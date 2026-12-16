"""USB primary ownership, WebRTC standby and exact frame ordering."""
import asyncio
import json
import struct
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
import numpy as np

from . import road_usb
from .live_protocol import ControlCadence
from .live_protocol import FrameSync


def raw(w=672, h=380, stamp=9876543210):
    return struct.pack('>4sIQHH', b'CVN1', 1520, stamp, w, h)+bytes([92])*(w*h)+bytes([128])*(w*h//2)


def observer():
    return SimpleNamespace(session_id='viewer', stop=asyncio.Event(), sync=FrameSync(),
        args=SimpleNamespace(endpoint=road_usb.ORIGIN), offer_camera_preview=Mock(),
        frame_queue=asyncio.Queue(1), counts={'received':0,'queue_dropped':0})


class RoadTransportTests(unittest.TestCase):
    def test_capture_rate_independent_of_vehicle_and_gpu(self):
        obj = observer()
        obj.detector = SimpleNamespace(control_max_fps=10, scheduler=Mock(side_effect=AssertionError()))
        feed = road_usb.RoadFeed(obj, 'viewer', 'c'*32)
        for active, expected in ((True,10),(False,5)):
            obj.control_observations_active = lambda: active
            self.assertEqual(feed.request_rate(), expected)
            obj.detector.scheduler.assert_not_called()
        self.assertFalse(hasattr(feed,'priority_reason'))

    def test_server_time_is_negotiated_and_the_camera_identity_is_unchanged(self):
        legacy = raw()
        packet = b'CVN3' + legacy[4:] + struct.pack('>III', 57000, 62000, 45000)
        info = {}
        frame, fid, stamp = road_usb.unpack_road(packet, 0, timing=info, service_time=True)
        self.assertEqual(info, dict(camera_pickup_ms=57., camera_dispatch_ms=62., usb_service_ms=45.))
        self.assertEqual((fid, stamp), (1520, 9876543210))
        np.testing.assert_array_equal(road_usb.unpack_road(legacy, 0)[0].to_ndarray(), frame.to_ndarray())
        for data, negotiated in [(packet, False), (legacy, True), (packet[:-4], True),
                                 (packet[:-4]+struct.pack('>I', 1500001), True)]:
            with self.assertRaises(ValueError):
                road_usb.unpack_road(data, 0, timing={}, service_time=negotiated)

    def test_usb_budget_charges_server_work_once_and_still_rejects_slow_wire(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj, 'viewer', 'a'*32)
        metrics = dict(camera_dispatch_ms=62., usb_pull_ms=88., usb_unpack_ms=1.)
        feed.offer_usb('old peer', 20, 991, 1., metrics)
        feed.offer_usb('invalid', 21, 992, 1.01, {**metrics, 'usb_service_ms':89.})
        feed.offer_usb('late', 22, 993, 1.02, {**metrics, 'usb_service_ms':15.9})
        self.assertEqual(feed.stats['usb_slow'], 2)
        self.assertEqual(feed.stats['usb_invalid_timing'], 1)
        self.assertTrue(obj.frame_queue.empty())
        feed.offer_usb('fresh', 23, 994, 1.03, {**metrics, 'usb_service_ms':45.})
        feed.offer_usb('replay', 23, 994, 1.04, {**metrics, 'usb_service_ms':45.})
        frame, received, _, key = obj.frame_queue.get_nowait()
        self.assertEqual((frame, received, obj.sync.source_timestamp(key, 1.05)), ('fresh', 1.03, 994))
        self.assertEqual(feed.stats['usb_budget_recovered'], 1)

    def test_only_negotiated_usb_timing_stays_bound_to_its_own_source(self):
        legacy=raw()
        current=b'CVN2'+legacy[4:]+struct.pack('>II',45000,46810)
        metrics={}
        actual,fid,stamp=road_usb.unpack_road(current,0,timing=metrics)
        self.assertEqual(metrics,{'camera_pickup_ms':45.,'camera_dispatch_ms':46.81})
        np.testing.assert_array_equal(actual.to_ndarray(),road_usb.unpack_road(legacy,0)[0].to_ndarray())
        for packet in (legacy,current[:-1],current[:-8]+struct.pack('>II',300,299),
                       current[:-8]+struct.pack('>II',1,100001)):
            with self.assertRaises(ValueError):road_usb.unpack_road(packet,0,timing={})
        with self.assertRaises(ValueError):road_usb.unpack_road(current,0)
        sync=FrameSync()
        key=sync.add_usb(fid,stamp,1.,metrics)
        self.assertEqual(sync.camera_timing(key,1.5),metrics)
        self.assertFalse(sync.camera_timing(key,3.1))
        self.assertFalse(sync.camera_timing(stamp,1.5))

    def test_private_scalers_preserve_chroma_and_do_not_change_an_older_frame(self):
        from av.video.reformatter import VideoReformatter
        from .resident_inference import ResidentDetector
        converter = VideoReformatter()
        detector = ResidentDetector(SimpleNamespace())
        rng = np.random.default_rng(28)
        previous = None
        for i, (w,h) in enumerate([(642,402),(642,402),(672,380),(672,380),(642,402)], 1):
            packet = struct.pack('>4sIQHH', b'CVN1', i, 1000+i, w, h) + rng.bytes(w*h*3//2)
            expected, _, _ = road_usb.unpack_road(packet, 0)
            actual, fid, stamp = road_usb.unpack_road(packet, 0, converter)
            self.assertEqual((fid,stamp),(i,1000+i))
            np.testing.assert_array_equal(actual.to_ndarray(),expected.to_ndarray())
            rgb = detector._pixels(actual)
            np.testing.assert_array_equal(rgb,expected.to_ndarray(format='bgr24'))
            if previous is not None:
                old, saved, colors = previous
                np.testing.assert_array_equal(old.to_ndarray(),saved)
                np.testing.assert_array_equal(old.to_ndarray(format='bgr24'),colors)
            previous = actual,actual.to_ndarray().copy(),rgb
        self.assertIsNot(converter,detector.converter)

    def test_nv12_full_frame_dimensions_and_identity(self):
        for w, h, height in ((642,402,604),(672,380,546)):
            frame, fid, stamp = road_usb.unpack_road(raw(w,h), 0)
            self.assertEqual((fid,stamp), (1520,9876543210))
            image = frame.to_ndarray(format='bgr24')
            self.assertEqual(image.shape, (height,964,3))
            self.assertLess(abs(float(np.mean(image))-88.), 4.)

    def test_rejects_repeat_truncation_and_invalid_header(self):
        packet = raw()
        for data in [b'',packet[:15],packet[:-1],packet+b'x',b'CVF2'+packet[4:],raw(640,480),raw(stamp=0)]:
            with self.assertRaises(ValueError):
                road_usb.unpack_road(data, 0)
        with self.assertRaises(ValueError):
            road_usb.unpack_road(packet, 9876543210)

    def test_usb_frame_key_cannot_collide_with_late_rtp_mapping(self):
        sync = FrameSync()
        key = sync.add_usb(456, 123, 10.)
        sync.add(struct.pack('>4sIIQ',b'CVF2',789,123,456), 10.1)
        self.assertEqual(sync.frame_id(123,10.2),789)
        self.assertEqual(sync.frame_id(key,10.2),456)
        self.assertEqual(sync.source_timestamp(key,10.2),123)
        self.assertIsNone(sync.frame_id(key,12.01))

    def test_no_recovery_off_usb_or_without_negotiated_key(self):
        obj=observer()
        for key in [None,'','q'*32,'a'*31,True]:
            self.assertIsNone(road_usb.RoadFeed(obj,'viewer',key).key)
        obj.args.endpoint='http://example.org:7000'
        self.assertIsNone(road_usb.RoadFeed(obj,'viewer','a'*32).key)

    def test_no_key_keeps_webrtc_preview_and_rejects_usb(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer',None)
        feed.rtp('legacy',None)
        feed.offer_usb('invalid',1,50,time.monotonic(),None)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'legacy')
        self.assertEqual(feed.stats['primary'],'webrtc')
        self.assertEqual(feed.stats['fallback_count'],0)
        self.assertEqual(feed.stats['usb_frames'],0)

    def test_paced_usb_gets_full_rate_preview_without_extra_inference_or_usb_pulls(self):
        # Same 20 Hz camera on both paths. Model pressure intentionally
        # admits USB at 10 or 5 Hz. Neither policy should freeze the display.
        for stride in (2, 4):
            obj = observer()
            feed = road_usb.RoadFeed(obj, 'viewer', 'a'*32)
            queued = []
            for n in range(40):
                at = 10. + .05*n
                if n % stride == 0:
                    feed.offer_usb(('usb', n), n, 100+n, at, None)
                    feed.usb_until = at + stride*.05 + .02
                obj.sync.add(struct.pack('>4sIIQ', b'CVF2', n, n, 100+n), at)
                with patch.object(road_usb.time, 'monotonic', return_value=at+.005):
                    feed.rtp(('rtp', n), n)
                if not obj.frame_queue.empty():
                    queued.append(obj.frame_queue.get_nowait()[0])
            self.assertEqual([c.args[0][1] for c in obj.offer_camera_preview.call_args_list], list(range(40)))
            self.assertEqual(queued, [('usb', i) for i in range(0, 40, stride)])
            self.assertEqual(obj.counts, dict(received=len(queued), queue_dropped=0))
            self.assertEqual(feed.stats['rtp_preview_only'], 40-len(queued))
            self.assertEqual(feed.stats['fallback_count'], 0)

    def test_preview_cannot_steal_an_exposure_or_promote_late_metadata(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj, 'viewer', 'a'*32)
        feed.offer_usb('first', 10, 500, 10., None)
        obj.frame_queue.get_nowait()
        with patch.object(road_usb.time, 'monotonic', return_value=10.10):
            feed.rtp('warm', 77)
        self.assertEqual(obj.offer_camera_preview.call_count, 1)
        obj.sync.add(struct.pack('>4sIIQ', b'CVF2', 12, 77, 600), 10.14)
        with patch.object(road_usb.time, 'monotonic', return_value=10.14):
            feed.resolve_pending()
        obj.offer_camera_preview.assert_called_with('warm', 10.10, 'viewer')
        self.assertTrue(obj.frame_queue.empty())
        self.assertEqual(feed.last_identity, (10, 500))
        self.assertEqual(obj.last_frame_at, 10.)
        self.assertEqual(feed.stats['source'], 'usb_road')
        for fid, stamp in ((11, 550), (12, 600), (13, 650)):
            feed.offer_usb(fid, fid, stamp, 10.15, None)
            self.assertEqual(obj.frame_queue.get_nowait()[0], fid)
        self.assertEqual([c.args[0] for c in obj.offer_camera_preview.call_args_list], ['first', 'warm', 13])

    def test_normal_100ms_usb_interval_does_not_cause_an_80ms_standby_switch(self):
        obj = observer()
        obj.detector = SimpleNamespace(control_max_fps=10)
        obj.control_observations_active = lambda:True
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.offer_usb('first',10,500,10.,None)
        obj.frame_queue.get_nowait()
        for key,fid,stamp in [(1,10,500),(2,11,550),(3,12,600)]:
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',fid,key,stamp),10.)
        with patch.object(road_usb.time,'monotonic',return_value=10.100):
            feed.rtp('still-preview',2)
        self.assertTrue(obj.frame_queue.empty())
        with patch.object(road_usb.time,'monotonic',return_value=10.125):
            feed.rtp('same',1)
            self.assertTrue(obj.frame_queue.empty())
            feed.rtp('next',2)
        self.assertEqual(feed.stats['fallback_count'],1)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'next')
        feed.offer_usb('duplicate',11,550,10.13,None)
        self.assertTrue(obj.frame_queue.empty())
        feed.offer_usb('recovered',12,600,10.14,None)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'recovered')
        self.assertEqual(feed.stats['usb_returns'],1)

    def test_usb_primary_exact_deadline_in_both_directions(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.offer_usb('first',10,500,10.,None)
        for key,fid,stamp in [(1,11,550),(2,12,600),(3,13,650)]:
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',fid,key,stamp),10.)
        with patch.object(road_usb.time,'monotonic',return_value=10.124):
            for _ in range(8):
                feed.rtp('warm',1)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'first')
        with patch.object(road_usb.time,'monotonic',return_value=10.125):
            feed.rtp('standby',2)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'standby')
        self.assertEqual(feed.stats['fallback_count'],1)
        for fid,stamp in [(11,650),(13,550),(12,600)]:
            feed.offer_usb('behind',fid,stamp,10.13,None)
        self.assertTrue(obj.frame_queue.empty())
        # The tie itself is never published. A consistently earlier RTP
        # arrival cannot starve a recovered USB connection indefinitely.
        with patch.object(road_usb.time,'monotonic',return_value=10.17):
            feed.rtp('early',3)
        feed.offer_usb('recovered',13,650,10.18,None)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'recovered')
        self.assertEqual(feed.stats['usb_frames'],2)
        self.assertEqual(feed.stats['usb_returns'],1)
        self.assertEqual(feed.stats['usb_behind'],3)
        self.assertEqual(feed.stats['source'],'usb_road')
        self.assertEqual(obj.counts['received'],3)

    def test_late_mapping_charges_original_arrival_and_never_reorders(self):
        obj=observer()
        feed=road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.offer_usb('usb',1035,500,10.,None)
        obj.frame_queue.get_nowait()
        with patch.object(road_usb.time,'monotonic',return_value=10.15):
            for key,fid,stamp in [(1,1033,400),(2,1036,450),(3,1035,600),(4,1035,500)]:
                obj.sync.add(struct.pack('>4sIIQ',b'CVF2',fid,key,stamp),10.14)
                feed.rtp('old',key)
            feed.rtp('new',5)
        self.assertEqual(feed.stats['rtp_behind'],4)
        self.assertTrue(obj.frame_queue.empty())
        with patch.object(road_usb.time,'monotonic',return_value=10.18):
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',1036,5,550),10.18)
            feed.resolve_pending()
            feed.resolve_pending()
        self.assertEqual(obj.frame_queue.get_nowait(),('new',10.15,'viewer',5))
        self.assertEqual(obj.counts['received'],2)

    def test_expired_unmapped_and_previous_session_cannot_publish(self):
        obj=observer()
        feed=road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.usb_until=10.
        with patch.object(road_usb.time,'monotonic',return_value=10.1):
            feed.rtp('unsynced',42)
        obj.sync.add(struct.pack('>4sIIQ',b'CVF2',42,42,500),10.24)
        with patch.object(road_usb.time,'monotonic',return_value=10.24):
            feed.resolve_pending()
        self.assertIsNone(feed.pending_rtp)
        obj.session_id='new'
        feed.rtp('old',42)
        feed.offer_usb('old',43,550,10.25,None)
        self.assertTrue(obj.frame_queue.empty())
        obj.offer_camera_preview.assert_not_called()

    def test_usb_clears_pending_rtp_and_ignores_late_or_slow_response(self):
        obj=observer()
        feed=road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.usb_until=10.
        with patch.object(road_usb.time,'monotonic',return_value=10.1):
            feed.rtp('web',1)
        timing=dict(camera_dispatch_ms=50,usb_pull_ms=85,usb_unpack_ms=2)
        feed.offer_usb('late',12,600,10.11,timing)
        self.assertEqual(feed.stats['usb_slow'],1)
        self.assertIsNone(feed.last_identity)
        self.assertNotIn(('usb',600),obj.sync.rows)
        feed.offer_usb('recovered',13,650,10.12,None)
        self.assertIsNone(feed.pending_rtp)
        obj.sync.add(struct.pack('>4sIIQ',b'CVF2',12,1,600),10.13)
        feed.resolve_pending()
        self.assertEqual(obj.frame_queue.get_nowait()[0],'recovered')
        self.assertEqual(obj.counts['received'],1)


class ReceiverTests(unittest.IsolatedAsyncioTestCase):
    async def test_off_usb_never_requests_a_frame(self):
        obj=observer()
        obj.args.endpoint='http://example.org:7000'
        feed=road_usb.RoadFeed(obj,'viewer','a'*32)
        http=Mock()
        await feed.receive_usb(http)
        await feed.recover(http,SimpleNamespace(connectionState='connected'))
        http.ws_connect.assert_not_called()

    async def test_session_change_during_usb_receive_cannot_publish(self):
        obj=observer()
        feed=road_usb.RoadFeed(obj,'viewer','c'*32)
        requests=[]
        class Camera:
            def ws_connect(self,*args,**kwargs):return self
            async def __aenter__(self):return self
            async def __aexit__(self,*args):pass
            async def receive_json(self,**kwargs):return {}
            async def send_bytes(self,value):requests.append(value)
            async def receive(self,**kwargs):
                obj.session_id='different'
                return SimpleNamespace(type=aiohttp.WSMsgType.BINARY,data=raw())
        await feed.receive_usb(Camera())
        self.assertEqual(requests,[b'next'])
        self.assertEqual(feed.stats['usb_frames'],0)
        self.assertTrue(obj.frame_queue.empty())



    async def test_only_one_pull_and_preview_does_not_require_inference(self):
        key = 'c'*32
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer',key)
        requests = []
        async def handler(request):
            if request.headers.get('X-Road-Session') != key:
                raise web.HTTPForbidden()
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_json({'rtp_sent':0,'encoded_frames':0,'private':key,'error_stage':'packet','error_type':'TypeError'})
            requests.append(await ws.receive_bytes())
            await ws.send_bytes(raw())
            await ws.close()
            return ws
        app = web.Application()
        app.router.add_get('/road-usb',handler)
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            with patch.object(road_usb,'ROAD_URL',str(server.make_url('/road-usb')).replace('http:','ws:')):
                await asyncio.wait_for(feed.receive_usb(http), 2)
        self.assertEqual(requests,[b'next'])
        self.assertEqual(feed.stats['source'],'usb_road')
        self.assertEqual(feed.stats['sender_at_connect'],dict(rtp_sent=0, encoded_frames=0, error_stage='packet', error_type='TypeError'))
        self.assertNotIn(key,json.dumps(feed.stats))
        obj.offer_camera_preview.assert_called_once()
        frame, now, session, identity = obj.frame_queue.get_nowait()
        self.assertEqual((session, frame.width, obj.sync.frame_id(identity,now)),('viewer',964,1520))
        self.assertEqual(obj.sync.source_timestamp(identity,now),9876543210)


class PacedFreshPullTests(unittest.IsolatedAsyncioTestCase):
    def native_feed(self):
        from .live_protocol import PLAN
        obj = observer()
        obj.args.native_road = True
        obj.control_observations_active = lambda:True
        cadence = ControlCadence()
        cadence.select('viewer', True, 20, 20, plan=PLAN)
        for _ in range(2):
            cadence.observe(0, 0, deferred=True)
        self.assertEqual(cadence.limit, 8)
        obj.detector = SimpleNamespace(control_max_fps=20, cadence=cadence, pair_anchor=lambda _:10.014)
        feed = road_usb.RoadFeed(obj, 'viewer', 'a'*32)
        feed.stats['usb_latest_supported'] = True
        feed.pull_slot = 10.014
        feed.latest_started = 9.941
        feed.usb_until = 9.990
        return obj,feed

    def test_eight_hz_lead_covers_repeated_jitter_but_not_an_outlier(self):
        obj,feed = self.native_feed()
        for values,expected in (([.050]*4+[.130],.050),([.048,.050,.050,.069,.120],.058),
                                ([.073,.075,.075,.089,.099],.080)):
            feed.pull_times.clear()
            feed.pull_times.extend(values)
            earliest,wake,target = feed.scheduled_pull(9.940,8,10.002)
            self.assertAlmostEqual(target,10.114)
            self.assertAlmostEqual(target-wake,expected)
            self.assertGreaterEqual(wake,earliest)
            feed.stats['usb_latest_supported'] = False
            self.assertAlmostEqual(target-feed.scheduled_pull(9.940,8,10.002)[1],values[2])
            feed.stats['usb_latest_supported'] = True

    async def test_js72_fallback_yields_to_newer_usb_with_its_exact_clock(self):
        obj,feed = self.native_feed()
        obj.sync.add(struct.pack('>4sIIQ',b'CVF2',2936,71,201645737181),10.002)
        with patch.object(road_usb,'time',SimpleNamespace(monotonic=lambda:10.004563)):
            feed.rtp('standby',71)
        item = obj.frame_queue.get_nowait()
        async def arrival(get, timeout):
            self.assertAlmostEqual(timeout,.008)
            feed.offer_usb('usb',2937,201699013059,10.020051,None)
            return await get
        with patch.object(road_usb,'time',SimpleNamespace(monotonic=lambda:10.014)), \
             patch.object(road_usb.asyncio,'wait_for',arrival):
            frame,received,session,key = await feed.prefer_latest_usb(item)
        self.assertEqual((frame,session,received),('usb','viewer',10.020051))
        self.assertEqual(obj.sync.frame_id(key,10.022),2937)
        self.assertEqual(obj.sync.source_timestamp(key,10.022),201699013059)
        self.assertEqual(obj.counts,{'received':2,'queue_dropped':1})
        self.assertEqual(feed.stats['usb_grace_used'],1)
        self.assertTrue(obj.frame_queue.empty())

    async def test_live_consumer_uses_new_identity_and_preserves_the_deadline_origin(self):
        from . import live,live_protocol
        from .test_observer_shadow_logging import consume_frames
        chosen = []
        async def prepare(obj, _):
            session = obj.session_id
            obj.args.native_road = True
            obj.args.endpoint = road_usb.ORIGIN
            obj.counts.update(received=0, queue_dropped=0)
            obj.control_observations_active = lambda:True
            obj.offer_camera_preview = Mock()
            obj.sync = FrameSync()
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',2936,100,201645737181),time.monotonic())
            obj.road_feed = feed = road_usb.RoadFeed(obj,session,'a'*32)
            feed.stats['usb_latest_supported'] = True
            feed.last_identity = (2936,201645737181)
            feed.request_rate = lambda:8
            feed.pull_slot = 10.014
            feed.latest_started = 9.941
            feed.usb_until = 9.990
            obj.detector.cadence = ControlCadence()
            obj.detector.cadence.select(session,True,20,20,plan=live_protocol.PLAN)
            obj.detector.cadence.limit = 8
            original = obj.detector.process
            def process(frame,session,received):
                chosen.append((frame,received))
                return original(frame,session,received)
            obj.detector.process = process
            original_prefer = feed.prefer_latest_usb
            async def arrival(item):
                stamp = time.monotonic()
                feed.offer_usb('latest',2937,201699013059,stamp,None)
                self.assertEqual(item[3],100)
                with patch.object(road_usb,'time',SimpleNamespace(monotonic=lambda:10.014)):
                    newer = await original_prefer((item[0],10.004,session,100))
                self.assertEqual(newer[1],stamp)
                obj.detector.cadence = None
                return newer
            feed.prefer_latest_usb = arrival
        obj,shown,_,_=await consume_frames(live.Observer.consume,on_ready=prepare)
        self.assertEqual(chosen,[('latest',shown[0]['received_monotonic_s'])])
        self.assertEqual(shown[0]['source_frame_id'],2937)
        self.assertEqual(shown[0]['source_timestamp_eof_ns'],201699013059)
        self.assertEqual(obj.counts['processed'],1)

    async def test_grace_timeout_keeps_original_standby_and_no_orphan_reader(self):
        obj,feed = self.native_feed()
        item = ('standby',10.004563,'viewer',71)
        with patch.object(road_usb,'time',SimpleNamespace(monotonic=lambda:10.014)):
            self.assertIs(await feed.prefer_latest_usb(item),item)
        self.assertEqual((feed.stats['usb_grace_checks'],feed.stats['usb_grace_used']),(1,0))
        feed.offer_usb('late',2937,201699013059,10.034,None)
        await asyncio.sleep(0)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'late')
        self.assertEqual(obj.counts['queue_dropped'],0)

    async def test_no_grace_on_miss_stall_session_change_legacy_or_recording(self):
        for mode in ('not_pending','slow','old','no_slot','late','different','legacy','record','old_peer','other_rate'):
            obj,feed = self.native_feed()
            item = ('standby',10.004563,'viewer',71)
            if mode=='not_pending': feed.latest_started = None
            if mode=='slow': feed.latest_started = 9.90
            if mode=='old': item = ('standby',9.960,'viewer',71)
            if mode=='no_slot': feed.pull_slot = None
            if mode=='late': feed.pull_slot = 10.
            if mode=='different': obj.session_id = 'other'
            if mode=='legacy': obj.args.native_road = False
            if mode=='record': obj.control_observations_active = lambda:False
            if mode=='old_peer': feed.stats['usb_latest_supported'] = False
            if mode=='other_rate': obj.detector.cadence.limit = 12
            with patch.object(road_usb,'time',SimpleNamespace(monotonic=lambda:10.014)):
                self.assertIs(await feed.prefer_latest_usb(item),item)
            self.assertEqual(feed.stats['usb_grace_checks'],0,mode)

    async def exchange(self, *, active=True, support=True, service=True, missed=False, fps=10, late=False, latest=False, count=4, interval=None, on_wait=None):
        obj = observer()
        obj.detector = SimpleNamespace(control_max_fps=fps, cadence=ControlCadence())
        obj.detector.cadence.select('viewer',active,20,fps)
        obj.control_observations_active = lambda: active
        feed = road_usb.RoadFeed(obj, 'viewer', 'c'*32)
        sent = []
        starts = []
        frames = []
        t = [100.]
        class Camera:
            def ws_connect(self, *args, **kwargs):
                self.headers = kwargs['headers']
                return self

            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass

            async def receive_json(self, **kwargs):
                info = {'timing':'usb-age-v1'}
                if support: info['fresh_pull'] = 'one-v1'
                if service: info['service_time'] = 'us-v1'
                if latest: info['latest_pull'] = 'one-v2'
                return info

            async def send_bytes(self, value):
                sent.append(value)
                starts.append(t[0])

            async def receive(self, **kwargs):
                if len(sent) == count:
                    obj.stop.set()
                    return None
                t[0] += .032 if fps == 20 else .060
                if missed and len(sent) == 2:
                    return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data='fresh_miss')
                fid = 1300 + len(sent)*(1 if fps == 20 else 2)
                frames.append(fid)
                buf = raw()[road_usb.HEADER.size:]
                pick = 42000 if late else 26000
                trailer = struct.pack('>III', pick, pick + 2000, 20000) if service else struct.pack('>II', 26000, 28000)
                data = road_usb.HEADER.pack(b'CVN3' if service else b'CVN2', fid, fid*50000000, 672, 380) + buf + trailer
                return SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=data)

        async def sleep(seconds):
            t[0] += seconds
            if on_wait:
                on_wait(obj.detector.cadence, starts, t[0])

        camera = Camera()
        with patch.object(road_usb, 'time', SimpleNamespace(monotonic=lambda:t[0])), patch.object(road_usb.asyncio, 'sleep', sleep):
            await feed.receive_usb(camera)
        if interval:
            self.assertEqual(len(starts),count)
            for previous, current in zip(starts, starts[1:]):
                self.assertAlmostEqual(current-previous,interval)
        self.assertEqual(camera.headers['X-Road-Fresh'], 'one-v1')
        if latest:
            self.assertEqual(camera.headers.get('X-Road-Latest'), 'one-v2')
        self.assertEqual(obj.counts['received'], len(frames))
        self.assertEqual(feed.last_identity, (frames[-1], frames[-1]*50000000))
        self.assertEqual(obj.offer_camera_preview.call_count,len(frames))
        return sent, feed.stats

    async def test_20hz_pull_keeps_latest_exposures_and_5hz_recording(self):
        for active, interval in ((True,.050),(False,.200)):
            sent, stats = await self.exchange(active=active, fps=20, latest=True, interval=interval, count=21)
            self.assertEqual(sent, [b'next']+[b'latest']*20)
            self.assertEqual(stats['usb_frames'], 20)

    async def test_request_rechecks_worker_deadline_after_sleep(self):
        # Worker replies while the camera loop is sleeping. Fetch early enough
        # for 60ms USB service, without accumulating an extra 70ms in the queue.
        def worker(cadence, starts, now):
            cadence.ready_at = starts[-1] + .170
        _, stats = await self.exchange(latest=True, interval=.107, count=6, on_wait=worker)
        self.assertEqual(stats['aligned_pulls'], 5)
        self.assertAlmostEqual(stats['alignment_ms'], 35.)

    async def test_rate_drop_during_sleep_never_bursts(self):
        def backoff(cadence, starts, now):
            if cadence.limit == 20:
                for _ in range(3):
                    cadence.observe(.060, .070)
        _, stats = await self.exchange(fps=20, latest=True, interval=.100, count=6, on_wait=backoff)
        self.assertEqual(stats['aligned_pulls'], 0)

    def test_balanced_pull_matches_primary_with_jitter_and_skips_missed_slots(self):
        from .live_protocol import PLAN
        obj = observer()
        c = ControlCadence()
        c.select('viewer',True,20,20,plan=PLAN)
        obj.detector = SimpleNamespace(cadence=c, pair_anchor=lambda now:10.014)
        feed = road_usb.RoadFeed(obj, 'viewer', 'c'*32)
        feed.pull_times.extend([.048,.050,.049,.135,.048])
        feed.pull_slot = 10.014
        previous = 10.014-.049
        for slot in (2,3,5,7,8,10):
            earliest, wake, target = feed.scheduled_pull(previous,12,previous+.049)
            self.assertGreaterEqual(wake,earliest)
            self.assertAlmostEqual(target,10.014+slot*.05)
            self.assertAlmostEqual(wake+.049,target)
            feed.pull_slot = target
            previous = wake
        _, wake, target = feed.scheduled_pull(previous,12,10.699)
        self.assertGreaterEqual(target,10.764)
        self.assertGreaterEqual(wake,10.699)
        c.select('other',True,20,20,plan=PLAN)
        self.assertIsNone(feed.scheduled_pull(previous,12,10.7)[2])

    def test_alignment_never_borrows_from_another_stream_or_recording(self):
        obj = observer()
        cadence = ControlCadence()
        obj.detector = SimpleNamespace(cadence=cadence)
        feed = road_usb.RoadFeed(obj, 'viewer', 'c'*32)
        cadence.select('viewer', True, None, 20)
        cadence.ready_at = 12.080
        self.assertEqual(feed.aligned_pull(12., 10), 12.)
        feed.pull_times.extend([.030, .032, .135, .032, .031])
        self.assertAlmostEqual(feed.aligned_pull(12., 10), 12.045)
        self.assertEqual(feed.aligned_pull(12., 5), 12.)
        cadence.select('viewer', True, 20, 20)
        cadence.ready_at = 12.055
        self.assertEqual(feed.aligned_pull(12., 20), 12.)
        cadence.select('next', True, 20, 20)
        self.assertEqual(cadence.ready_at, 0.)
        cadence.ready_at = 12.080
        self.assertEqual(feed.aligned_pull(12., 20), 12.)

    def test_constant_usb_does_not_drift_away_from_worker(self):
        obj = observer()
        for rate, turnaround in ((10, .060), (20, .025)):
            cadence = ControlCadence()
            cadence.select('viewer', True, rate, 20)
            obj.detector = SimpleNamespace(cadence=cadence)
            feed = road_usb.RoadFeed(obj, 'viewer', 'c'*32)
            previous = 0.
            waits = []
            for _ in range(120):
                start = feed.aligned_pull(previous + 1 / rate, rate)
                self.assertGreaterEqual(start, previous + 1 / rate)
                arrival = start + turnaround
                wait = max(.001, cadence.ready_at - arrival)
                cadence.ready_at = arrival + wait + .003 + 1 / rate
                feed.pull_times.append(turnaround)
                waits.append(wait)
                previous = start
            self.assertLess(max(waits), .009)
            self.assertGreater(120 / previous, rate * .91)

    async def test_fixed_cadence_with_or_without_late_frames(self):
        for active, late, interval in ((True,False,.100),(False,False,.200),(True,True,.100)):
            sent, stats = await self.exchange(active=active,late=late,latest=True,interval=interval,count=10)
            self.assertEqual(sent,[b'next']+[b'latest']*9)
            self.assertEqual(stats['paced_pulls'],9)

    async def test_missing_new_exposure_never_replays_or_retries_early(self):
        sent,stats = await self.exchange(latest=True, missed=True, late=True, interval=.100, count=8)
        self.assertEqual(sent,[b'next']+[b'latest']*7)
        self.assertEqual(stats['usb_fresh_misses'],1)
        self.assertEqual(stats['usb_frames'],6)

    async def test_negotiation_requires_fresh_and_service_capabilities(self):
        for support, service, latest, wire in ((True,True,False,b'fresh'), (False,True,True,b'next'),
                                                (True,False,True,b'next'),(True,True,True,b'latest')):
            sent, stats = await self.exchange(latest=latest, support=support, service=service, interval=.100)
            self.assertEqual(sent, [b'next']+[wire]*3)


class CpuTrialTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        from .cpu_trial import CpuTrial
        self.obj = obj = observer()
        obj.road_feed = road_usb.RoadFeed(obj, obj.session_id, 'd'*32)
        obj.road_feed.stats['source'] = 'usb_road'
        obj.counts['processed'] = 0
        obj.args.simulation, obj.args.resident_socket = False, 'test'
        obj.track_bridge = SimpleNamespace(remote={}, offer=Mock())
        obj.wifi_preview = SimpleNamespace(frame='old')
        obj.road_feed.last_usb_at = obj.last_frame_at = time.monotonic()
        self.trial = obj.cpu_trial = CpuTrial(obj, None)

    async def asyncTearDown(self):
        await self.trial.close(None)

    def activate(self):
        trial = self.trial
        trial.exclusive = True
        trial.guard_until = trial.expires = time.monotonic()+5
        trial.session = self.obj.session_id
        trial.entered, trial.available = asyncio.Event(), asyncio.Event()
        trial.last_stamp = 0
        trial.task = Mock()
        trial.task.done.return_value = False
        trial.reason = None

    async def test_only_one_accepted_nv12_without_timing_trailer_or_extra_pull(self):
        obj, trial, calls = self.obj, self.trial, []
        self.activate()
        packet = raw(642,402)
        class Camera:
            def ws_connect(self,*args,**kwargs):return self
            async def __aenter__(self):return self
            async def __aexit__(self,*args):pass
            async def receive_json(self,**kwargs):
                return {'timing':'usb-age-v1','service_time':'us-v1'}
            async def send_bytes(self,value):calls.append(value)
            async def receive(self,**kwargs):
                if len(calls)>1:
                    return SimpleNamespace(type=aiohttp.WSMsgType.CLOSED,data=None)
                data = b'CVN3'+packet[4:]+road_usb.SERVICE_TIMING.pack(10,20,30)
                return SimpleNamespace(type=aiohttp.WSMsgType.BINARY,data=data)
        try:
            self.assertEqual(obj.road_feed.request_rate(),20)
            await obj.road_feed.receive_usb(Camera())
            self.assertEqual(obj.road_feed.stats['usb_frames'],1)
            self.assertEqual(calls,[b'next',b'next'])
            self.assertEqual(trial.latest[1:3],(642,402))
            self.assertEqual(trial.latest[3], packet[road_usb.HEADER.size:])
            self.assertTrue(trial.skip_gpu('viewer'))
            self.assertIsNone(obj.wifi_preview.frame)
            self.assertTrue(trial.entered.is_set())
            obj.track_bridge.offer.assert_not_called()
        finally:
            trial.task = None

    async def test_newest_only_and_expired_or_unsafe_gate_immediately_releases(self):
        trial=self.trial
        try:
            for event in ('session','assist','stale','fallback','timeout'):
                self.obj.track_bridge.remote={}
                self.obj.road_feed.stats['source']='usb_road'
                self.obj.road_feed.last_usb_at=self.obj.last_frame_at=time.monotonic()
                self.activate()
                for i in [1,3,2]:
                    trial.offer('viewer',i,time.monotonic(),642,402,bytes([i]))
                self.assertEqual(trial.latest[-1],b'\x03')
                if event=='assist': self.obj.track_bridge.remote['control_request']=True
                if event=='stale': self.obj.road_feed.last_usb_at-=2
                if event=='fallback':
                    self.obj.road_feed.stats['source']='webrtc'
                    self.obj.road_feed.last_usb_at=None
                if event=='timeout': trial.guard_until-=10
                self.assertFalse(trial.skip_gpu('other' if event=='session' else 'viewer'))
                trial.task.cancel.assert_called_once()
                self.assertFalse(trial.exclusive)
        finally:
            trial.task = None

    async def test_short_webrtc_fallback_during_both_phases_uses_only_fresh_usb(self):
        from . import cpu_trial
        obj, trial = self.obj, self.trial
        feed = obj.road_feed
        clock = SimpleNamespace(monotonic=lambda:now)
        now = time.monotonic()
        trial.session = obj.session_id
        with patch.object(road_usb,'time',clock), patch.object(cpu_trial,'time',clock):
            try:
                for i in range(5):
                    if i == 2:
                        self.activate()
                    base = 100+i*3
                    feed.offer_usb('original', base, base, now, None)
                    received = now
                    now += .18
                    obj.sync.add(struct.pack('>4sIIQ',b'CVF2',base+1,i,base+1),now)
                    feed.rtp('standby',i)
                    self.assertEqual(feed.stats['source'],'webrtc')
                    self.assertEqual(feed.last_usb_at,received)
                    trial.check_session()
                    self.assertEqual(trial.skip_gpu(obj.session_id), i>=2)
                    if i>=2:
                        self.assertFalse(trial.available.is_set())
                        self.assertEqual(feed.request_rate(),20)
                        trial.task.cancel.assert_not_called()
                    now += .04
                    feed.offer_usb('back',base+2,base+2,now,None)
                    self.assertEqual(feed.stats['source'],'usb_road')
                    self.assertEqual(feed.last_usb_at,now)
                    now += .05
                self.assertEqual((feed.stats['fallback_count'],feed.stats['usb_returns']),(5,5))
                obj.track_bridge.offer.assert_not_called()
            finally:
                trial.task = None

    async def test_only_valid_new_usb_exposures_refresh_timeout(self):
        from . import cpu_trial
        obj, trial = self.obj, self.trial
        feed = obj.road_feed
        now = time.monotonic()
        clock = SimpleNamespace(monotonic=lambda:now)
        with patch.object(road_usb,'time',clock), patch.object(cpu_trial,'time',clock):
            feed.offer_usb('original',1,1,now,None)
            received = now
            self.activate()
            try:
                now += .20
                obj.sync.add(struct.pack('>4sIIQ',b'CVF2',2,9,2),now)
                feed.rtp('standby',9)
                feed.offer_usb('duplicate',2,2,now,None)
                feed.offer_usb('late',3,3,now,dict(usb_pull_ms=120,usb_unpack_ms=3,camera_dispatch_ms=45))
                feed.offer_usb('bad timing',4,4,now,dict(usb_pull_ms=20,usb_service_ms=30))
                self.assertEqual(feed.last_usb_at,received)
                self.assertTrue(trial.skip_gpu('viewer'))
                now = received + cpu_trial.USB_MAX_GAP + .01
                obj.sync.add(struct.pack('>4sIIQ',b'CVF2',5,10,5),now)
                feed.rtp('still playing',10)
                self.assertEqual(obj.last_frame_at,now)
                self.assertEqual(feed.stats['usb_frames'],1)
                self.assertFalse(trial.skip_gpu('viewer'))
                self.assertIn('0.6초',trial.reason)
                self.assertFalse(trial.exclusive)
                trial.task.cancel.assert_called_once()
            finally:
                trial.task = None

    async def test_initial_rtp_only_and_replaced_session_cannot_start(self):
        from .cpu_trial import Blocked
        obj, trial = self.obj, self.trial
        trial.session = obj.session_id
        feed = obj.road_feed = road_usb.RoadFeed(obj,obj.session_id,'c'*32)
        self.assertIsNone(feed.last_usb_at)
        feed.stats['source']='webrtc'
        with self.assertRaisesRegex(Blocked,'첫 원본'):
            trial.check_session()
        feed.last_usb_at=time.monotonic()
        feed.session='another'
        with self.assertRaisesRegex(Blocked,'세션'):
            trial.check_session()

    async def test_expiry_inside_measurement_preserves_cleanup_and_reason(self):
        from .cpu_trial import Blocked
        trial = self.trial
        self.activate()
        completed = asyncio.Event()
        async def measure():
            trial.task = asyncio.current_task()
            self.obj.road_feed.last_usb_at = time.monotonic()-1
            try:
                with self.assertRaisesRegex(Blocked,'0.6초'):
                    await trial.measure(True,1)
            finally:
                await asyncio.sleep(0)
                completed.set()
        try:
            await asyncio.create_task(measure())
            self.assertTrue(completed.is_set())
            self.assertFalse(trial.exclusive)
        finally:
            trial.task = None

    async def test_park_check_and_model_are_required(self):
        from . import cpu_trial, mobile_manager
        with patch.object(mobile_manager,'maintenance_sample',return_value='offroad') as check:
            with self.assertRaises(cpu_trial.Blocked):
                cpu_trial.check_parked()
            check.assert_called_once_with(True,park_only=True)
        with patch.object(mobile_manager,'maintenance_sample',return_value='parked_gear'), patch.object(cpu_trial,'LOADED') as path:
            path.read_bytes.return_value = b'{"backend":"trt","sha256":"wrong"}'
            with self.assertRaises(cpu_trial.Blocked):
                cpu_trial.check_parked()
            path.read_bytes.return_value=json.dumps(dict(backend='trt',sha256=cpu_trial.MODELS['n16'][1]))
            cpu_trial.check_parked()

    async def test_handoff_is_not_a_second_completion_and_restarts_fail_closed(self):
        from .cpu_trial import Sampler
        sample = Sampler()
        for t,n,busy,pending in [(0,0,True,False),(.018,0,False,True),(.033,1,False,False),
                                (.05,1,True,False),(.08,2,False,False),(.10,2,True,False)]:
            sample.observe(dict(owner_pid=4,generation='a',updated=t,frames=n,busy=busy,reply_pending=pending))
        result=sample.summary(0,.10)
        self.assertEqual((result['n16_samples'],result['n16_mean_ms'],result['n16_p95_ms'],result['n16_hz']),
                         (2,31.5,33,20))
        sample.observe(dict(owner_pid=4,generation='b'))
        self.assertTrue(sample.fault)

    async def test_no_implicit_start_duplicate_or_cross_site_post(self):
        from aiohttp.test_utils import TestClient
        from .cpu_trial import add_routes
        app = web.Application()
        trial = Mock()
        trial.close = self.trial.close
        trial.status.return_value = dict(running=False)
        add_routes(app,trial)
        async with TestClient(TestServer(app)) as client:
            api='/api/cpu-trial'
            self.assertEqual((await client.get(api)).status,200)
            self.assertEqual((await client.post(api,json={'action':'start'})).status,403)
            head={'Origin':str(client.make_url('/')).rstrip('/')}
            self.assertEqual((await client.post(api,json={'action':'start','url':'extra'},headers=head)).status,400)
            trial.start.assert_not_called()
            self.assertEqual((await client.post(api,json={'action':'start'},headers=head)).status,200)
            trial.start.return_value=False
            self.assertEqual((await client.post(api,json={'action':'start'},headers=head)).status,409)
            self.assertEqual((await client.post(api,json={'action':'stop'},headers=head)).status,200)
            trial.abort.assert_called_once()

    async def test_cancel_before_first_schedule_is_reusable(self):
        trial = self.trial
        self.assertTrue(trial.start())
        self.assertFalse(trial.start())
        await trial.close(None)
        self.assertFalse(trial.status()['running'])
        self.assertFalse(trial.exclusive)

    async def test_missing_usb_never_suspends_gpu_or_downloads(self):
        from . import cpu_detector
        self.obj.road_feed = None
        with patch.object(cpu_detector,'prepare_files') as setup:
            self.trial.start()
            await self.trial.task
            setup.assert_not_called()
            self.assertEqual(self.trial.data['phase'],'stopped')
            self.assertFalse(self.trial.exclusive)

    async def test_worker_failure_or_stop_releases_gpu_and_verifies_new_completion(self):
        from unittest.mock import AsyncMock
        from . import cpu_trial
        import tempfile
        trial=self.trial
        async def measure(cpu,seconds):
            if cpu:
                if failed: raise cpu_trial.Blocked('failed')
                await asyncio.sleep(3)
        async def camera():
            while True:
                self.obj.road_feed.last_usb_at = self.obj.last_frame_at = time.monotonic()
                if not trial.skip_gpu('viewer'):
                    self.obj.counts['processed'] += 1
                await asyncio.sleep(.01)
        trial.measure=measure
        task=asyncio.create_task(camera())
        try:
            for failed in (True,False):
                worker=Mock(returncode=None)
                worker.stdout.readline=AsyncMock(return_value=b'READY\n')
                worker.wait=AsyncMock()
                trial.open_worker=AsyncMock(return_value=worker)
                with tempfile.TemporaryDirectory() as root, patch.object(cpu_trial.cpu_detector,'prepare_files',return_value=root), \
                      patch.object(cpu_trial,'check_parked'),patch.object(cpu_trial,'Sampler'):
                    self.assertTrue(trial.start())
                    await asyncio.wait_for(trial.entered.wait(),1)
                    if not failed: trial.abort()
                    await asyncio.wait_for(trial.task,1)
                    self.assertFalse(trial.exclusive)
                    self.assertTrue(trial.data['gpu_resumed'])
                    self.assertEqual(trial.data['phase'],'stopped')
                    worker.kill.assert_called_once()
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)

    async def test_cache_rejects_bad_hash_and_symlink(self):
        from .cpu_detector import asset,cache_directory
        import tempfile,hashlib
        with tempfile.TemporaryDirectory() as root:
            cache=cache_directory(root)
            digest=hashlib.sha256(b'model').hexdigest()
            spec=(digest,5,'unused')
            path=cache/digest
            path.write_bytes(b'other')
            with self.assertRaises(ValueError):asset(cache,spec)
            path.write_bytes(b'model')
            self.assertEqual(asset(cache,spec), b'model')
            link=cache/'unsafe'
            link.symlink_to(path)
            with self.assertRaises(ValueError):asset(cache,('unsafe',5,'unused'))

    async def test_live_consumer_skips_gpu_before_every_observation_then_resumes(self):
        from . import live
        from .test_observer_shadow_logging import consume_frames
        calls = []
        async def setup(obj, preview):
            def gate(session):
                self.assertEqual(session, obj.session_id)
                calls.append(session)
                if len(calls) == 1:
                    obj.frame_queue.put_nowait((object(),time.monotonic(),session,101))
                    return True
                return False
            obj.cpu_trial=SimpleNamespace(skip_gpu=gate)
            obj.detector.process=Mock(wraps=obj.detector.process)
        obj,shown,results,_ = await consume_frames(live.Observer.consume,on_ready=setup)
        self.assertEqual(len(calls),2)
        obj.detector.process.assert_called_once()
        self.assertEqual([r['source_frame_id'] for r in shown],[101])
        self.assertEqual(len(results),1)
