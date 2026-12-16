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


class LiveCpuVehicleTests(unittest.TestCase):
    def setUp(self):
        from . import cpu_detector, profile
        self.args = SimpleNamespace(native_road=True,road_engine=None,cooperative_schedule='verified',
                                    simulation=False,installation_root='test',review_spool='candidates',engine='original.plan')
        self.engine = Mock(graph_exec=None)
        self.engine.host_input.return_value = np.zeros((1,3,320,512),np.float32)
        self.engine.run.return_value = {'detections':np.array([[[100,80,200,160,.88,2]]],np.float32)}
        self.detector = cpu_detector.CpuResidentDetector(self.args,self.engine,profile.defaults())
        self.detector.request = Mock(side_effect=AssertionError('Unexpected GPU vehicle inference'))

    def test_camera_reuses_original_yuv_tracks_and_publishes_a_regular_frame(self):
        import cv2
        from . import cpu_detector, track_bridge
        from .resident_inference import Pixels
        detector=self.detector
        callback=Mock()
        yuv,_,_=road_usb.unpack_road(raw(642,402),0)
        # Include the normal decoded standby path in the same running session.
        bgr=Pixels(np.zeros((604,964,3),np.uint8),964,604)
        detector.control_observations=True
        for frame in [yuv,bgr]:
            received=time.monotonic()
            detector.frame_age_sample=('standard',received,20.)
            result,jpeg=detector.process_early(frame,'standard',received,callback)
            self.assertEqual(result['road_source'],track_bridge.NATIVE_ROAD)
            self.assertEqual((result['width'],result['height']),(964,604))
            self.assertEqual(result['detections'],callback.call_args.args[0]['detections'])
            self.assertEqual(result['detections'][0]['class_id'],2)
            self.assertEqual(result['vehicle_engine_sha256'],cpu_detector.MODEL)
            self.assertEqual(cv2.imdecode(np.frombuffer(jpeg,np.uint8),1).shape,(604,964,3))
        self.assertEqual(callback.call_count,2)
        self.assertEqual(detector.cpu_frames,2)
        self.assertEqual(self.engine.run.call_count,2)
        self.assertEqual(len(result['detections'][0]['trail']),2)
        detector.request.assert_not_called()

    def test_ordinary_unarmed_viewer_also_processes_on_cpu(self):
        from . import cpu_detector
        frame,_,_=road_usb.unpack_road(raw(),0)
        result,jpeg=self.detector.process(frame,'camera',time.monotonic())
        self.assertTrue(jpeg)
        self.assertEqual(result['vehicle_backend'],'cpu')
        self.assertEqual(cpu_detector.backend_status(self.detector)['frames'],1)
        self.detector.request.assert_not_called()

    def test_native_limit_and_12fps_target_independent_of_gpu_slots(self):
        from .live_protocol import resident_fps, PLAN
        detector=self.detector
        obj=observer()
        obj.detector=detector
        feed=road_usb.RoadFeed(obj,'viewer','d'*32)
        for active,peer,rate in [(True,20,12),(False,None,12),(True,10,10),(True,8,8),(True,None,10)]:
            detector.cadence.select('camera',active,peer,20,plan=PLAN)
            self.assertEqual(resident_fps(detector,active),rate)
            self.assertEqual(feed.request_rate(),20)
            self.assertFalse(detector.cadence.balanced)
            self.assertEqual(detector.control_cadence['reason'],'cpu')

    def test_expired_and_inconsistent_camera_times_never_trigger_inference(self):
        from .gpu_schedule import GpuDeferred
        detector=self.detector
        detector.control_observations=True
        for latency,age in ((.22,0.),(.10,110.),(0,float('nan')),(-1,0.)):
            ts=time.monotonic()-latency
            detector.frame_age_sample=('s',ts,age)
            with self.assertRaises(GpuDeferred):
                detector.process_early(None,'s',ts,Mock())
        self.engine.run.assert_not_called()
        detector.request.assert_not_called()

    def test_boot_failure_uses_backup_without_relabelling_model(self):
        from . import cpu_detector
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(1) as pool, patch.object(cpu_detector,'load_cpu',side_effect=ValueError()), self.assertLogs(level='ERROR'):
            detector=cpu_detector.make_detector(self.args,pool)
            self.assertEqual(self.args.engine,'original.plan')
            self.assertEqual(cpu_detector.backend_status(detector)['device'],'gpu')
            self.assertEqual(cpu_detector.backend_status(detector)['fallback'],'ValueError')

    def test_simulation_and_old_road_engine_do_not_switch(self):
        from . import cpu_detector
        for kind in ('simulation','road_engine'):
            opts=SimpleNamespace(**vars(self.args))
            setattr(opts,kind,True)
            executor=Mock()
            detector=cpu_detector.make_detector(opts,executor)
            executor.submit.assert_not_called()
            self.assertFalse(getattr(detector,'cpu_yolo',False))

    def test_repeated_errors_end_session_before_model_change(self):
        from . import cpu_detector
        from .gpu_schedule import GpuDeferred
        with patch.object(cpu_detector,'mark_failed') as mark:
            self.engine.run.side_effect=RuntimeError('simulated engine fault')
            frame,_,_=road_usb.unpack_road(raw(),0)
            for _ in range(2):
                with self.assertRaises(GpuDeferred):
                    self.detector.process(frame,'s',time.monotonic())
            mark.assert_not_called()
            with self.assertRaisesRegex(RuntimeError,'failed repeatedly'):
                self.detector.process(frame,'s',time.monotonic())
            mark.assert_called_once()
            self.detector.request.assert_not_called()

    def test_cached_model_bytes_checked_again_before_initialization(self):
        import hashlib,tempfile
        from .cpu_detector import asset,cache_directory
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
