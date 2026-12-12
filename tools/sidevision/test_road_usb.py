"""Jetson fallback admission, exact associations and recovery hysteresis."""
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
from .live_protocol import FrameSync


def raw(w=672, h=380, stamp=9876543210):
    return struct.pack('>4sIQHH', b'CVN1', 1520, stamp, w, h)+bytes([92])*(w*h)+bytes([128])*(w*h//2)


def observer():
    return SimpleNamespace(session_id='viewer', stop=asyncio.Event(), sync=FrameSync(),
        args=SimpleNamespace(endpoint=road_usb.ORIGIN), offer_camera_preview=Mock(),
        frame_queue=asyncio.Queue(1), counts={'received':0,'queue_dropped':0})


class RoadTransportTests(unittest.TestCase):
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

    def test_late_rtp_isolated_until_stable_and_old_session_cannot_publish(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.usb_active = True
        feed.last_rtp = time.monotonic()-2
        feed.rtp('late',1)
        self.assertTrue(feed.usb_active)
        self.assertTrue(obj.frame_queue.empty())
        for n in range(2,8):
            feed.rtp('rtp',n)
        self.assertFalse(feed.usb_active)
        self.assertEqual(obj.frame_queue.get_nowait()[-1],7)
        self.assertEqual(obj.counts['queue_dropped'],1)
        obj.session_id = None
        feed.rtp('old',8)
        self.assertTrue(obj.frame_queue.empty())


class ReceiverTests(unittest.IsolatedAsyncioTestCase):
    async def test_lag_probe_rechecks_arm_between_paced_requests(self):
        obj=observer()
        obj.track_bridge=SimpleNamespace(stream_session=lambda:'epoch')
        feed=road_usb.RoadFeed(obj,'viewer','a'*32)
        obj.sync.add(struct.pack('>4sIIQ',b'CVF2',10,1,500_000_000),time.monotonic())
        feed.rtp('first',1)
        requests=[]
        class Camera:
            def ws_connect(self,*args,**kwargs):return self
            async def __aenter__(self):return self
            async def __aexit__(self,*args):pass
            async def receive_json(self,**kwargs):return {'timing':'usb-age-v1'}
            async def send_bytes(self,value):requests.append(value)
            async def receive(self,**kwargs):
                body=road_usb.HEADER.pack(b'CVN2',13,650_000_000,672,380)
                body+=raw()[road_usb.HEADER.size:]+road_usb.TIMING.pack(20_000,21_000)
                return SimpleNamespace(type=aiohttp.WSMsgType.BINARY,data=body)
        async def disarm(seconds):
            self.assertGreater(seconds,0.)
            self.assertLessEqual(seconds,.1)
            obj.track_bridge.stream_session=lambda:None
        with patch.object(road_usb.asyncio,'sleep',side_effect=disarm) as gap:
            await feed.receive_usb(Camera(),'epoch')
        gap.assert_awaited_once()
        self.assertEqual(requests,[b'next'])
        self.assertEqual(feed.stats['lag_usb_frames'],1)

    async def test_lag_probe_is_bounded_and_cannot_regress_the_camera_or_repeat_a_frame(self):
        for case in ('good','old','missing_sync','changed_arm','untimed','slow','caught_up','limit','one_slow','two_slow'):
            with self.subTest(case=case):
                obj=observer()
                bridge=SimpleNamespace(stream_session=lambda:'epoch',slow_video_session=lambda *_:'epoch')
                obj.track_bridge=bridge
                feed=road_usb.RoadFeed(obj,'viewer','a'*32)
                def mapped(key,fid):
                    obj.sync.add(struct.pack('>4sIIQ',b'CVF2',fid,key,fid*50_000_000),time.monotonic())
                if case!='missing_sync':mapped(1,10)
                feed.rtp('original',1)
                self.assertEqual(feed.probe_session(time.monotonic()),'epoch')
                class Fake:
                    requests=0
                    def ws_connect(self,*args,**kwargs):return self
                    async def __aenter__(self):return self
                    async def __aexit__(self,*args):pass
                    async def receive_json(self,**kwargs):return {} if case=='untimed' else {'timing':'usb-age-v1'}
                    async def send_bytes(self,value):
                        assert value==b'next'
                        self.requests+=1
                    async def receive(self,**kwargs):
                        if case=='changed_arm':bridge.stream_session=lambda:'other'
                        slow=(case=='slow' or (case=='one_slow' and self.requests==2)
                              or (case=='two_slow' and self.requests>=2))
                        if slow:await asyncio.sleep(.02)
                        if self.requests==2 and case=='caught_up':
                            mapped(2,17)
                            feed.rtp('caught up',2)
                        if self.requests>1 and case not in ('caught_up','limit','one_slow','two_slow'):
                            return SimpleNamespace(type=aiohttp.WSMsgType.TEXT,data='camera_timeout')
                        fid=9 if case=='old' else 12+self.requests
                        delay=99_000 if slow else 21_000
                        body=road_usb.HEADER.pack(b'CVN2',fid,50_000_000*fid,672,380)
                        body+=raw()[road_usb.HEADER.size:]+road_usb.TIMING.pack(20_000,delay)
                        return SimpleNamespace(type=aiohttp.WSMsgType.BINARY,data=body)
                http=Fake()
                await feed.receive_usb(http,'epoch')
                if case=='one_slow':
                    self.assertEqual(http.requests,20)
                    self.assertEqual(feed.stats['lag_usb_frames'],19)
                    self.assertEqual(feed.stats['lag_usb_slow'],1)
                    self.assertNotIn(('usb',14*50_000_000),obj.sync.rows)
                elif case=='two_slow':
                    self.assertEqual(http.requests,3)
                    self.assertEqual(feed.stats['lag_usb_frames'],1)
                    self.assertEqual(feed.stats['lag_usb_slow'],2)
                elif case=='limit':
                    self.assertEqual(http.requests,20)
                    self.assertEqual(feed.stats['lag_usb_frames'],20)
                elif case=='caught_up':
                    self.assertEqual(feed.stats['lag_usb_frames'],1)
                    self.assertEqual(obj.frame_queue.get_nowait()[0],'caught up')
                elif case=='good':
                    identity=obj.frame_queue.get_nowait()[-1]
                    self.assertEqual(obj.sync.frame_id(identity,time.monotonic()),13)
                    obj.last_frame_at=time.monotonic()-1.1
                    self.assertTrue(feed.stalled(time.monotonic()))
                    for key,fid in ((2,12),(3,13)):
                        mapped(key,fid)
                        feed.rtp('late',key)
                        self.assertTrue(obj.frame_queue.empty())
                    feed.rtp('fresh',4)
                    self.assertTrue(obj.frame_queue.empty())
                    original_time=feed.last_rtp
                    mapped(4,14)
                    feed.resolve_pending()
                    self.assertEqual(obj.frame_queue.get_nowait(),('fresh',original_time,'viewer',4))
                    self.assertEqual(feed.stats['source'],'webrtc')
                else:
                    self.assertEqual(feed.stats['lag_usb_frames'],0)
                    self.assertEqual(obj.frame_queue.get_nowait()[0],'original')

    async def test_only_one_pull_and_preview_does_not_require_inference(self):
        key = 'c'*32
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer',key)
        feed.last_rtp = time.monotonic()-2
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
        self.assertEqual(feed.stats['sender_at_stall'],dict(rtp_sent=0, encoded_frames=0, error_stage='packet', error_type='TypeError'))
        self.assertNotIn(key,json.dumps(feed.stats))
        obj.offer_camera_preview.assert_called_once()
        frame, now, session, identity = obj.frame_queue.get_nowait()
        self.assertEqual((session, frame.width, obj.sync.frame_id(identity,now)),('viewer',964,1520))
        self.assertEqual(obj.sync.source_timestamp(identity,now),9876543210)
