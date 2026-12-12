"""End-to-end input ordering and pacing; no GPU or vehicle access."""
import asyncio
import json
import struct
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer

from . import control_application, live, live_protocol, resident_inference, track_bridge
from .test_observer_shadow_logging import consume_frames, shadow_result
from .test_resident_inference import FakeDetector, header
from . import test_track_bridge as bridge_fixtures
from .test_track_bridge import CONFIG


class SourceTests(unittest.TestCase):
    def test_native_cache_diagnostics_do_not_accept_unbounded_or_false_typed_fields(self):
        value = {'camera_present':True,'camera_valid':True,'model_present':False,'model_valid':False,
                 'latest_camera_frame_id':123,'latest_model_frame_id':122}
        self.assertEqual(control_application.source_cache_snapshot(value),value)
        for bad in (None,{},dict(value,camera_valid=1),dict(value,latest_model_frame_id=2**32),
                    dict(value,latest_camera_frame_id=True)):
            self.assertIsNone(control_application.source_cache_snapshot(bad))
        self.assertNotIn('untrusted', control_application.source_cache_snapshot(dict(value,untrusted='x')))

    def test_path_readiness_metadata_is_bounded_and_not_a_control_permission(self):
        path={'ready':False,'input_points':33,'forward_points':1,'discarded_initial_points':0,'first_x_m':0.,'last_x_m':0.}
        self.assertEqual(control_application.source_path_snapshot(path),path)
        for bad in (None,{},dict(path,ready=1),dict(path,forward_points=34),dict(path,first_x_m=float('nan')),
                    dict(path,discarded_initial_points=33),dict(path,input_points=True)):
            self.assertIsNone(control_application.source_path_snapshot(bad))
        self.assertNotIn('extra',control_application.source_path_snapshot(dict(path,extra='untrusted')))

    def test_source_timestamp_survives_legacy_packet_reordering_and_rtp_wrap(self):
        sync=live_protocol.FrameSync()
        packet=struct.pack('>4sIIQ',b'CVF2',321,0xfffffff0,1234567890)
        self.assertTrue(sync.add(packet,1))
        self.assertTrue(sync.add(struct.pack('>4sII',b'CVF1',321,0xfffffff0),1.01))
        self.assertEqual(sync.frame_id(0xfffffff0,1.02),321)
        self.assertEqual(sync.source_timestamp(0xfffffff0,1.02),1234567890)
        self.assertIsNone(sync.source_timestamp(0xfffffff1,1.02))
        self.assertIsNone(sync.source_timestamp(0xfffffff0,3.02))
        self.assertFalse(sync.add(packet[:-1],1.03))
        self.assertFalse(sync.add(struct.pack('>4sIIQ',b'CVF2',321,4,0),1.03))
        sync.add(struct.pack('>4sII',b'CVF1',999,0xfffffff0),1.04)
        self.assertIsNone(sync.source_timestamp(0xfffffff0,1.05))

    def test_higher_supply_rate_is_bounded_and_does_not_bypass_primary_admission(self):
        now=[10.];detector=FakeDetector()
        worker=resident_inference.Worker(detector,'models',lambda:now[0])
        request=lambda:{**header(now[0]),'control_observation':True}
        reply,_=worker.handle(request(),bytes(768))
        self.assertAlmostEqual(reply['next_frame_at'],10.1)
        now[0]=10.099
        with self.assertRaises(resident_inference.GpuDeferred):worker.handle(request(),bytes(768))
        now[0]=10.101;worker.handle(request(),bytes(768))
        now[0]=10.202;detector.scheduler.available=lambda:False
        with self.assertRaises(resident_inference.GpuDeferred):worker.handle(request(),bytes(768))
        self.assertEqual(detector.calls,2)
        detector.scheduler.available=lambda:True
        reply,_=worker.handle(header(now[0]),bytes(768))
        self.assertAlmostEqual(reply['next_frame_at'],now[0]+.2)
        detector.prepare.assert_not_called()

    def test_rejected_input_is_fresh_only_for_its_current_session(self):
        delivery={'session_id':'a','received_monotonic_s':10.,'accepted':False,
                  'reason':'stale_or_future_source','source_age_ms':245.}
        value=control_application.input_snapshot(delivery,'a',10.1,connected=True,armed=True)
        self.assertTrue(value['fresh']);self.assertEqual(value['source_age_ms'],245.)
        for session,now,connected in [('b',10.1,True),('a',11.6,True),('a',9.,True),('a',10.1,False)]:
            self.assertFalse(control_application.input_snapshot(delivery,session,now,connected=connected,armed=True)['fresh'])


class PipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_input_precedes_slow_evidence_without_waiting_for_display_state(self):
        events=[];offered=[]
        async def prepare(obj,preview):
            obj.sync=live_protocol.FrameSync()
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',100,100,1234567890),time.monotonic())
            obj.history=SimpleNamespace(associated=lambda *_:{'model_frame_id_exact':False})
            obj.control_observations_active=lambda:True
            async def offer(record,masks):
                events.append('input');offered.append(dict(record))
                self.assertFalse(record['context']['model_frame_id_exact'])
                self.assertTrue(obj.detector.control_observations)
            async def evidence(record,masks,executor):
                events.append('evidence')
                self.assertEqual(events,['input','evidence'])
                await asyncio.sleep(.06)
                return shadow_result(record['source_frame_id'])
            obj.offer_control_observation=offer
            obj.shadow=SimpleNamespace(evaluate=evidence)
        with patch('tools.sidevision.diagnostics.emit'):
            obj,shown,_,_=await consume_frames(live.Observer.consume,on_ready=prepare)
        self.assertEqual(events,['input','evidence'])
        self.assertEqual(offered[0]['source_timestamp_eof_ns'],1234567890)
        self.assertEqual(shown[0]['source_frame_id'],100)
        self.assertGreater(shown[0]['receive_to_result_ms']-offered[0]['receive_to_result_ms'],50)
        self.assertEqual(obj.counts['processed'],1)


class DeliveryTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp=bridge_fixtures.BridgeTests.asyncSetUp
    asyncTearDown=bridge_fixtures.BridgeTests.asyncTearDown

    async def test_received_waiting_path_is_not_counted_as_rejected(self):
        self.bridge.pending_disarm=False
        self.bridge.remote.update(armed=True,session_id='a')
        path={'ready':False,'input_points':33,'forward_points':1,'discarded_initial_points':0,'first_x_m':0.,'last_x_m':0.}
        async def receive(request):
            await request.json()
            return web.json_response({'accepted':True,'reason':'source_path_waiting','source_age_ms':120.,'source_path':path})
        app=web.Application();app.router.add_post('/api/sidevision/track/observation',receive)
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            self.bridge.http=http
            with patch.object(track_bridge,'ORIGIN',str(server.make_url('/')).rstrip('/')):
                task=asyncio.create_task(self.bridge.send())
                try:
                    self.bridge.queue.put_nowait({'source_frame_id':10,'source_timestamp_eof_ns':12345,'session':'source'})
                    for _ in range(100):
                        if self.bridge.last_delivery:break
                        await asyncio.sleep(.005)
                    value=self.bridge.status()
                    self.assertEqual(value['sent'],1)
                    self.assertEqual(value['rejected'],0)
                    self.assertEqual(value['rejection_reasons'],{})
                    self.assertTrue(value['application']['input']['accepted'])
                    self.assertEqual(value['application']['input']['reason'],'source_path_waiting')
                    self.assertEqual(value['application']['input']['source_path'],path)
                    self.assertEqual(value['recent_deliveries'][-1]['source_path'],path)
                    self.assertFalse(value['control_request'])
                finally:
                    task.cancel();await asyncio.gather(task,return_exceptions=True)
            self.bridge.http=None

    async def test_http_rejection_reason_and_camera_age_reach_the_viewer(self):
        self.bridge.pending_disarm=False
        self.bridge.remote.update(armed=True,session_id='a')
        async def reject(request):
            self.assertEqual(request.headers['Authorization'],'Bearer '+CONFIG['token'])
            await request.json()
            return web.json_response({'accepted':False,'reason':'stale_or_future_source','source_age_ms':235.5},status=400)
        app=web.Application();app.router.add_post('/api/sidevision/track/observation',reject)
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            self.bridge.http=http
            with patch.object(track_bridge,'ORIGIN',str(server.make_url('/')).rstrip('/')):
                task=asyncio.create_task(self.bridge.send())
                try:
                    self.bridge.queue.put_nowait({'source_frame_id':10,'source_timestamp_eof_ns':12345,'session':'source'})
                    for _ in range(100):
                        if self.bridge.last_delivery:break
                        await asyncio.sleep(.005)
                    value=self.bridge.status()
                    self.assertEqual(value['rejected'],1)
                    self.assertEqual(value['application']['input']['reason'],'stale_or_future_source')
                    self.assertEqual(value['application']['input']['source_age_ms'],235.5)
                    self.assertEqual(value['rejection_reasons'],{'stale_or_future_source':1})
                    self.assertEqual(value['recent_deliveries'][0]['reason'],'stale_or_future_source')
                    self.assertNotIn(CONFIG['token'],json.dumps(value))
                    for count in range(2,26):
                        self.bridge.queue.put_nowait({'source_frame_id':count+10,'source_timestamp_eof_ns':12345,'session':'source'})
                        for _ in range(100):
                            if self.bridge.rejected==count:break
                            await asyncio.sleep(.005)
                    value=self.bridge.status()
                    self.assertEqual(value['rejection_reasons'],{'stale_or_future_source':25})
                    self.assertEqual(len(value['recent_deliveries']),20)
                    self.assertEqual(value['recent_deliveries'][-1]['source_frame_id'],35)
                finally:
                    task.cancel();await asyncio.gather(task,return_exceptions=True)
            self.bridge.http=None


if __name__=='__main__':unittest.main()
