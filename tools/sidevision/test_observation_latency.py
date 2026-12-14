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
    def test_age_at_validation_is_not_age_after_cleanup(self):
        delivery = dict(session_id='s',received_monotonic_s=10.,accepted=False,
                        reason='stale_or_future_source',source_age_ms=209.842,ingress_age_ms=195.831,check_age_ms=200.691)
        def snapshot(**changes):
            return control_application.input_snapshot({**delivery,**changes},'s',10.1,connected=True,armed=True)
        data = snapshot()
        self.assertEqual(data['ingress_age_ms'],195.831)
        self.assertEqual(data['check_age_ms'],200.691)
        self.assertFalse(data['accepted'])
        for v in (None,True,192.,280.,float('nan')):
            self.assertNotIn('check_age_ms',snapshot(check_age_ms=v))
        self.assertNotIn('check_age_ms',snapshot(session_id='other'))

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
    async def test_real_consumer_exposes_worker_deadline_to_usb(self):
        async def prepare(obj, preview):
            detector = obj.detector
            detector.control_max_fps = 20
            detector.cadence = live_protocol.ControlCadence()
            obj.control_observations_active = lambda: True
            obj.track_bridge = SimpleNamespace(remote={'observation_max_fps':20})
            original = detector.process
            def process(*args):
                self.assertGreater(detector.cadence.ready_at, 0.)
                detector.next_frame_at = detector.cadence.ready_at + .003
                return original(*args)
            detector.process = process
        with patch('tools.sidevision.diagnostics.emit'):
            obj, _, _, _ = await consume_frames(live.Observer.consume, on_ready=prepare)
        self.assertEqual(obj.detector.cadence.ready_at, obj.detector.next_frame_at)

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


class CameraAgeTests(unittest.TestCase):
    def test_video_age_requires_matched_recent_checks_not_local_inference_load(self):
        stamp=500_000_000_000
        flags=dict(camera_present=True,camera_valid=True,model_present=True,model_valid=True)
        ack=dict(session_id='arm',source_session='cam',transport='websocket',accepted=True,
                 source_timestamp_ns=stamp,received_monotonic_s=70.,round_trip_ms=20.,
                 receive_to_send_ms=30.,check_age_ms=180.,source_cache=flags)
        self.assertEqual(track_bridge.camera_age_floor(ack,[ack]),130.)
        self.assertEqual(track_bridge.camera_age_floor(dict(ack,receive_to_send_ms=110.),[ack]),50.)
        later=dict(ack,received_monotonic_s=70.2,round_trip_ms=0.,source_timestamp_ns=stamp+180_000_000,
                   accepted=False,reason='predicted_late')
        self.assertEqual(track_bridge.camera_age_floor(later,[ack,later]),170.)
        for changes in (dict(session_id='previous'),dict(source_session='other'),dict(transport='http'),
                        dict(source_cache={}),dict(check_age_ms=None),dict(round_trip_ms=77),
                        dict(received_monotonic_s=30.),dict(source_timestamp_ns=stamp+200_000_000)):
            self.assertIsNone(track_bridge.camera_age_floor(later,[dict(ack,**changes),later]))

class StreamTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp=bridge_fixtures.BridgeTests.asyncSetUp
    asyncTearDown=bridge_fixtures.BridgeTests.asyncTearDown

    @staticmethod
    def packet(fid):
        return {'source_frame_id':fid, 'source_timestamp_eof_ns':10_000+fid, 'session':'camera'}

    @staticmethod
    def receipt(packet):
        return {'source_frame_id':packet['source_frame_id'], 'source_timestamp_ns':packet['source_timestamp_eof_ns'],
                'session_id':'arm', 'accepted':True, 'reason':'receiving', 'source_age_ms':116,
                'handler_ms':1., 'source_wait_ms':.2}

    async def wait_for(self, condition):
        async def wait():
            while not condition():
                await asyncio.sleep(.002)
        await asyncio.wait_for(wait(), 1.)

    async def connect(self, handler, protocols=()):
        b=self.bridge
        b.pending_disarm=False
        b.remote.update(armed=True,session_id='arm',observation_stream=track_bridge.OBSERVATION_STREAM)
        b.remote_at=time.monotonic()
        self.posted=[]
        async def receive(request):
            self.assertEqual(request.headers['Authorization'],'Bearer '+CONFIG['token'])
            self.assertEqual(request.headers['X-Sidevision-Session'],'arm')
            ws=web.WebSocketResponse(compress=False,protocols=protocols)
            await ws.prepare(request)
            try:
                await handler(ws)
            finally:
                await ws.close()
            return ws
        async def post(request):
            data=await request.json()
            self.posted.append(data['source_frame_id'])
            return web.json_response(self.receipt(data))
        app=web.Application()
        app.router.add_get('/api/sidevision/track/observations',receive)
        app.router.add_post('/api/sidevision/track/observation',post)
        server=TestServer(app)
        await server.start_server()
        self.addAsyncCleanup(server.close)
        url=str(server.make_url('/')).rstrip('/')
        override=patch.multiple(track_bridge,ORIGIN=url,STREAM_ORIGIN=url)
        override.start()
        self.addCleanup(override.stop)
        b.http=aiohttp.ClientSession()
        await b.prepare_stream()
        self.assertIsNotNone(b.stream)
        b.tasks=[asyncio.create_task(b.send())]

    async def test_negotiated_idle_marker_never_needs_an_ack_or_counts_as_input(self):
        received=[]
        async def stream(ws):
            received.append(await ws.receive_bytes())
            first=json.loads(await ws.receive_bytes())
            await ws.send_json(self.receipt(first))
        await self.connect(stream,protocols=(track_bridge.IDLE_PROTOCOL,))
        b=self.bridge
        b.stream_activity-=2.
        await b.prepare_stream()
        await self.wait_for(lambda:received)
        self.assertEqual(received,[b'IDLE'])
        self.assertEqual((b.sent,b.rejected,len(b.pending_acks)),(0,0,0))
        b.queue.put_nowait(self.packet(1))
        await self.wait_for(lambda:b.sent==1)
        self.assertEqual(b.last_delivery['source_frame_id'],1)
        self.assertFalse(self.posted)

    async def test_delay_before_jetson_receipt_counts_and_next_fresh_frame_is_sent_once(self):
        ids=[]
        async def stream(ws):
            row=json.loads(await ws.receive_bytes())
            ids.append(row['source_frame_id'])
            await ws.send_json(self.receipt(row))
        await self.connect(stream)
        b=self.bridge
        t=time.monotonic()
        base=129_000_000_000
        def offer(fid,stamp,age):
            b.queue.put_nowait(dict(self.packet(fid),source_timestamp_eof_ns=stamp,_delivery_context=('arm',t-.105,t),
                                    observer_timing={'camera_dispatch_ms':age}))
        offer(4,base+450_000_000,96.)
        await self.wait_for(lambda:b.rejected==1)
        self.assertEqual(b.rejection_reasons,{'expired_before_send':1})
        status=b.status()['application']['input']
        self.assertFalse(status['accepted'])
        self.assertNotIn('estimated_arrival_ms',status)
        self.assertIsNone(status['source_age_ms'])
        self.assertEqual((b.sent,len(b.pending_acks),len(self.posted)),(0,0,0))
        offer(5,base+600_000_000,10.)
        await self.wait_for(lambda:b.sent==1)
        self.assertEqual(ids,[5])
        self.assertEqual(b.last_delivery['source_age_ms'],116)
        self.assertEqual(b.last_failure['source_frame_id'],4)

    async def test_legacy_stream_never_gets_idle_bytes(self):
        async def stream(ws):
            await ws.send_json(self.receipt(json.loads(await ws.receive_bytes())))
        await self.connect(stream)
        b=self.bridge
        b.stream_activity-=5.
        await b.prepare_stream()
        b.queue.put_nowait(self.packet(1))
        await self.wait_for(lambda:b.sent==1)
        self.assertEqual(b.rejected,0)

    async def test_slow_first_receipt_does_not_hold_next_frame_or_allow_backlog(self):
        received=[]
        release=asyncio.Event()
        async def stream(ws):
            first,second=json.loads(await ws.receive_bytes()),json.loads(await ws.receive_bytes())
            received.extend([first,second])
            await release.wait()
            await ws.send_json(self.receipt(first))
            await ws.send_json(self.receipt(second))
            last=json.loads(await ws.receive_bytes())
            received.append(last)
            await ws.send_json(self.receipt(last))
        await self.connect(stream)
        b=self.bridge
        b.queue.put_nowait(self.packet(1))
        await self.wait_for(lambda:len(b.pending_acks)==1)
        b.queue.put_nowait(self.packet(2))
        await self.wait_for(lambda:len(received)==2)
        self.assertEqual(len(b.pending_acks),2)
        self.assertEqual(b.sent,0)
        b.queue.put_nowait(self.packet(3))
        await asyncio.sleep(.11)
        self.assertEqual(b.queue.qsize(),1)
        release.set()
        await self.wait_for(lambda:b.sent==3)
        self.assertEqual([d['source_frame_id'] for d in b.delivery_history],[1,2,3])
        status=b.status()
        self.assertEqual(status['rejected'],0)
        self.assertEqual(status['application']['input']['transport'],'websocket')
        self.assertEqual(status['last_delivery']['source_wait_ms'],.2)
        self.assertEqual(self.posted,[])
        self.assertNotIn(CONFIG['token'],json.dumps(status))

    async def test_timeouts_use_http_for_next_frame_without_resending_uncertain_input(self):
        async def stream(ws):
            json.loads(await ws.receive_bytes())
            await ws.receive()
        await self.connect(stream)
        b=self.bridge
        b.queue.put_nowait(self.packet(1))
        await self.wait_for(lambda:b.rejected==1 and b.stream is None)
        self.assertEqual(b.last_failure['reason'],'response_timeout')
        b.queue.put_nowait(self.packet(2))
        await self.wait_for(lambda:b.sent==1)
        self.assertEqual(self.posted,[2])
        self.assertEqual(b.last_delivery['transport'],'http')
        self.assertEqual(b.last_failure['source_frame_id'],1)

    async def test_mismatched_ack_is_not_applied_to_a_new_frame(self):
        async def stream(ws):
            item=json.loads(await ws.receive_bytes())
            await ws.send_json(dict(self.receipt(item),source_frame_id=9))
        await self.connect(stream)
        b=self.bridge
        b.queue.put_nowait(self.packet(1))
        await self.wait_for(lambda:b.rejected==1)
        self.assertEqual(b.last_delivery['reason'],'receipt_mismatch')
        self.assertEqual(b.sent,0)
        self.assertEqual(self.posted,[])

    async def test_expired_and_old_session_packets_do_not_reach_stream(self):
        ids=[]
        async def stream(ws):
            value=json.loads(await ws.receive_bytes())
            ids.append(value['source_frame_id'])
            self.assertNotIn('_delivery_context',value)
            await ws.send_json(self.receipt(value))
        await self.connect(stream)
        b=self.bridge
        t=time.monotonic()
        b.queue.put_nowait(dict(self.packet(1),_delivery_context=('old',t,t)))
        await self.wait_for(b.queue.empty)
        b.queue.put_nowait(dict(self.packet(2),_delivery_context=('arm',t-.25,t)))
        await self.wait_for(lambda:b.rejected==1)
        self.assertEqual(b.last_failure['reason'],'expired_before_send')
        b.queue.put_nowait(dict(self.packet(3),_delivery_context=('arm',t,t)))
        await self.wait_for(lambda:b.sent==1)
        self.assertEqual(ids,[3])

    async def test_native_rejection_keeps_stream_and_reports_actual_camera_age(self):
        async def stream(ws):
            item=json.loads(await ws.receive_bytes())
            await ws.send_json(dict(self.receipt(item),accepted=False,reason='stale_or_future_source',source_age_ms=222))
            await ws.send_json(self.receipt(json.loads(await ws.receive_bytes())))
        await self.connect(stream)
        b=self.bridge
        b.queue.put_nowait(self.packet(1))
        await self.wait_for(lambda:b.rejected==1)
        self.assertEqual(b.last_delivery['source_age_ms'],222)
        self.assertEqual(b.last_delivery['reason'],'stale_or_future_source')
        b.queue.put_nowait(self.packet(2))
        await self.wait_for(lambda:b.sent==1)
        self.assertEqual(b.stream_failures,0)
        self.assertEqual(self.posted,[])
        self.assertEqual(b.outcomes,dict(native_rejected=1,accepted=1,local_skipped=0,unconfirmed=0))

    async def test_expiry_phase_is_bound_to_native_rejection_and_never_changes_result(self):
        async def stream(ws):
            for age, phase in [(200.1, 'commit'), (199., 'observation'), (210., 'commit'), (201., 'invalid')]:
                item = json.loads(await ws.receive_bytes())
                await ws.send_json(dict(self.receipt(item), accepted=False, reason='stale_or_future_source',
                    ingress_age_ms=192.991, check_age_ms=199.02, expired_age_ms=age,
                    expired_phase=phase, source_age_ms=207.999))
        await self.connect(stream)
        b = self.bridge
        for fid in range(1,5):
            b.queue.put_nowait(self.packet(fid))
            await self.wait_for(lambda:b.rejected==fid)
        failures = b.input_diagnostics()['recent_failures']
        self.assertEqual(failures[0]['expired_phase'],'commit')
        self.assertEqual(failures[0]['check_to_expiry_ms'],1.08)
        self.assertEqual(failures[0]['rejection_cleanup_ms'],7.899)
        self.assertTrue(all('expired_phase' not in f for f in failures[1:]))
        self.assertEqual(b.sent,0)

    async def test_stage_timing_is_bound_to_ack_and_commit_delay_is_separate(self):
        async def stream(ws):
            for value in (166., False, 5001.):
                packet = json.loads(await ws.receive_bytes())
                await ws.send_json(dict(self.receipt(packet), ingress_age_ms=110., check_age_ms=116.,
                    published_age_ms=149.,commit_return_age_ms=value,stage_ms=28.,validation_ms=5.,
                    refresh_ms=2.,mailbox_wait_ms=-2.,decode_dispatch_ms=4.))
        await self.connect(stream)
        b = self.bridge
        for fid in range(1,4):
            b.queue.put_nowait(self.packet(fid))
            await self.wait_for(lambda:b.sent==fid)
        stages=b.input_diagnostics()['stages_ms']
        self.assertEqual(stages['commit_return_ms']['p50'],17.)
        self.assertEqual(stages['commit_return_ms']['samples'],1)
        self.assertEqual(stages['validation_ms']['samples'],3)
        self.assertEqual(stages['stage_ms']['p95'],28.)
        self.assertNotIn('mailbox_wait_ms',stages)
        self.assertEqual(b.gaps.ack[2],3)

    async def test_receipts_keep_publication_separate_from_validation_and_ignore_bad_timings(self):
        async def stream(ws):
            for age in (136., None, 100., 200., True):
                packet=json.loads(await ws.receive_bytes())
                await ws.send_json(dict(self.receipt(packet), ingress_age_ms=110., check_age_ms=116.,published_age_ms=age))
        await self.connect(stream)
        b=self.bridge
        for fid in range(1,6):
            now=time.monotonic()
            b.queue.put_nowait(dict(self.packet(fid),_delivery_context=('arm',now-.04,now)))
            await self.wait_for(lambda:b.sent==fid)
        diag=b.input_diagnostics()['stages_ms']
        self.assertEqual(diag['published_age_ms']['samples'],1)
        self.assertEqual(diag['remaining_at_publish_ms']['p50'],64.)
        self.assertEqual(diag['check_age_ms']['samples'],5)

    async def test_timing_diagnostics_stay_local_and_keep_rejections_separate(self):
        seen=[]
        async def stream(ws):
            packet=json.loads(await ws.receive_bytes())
            seen.append(packet)
            await ws.send_json(dict(self.receipt(packet),accepted=False,reason='stale_or_future_source',
                                    source_age_ms=209.,ingress_age_ms=187.,check_age_ms=202.))
        await self.connect(stream)
        b=self.bridge
        now=time.monotonic()
        b.queue.put_nowait(dict(self.packet(1),_delivery_context=('arm',now-.1,now),
                                observer_timing={'camera_dispatch_ms':50.,'road_wait_ms':27.}))
        await self.wait_for(lambda:b.rejected==1)
        self.assertNotIn('observer_timing',seen[0])
        b.queue.put_nowait(dict(self.packet(2),_delivery_context=('arm',now-.3,now)))
        await self.wait_for(lambda:b.rejected==2)
        diag=b.input_diagnostics()
        self.assertEqual(diag['recent_counts'],dict(native_rejected=1,accepted=0,local_skipped=1,unconfirmed=0))
        self.assertEqual(diag['stages_ms']['check_age_ms']['maximum'],202.)
        self.assertEqual(diag['stages_ms']['road_wait_ms']['p95'],27.)
        failed,skipped=diag['recent_failures']
        self.assertAlmostEqual(failed['link_and_dispatch_ms']+failed['receive_to_send_ms']+50.,187.,places=2)
        self.assertNotIn('round_trip_ms',skipped)
        self.assertNotIn('session_id',json.dumps(diag))
        self.assertNotIn(CONFIG['token'],json.dumps(diag))
        self.assertEqual(b.sent,0)

    async def test_websocket_redirect_refused_before_any_key_is_forwarded(self):
        followed=[]
        async def redirect(_):
            raise web.HTTPFound('/elsewhere')
        async def destination(request):
            followed.append(request.path)
            raise web.HTTPForbidden()
        app=web.Application()
        app.router.add_get('/api/sidevision/track/observations',redirect)
        app.router.add_get('/elsewhere',destination)
        b=self.bridge
        async with TestServer(app) as server:
            with patch.object(track_bridge,'STREAM_ORIGIN',str(server.make_url('/')).rstrip('/')):
                with patch.object(b,'monitor',asyncio.Event().wait):
                    await b.start()
                    b.config=dict(CONFIG)
                    b.pending_disarm=False
                    b.remote.update(armed=True,session_id='arm',observation_stream=track_bridge.OBSERVATION_STREAM)
                    await b.prepare_stream()
                    self.assertIsNone(b.stream)
                    self.assertEqual(b.stream_failures,1)
                    self.assertEqual(followed,[])
                    b.config=None


if __name__=='__main__':unittest.main()
