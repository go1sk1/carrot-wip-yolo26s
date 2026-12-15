"""Exact-frame early delivery across the real socket/observer paths; CPU only."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from . import live, live_protocol, resident_inference as resident, track_bridge
from .test_observer_shadow_logging import consume_frames
from .test_resident_inference import FakeDetector
from . import test_track_bridge as bridge_fixtures


def result(width=32, height=24):
    masks=np.zeros((2,height,width),bool)
    masks[0,0,0]=True;masks[1,-1,-1]=True
    return {'width':width,'height':height,'detections':[],
            'processing_ms':1.,'_masks':masks},b'jpeg-bytes'


def compact(value):
    return {key:value[key] for key in ('width','height','detections')} | {
        '_compact_control_masks':track_bridge.compact_masks(value['_masks'],value['width'],value['height'])}


class MaskTests(unittest.TestCase):
    def test_early_and_complete_observations_have_identical_masks(self):
        rng=np.random.default_rng(7)
        for width,height in ((32,24),(641,417),(1928,1208)):
            value,_=result(width,height)
            value['_masks']=rng.random((2,height,width))<.02
            row={**value,'session':'s','source_frame_id':123,'source_timestamp_eof_ns':456}
            normal=track_bridge.pack_packet(row,value['_masks'],{},False)
            early=track_bridge.pack_packet({**row,**compact(value)},None,{},False)
            self.assertEqual(early,normal)

    def test_compact_masks_cannot_change_dimensions_or_payload(self):
        value,_=result();masks=compact(value)['_compact_control_masks']
        for change in ({'width':33},{'height':True},{'road':'??'},{'lane':''},{'extra':1}):
            with self.assertRaises(ValueError):track_bridge.checked_compact_masks({**masks,**change},32,24)

    def test_missing_source_identity_is_never_replaced(self):
        value,_=result()
        self.assertIsNone(track_bridge.pack_packet(compact(value),None,{},False))


class SlowPreviewDetector(FakeDetector):
    def __init__(self):
        super().__init__();self.finished=False;self.delay=.09

    def process(self,frame,session,received,observation_ready=None):
        value,jpeg=super().process(frame,session,received)
        if observation_ready is not None:observation_ready(value)
        time.sleep(self.delay)
        self.finished=True
        return value,jpeg


class ConnectedSocket:
    def __init__(self,stream):self.stream=stream
    def __enter__(self):return self
    def __exit__(self,*_):self.stream.close()
    def connect(self,_):pass
    def settimeout(self,value):self.stream.settimeout(value)
    def sendall(self,value):self.stream.sendall(value)
    def recv(self,size):return self.stream.recv(size)
    def recv_into(self,buffer):return self.stream.recv_into(buffer)


def exchange(detector,callback,*,legacy=False,alter=None):
    left,right=socket.socketpair()
    worker=resident.Worker(detector,'models')
    errors=[]
    def server():
        try:
            with right:
                right.settimeout(2)
                header,body=resident.receive(right)
                def emit(value):resident.send(right,alter(value) if alter else value)
                reply,data=worker.handle(header,body,None if legacy else emit)
                resident.send(right,reply,data)
        except OSError:
            if alter is None:errors.append('unexpected socket disconnect')
        except Exception as error:errors.append(repr(error))
    thread=threading.Thread(target=server);thread.start()
    viewer=resident.ResidentDetector(SimpleNamespace(resident_socket='unused',cooperative_id='models'))
    viewer.control_observations=True
    try:
        with patch.object(resident.socket,'socket',return_value=ConnectedSocket(left)):
            value=viewer.process_early(resident.Pixels(bytes(16*16*3),16,16),'camera-session',time.monotonic(),callback)
        return value,worker
    finally:
        left.close();thread.join(3)
        if thread.is_alive():raise AssertionError('Socket test did not complete')
        if errors:raise AssertionError(errors)


class SocketTests(unittest.TestCase):
    def test_optional_worker_stage_times_are_bounded_and_never_replace_identity(self):
        def altered(value):
            return dict(value,timing={**value['timing'],'road_wait_ms':33.5,'detector_run_ms':6.4,'detector_recovered':1,
                        'road_in_reply':1,'detector_first_window_ms':6.3,'road_first_busy':0,
                        'source_frame_id':99,'road_run_ms':-2,'detector_wait_ms':False})
        received=[]
        exchange(SlowPreviewDetector(),received.append,alter=altered)
        metrics=received[0]['_input_timing']
        self.assertEqual(set(metrics),{'worker_start_ms','worker_elapsed_ms','road_wait_ms','detector_run_ms',
                                       'road_in_reply','detector_first_window_ms','road_first_busy','detector_recovered'})
        self.assertEqual(metrics['road_wait_ms'],33.5)
        self.assertNotIn('source_frame_id',received[0])
        def old(value):
            value.pop('timing')
            return value
        exchange(SlowPreviewDetector(),received.append,alter=old)
        self.assertNotIn('_input_timing',received[1])

    def test_control_reply_arrives_before_slow_jpeg_and_final_masks_are_retained(self):
        detector=SlowPreviewDetector();received=[]
        def early(value):
            self.assertFalse(detector.finished)
            received.append(value)
        (value,jpeg),worker=exchange(detector,early)
        self.assertEqual(len(received),1);self.assertTrue(detector.finished)
        self.assertEqual(jpeg,b'jpeg-bytes');self.assertEqual(np.count_nonzero(value['_masks']),2)
        self.assertEqual(received[0]['_compact_control_masks'],track_bridge.compact_masks(value['_masks'],16,16))
        self.assertIsNone(worker.failed);detector.prepare.assert_not_called()

    def test_old_worker_final_reply_remains_compatible(self):
        detector=SlowPreviewDetector();received=[]
        (value,jpeg),_=exchange(detector,received.append,legacy=True)
        self.assertEqual(received,[]);self.assertEqual(jpeg,b'jpeg-bytes')
        self.assertEqual(np.count_nonzero(value['_masks']),2)

    def test_mismatched_session_time_or_dimensions_never_reaches_callback(self):
        changes=[lambda value:{**value,'session':'other'},lambda value:{**value,'received':0},
                 lambda value:{**value,'result':{**value['result'],'width':17}},
                 lambda value:{**value,'result':{**value['result'],'source_frame_id':999}}]
        for alter in changes:
            received=[]
            with self.assertRaises(resident.GpuDeferred):exchange(SlowPreviewDetector(),received.append,alter=alter)
            self.assertEqual(received,[])

    def test_native_road_early_result_carries_only_its_own_gpu_timings(self):
        detector = live.Detector(SimpleNamespace(cooperative_schedule=None,road_engine=None,
                                                 native_road=True,review_spool=None))
        detector.engine = SimpleNamespace(host_input=lambda _:np.zeros((1,3,16,16),np.float32),graph_exec=None)
        detector.meta = {'imgsz':16}
        detector.profile = {'rules':{'vehicle_duplicate_filter':False}}
        detector.scheduler = SimpleNamespace(records=[])
        def infer(engine):
            if detector.scheduler.records:
                detector._record_gpu_time(engine)
            return {'output':np.zeros(1)}
        detector.infer = infer
        fake = SimpleNamespace(prepare=lambda *a,**k:(None,None),decode=lambda *a:[])
        early = []
        with patch.dict(sys.modules,{'tools.sidevision.native_trt':fake}):
            for row in ({'wait_ms':32.,'run_ms':5.2,'recovered':1},None):
                detector.scheduler.records = [row] if row else []
                final,_ = detector.process(resident.Pixels(bytes(768),16,16),'s',time.monotonic(),
                                           observation_ready=early.append)
                self.assertNotIn('_input_timing',final)
        self.assertEqual(early[0]['road_source'],track_bridge.NATIVE_ROAD)
        self.assertNotIn('_compact_control_masks',early[0])
        self.assertEqual(early[0]['_input_timing'],dict(detector_wait_ms=32.,detector_run_ms=5.2,
                                                        detector_recovered=1,detector_center_upload=0))
        self.assertEqual(early[1]['_input_timing'],{})

    def test_detector_emits_before_actual_jpeg_encoder(self):
        import cv2
        detector=live.Detector(SimpleNamespace(cooperative_schedule=None,road_engine=None,review_spool=None))
        detector.engine=SimpleNamespace(host_input=lambda _:np.zeros((1,3,16,16),np.float32),graph_exec=None)
        detector.meta={'imgsz':16};detector.profile={'rules':{'vehicle_duplicate_filter':False}}
        detector.infer=lambda *_:{'output':np.zeros(1)}
        events=[]
        def encode(*_):
            events.append('jpeg');self.assertEqual(events,['observation','jpeg'])
            return True,np.array([1,2,3],dtype=np.uint8)
        fake=SimpleNamespace(prepare=lambda *a,**k:(None,None),decode=lambda *a:[])
        with patch.dict(sys.modules,{'tools.sidevision.native_trt':fake}),patch.object(cv2,'imencode',side_effect=encode):
            detector.process(resident.Pixels(bytes(768),16,16),'s',time.monotonic(),
                             observation_ready=lambda _:events.append('observation'))
        self.assertEqual(events,['observation','jpeg'])


class ObserverTests(unittest.IsolatedAsyncioTestCase):
    async def test_slow_evidence_does_not_block_next_offer_and_drains_in_order(self):
        events, offered, saved = [], [], []
        release = threading.Event()
        recording = threading.Event()
        def observe(row,jpeg,masks):
            if not saved:
                recording.set()
                events.append('recording')
                if not release.wait(2):
                    events.append('timed_out')
            saved.append((row['index'],row['source_frame_id']))
            return []
        async def prepare(obj,_):
            obj.args.resident_socket = 'fixture'
            obj.shadow = None
            obj.recorder = SimpleNamespace(observe=observe,state={})
            obj.control_observations_active = lambda:True
            async def offer(row,masks):
                offered.append(row['source_frame_id'])
                if len(offered)==2:
                    events.append('second_offer')
                    release.set()
                return True
            obj.offer_control_observation = offer
            # This feed produces its next image when the consumer is ready.
            async def next_frame():
                await asyncio.to_thread(recording.wait,1)
                return object(),time.monotonic(),obj.session_id,101
            obj.frame_queue.get = next_frame
            def publish(row,jpeg):
                if row['source_frame_id']==101:
                    obj.stop.set()
            obj.publish_preview = publish
        try:
            obj,_,_,_=await consume_frames(live.Observer.consume,on_ready=prepare)
        finally:
            release.set()
        self.assertEqual(events,['recording','second_offer'])
        self.assertEqual(offered,[100,101])
        self.assertEqual(saved,[(0,100),(1,101)])
        self.assertEqual(obj.counts['processed'],2)
        self.assertIsNone(obj.output_task)

    async def test_reconnect_during_preview_preserves_old_record_without_showing_it(self):
        saved=[]
        async def prepare(obj,_):
            obj.args.resident_socket = 'fixture'
            obj.shadow = None
            obj.control_observations_active = lambda:True
            obj.recorder = SimpleNamespace(state={},observe=lambda row,*_:saved.append(row['session']))
            async def preview(row,masks):
                obj.session_id = 'new-camera'
                obj.stop.set()
                return row
            obj.prepare_preview = preview
        obj,shown,_,_=await consume_frames(live.Observer.consume,on_ready=prepare)
        self.assertEqual(shown,[])
        self.assertEqual(saved,['synthetic-session'])
        self.assertEqual(obj.counts['processed'],1)

    async def test_early_result_waits_briefly_for_its_own_next_frame_mapping(self):
        obj=live.Observer.__new__(live.Observer);obj.stop=asyncio.Event();obj.session_id='camera'
        obj.control_observations_active=lambda:True;obj.sync=live_protocol.FrameSync()
        obj.route_id=None;obj.source_segment_index=0;offered=[]
        async def offer(row,masks):offered.append(row);return True
        obj.offer_control_observation=offer
        async def mapping():
            await asyncio.sleep(.004)
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',100,100,123456789),time.monotonic())
        producer=asyncio.create_task(mapping())
        value,_=result();now=time.monotonic()
        try:
            self.assertTrue(await obj.offer_early_control_observation(compact(value),'camera',100,now,now))
        finally:await producer
        self.assertEqual(len(offered),1)
        self.assertEqual(offered[0]['source_frame_id'],100)
        self.assertEqual(offered[0]['source_timestamp_eof_ns'],123456789)
        self.assertGreater(offered[0]['observation_timing']['frame_sync_wait_ms'],0)

    async def test_session_change_during_mapping_wait_never_sends_input(self):
        obj=live.Observer.__new__(live.Observer);obj.stop=asyncio.Event();obj.session_id='camera'
        obj.control_observations_active=lambda:True;obj.sync=live_protocol.FrameSync()
        async def reconnect():
            await asyncio.sleep(.002)
            obj.session_id='new-camera'
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',100,100,123456789),time.monotonic())
        producer=asyncio.create_task(reconnect());value,_=result();now=time.monotonic()
        try:self.assertFalse(await obj.offer_early_control_observation(compact(value),'camera',100,now,now))
        finally:await producer

    async def test_early_offer_uses_exact_source_and_does_not_duplicate_final_result(self):
        events=[];offered=[]
        async def prepare(obj,_):
            obj.shadow=None;obj.control_observations_active=lambda:True
            obj.sync=live_protocol.FrameSync()
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',100,100,123456789),time.monotonic())
            queued=threading.Event()
            def process_early(frame,session,received,callback):
                value,jpeg=result();callback(compact(value))
                if not queued.wait(.8):raise AssertionError('Control observation waited for JPEG completion')
                events.append('jpeg');return value,jpeg
            obj.detector.process_early=process_early
            async def offer(row,masks):
                events.append('input');offered.append(row)
                self.assertIsNone(masks);self.assertNotIn('jpeg',events)
                queued.set();return True
            obj.offer_control_observation=offer
        obj,shown,_,_=await consume_frames(live.Observer.consume,on_ready=prepare)
        self.assertEqual(events,['input','jpeg']);self.assertEqual(len(offered),1)
        self.assertEqual(offered[0]['source_frame_id'],100)
        self.assertEqual(offered[0]['source_timestamp_eof_ns'],123456789)
        self.assertEqual(len(shown),1);self.assertEqual(obj.counts['processed'],1)

    async def test_missing_exact_timestamp_uses_final_legacy_path_once(self):
        offered=[]
        async def prepare(obj,_):
            obj.shadow=None;obj.control_observations_active=lambda:True
            def process_early(frame,session,received,callback):
                value,jpeg=result();callback(compact(value));return value,jpeg
            obj.detector.process_early=process_early
            async def offer(row,masks):offered.append((row,masks));return True
            obj.offer_control_observation=offer
        await consume_frames(live.Observer.consume,on_ready=prepare)
        self.assertEqual(len(offered),1);self.assertIsNotNone(offered[0][1])
        self.assertNotIn('_compact_control_masks',offered[0][0])

    async def test_old_session_and_missing_camera_mapping_are_not_sent(self):
        obj=live.Observer.__new__(live.Observer);obj.stop=asyncio.Event();obj.session_id='new'
        obj.control_observations_active=lambda:True
        obj.sync=live_protocol.FrameSync()
        value,_=result();now=time.monotonic()
        self.assertFalse(await obj.offer_early_control_observation(compact(value),'old',100,now,now))
        self.assertFalse(await obj.offer_early_control_observation(compact(value),'new',100,now,now))
        obj.stop.set()
        self.assertFalse(await obj.offer_early_control_observation(compact(value),'new',100,now,now))

    async def test_short_queue_wait_never_requires_a_gpu_slot(self):
        producer=[]
        async def prepare(obj,_):
            obj.counts['processed']=1
            obj.shadow=None;obj.control_observations_active=lambda:True
            original=obj.frame_queue.put_nowait
            def offer(item):
                frame,received,session,rtp=item
                original((frame,received-.015 if rtp==100 else received,session,rtp))
            obj.frame_queue.put_nowait=offer
            async def fresh():
                await asyncio.sleep(.03)
                obj.frame_queue.put_nowait((object(),time.monotonic(),obj.session_id,101))
            producer.append(asyncio.create_task(fresh()))
        try:
            obj,shown,_,_=await consume_frames(live.Observer.consume,on_ready=prepare)
            self.assertEqual(shown[0]['source_frame_id'],100)
            self.assertNotIn('control_queue_dropped',obj.counts)
        finally:
            for task in producer:task.cancel()
            await asyncio.gather(*producer,return_exceptions=True)


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp=bridge_fixtures.BridgeTests.asyncSetUp
    asyncTearDown=bridge_fixtures.BridgeTests.asyncTearDown

    async def test_cadence_uses_unique_camera_times_and_counts_rejections_in_span(self):
        def frame(t,outcome='accepted',session='camera',arm='arm'):
            return dict(source_timestamp_ns=t*1_000_000,source_session=session,session_id=arm,outcome=outcome)
        history = self.bridge.timing_history
        history.extend([frame(10,session='other'),frame(20,arm='other'),frame(100),
                        frame(300,'local_skipped'),frame(200),frame(200,'native_rejected'),
                        frame(400),frame(500,'unconfirmed')])
        cadence = self.bridge.input_diagnostics()['camera_cadence']
        self.assertEqual(cadence,dict(samples=5,span_ms=400.,offered_hz=10.,
                                      accepted_hz=5.,max_accepted_gap_ms=200.))
        history.append(frame(600,session='new'))
        self.assertEqual(track_bridge.input_cadence(history),{'samples':1})
        history.append({'outcome':'unconfirmed'})
        self.assertEqual(track_bridge.input_cadence(history),{'samples':0})

    async def test_publication_gaps_are_separate_from_accepted_counts_and_model_decisions(self):
        def frame(t, age, ingress, **changes):
            row = dict(source_session='camera', session_id='arm', source_timestamp_ns=round(t*1e6),
                       outcome='accepted', published_age_ms=age, ingress_age_ms=ingress)
            return {**row, **changes}
        # No rejection. The next exposure took 147.219ms to arrive, and
        # the new result needed another 146.114ms to reach the publish check.
        history = self.bridge.timing_history
        history.extend([frame(1000,113.848,109.), frame(1147.219,146.114,132.62),
                        frame(1197.219,150.,145.), frame(1247.219,155.,148.)])
        diag = self.bridge.input_diagnostics()
        self.assertEqual(diag['recent_counts']['accepted'],4)
        self.assertEqual(diag['publication_gaps'],dict(pairs=3, gaps=2, late_at_ingress=1,
                         at_least_50ms=1, total_ms=98.333, maximum_ms=93.333))
        self.assertEqual(diag['observation_supply'],{})
        for change in (dict(session_id='other'), dict(source_session='other'), dict(outcome='local_skipped'),
                       dict(outcome='unconfirmed'), dict(outcome='native_rejected'), dict(published_age_ms=None),
                       dict(published_age_ms=201.), dict(ingress_age_ms=True), dict(ingress_age_ms=195.),
                       dict(source_timestamp_ns=0), dict(source_timestamp_ns=1000000000)):
            history.clear()
            history.extend([frame(1000,100.,90.), frame(1200,150.,120.,**change)])
            self.assertEqual(self.bridge.input_diagnostics()['publication_gaps']['pairs'],0)
        history.clear()
        history.extend([frame(1000,100.,90.),frame(1200,150.,110.),frame(1300,140.,100.,session_id='new')])
        self.assertEqual(self.bridge.input_diagnostics()['publication_gaps']['pairs'],0)

    async def test_receipt_gaps_use_comma_time_and_do_not_cross_sessions(self):
        bridge = self.bridge
        bridge.remote.update(session_id='arm')
        def receipt(t,age,outcome='accepted',camera='camera'):
            row = dict(source_timestamp_ns=t*1_000_000,source_session=camera,session_id='arm',
                       outcome=outcome,source_age_ms=age)
            bridge.observe_cadence(row)
            bridge.timing_history.append(row)
            return row
        receipt(100,86.5)
        receipt(150,0,'local_skipped')
        row = receipt(248,104.1)
        self.assertEqual(row['receive_gap_ms'],165.6)
        self.assertEqual(bridge.input_diagnostics()['stages_ms']['receive_gap_ms']['maximum'],165.6)
        self.assertNotIn('receive_gap_ms',receipt(410,112.,camera='next'))
        self.assertEqual(receipt(510,150.,camera='next')['receive_gap_ms'],138.)
        receipt(610,160.,camera='next')
        bridge.remote.update(session_id='rearmed')
        self.assertFalse(hasattr(bridge, 'cadence_pressure'))

    async def test_prepared_packet_does_not_wait_for_busy_image_executor(self):
        self.bridge.pending_disarm=False;self.bridge.remote.update(armed=True,session_id='a')
        value,_=result();row={**compact(value),'session':'camera','source_frame_id':100,'source_timestamp_eof_ns':123}
        release=threading.Event()
        with ThreadPoolExecutor(max_workers=1) as pool:
            busy=pool.submit(release.wait)
            try:
                self.assertTrue(await asyncio.wait_for(self.bridge.offer(row,None,pool),.2))
                self.assertEqual(self.bridge.queue.get_nowait()['source_frame_id'],100)
            finally:release.set();busy.result(timeout=1)
