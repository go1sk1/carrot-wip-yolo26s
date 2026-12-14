"""Linux CPU/socket tests. No GPU, systemd action or filesystem test fixtures."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import uuid

HERE=Path(__file__).parent
# HTTP is injected only where unavailable; do not pollute other tests' imports.
if importlib.util.find_spec('aiohttp') is None:
    sys.modules['aiohttp']=SimpleNamespace(ClientTimeout=lambda **_:None,ClientError=type('ClientError',(Exception,),{}))
from tools.sidevision import resident_inference as resident,live,viewer_diagnostics


def primary():return {'ActiveState':'activating','MainPID':'0','After':resident.UNIT,'Wants':resident.UNIT}
def own():return {'ActiveState':'activating','MainPID':str(os.getpid()),'Type':'notify','Before':resident.PRIMARY,
    'TimeoutStartUSec':'30s','TimeoutStartFailureMode':'kill','KillMode':'control-group'}


class PreparationTests(unittest.TestCase):
    def test_boot_preparation_needs_no_comma_or_offroad(self):
        detector=Mock()
        self.assertEqual(resident.prepare(detector,lambda unit:primary() if unit==resident.PRIMARY else own()),'before-primary')
        detector.prepare.assert_called_once_with();detector.prepare_cooperative.assert_not_called()
        self.assertIs(detector.cooperative_prepared,True)

    def test_running_primary_never_triggers_cold_load(self):
        detector=Mock()
        with self.assertRaisesRegex(RuntimeError,'verified boot order'):
            resident.prepare(detector,lambda unit:{**primary(),'MainPID':'123','ActiveState':'active'} if unit==resident.PRIMARY else own())
        detector.prepare.assert_not_called();detector.prepare_cooperative.assert_not_called()

    def test_missing_order_timeout_or_identity_refuses_preparation(self):
        for key,value in [('After',''),('Wants',''),('MainPID','12'),('ActiveState','active')]:
            self.assertFalse(resident.boot_preparation_allowed({**primary(),key:value},own(),os.getpid()))
        for key,value in [('MainPID','0'),('ActiveState','active'),('Type','simple'),('Before',''),
                ('TimeoutStartUSec','infinity'),('TimeoutStartFailureMode','terminate'),('KillMode','process')]:
            self.assertFalse(resident.boot_preparation_allowed(primary(),{**own(),key:value},os.getpid()))

    def test_failure_never_claims_prepared(self):
        detector=SimpleNamespace(cooperative_prepared=False,prepare=Mock(side_effect=RuntimeError('test init failure')))
        with self.assertRaisesRegex(RuntimeError,'test init failure'):
            resident.prepare(detector,lambda unit:primary() if unit==resident.PRIMARY else own())
        self.assertFalse(detector.cooperative_prepared)

    def test_timeout_and_failure_do_not_restart_primary(self):
        unit=resident.unit_text('/data-fixture')
        for required in ('Type=notify','Before=carrot-jetlink.service','Restart=no','TimeoutStartSec=30',
                         'TimeoutStartFailureMode=kill','KillMode=control-group'):
            self.assertIn(required,unit)
        self.assertNotIn('Requires=carrot-jetlink.service',unit)


class FakeDetector:
    def __init__(self):
        self.cooperative_prepared=True;self.calls=0;self.close=Mock();self.prepare=Mock()
        self.scheduler=SimpleNamespace(available=lambda:True,read_state=lambda:{'updated':time.monotonic(),
             'enabled':True,'busy':False,'frames':100,'last_wait_ms':0,'max_wait_ms':0,'timeouts':0})
    def process(self,frame,session,received):
        import numpy as np
        self.calls+=1;pixels=frame.to_ndarray('bgr24');h,w=pixels.shape[:2]
        masks=np.zeros((2,h,w),bool);masks[0,0,0]=True;masks[1,-1,-1]=True
        return {'width':w,'height':h,'detections':[],'_masks':masks,'processing_ms':1.5},b'jpeg-bytes'


def header(now=10):return {'protocol':resident.PROTOCOL,'identity':'models','action':'frame','width':16,'height':16,'session':'s1','received':now}


class CadenceTests(unittest.TestCase):
    def setUp(self):
        self.now = 10.
        self.state = dict(enabled=True,last_wait_ms=.4,timeouts=0)
        self.schedule = SimpleNamespace(read_state=self.read)
        self.cadence = resident.ControlCadence()

    def read(self):
        # Publication can race the status query. Read the clock afterwards.
        self.now += .00001
        return dict(updated=self.now,**self.state)

    def step(self, start, elapsed=.031, pressure=None, offset=0.):
        self.now = start + elapsed
        return self.cadence.next_at(start,start-offset,lambda:self.now,self.schedule,'s1',pressure)

    def test_rolling_limit_survives_jitter_and_recovery(self):
        start, starts = 10., []
        for i in range(600):
            starts.append(start)
            due = self.step(start,pressure='input_gap' if i%137==136 else None)
            start = due + (0,.001,.009,.044,.003)[i%5]
        for n,limit in ((1,.050),(2,.150),(3,.250),(12,1.)):
            self.assertGreaterEqual(min(b-a for a,b in zip(starts,starts[n:])),limit-1e-9)
        self.assertGreater(sum(b-a < .060 for a,b in zip(starts,starts[1:])),50)

    def test_late_start_preserves_next_camera_opportunity(self):
        # Replay the 1144,1146,1147 -> 1150 miss. A 20 ms offset originated
        # two starts before the bonus frame. Frame 1149 arrives at +250 ms.
        for start in (9.7,9.8,9.9,10.020):
            self.step(start)
        old_deadline = 10.020+.25
        self.assertGreater(old_deadline-resident.CONTROL_PREPARE_S-10.250,.006)
        self.assertLessEqual(old_deadline-resident.ADAPTIVE_PREPARE_S,10.250)
        # At 1146 the pending 1147 launch is 70 ms after receipt. Keep
        # 1148 and 1150, then allow 1151 once the old offset has expired.
        self.assertAlmostEqual(self.step(10.106,offset=.006),10.200)
        self.assertAlmostEqual(self.step(10.205,offset=.005),10.300)
        self.assertAlmostEqual(self.step(10.305,offset=.005),10.356)

    def test_extra_slot_requires_room_for_jitter(self):
        for offset,expected in ((.013,.063),(.015,.100)):
            self.cadence = resident.ControlCadence()
            self.step(10.)
            self.step(10.1)
            self.assertAlmostEqual(self.step(10.2+offset,offset=offset),10.2+expected)

    def test_pressure_recovers_only_after_ten_healthy_frames(self):
        for start in (10.,10.1,10.2):
            due = self.step(start)
        self.assertEqual(self.cadence.status()['limit_fps'],12)
        for reason in ('primary_wait','primary_timeout','primary_unavailable',
                       'input_gap','input_delay','input_rejected','gpu_deferred'):
            self.state.update(last_wait_ms=2. if reason=='primary_wait' else 0.,
                              enabled=reason!='primary_unavailable')
            if reason=='primary_timeout':
                self.state['timeouts'] += 1
            start = due
            due = self.step(start,pressure=None if reason.startswith('primary') else reason)
            self.assertAlmostEqual(due,start+.1)
            self.assertEqual(self.cadence.reason,reason)
            self.state.update(enabled=True,last_wait_ms=.1)
            for _ in range(9):
                start = due
                due = self.step(start)
                self.assertAlmostEqual(due,start+.1)
            self.assertEqual(self.cadence.status()['limit_fps'],10)
            start = due
            due = self.step(start)
            self.assertAlmostEqual(due,start+.05)
        self.assertEqual(self.cadence.backoffs,7)

    def test_busy_worker_and_stale_schedule_never_grant_extra_starts(self):
        for i in range(12):
            start = 10+i*.1
            self.assertAlmostEqual(self.step(start,elapsed=.070),start+.1)
        self.assertEqual(self.cadence.reason,'worker_busy')
        for state in ({},dict(self.state,updated=8.),dict(self.state,updated=15.),
                      dict(self.state,updated=11.22,last_wait_ms=float('nan'))):
            self.schedule.read_state = lambda:state
            self.assertAlmostEqual(self.step(11.2),11.3)
            self.assertEqual(self.cadence.reason,'primary_unavailable')


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux abstract UNIX socket integration runs on Jetson')
class WorkerTests(unittest.TestCase):
    def test_negotiated_preparation_waits_for_exact_admission_without_drift(self):
        now = [10.]
        starts, waits = [], []
        def sleep(seconds):
            waits.append(seconds)
            now[0] += seconds
        detector = FakeDetector()
        def process(frame,session,received,observation_ready):
            starts.append(now[0])
            result,jpeg = FakeDetector.process(detector,frame,session,received)
            observation_ready(result)
            return result,jpeg
        detector.process = process
        worker = resident.Worker(detector,'models',lambda:now[0],sleep)
        viewer = resident.ResidentDetector(SimpleNamespace())
        def request(h,body=b'',observation_callback=None):
            return worker.handle(dict(protocol=resident.PROTOCOL,identity='models',**h),body,
                                 lambda reply:observation_callback(reply['timing']))
        viewer.request = request
        viewer.refresh()
        self.assertEqual(viewer.control_prepare_s,.020)
        self.assertEqual(viewer.control_max_fps,12)
        viewer.control_observations = True
        timing = []
        for i,delay in enumerate((.007,.003,.005,.002)):
            stamp = 10+i*.1
            now[0] = stamp+delay
            viewer.process_early(resident.Pixels(bytes(768),16,16),'s1',stamp,timing.append)
        self.assertEqual(len(waits),3)
        for i,start in enumerate(starts):
            self.assertAlmostEqual(start,10.007+i*.1)
        self.assertAlmostEqual(timing[-1]['worker_cadence_wait_ms'],5.)
        self.assertAlmostEqual(timing[-1]['worker_start_ms'],7.)

    def test_no_early_admission_for_legacy_inactive_stale_or_far_early_frames(self):
        detector = FakeDetector()
        sleep = Mock()
        worker = resident.Worker(detector,'models',lambda:10.,sleep)
        frame = dict(header(),control_observation=True,early_observation=True,control_prepare=True)
        for change in ({'control_prepare':False},{'control_prepare':1},{'control_observation':False},
                       {'early_observation':False},{'received':9.751},{'received':10.001}):
            worker.next_frame = 10.008
            with self.assertRaises(resident.GpuDeferred):
                worker.handle({**frame,**change},bytes(768),Mock())
        worker.next_frame = 10.013
        with self.assertRaises(resident.GpuDeferred):
            worker.handle(frame,bytes(768),Mock())
        sleep.assert_not_called()
        self.assertEqual(detector.calls,0)

    def test_preparation_rechecks_clock_age_and_primary_before_inference(self):
        for wakeup,available in ((10.001,True),(10.254,True),(10.009,False)):
            detector = FakeDetector()
            now = [10.]
            def sleep(seconds):
                now[0] = wakeup
                detector.scheduler.available = lambda:available
            worker = resident.Worker(detector,'models',lambda:now[0],sleep)
            worker.next_frame = 10.008
            frame = dict(header(),control_observation=True,early_observation=True,control_prepare=True)
            with self.assertRaises(resident.GpuDeferred):
                worker.handle(frame,bytes(768),Mock())
            self.assertEqual(detector.calls,0)
            self.assertEqual(worker.next_frame,10.008)

    def test_legacy_or_unavailable_status_cannot_enable_early_transfer(self):
        viewer = resident.ResidentDetector(SimpleNamespace())
        status = dict(prepared=True,available=True,worker_pid=1,control_max_fps=10,early_observation_supported=True)
        for change in ({},{'control_prepare_supported':1},{'control_prepare_supported':True,'control_max_fps':5},
                       {'control_prepare_supported':True,'early_observation_supported':False}):
            viewer.request = Mock(return_value=({**status,**change},b''))
            viewer.refresh()
            self.assertEqual(viewer.control_prepare_s,0.)
        viewer.control_prepare_s = .012
        viewer.request = Mock(side_effect=OSError())
        viewer.refresh()
        self.assertEqual(viewer.control_prepare_s,0.)
        self.assertEqual(viewer.control_max_fps,5)

    def test_version_mismatch_preserves_legacy_preparation_and_rate(self):
        viewer = resident.ResidentDetector(SimpleNamespace())
        status = dict(prepared=True,available=True,worker_pid=1,control_max_fps=10,
                      early_observation_supported=True,control_prepare_supported=True)
        for version in (None,1,True,'bounded-12-v2'):
            viewer.request = Mock(return_value=(dict(status,adaptive_control=version),b''))
            viewer.refresh()
            self.assertEqual((viewer.control_max_fps,viewer.control_prepare_s),(10,.012))

    def test_bonus_not_shared_across_sessions_legacy_requests_or_recording(self):
        for changes in ({'session':'s2'},{'control_observation':False},{'control_prepare':1},
                        {'adaptive_control':None},{'control_pressure':'input_gap'}):
            now = [10.]
            detector = FakeDetector()
            detector.scheduler.read_state = lambda:dict(updated=now[0],enabled=True,last_wait_ms=0.,timeouts=0)
            detector.process = Mock(return_value=({},b'jpeg'))
            worker = resident.Worker(detector,'models',lambda:now[0])
            def request(**change):
                frame = dict(header(now[0]),control_observation=True,early_observation=True,
                             control_prepare=True,adaptive_control=resident.ADAPTIVE_CONTROL)
                return worker.handle({**frame,**change},bytes(768),Mock())
            for _ in range(3):
                start = now[0]
                request()
                now[0] = worker.next_frame
            self.assertAlmostEqual(now[0]-start,.05)
            with self.assertRaises(resident.GpuDeferred):
                request(**changes)
            self.assertAlmostEqual(worker.next_frame-start,.1)
            self.assertEqual(detector.process.call_count,3)
            now[0] = worker.next_frame
            request(**changes)
            self.assertAlmostEqual(worker.next_frame-now[0],.2 if changes.get('control_observation') is False else .1)

    def test_closed_primary_cancels_bonus_and_reconnect_does_not_reset_hold(self):
        now = [10.]
        detector = FakeDetector()
        detector.scheduler.read_state = lambda:dict(updated=now[0],enabled=True,last_wait_ms=0.,timeouts=0)
        detector.process = Mock(return_value=({},b'jpeg'))
        worker = resident.Worker(detector,'models',lambda:now[0])
        def request(session):
            frame = dict(header(now[0]),session=session,control_observation=True,early_observation=True,
                         control_prepare=True,adaptive_control=resident.ADAPTIVE_CONTROL)
            return worker.handle(frame,bytes(768),Mock())
        for _ in range(3):
            request('s1')
            now[0] = worker.next_frame
        detector.scheduler.available = lambda:False
        with self.assertRaises(resident.GpuDeferred):
            request('s1')
        self.assertAlmostEqual(worker.next_frame-now[0],.1)
        self.assertEqual(worker.cadence.reason,'gpu_deferred')
        self.assertEqual(worker.cadence.backoffs,1)
        detector.scheduler.available = lambda:True
        now[0] += 1.
        request('s2')
        self.assertEqual(worker.cadence.remaining,9)
        self.assertAlmostEqual(worker.next_frame-now[0],.1)

    def test_jpeg_tail_does_not_trigger_false_gpu_recovery(self):
        now = [10.]
        detector = FakeDetector()
        detector.scheduler.read_state = lambda:dict(updated=now[0],enabled=True,last_wait_ms=0.,timeouts=0)
        delays = iter((.053,.064,.059,.026,.060,.060,.060))
        def process(frame,session,received,observation_ready):
            value,jpeg = FakeDetector.process(detector,frame,session,received)
            now[0] += next(delays)
            observation_ready(value)
            now[0] += .008
            return value,jpeg
        detector.process = process
        worker = resident.Worker(detector,'models',lambda:now[0])
        for i in range(7):
            now[0] = 10.+i*.11
            frame = dict(header(now[0]),control_observation=True,early_observation=True,
                         control_prepare=True,adaptive_control=resident.ADAPTIVE_CONTROL)
            worker.handle(frame,bytes(768),Mock())
            if i == 2:
                self.assertEqual(worker.cadence.reason,'adaptive')
        self.assertEqual(worker.cadence.reason,'worker_busy')
        self.assertEqual(worker.cadence.backoffs,1)

    def test_stale_future_busy_or_unprepared_never_infer(self):
        detector=FakeDetector();worker=resident.Worker(detector,'models',lambda:10)
        for stamp in (9,11):
            with self.assertRaises(resident.GpuDeferred):worker.handle(header(stamp),bytes(768))
        detector.scheduler.available=lambda:False
        with self.assertRaises(resident.GpuDeferred):worker.handle(header(),bytes(768))
        detector.scheduler.available=lambda:True;detector.cooperative_prepared=False
        with self.assertRaises(resident.GpuDeferred):worker.handle(header(),bytes(768))
        self.assertEqual(detector.calls,0)

    def test_invalid_action_identity_frame_rejected(self):
        detector=FakeDetector();worker=resident.Worker(detector,'models',lambda:10)
        for change in ({'action':'initialize'},{'identity':'other'},{'width':99999},{'height':False},{'received':float('nan')},{'session':''}):
            with self.assertRaises(ValueError):worker.handle({**header(),**change},bytes(768))
        self.assertEqual(detector.calls,0)

    def test_aggregate_frame_rate_bound(self):
        detector=FakeDetector();worker=resident.Worker(detector,'models',lambda:10)
        worker.handle(header(),bytes(768))
        with self.assertRaises(resident.GpuDeferred):worker.handle({**header(),'session':'other'},bytes(768))
        self.assertEqual(detector.calls,1)

    def test_oversized_wire_request_stops_before_body(self):
        left,right=socket.socketpair()
        try:
            right.sendall(struct.pack('!II',1,resident.MAX_BODY+1))
            with self.assertRaises(ValueError):resident.receive(left)
        finally:left.close();right.close()

    def test_worker_error_is_reported_without_reinitialization(self):
        detector=FakeDetector();detector.process=Mock(side_effect=RuntimeError('test inference fault'))
        worker=resident.Worker(detector,'models',lambda:10)
        with self.assertRaises(resident.GpuDeferred):worker.handle(header(),bytes(768))
        status,_=worker.handle({'protocol':resident.PROTOCOL,'identity':'models','action':'status'},b'')
        self.assertFalse(status['prepared']);self.assertFalse(status['available'])
        self.assertIn('test inference fault',status['error_reason'])
        with self.assertRaises(resident.GpuDeferred):worker.handle(header(),bytes(768))
        detector.process.assert_called_once();detector.prepare.assert_not_called()

    def test_viewer_restarts_reuse_model_worker_and_masks(self):
        import numpy as np
        address='\0resident-viewer-test-'+uuid.uuid4().hex
        now=[time.monotonic()];detector=FakeDetector();worker=resident.Worker(detector,'models',lambda:now[0])
        listener=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);listener.bind(address);listener.listen(2);listener.settimeout(3)
        errors=[]
        def server():
            try:
                for _ in range(4):
                    stream,_=listener.accept()
                    with stream:
                        stream.settimeout(2);request,body=resident.receive(stream)
                        reply,data=worker.handle(request,body);resident.send(stream,reply,data)
            except Exception as error:errors.append(repr(error))
            finally:listener.close()
        thread=threading.Thread(target=server);thread.start()
        try:
            for _ in range(2):
                viewer=resident.ResidentDetector(SimpleNamespace(resident_socket=address,cooperative_id='models'))
                viewer.refresh();self.assertTrue(viewer.available());self.assertEqual(viewer.worker_pid,os.getpid())
                self.assertTrue(viewer.read_state()['enabled'])
                result,jpeg=viewer.process(resident.Pixels(bytes(768),16,16),'s1',now[0])
                self.assertEqual(jpeg,b'jpeg-bytes');self.assertEqual(np.count_nonzero(result['_masks']),2)
                viewer.close();now[0]+=.21
        finally:thread.join(4)
        self.assertFalse(thread.is_alive());self.assertEqual(errors,[]);self.assertEqual(detector.calls,2)
        detector.prepare.assert_not_called();detector.close.assert_not_called()

    def test_unavailable_worker_never_falls_back_to_local_cuda(self):
        viewer=resident.ResidentDetector(SimpleNamespace(resident_socket='\0missing-'+uuid.uuid4().hex,cooperative_id='models'))
        viewer.refresh();self.assertFalse(viewer.cooperative_prepared);self.assertFalse(viewer.available())
        self.assertEqual(viewer.read_state(),{})


class Reply:
    status=200
    def __init__(self,value):self.value=value
    async def __aenter__(self):return self
    async def __aexit__(self,*_):pass
    def raise_for_status(self):pass
    async def json(self):return self.value


class Comma:
    def get(self,url,**_):
        if url.endswith('/api/vision_test/status'):
            return Reply({'device':{'is_onroad':True,'is_offroad':False,'carrot_vision_enabled':True}})
        if url.endswith('/api/egpu/model'):
            return Reply({'ok':True,'jetlink':{'fresh':True,'state':'ready','active':True}})
        return Reply({'schema':'sidevision-review-status-v1','is_onroad':True})


class TransferTests(unittest.TestCase):
    def test_planar_warmup_requires_matching_pixels_or_uses_legacy_transport(self):
        from unittest.mock import patch
        import av
        worker = resident.Worker(FakeDetector(),'models',lambda:10.)
        self.assertEqual(set(worker.road_pixels),set(resident.ROAD_SIZES))
        self.assertEqual(worker.yuv_frames,0)
        bad = av.VideoFrame(16,16,'bgr24')
        for options in (dict(return_value=bad),dict(side_effect=ImportError('unavailable'))):
            with patch.object(resident.RoadPixels,'decode',**options):
                worker = resident.Worker(FakeDetector(),'models',lambda:10.)
            status,_ = worker.handle(dict(header(),action='status'),b'')
            self.assertIsNone(status['road_pixels'])
            with self.assertRaises(ValueError):
                worker.handle(dict(header(),width=964,height=546,road_pixels=resident.YUV420),
                              bytes(964*546*3//2))
            worker.handle(header(),bytes(16*16*3))
            self.assertEqual((worker.detector.calls,worker.yuv_frames),(1,0))

    def test_negotiated_planar_payload_preserves_every_pixel_across_camera_switches(self):
        import av
        import numpy as np
        from .road_usb import HEADER, unpack_road
        rng = np.random.default_rng(56)
        viewer = resident.ResidentDetector(SimpleNamespace())
        detector = FakeDetector()
        now = [10.]
        worker = resident.Worker(detector,'models',lambda:now[0])
        capture = []
        seen = []
        original = detector.process
        def observe(frame,*args,**kwargs):
            seen.append(frame.to_ndarray('bgr24').copy())
            return original(frame,*args,**kwargs)
        detector.process = observe
        def request(h,body=b'',**_):
            if h['action']=='frame':
                capture.append((h.get('road_pixels'),len(body)))
            return worker.handle(dict(h,protocol=resident.PROTOCOL,identity='models'),bytearray(body))
        viewer.request = request
        viewer.refresh()
        self.assertTrue(viewer.road_pixels_supported)
        for i,(w,h) in enumerate(((672,380),(672,380),(642,402),(672,380),(642,402))):
            packet = HEADER.pack(b'CVN1',i+1,i+1,w,h)+rng.bytes(w*h*3//2)
            frame = unpack_road(packet,0)[0]
            expected = viewer._pixels(frame).copy()
            now[0] += .3
            viewer.process(frame,'same',now[0])
            self.assertEqual(capture[-1],(resident.YUV420,frame.width*frame.height*3//2))
            np.testing.assert_array_equal(seen[-1],expected)
        viewer.refresh()
        self.assertEqual((viewer.yuv_frames,viewer.center_uploads),(5,0))
        for legacy in (False, True):
            frame=av.VideoFrame.from_ndarray(rng.integers(0,256,(819,964),dtype=np.uint8),format='yuv420p')
            if legacy:
                viewer.road_pixels_supported=False
            else:
                frame.color_range=2
            now[0] += .3
            viewer.process(frame,'same',now[0])
            self.assertEqual(capture[-1],(None,964*546*3))
            np.testing.assert_array_equal(seen[-1],viewer._pixels(frame))

    def test_prior_peer_invalid_layout_and_short_payload_cannot_select_planar_path(self):
        viewer = resident.ResidentDetector(SimpleNamespace())
        viewer.road_pixels_supported = True
        viewer.request=Mock(return_value=(dict(available=True,prepared=True,worker_pid=12),b''))
        viewer.refresh()
        self.assertFalse(viewer.road_pixels_supported)
        self.assertEqual((viewer.yuv_frames, viewer.center_uploads),(None,None))
        worker = resident.Worker(FakeDetector(),'models',lambda:10.)
        h = dict(header(),road_pixels=resident.YUV420,width=964,height=546)
        raw = bytes(964*546*3//2)
        for request,body in ((h,raw[:-1]),(h,raw+b'x'),(dict(h,road_pixels=True),raw),
                            (dict(h,width=16,height=16),bytes(384)),(header(),bytes(384))):
            with self.assertRaises(ValueError):
                worker.handle(request,body)
        with self.assertRaises(resident.GpuDeferred):
            worker.handle(dict(h,received=9.),raw)
        self.assertEqual(worker.yuv_frames,0)
        self.assertEqual(worker.detector.calls,0)

class IntegrationTests(unittest.TestCase):
    def test_onroad_first_viewer_uses_prepared_worker_without_offroad_observation(self):
        obj=live.Observer.__new__(live.Observer)
        obj.args=SimpleNamespace(endpoint='http://fixture',cooperative_schedule=Path('/fixture'),resident_socket=Path('/fixture.sock'))
        obj.gpu_admission=SimpleNamespace(update=lambda _:None)
        obj.offroad_since=None;obj.preparation_error=None;obj.prepare_attempts=0;obj.prepare_last_deferred=None
        obj.offroad_observations=0;obj.started=time.monotonic();obj.state='driving_model_priority';obj.counts={};obj.reason='';obj.last_frame_at=None
        obj.detector=SimpleNamespace(cooperative_prepared=True,scheduler=SimpleNamespace(available=lambda:True,
            read_state=lambda:{'updated':time.monotonic(),'enabled':True}),refresh=Mock(),
            prepare_cooperative=Mock(side_effect=AssertionError('No cold GPU preparation')))
        with ThreadPoolExecutor(max_workers=1) as pool:
            obj.executor=pool
            self.assertEqual(asyncio.run(obj.runtime(Comma())),(True,True))
        self.assertTrue(obj.gpu_allowed());self.assertEqual(obj.offroad_observations,0);self.assertEqual(obj.prepare_attempts,0)
        obj.detector.refresh.assert_called_once();obj.detector.prepare_cooperative.assert_not_called()
        self.assertTrue(viewer_diagnostics.snapshot(obj)['resident']['enabled'])

    def test_resident_proxy_is_compatible_with_latest_diagnostic_reader(self):
        viewer=resident.ResidentDetector(SimpleNamespace(resident_socket='/fixture',cooperative_id='models'))
        viewer.cooperative_prepared=True;viewer.last_status=time.monotonic();viewer.available_cached=True
        viewer.schedule_state={'updated':time.monotonic(),'enabled':True,'frames':123};viewer.worker_pid=55
        observer=SimpleNamespace(args=SimpleNamespace(cooperative_schedule=Path('/fixture'),resident_socket=Path('/fixture.sock')),
            detector=viewer,state='driving_model_priority',preparation_error=None,reason='',started=time.monotonic(),counts={},last_frame_at=None)
        result=viewer_diagnostics.snapshot(observer)
        self.assertTrue(result['scheduler']['present']);self.assertEqual(result['scheduler']['frames'],123)
        self.assertEqual(result['resident']['worker_pid'],55)



if __name__=="__main__":unittest.main()
