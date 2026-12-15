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


class AutomaticRateTests(unittest.TestCase):
    def setUp(self):
        self.c = resident.ControlCadence()
        self.c.select('s1', True, 20, 20, plan=resident.PLAN)
        self.c.load.average = Mock(return_value=68.)

    def observe(self, count, wait=4., elapsed=.040, age=.063):
        for _ in range(count):
            self.c.observe(elapsed, age, wait_ms=wait)

    def test_sustained_headroom_and_ordered_backoff_recovery(self):
        c = self.c
        self.assertEqual((c.limit,c.reason), (12,'balanced'))
        self.observe(29)
        self.assertEqual(c.limit, 12)
        self.observe(1)
        self.assertEqual((c.limit,c.reason), (16,'headroom'))
        c.load.average.return_value = 85
        self.observe(2)
        self.assertEqual(c.limit, 16)
        self.observe(10)
        self.assertEqual((c.limit,c.reason), (12,'balanced'))
        self.observe(3,wait=43.)
        self.assertEqual(c.limit, 8)
        self.assertEqual(c.last_backoff['gpu_wait_over_30ms'], 3)
        c.load.average.return_value = 73
        self.observe(90)
        self.assertEqual(c.limit, 12)
        c.load.average.return_value = 67
        self.observe(30)
        self.assertEqual(c.limit, 16)
        c.select('s2', True, 20, 20, plan=resident.PLAN)
        self.assertEqual(c.limit, 12)

    def test_sensor_required_for_upgrade_and_measured_at_more_than_one_instant(self):
        from .live_protocol import GpuLoad
        path = Mock()
        path.read_text.return_value = '699'
        load = GpuLoad(path)
        for i in range(40):
            load.sample(i*.03)
        self.assertIsNone(load.average(1.2))
        for i in range(40,60):
            load.sample(i*.03)
        self.assertEqual(load.average(1.8), 69.9)
        path.read_text.side_effect = OSError
        load.sample(2.1)
        self.assertIsNone(load.average(2.1))
        self.observe(30)
        self.c.load.average.return_value = None
        self.observe(1)
        self.assertEqual(self.c.limit,12)
        self.observe(70)
        self.assertEqual(self.c.limit,12)

    def test_deferred_frames_do_not_count_as_success_or_authorize_bursts(self):
        c = self.c
        self.observe(30)
        for target in (12,8):
            for _ in range(2):
                c.observe(0,0,deferred=True)
            self.assertEqual(c.limit,target)
        self.assertFalse(c.completed)
        for rate, expected in ((8,[0,2]),(12,[0,2,3]),(16,[0,1,2,3])):
            c.limit = rate
            tick, ticks = 0.,[]
            while tick < .9999:
                ticks.append(round(tick*20))
                tick = c.next_start(tick,0.,tick+.052)
            self.assertEqual(ticks, [n*5+s for n in range(4) for s in expected])
        self.assertGreaterEqual(c.next_start(.15,0.,.29),.29)

    def test_new_plan_cannot_raise_an_older_peer_or_a_recording(self):
        c=self.c
        for active,native,worker,limit in [(True,10,20,10),(True,20,10,10),(False,20,20,5)]:
            c.select('s1',active,native,worker,plan=resident.PLAN)
            self.assertFalse(c.balanced)
            self.assertEqual(c.status()['limit_fps'],limit)


class CadenceTests(unittest.TestCase):
    def test_rate_is_negotiated_without_borrowing_record_or_legacy_capacity(self):
        proxy = resident.ResidentDetector(SimpleNamespace())
        for worker, comma, active, expected in (
                (20, None, True, 10), (20, '20', True, 10), (10, 20, True, 10),
                (20, 20, False, 5), (20, 20, True, 20), (5, 20, True, 5)):
            proxy.control_max_fps = worker
            proxy.cadence.select('s', active, comma, worker)
            self.assertEqual(resident.resident_fps(proxy, active), expected)

    def test_overload_falls_back_and_recovers_only_with_margin(self):
        cadence = resident.ControlCadence()
        cadence.select('s', True, 20, 20)
        cadence.observe(.051, .060)
        cadence.observe(.038, .102)
        self.assertEqual(cadence.limit, 20)
        cadence.observe(0, 0, deferred=True)
        self.assertEqual(cadence.limit, 10)
        for _ in range(29):
            cadence.select('s', True, 20, 20)
            cadence.observe(.041, .058)
        cadence.observe(.046, .058)
        for _ in range(29):
            cadence.observe(.041, .058)
        self.assertEqual(cadence.status()['reason'], 'busy')
        cadence.observe(.041, .058)
        self.assertEqual(cadence.limit, 20)
        cadence.select('s', False, 20, 20)
        self.assertEqual(cadence.status()['limit_fps'], 5)
        cadence.select('other', True, None, 20)
        self.assertEqual(cadence.limit, 10)

    def test_backoff_evidence_and_bounded_recovery_jitter(self):
        cadence = resident.ControlCadence()
        cadence.select('s', True, 20, 20)
        cadence.observe(.052, .080)
        cadence.observe(.032, .105)
        cadence.observe(0, 0, deferred=True)
        self.assertEqual(cadence.status()['last_backoff'], dict(
            samples=3, deferred=1, work_over_50ms=1, age_over_100ms=1))
        for i in range(64):
            self.assertEqual(cadence.limit, 10)
            cadence.observe(.060 if i in (8, 28, 48) else .039, .095 if i == 18 else .072)
        self.assertEqual(cadence.limit, 20)
        self.assertEqual(cadence.status()['recoveries'], 1)
        self.assertEqual(cadence.status()['backoffs'], 1)
        cadence.select('new', True, None, 20)
        self.assertIsNone(cadence.status()['last_backoff'])
        for _ in range(40):
            cadence.observe(.035, .040)
        self.assertEqual(cadence.limit, 10)

    def test_busy_recovery_rejects_repeated_jitter_stalls_or_deferrals(self):
        cadence = resident.ControlCadence()
        cadence.select('s', True, 20, 20)
        for _ in range(3):
            cadence.observe(.056, .120)
        for i in range(96):
            cadence.observe(.037, .093 if i % 8 == 0 else .070)
        self.assertEqual(cadence.limit, 10)
        for elapsed, age, deferred in ((.033, .101, False), (.076, .081, False), (0., 0., True)):
            cadence.observe(elapsed, age, deferred=deferred)
            self.assertEqual(cadence.status()['recovery_frames'], 0)
            for _ in range(29):
                cadence.observe(.042, .065)
            self.assertEqual(cadence.limit, 10)

    def test_long_window_requires_a_clean_tail_and_keeps_backoff(self):
        cadence = resident.ControlCadence()
        cadence.select('s', True, 20, 20)
        for _ in range(3):
            cadence.observe(.060, .065)
        for i in range(64):
            cadence.observe(.046 if i in (10, 32, 57) else .036, .060)
        self.assertEqual(cadence.limit, 10)
        for _ in range(2):
            cadence.observe(.035, .060)
        self.assertEqual(cadence.limit, 20)
        for _ in range(3):
            cadence.observe(.055, .060)
        self.assertEqual(cadence.limit, 10)
        self.assertEqual(cadence.backoffs, 2)

    def test_rate_display_uses_completed_frames_and_expires(self):
        from unittest.mock import patch
        cadence = resident.ControlCadence()
        cadence.select('s', True, 20, 20)
        with patch('tools.sidevision.live_protocol.time.monotonic', return_value=21.):
            for i in range(21):
                cadence.observe(.034, .036, finished=20.+i/20)
            self.assertEqual(cadence.status()['measured_fps'], 20.)
        with patch('tools.sidevision.live_protocol.time.monotonic', return_value=22.):
            self.assertIsNone(cadence.status()['measured_fps'])
        cadence.select('other', True, 20, 20)
        self.assertFalse(cadence.completed)

    def test_worker_caps_new_clients_and_refuses_bursts_across_rate_changes(self):
        worker = resident.Worker(FakeDetector(),'models',lambda:now[0])
        now = [10.]
        for requested,active,interval in [(20, True,.05), (20,True,.05), (10,True,.1),
                                           (50,True,.1), ('20',True,.1), (20,False,.2)]:
            info = dict(header(now[0]),control_observation=active,control_fps=requested)
            reply,_ = worker.handle(info,bytes(768))
            self.assertAlmostEqual(reply['next_frame_at'], now[0]+interval)
            self.assertEqual(reply['control_cadence']['limit_fps'], round(1/interval))
            now[0] = reply['next_frame_at']-.001
            with self.assertRaises(resident.GpuDeferred):
                worker.handle(dict(info, received=now[0], session='second'),bytes(768))
            now[0] = reply['next_frame_at']

    def test_status_refresh_preserves_backoff_and_proxy_requests_matching_rate(self):
        proxy = resident.ResidentDetector(SimpleNamespace())
        status = dict(prepared=True, available=True, worker_pid=1, mode=resident.MODE, control_max_fps=20)
        proxy.request = Mock(return_value=(status,b''))
        proxy.refresh()
        proxy.cadence.select('s',True,20,proxy.control_max_fps)
        proxy.control_observations = True
        for expected in (20,10):
            proxy.refresh()
            with self.assertRaisesRegex(ValueError,'Invalid inference result'):
                proxy.process(resident.Pixels(bytes(768),16,16),'s',time.monotonic())
            self.assertEqual(proxy.request.call_args.args[0]['control_fps'],expected)
            for _ in range(3):
                proxy.cadence.observe(.060,.070)


    def test_balanced_wire_negotiation_survives_refresh_and_handles_a_missing_worker(self):
        proxy = resident.ResidentDetector(SimpleNamespace())
        status = dict(prepared=True, available=True, worker_pid=1, mode=resident.MODE,
                      control_max_fps=20, plan=resident.PLAN, signal_ready=True)
        proxy.request = Mock(return_value=(status,b''))
        proxy.refresh()
        proxy.cadence.select('s',True,20,proxy.control_max_fps,plan=proxy.plan)
        proxy.control_observations = True
        proxy.refresh()
        self.assertTrue(proxy.signal_ready)
        with self.assertRaisesRegex(ValueError,'Invalid inference result'):
            proxy.process(resident.Pixels(bytes(768),16,16),'s',time.monotonic())
        sent = proxy.request.call_args.args[0]
        self.assertEqual((sent['control_fps'],sent['plan']),(12,resident.PLAN))
        proxy.request.side_effect = OSError
        proxy.refresh()
        self.assertIsNone(proxy.plan)
        self.assertFalse(proxy.signal_ready)
        self.assertFalse(proxy.available())

    def test_no_bonus_under_jitter_missed_slots_or_clients_requesting_old_policy(self):
        detector = FakeDetector()
        detector.process = Mock(return_value=({},b'jpeg'))
        now = [10.]
        worker = resident.Worker(detector,'models',lambda:now[0])
        for index in range(600):
            info = dict(header(now[0]),control_observation=True,early_observation=True,
                        control_prepare=True,adaptive_control='bounded-12-v1',
                        session='a' if index%3 else 'b')
            start = now[0]
            reply,_ = worker.handle(info,bytes(768),Mock())
            self.assertAlmostEqual(reply['next_frame_at'], start+.1)
            self.assertEqual(reply['control_cadence']['limit_fps'],10)
            now[0] += .05
            with self.assertRaises(resident.GpuDeferred):
                worker.handle(dict(info, received=now[0]),bytes(768),Mock())
            now[0] = reply['next_frame_at'] + (0,.001,.009,.044,.5)[index%5]
        self.assertEqual(detector.process.call_count,600)

    def test_no_unearned_gpu_work_on_expiry_before_start_or_after_sleep(self):
        for age,delay in ((200.,0.),(191.,.010),(195.,.012)):
            now = [10.]
            detector = FakeDetector()
            def sleep(seconds):
                now[0] += delay
            worker = resident.Worker(detector,'models',lambda:now[0],sleep)
            worker.next_frame += 10.01
            packet = dict(header(),control_observation=True,early_observation=True,control_prepare=True,
                          frame_age_floor_ms=age)
            with self.assertRaisesRegex(resident.GpuDeferred,'Expired'):
                worker.handle(packet,bytes(768),Mock())
            self.assertEqual(detector.calls,0)
            self.assertIsNone(worker.failed)

    def test_slow_recording_period_survives_reconnect(self):
        detector = FakeDetector()
        now = [10.]
        worker = resident.Worker(detector,'models',lambda:now[0])
        reply,_ = worker.handle(header(),bytes(768))
        self.assertAlmostEqual(reply['next_frame_at'],10.2)
        now[0] = 10.15
        with self.assertRaises(resident.GpuDeferred):
            worker.handle(dict(header(now[0]),session='new',control_observation=True),bytes(768))
        self.assertEqual(detector.calls,1)


@unittest.skipUnless(sys.platform.startswith('linux'), 'Linux abstract UNIX socket integration runs on Jetson')
class WorkerTests(unittest.TestCase):
    def test_control_never_waits_for_a_primary_window_or_starts_early(self):
        now=[10.]
        detector=FakeDetector()
        detector.process=Mock(return_value=({},b'jpeg'))
        worker=resident.Worker(detector,'models',lambda:now[0])
        packet=dict(header(),control_observation=True,early_observation=True,control_prepare=True)
        worker.handle(packet,bytes(768),Mock())
        now[0]=10.095
        with self.assertRaises(resident.GpuDeferred):worker.handle(packet,bytes(768),Mock())
        self.assertEqual(detector.process.call_count,1)
        now[0]=10.10
        worker.handle(packet,bytes(768),Mock())
        self.assertEqual(detector.process.call_count,2)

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

    def test_legacy_worker_cannot_grant_access_to_yolo(self):
        viewer=resident.ResidentDetector(SimpleNamespace())
        status=dict(prepared=True,available=True,worker_pid=1,control_max_fps=10,early_observation_supported=True)
        for mode, expected in ((None,False),('old',False),(resident.MODE,True),(None,False)):
            viewer.request=Mock(return_value=({**status,'mode':mode},b''))
            viewer.refresh()
            self.assertEqual(viewer.available(),expected)
            self.assertEqual(viewer.cooperative_prepared,expected)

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
        obj.offroad_observations=0;obj.started=time.monotonic();obj.state='vision_waiting';obj.counts={};obj.reason='';obj.last_frame_at=None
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
            detector=viewer,state='vision_waiting',preparation_error=None,reason='',started=time.monotonic(),counts={},last_frame_at=None)
        result=viewer_diagnostics.snapshot(observer)
        self.assertTrue(result['scheduler']['present']);self.assertEqual(result['scheduler']['frames'],123)
        self.assertEqual(result['resident']['worker_pid'],55)



if __name__=="__main__":unittest.main()
