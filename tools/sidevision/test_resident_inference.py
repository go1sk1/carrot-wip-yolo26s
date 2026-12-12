"""Linux CPU/socket tests. No GPU, systemd action or filesystem test fixtures."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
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
        self.assertEqual(viewer.control_prepare_s,.012)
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
