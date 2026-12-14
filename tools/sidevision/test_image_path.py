"""Recognition-preserving image path regressions for CPU latency changes."""
import unittest
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np

from . import native_trt,road


class UploadTests(unittest.TestCase):
    """Simulate the captured transfers with separate host and device memory."""
    def make_engine(self, fault=None):
        import importlib.util
        from pathlib import Path
        from . import __name__ as package
        dtype = SimpleNamespace(**{key:i for i,key in enumerate(('FLOAT','HALF','INT8','INT32','INT64','BOOL','UINT8'))})
        trt = SimpleNamespace(DataType=dtype,Logger=SimpleNamespace(WARNING=0))
        rt = SimpleNamespace()
        spec = importlib.util.spec_from_file_location(package+'._test_trt',Path(__file__).with_name('trt_backend.py'))
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{'tensorrt':trt,spec.name:module,package+'.trt_cuda':rt}), \
                patch.object(sys.modules[package],'trt_cuda',rt,create=True):
            spec.loader.exec_module(module)
        obj = module.TrtEngine.__new__(module.TrtEngine)
        clock = [0]
        module.time = SimpleNamespace(perf_counter_ns=lambda:clock[0],perf_counter=lambda:clock[0]*1e-9)
        host = np.zeros((1,3,640,640),np.float32)
        device = np.empty_like(host)
        def binding(x):
            return SimpleNamespace(host=x,shape=x.shape,nbytes=x.nbytes,dtype=x.dtype,host_ptr=100,device_ptr=200)
        obj.inputs = {'images':binding(host)}
        obj.outputs = {'output':binding(np.zeros(1,np.float32))}
        obj.graph_exec = [(0,host.nbytes)]
        obj._letterbox_graph = obj._padding = None
        obj.last_center_upload = obj._edges_valid = False
        obj.stream = 77
        obj.context = SimpleNamespace(execute_async_v3=lambda stream:True)
        current = []
        def capture(stream):
            if fault=='capture':
                raise ValueError('unsupported capture')
        def upload(dst,src,size,stream):
            self.assertEqual(dst-200,src-100)
            self.assertEqual(stream,77)
            current.append((dst-200,size))
        def download(dst,src,size,stream):
            if size==host.nbytes:
                host[:]=device
        def launch(graph,stream):
            short = len(graph)==3
            for offset,n in graph:
                if short and fault=='rows':
                    n-=4
                device.ravel()[offset//4:(offset+n)//4] = host.ravel()[offset//4:(offset+n)//4]
            obj.outputs['output'].host[:] = int(short and fault=='output')
            clock[0] += (7900000 if fault=='slower' else 6600000) if short else 6800000
        rt.graph_launch=launch
        rt.stream_begin_capture=capture
        rt.stream_end_capture=lambda stream:current
        rt.graph_instantiate=lambda graph:list(graph)
        rt.graph_destroy=rt.graph_exec_destroy=rt.stream_sync=lambda _:None
        rt.memcpy_h2d_async,rt.memcpy_d2h_async=upload,download
        return obj,host,device

    def test_center_upload_reseeds_after_other_shapes_and_preserves_device_pixels(self):
        obj,host,device=self.make_engine()
        cache={}
        self.assertTrue(obj.prepare_letterbox(cache))
        self.assertEqual(sum(n for offset,n in obj._letterbox_graph)*100,host.nbytes*65)
        rng=np.random.default_rng(56)
        for height,width,short in ((546,964,False),(604,964,True),(546,964,True),
                                   (500,500,False),(604,964,False),(604,964,True)):
            frame=rng.integers(0,256,(height,width,3),np.uint8)
            native_trt.prepare(frame,640,out=host,padding_cache=cache)
            obj.run()
            self.assertEqual(obj.last_center_upload,short)
            np.testing.assert_array_equal(device,native_trt.prepare(frame,640)[0])
        obj.load_inputs({'images':np.zeros_like(host)})
        obj.run()
        self.assertFalse(obj.last_center_upload)
        self.assertFalse(device.any())

    def test_any_corruption_capture_error_or_slowdown_retains_full_upload(self):
        for fault in ('rows','output','capture','slower'):
            with self.subTest(fault=fault):
                obj,host,device=self.make_engine(fault)
                self.assertFalse(obj.prepare_letterbox({}))
                self.assertIsNone(obj._letterbox_graph)
                host.fill(.125)
                obj.run()
                np.testing.assert_array_equal(host,device)
                self.assertFalse(obj.last_center_upload)


class ImagePreparationTests(unittest.TestCase):
    def detector(self):
        from .live import Detector
        detector=Detector(SimpleNamespace(cooperative_schedule='guarded',road_engine='road',review_spool=None))
        def engine(size,outputs):
            tensor=np.empty((1,3,*size),np.float32)
            return SimpleNamespace(host_input=lambda _:tensor,run=lambda:outputs,graph_exec=None)
        detector.engine=engine((640,640),{'output':np.array([[[100,200,200,300,.9,2]]],np.float32)})
        detector.road_engine=engine((416,640),{name:np.zeros((1,2,416,640),np.float32) for name in ('road','lane')})
        detector.meta={'imgsz':640,'names':{'2':'car'},'classes':[2],'conf':.25}
        detector.profile={'rules':{'vehicle_duplicate_filter':False}}
        return detector

    def test_overlapped_control_is_identical_to_serial_for_both_camera_layouts(self):
        from .resident_inference import Pixels
        from .track_bridge import compact_masks
        rng=np.random.default_rng(28)
        parallel,serial=self.detector(),self.detector()
        for d in (parallel,serial):
            d.cooperative_prepared=True
            for engine in (d.engine,d.road_engine):engine.close=lambda:None
            self.addCleanup(d.close)
        for h in (546,604,546):
            outputs={key:rng.random((1,2,416,640),dtype=np.float32) for key in ('road','lane')}
            parallel.road_engine.run=serial.road_engine.run=lambda outputs=outputs:outputs
            pixels=Pixels(rng.integers(0,256,(h,964,3),dtype=np.uint8).tobytes(),964,h)
            expected,jpeg=serial.process(pixels,'camera',123.)
            delivered=[]
            actual,image=parallel.process(pixels,'camera',123.,delivered.append)
            self.assertEqual(len(delivered),1)
            self.assertEqual(delivered[0]['_compact_control_masks'],compact_masks(expected['_masks'],964,h))
            self.assertNotIn('_compact_control_masks',actual)
            self.assertEqual(actual['detections'],expected['detections'])
            self.assertEqual(actual['raw_detections'],expected['raw_detections'])
            self.assertEqual(actual['brightness_jump'],expected['brightness_jump'])
            for name in ('engine','road_engine'):
                np.testing.assert_array_equal(getattr(parallel,name).host_input('images'),getattr(serial,name).host_input('images'))
            np.testing.assert_array_equal(actual['_masks'],expected['_masks'])
            self.assertEqual(jpeg,image)

    @unittest.skipIf(sys.platform == 'win32', 'Tests the POSIX priority lock')
    def test_short_window_detector_first_keeps_exact_frame_and_requires_second_lease(self):
        import os
        import tempfile
        from .gpu_schedule import PrimarySchedule, OptionalSchedule, GpuDeferred
        from .resident_inference import Pixels
        rng = np.random.default_rng(43)
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as tmp:
            now = [5.]
            primary = PrimarySchedule(tmp, lambda:now[0])
            self.addCleanup(os.close,primary.lock)
            primary.window.deadline = lambda t:t+.009
            for height, second_allowed in ((546,True),(604,True),(546,False)):
                frame = Pixels(rng.integers(0,256,(height,964,3),dtype=np.uint8).tobytes(),964,height)
                candidate, reference = self.detector(), self.detector()
                masks = {name:rng.random((1,2,416,640),dtype=np.float32) for name in ('road','lane')}
                for obj in (candidate,reference):
                    obj.cooperative_prepared = True
                    obj.engine.close = obj.road_engine.close = lambda:None
                    obj.road_engine.run = lambda:masks
                    self.addCleanup(obj.close)
                expected = []
                _, jpeg = reference.process(frame,'same',12.,expected.append)
                calls, observed = [], []
                candidate.scheduler = OptionalSchedule(tmp, lambda:now[0])
                def advance(remaining):
                    if calls:
                        now[0] += .01
                    else:
                        threading.Event().wait(.0005)
                candidate.scheduler._wait_for_state = advance
                def detector():
                    np.testing.assert_array_equal(candidate.engine.host_input('images'),reference.engine.host_input('images'))
                    calls.append('vehicle')
                    now[0] += .007
                    primary.window.deadline = lambda t:t+.011
                    primary.publish(not second_allowed, now[0])
                    return reference.engine.run()
                def road_job():
                    calls.append('road')
                    np.testing.assert_array_equal(candidate.road_engine.host_input('images'),reference.road_engine.host_input('images'))
                    return masks
                candidate.engine.run, candidate.road_engine.run = detector, road_job
                primary.window.deadline = lambda t:t+.009
                primary.publish(False,now[0])
                if not second_allowed:
                    with self.assertRaises(GpuDeferred):
                        candidate.process(frame,'same',12.,observed.append)
                    self.assertEqual(calls,['vehicle'])
                    self.assertEqual(observed,[])
                    continue
                _, actual = candidate.process(frame,'same',12.,observed.append)
                self.assertEqual(calls,['vehicle','road'])
                self.assertEqual(len(candidate.scheduler.records),2)
                self.assertEqual(jpeg,actual)
                for field in ('_compact_control_masks','detections','raw_detections'):
                    self.assertEqual(expected[0][field],observed[0][field])

    @unittest.skipIf(sys.platform == 'win32', 'POSIX scheduler')
    def test_early_road_preparation_overlaps_only_the_cadence_wait(self):
        import os
        import tempfile
        from .gpu_schedule import PrimarySchedule, OptionalSchedule, GpuDeferred
        from .resident_inference import Worker, ADAPTIVE_CONTROL
        from .test_resident_inference import header
        # Camera receipt at t=0, cadence opens at 10 ms. The first gap is
        # just long enough with CPU preparation already complete.
        for height, delay, available in ((546,.004,True),(604,.012,True),(546,.004,False)):
            with self.subTest(height=height, delay=delay, available=available), \
                    tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as tmp:
                now, prep, runs, delivered = [10.], [], [], []
                primary = PrimarySchedule(tmp,lambda:now[0],identity='models')
                self.addCleanup(os.close,primary.lock)
                primary.window.deadline = lambda t:10.021
                primary.publish(False, now[0])
                detector = self.detector()
                detector.cooperative_prepared = True
                detector.scheduler = OptionalSchedule(tmp,lambda:now[0],identity='models')
                self.addCleanup(detector.close)
                def advance(dt):
                    now[0] += dt
                    if now[0] >= 10.05:
                        primary.window.deadline = lambda t:10.09
                        primary.publish(False,now[0])
                detector.scheduler._wait_for_state = lambda remaining:advance(min(.001,remaining))
                prepare = road.prepare
                def cpu(*args,**kw):
                    prep.append(now[0])
                    now[0] += delay
                    return prepare(*args,**kw)
                def job(name,original):
                    runs.append((name,now[0]))
                    now[0] += .008
                    return original()
                for name,engine in [('road',detector.road_engine),('vehicle',detector.engine)]:
                    engine.close = lambda:None
                    engine.run = lambda name=name,op=engine.run:job(name,op)
                def sleep(duration):
                    self.assertGreater(duration,0)
                    advance(duration)
                    if not available:
                        primary.cooldown=20.
                        primary.publish(True,now[0])
                worker = Worker(detector,'models',lambda:now[0],sleep)
                worker.next_frame = 10.01
                worker.long_gpu_wait = ('s1',9.9)
                request = dict(header(),width=964,height=height,control_observation=True,early_observation=True,
                               control_prepare=True,adaptive_control=ADAPTIVE_CONTROL,frame_age_floor_ms=60.)
                raw = np.random.default_rng(49).integers(0,256,(height,964,3),dtype=np.uint8)
                expected,_ = prepare(raw,'yolop')
                with patch.object(road,'prepare',side_effect=cpu):
                    if not available:
                        with self.assertRaises(GpuDeferred):
                            worker.handle(request,raw.tobytes(),delivered.append)
                        self.assertEqual((runs,delivered),([],[]))
                        self.assertIsNone(detector.session)
                    else:
                        worker.handle(request,raw.tobytes(),delivered.append)
                        self.assertEqual(len(runs),2)
                        self.assertGreaterEqual(min(t for _,t in runs),max(10.01,10.+delay))
                        self.assertEqual(len(delivered),1)
                        self.assertAlmostEqual(delivered[0]['timing']['worker_overlap_ms'],min(delay,.01)*1000)
                        if delay < .01:
                            self.assertEqual(runs[0],('road',10.01))
                        self.assertEqual(len(detector.scheduler.records),2)
                self.assertEqual(prep,[10.])
                np.testing.assert_array_equal(expected,detector.road_engine.host_input('images'))
                self.assertIsNone(detector.scheduler.frame_deadline)

    @unittest.skipIf(sys.platform == 'win32', 'POSIX scheduler')
    def test_prefill_catches_short_window_without_starting_either_job_early(self):
        import os
        import tempfile
        from .driving_models import MODELS, identity
        from .gpu_schedule import PrimarySchedule, OptionalSchedule
        from .resident_inference import Worker, ADAPTIVE_CONTROL
        from .test_resident_inference import header
        for key, (_, sha, _) in MODELS.items():
            model = identity(key,sha)['id']
            with self.subTest(model=model), tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as folder:
                now = [10.]
                primary = PrimarySchedule(folder,lambda:now[0],identity=model)
                self.addCleanup(os.close,primary.lock)
                obj = self.detector()
                obj.cooperative_prepared = True
                obj.scheduler = OptionalSchedule(folder,lambda:now[0],identity=model)
                obj.engine.close = obj.road_engine.close = lambda:None
                self.addCleanup(obj.close)
                calls, delivered = [], []
                incoming = np.random.default_rng(51).integers(0,256,(546,964,3),dtype=np.uint8)
                primary.window.deadline = lambda t:10.019
                primary.publish(False, now[0])
                def wait_for_next(left):
                    self.assertTrue(calls)
                    now[0] = 10.060
                    primary.window.deadline = lambda t:10.071
                    primary.publish(False, now[0])
                obj.scheduler._wait_for_state = wait_for_next
                def gpu(tag, run, expected, cost, engine):
                    def execute():
                        calls.append((tag,now[0]))
                        np.testing.assert_array_equal(engine.host_input('images'),expected)
                        now[0] += cost
                        return run()
                    return execute
                obj.engine.run = gpu('detector',obj.engine.run,native_trt.prepare(incoming,640)[0],.006667,obj.engine)
                obj.road_engine.run = gpu('road',obj.road_engine.run,road.prepare(incoming,'yolop')[0],.008187,obj.road_engine)
                def sleep(delay):
                    self.assertEqual(calls,[])
                    # Barrier on the test CPU helper, never in production.
                    obj.image_helper.submit(lambda:None).result(timeout=2)
                    now[0] += delay
                worker = Worker(obj,model,lambda:now[0],sleep)
                worker.next_frame = 10.010
                worker.long_gpu_wait = ('s1',9.90)
                packet = dict(header(),identity=model,width=964,height=546,control_observation=True,
                              early_observation=True,control_prepare=True,adaptive_control=ADAPTIVE_CONTROL,
                              frame_age_floor_ms=78.)
                worker.handle(packet,incoming.tobytes(),delivered.append)
                self.assertEqual(calls,[('detector',10.010),('road',10.060)])
                self.assertEqual(len(delivered),1)
                timing = delivered[0]['timing']
                self.assertEqual(timing['detector_first'],1)
                self.assertAlmostEqual(timing['detector_window_ms'],9.)
                self.assertAlmostEqual(timing['road_window_ms'],11.)
                self.assertEqual(worker.long_gpu_wait,('s1',10.))
                self.assertIsNone(obj.scheduler.frame_deadline)

    @unittest.skipIf(sys.platform == 'win32', 'POSIX scheduler')
    def test_tight_second_grant_precedes_mask_submit_and_rechecks_both_jobs(self):
        import os
        import tempfile
        from .gpu_schedule import PrimarySchedule, OptionalSchedule
        from .resident_inference import Pixels
        # JS-53 frame 21915 had only 8.318 ms left before handoff.
        for preempt in (False, True):
            with self.subTest(preempt=preempt), tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as folder:
                now = [10.]
                primary = PrimarySchedule(folder,lambda:now[0])
                self.addCleanup(os.close,primary.lock)
                d = self.detector()
                d.cooperative_prepared = True
                d.scheduler = OptionalSchedule(folder,lambda:now[0])
                d.engine.close = d.road_engine.close = lambda:None
                self.addCleanup(d.close)
                calls = []
                primary.window.deadline = lambda t:t+.016604
                primary.publish(False, now[0])
                def wait(left):
                    self.assertTrue(preempt)
                    now[0] += .040
                    primary.publish(False, now[0])
                d.scheduler._wait_for_state = wait
                from concurrent.futures import ThreadPoolExecutor
                d.image_helper = ThreadPoolExecutor(max_workers=1)
                run_road, run_detector, submit = d.road_engine.run, d.engine.run, d.image_helper.submit
                def first():
                    calls.append('road')
                    now[0] += .008286
                    if preempt:
                        primary.publish(True, now[0])
                    return run_road()
                def second():
                    calls.append('detector')
                    now[0] += .006694
                    return run_detector()
                def queue(fn,*args,**kwargs):
                    if fn.__name__ == 'restore':
                        calls.append('restore')
                        now[0] += .0005
                    return submit(fn,*args,**kwargs)
                d.road_engine.run, d.engine.run, d.image_helper.submit = first, second, queue
                early = []
                d.process(Pixels(bytes(964*546*3),964,546),'camera',10.,early.append)
                self.assertEqual(calls,['road','restore','detector'] if preempt else ['road','detector','restore'])
                self.assertEqual(len(d.scheduler.records),2)
                metrics = early[0]['_input_timing']
                self.assertEqual(metrics['detector_first_busy'],int(preempt))
                self.assertAlmostEqual(metrics['detector_wait_ms'],40.5 if preempt else 0.)
                self.assertEqual(len(early),1)

    def test_owned_padding_cache_never_reuses_picture_pixels_after_layout_changes(self):
        rng = np.random.default_rng(56)
        cache = {}
        tensor = np.empty((1,3,640,640),np.float32)
        for h,w in ((546,964),(546,964),(604,964),(546,964),(704,216),(704,216),(546,964)):
            pixels = rng.integers(0,256,(h,w,3),np.uint8)
            target = native_trt.prepare(pixels,640)[0]
            native_trt.prepare(pixels,640,out=tensor,padding_cache=cache)
            np.testing.assert_array_equal(tensor,target)
        other = np.full_like(tensor,np.nan)
        native_trt.prepare(pixels,640,out=other,padding_cache=cache)
        np.testing.assert_array_equal(other,target)
        with patch.object(native_trt,'normalize_planes',side_effect=ValueError('normalization failed')):
            with self.assertRaises(ValueError):
                native_trt.prepare(pixels,640,out=other,padding_cache=cache)
        self.assertEqual(cache,{})

    def test_shared_rgb_planes_cover_all_padding_after_camera_changes(self):
        rng = np.random.default_rng(51)
        detector = np.full((1,3,640,640),np.nan,np.float32)
        segment = np.full((1,3,416,640),np.nan,np.float32)
        split = cv2.split
        with patch.object(cv2,'split',wraps=split) as split_calls:
            for h,w in ((546,964),(604,964),(417,641),(1208,1928),(129,73),(546,964)):
                camera = rng.integers(0,256,(h,w,3),np.uint8)
                cache = {}
                split_calls.reset_mock()
                _, tr = road.prepare(camera,'yolop',out=segment,resize_cache=cache)
                _, (_,left,top,_,_) = native_trt.prepare(camera,640,out=detector,resize_cache=cache)
                self.assertEqual(split_calls.call_count,len(cache))
                for target,x,y in ((segment,tr.left,tr.top),(detector,left,top)):
                    th,tw = target.shape[2:]
                    scale = min(th/h,tw/w)
                    rw,rh = round(w*scale), round(h*scale)
                    canvas = np.full((th,tw,3),114,np.uint8)
                    canvas[y:y+rh,x:x+rw] = cv2.resize(camera,(rw,rh),interpolation=cv2.INTER_LINEAR)
                    expected = canvas[:,:,::-1].astype(np.float32)/np.float32(255)
                    if target is segment:
                        expected = (expected-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
                    np.testing.assert_array_equal(target[0],expected.transpose(2,0,1))

    def test_parallel_cpu_inputs_are_identical_and_join_even_if_road_preparation_fails(self):
        from .resident_inference import Pixels
        from concurrent.futures import ThreadPoolExecutor
        rng = np.random.default_rng(49)
        ref, d = self.detector(), self.detector()
        for detector in (ref,d):
            detector.cooperative_prepared = True
            detector.engine.close = detector.road_engine.close = lambda:None
            self.addCleanup(detector.close)
        for h in (546,604,546):
            pixels = Pixels(rng.integers(0,256,(h,964,3),dtype=np.uint8).tobytes(),964,h)
            before, after = [], []
            _, jpeg = ref.process(pixels,'cam',10.,before.append)
            with patch.object(cv2,'resize',wraps=cv2.resize) as resize:
                _, actual = d.process(pixels,'cam',10.,after.append,parallel_prepare=True)
            self.assertEqual(jpeg,actual)
            self.assertEqual(sum(call.args[0].shape == (h,964,3) and call.args[1][0] == 640 for call in resize.call_args_list),1)
            self.assertIn('parallel_prepare_ms',after[0]['_input_timing'])
            self.assertEqual(before[0]['_compact_control_masks'],after[0]['_compact_control_masks'])
            self.assertEqual(before[0]['detections'],after[0]['detections'])
            for name in ('engine','road_engine'):
                np.testing.assert_array_equal(getattr(d,name).host_input('images'),getattr(ref,name).host_input('images'))
        class Helper(ThreadPoolExecutor):
            def submit(self,*args,**kwargs):
                self.pending = super().submit(*args,**kwargs)
                return self.pending
        d.image_helper.shutdown()
        d.image_helper = Helper(max_workers=1)
        prepare = road.prepare
        def fail(*args,**kwargs):
            prepare(*args,**kwargs)
            raise ValueError('road normalization')
        with patch.object(road,'prepare',side_effect=fail):
            with self.assertRaisesRegex(ValueError,'road normalization'):
                d.process(pixels,'cam',11.,after.append,parallel_prepare=True)
        self.assertTrue(d.image_helper.pending.done())
        self.assertEqual(len(after),1)

    @unittest.skipIf(sys.platform == 'win32', 'POSIX scheduler')
    def test_short_and_long_waits_use_measured_feedback_on_the_same_camera_only(self):
        import os
        import tempfile
        from .gpu_schedule import PrimarySchedule, OptionalSchedule
        from .resident_inference import Worker, ADAPTIVE_CONTROL
        from .test_resident_inference import header, FakeDetector
        with tempfile.TemporaryDirectory(dir=os.environ['SIDEVISION_TEST_ROOT']) as tmp:
            now = [10.]
            primary = PrimarySchedule(tmp,lambda:now[0],identity='models')
            self.addCleanup(os.close, primary.lock)
            d = FakeDetector()
            d.scheduler = OptionalSchedule(tmp,lambda:now[0],identity='models')
            self.addCleanup(d.scheduler.close)
            d.prepare_control_road = lambda frame:self.fail('no idle time to prepare')
            worker = Worker(d,'models',lambda:now[0])
            feedback = []
            def process(frame,session,received,observation_ready,**kw):
                feedback.append(kw.get('parallel_prepare',False))
                result,jpeg = FakeDetector.process(d,frame,session,received)
                result['_input_timing'] = {'detector_wait_ms':wait}
                observation_ready(result)
                return result,jpeg
            d.process = process
            for dt,camera,wait in ((0,'s',.315),(.11,'s',38.692),(.11,'s',30.),(.11,'new',39.),
                                   (.30,'new',30.),(.11,'new',29.99),(.11,'new',float('nan'))):
                now[0] += dt
                primary.publish(False,now[0])
                worker.handle(dict(header(now[0]),session=camera,control_observation=True,early_observation=True,
                                   control_prepare=True,adaptive_control=ADAPTIVE_CONTROL),bytes(768),lambda row:None)
            self.assertEqual(feedback,[False,False,True,False,False,True,False])
            self.assertIsNone(worker.long_gpu_wait)

    def test_cpu_work_overlaps_distinct_gpu_leases_and_joins_on_deferral(self):
        from .gpu_schedule import GpuDeferred
        from .resident_inference import Pixels
        d=self.detector()
        d.cooperative_prepared=True
        for engine in (d.engine,d.road_engine):engine.close=lambda:None
        self.addCleanup(d.close)
        owner=threading.get_ident()
        pixels=Pixels(bytes(964*546*3),964,546)
        for defer in (.010,.008,None):
            started,release,done=threading.Event(),threading.Event(),threading.Event()
            leases,delivered=[],[]
            def wrap(operation):
                def work(*args,**kwargs):
                    self.assertNotEqual(threading.get_ident(),owner)
                    started.set()
                    self.assertTrue(release.wait(2.))
                    try:return operation(*args,**kwargs)
                    finally:done.set()
                return work
            def infer(engine,budget):
                self.assertEqual(threading.get_ident(),owner)
                self.assertIs(engine,d.engine if budget==.008 else d.road_engine)
                leases.append(budget)
                self.assertTrue(started.wait(2.))
                self.assertFalse(done.is_set())
                release.set()
                if budget==defer:raise GpuDeferred('primary')
                if budget==.010:
                    self.assertTrue(done.wait(2.))
                    for event in (started,release,done):event.clear()
                return engine.run()
            with patch.object(road,'decode',wrap(road.decode)),patch.object(native_trt,'prepare',wrap(native_trt.prepare)):
                if defer is None:
                    d._process(pixels,'camera',123.,infer,delivered.append)
                    self.assertEqual(len(delivered),1)
                else:
                    with self.assertRaises(GpuDeferred):d._process(pixels,'camera',123.,infer,delivered.append)
                    self.assertEqual(delivered,[])
                    self.assertIsNone(d.brightness)
            self.assertTrue(done.is_set())
            self.assertEqual(leases,[.010] if defer==.010 else [.010,.008])

    def test_preparation_warms_full_camera_and_masks_without_camera_state(self):
        from . import track_bridge
        detector=self.detector()
        with patch.object(track_bridge,'compact_masks',wraps=track_bridge.compact_masks) as masks:
            detector._prepare_image_path()
        self.assertEqual(masks.call_count,1)
        self.assertEqual(masks.call_args.args[0].shape,(2,1208,1928))
        self.assertEqual(masks.call_args.args[1:],(1928,1208))
        self.assertIsNone(detector.session);self.assertIsNone(detector.brightness)
        self.assertFalse(hasattr(detector,'tracker'));self.assertFalse(detector.cooperative_prepared)

    def test_first_camera_frame_keeps_fresh_tracking_and_same_output(self):
        from .resident_inference import Pixels
        cold,warm=self.detector(),self.detector()
        warm._prepare_image_path()
        frame=Pixels(bytes(1928*1208*3),1928,1208)
        for detector in (cold,warm):detector.cooperative_prepared=True
        expected,jpeg=cold.process(frame,'camera',123.)
        actual,warmed_jpeg=warm.process(frame,'camera',123.)
        self.assertEqual(actual['detections'],expected['detections'])
        self.assertEqual(actual['detections'][0]['track_id'],1)
        self.assertEqual(actual['detections'][0]['first_seen_s'],123.)
        self.assertEqual(actual['brightness_jump'],1)
        np.testing.assert_array_equal(actual['_masks'],expected['_masks'])
        self.assertEqual(jpeg,warmed_jpeg)

    def test_failed_warmup_preserves_session_and_never_claims_prepared(self):
        detector=self.detector();tracker=object()
        detector.session,detector.brightness,detector.tracker='existing',.7,tracker
        with patch.object(cv2,'imencode',side_effect=RuntimeError('image path failure')), \
                patch.dict(sys.modules,{'tools.sidevision.trt_backend':SimpleNamespace(TrtEngine=None)}):
            with self.assertRaisesRegex(RuntimeError,'image path failure'):detector.prepare()
        self.assertEqual(detector.session,'existing');self.assertEqual(detector.brightness,.7)
        self.assertIs(detector.tracker,tracker);self.assertFalse(detector.image_path_prepared)
        self.assertFalse(detector.cooperative_prepared)

    def test_os04c10_stream_preserves_image_and_control_mask_coordinates(self):
        from .resident_inference import Pixels
        from .track_bridge import pack_packet
        detector=self.detector()
        detector._prepare_image_path();detector.cooperative_prepared=True
        actual,_=detector.process(Pixels(bytes(964*546*3),964,546),'camera',123.)
        self.assertEqual((actual['width'],actual['height']),(964,546))
        self.assertEqual(actual['_masks'].shape,(2,546,964))
        actual.update(session='os04c10-stream',source_frame_id=1,source_timestamp_eof_ns=123000000000)
        hashes={'engine':'a'*64,'road_engine':'b'*64,'profile':'c'*64}
        packet=pack_packet(actual,actual['_masks'],hashes,False)
        self.assertEqual((packet['width'],packet['height']),(964,546))
        self.assertEqual((packet['masks']['width'],packet['masks']['height']),(138,78))
        self.assertEqual(packet['detections'][0]['box'],actual['detections'][0]['box'])

    def test_preparation_is_once_and_never_bypasses_live_guard(self):
        from .gpu_schedule import GpuDeferred
        detector=self.detector()
        with patch.object(detector,'_prepare_image_path',wraps=detector._prepare_image_path) as warm, \
                patch.dict(sys.modules,{'tools.sidevision.trt_backend':SimpleNamespace(TrtEngine=None)}):
            detector.prepare();detector.prepare();self.assertEqual(warm.call_count,1)
        with self.assertRaises(GpuDeferred):detector.process(None,'camera',123.)

class ImagePathTests(unittest.TestCase):
    def test_reused_segmentation_planes_are_exact_bounded_and_do_not_mutate_old_masks(self):
        rng=np.random.default_rng(186)
        workspace={}
        previous=None
        for model in ('yolop','yolopv2'):
            for width,height in ((1928,1208),(1928,1208),(641,417),(960,602),(964,546)):
                frame=np.zeros((height,width,3),np.uint8)
                _,transform=road.prepare(frame,model)
                road_output=rng.random((1,2,416,640),dtype=np.float32)
                lane_output=rng.random((1,2 if model=='yolop' else 1,416,640),dtype=np.float32)
                expected=road.decode(road_output,lane_output,transform,model)
                old_planes=workspace.get('planes')
                old_shape=workspace.get('shape')
                actual=road.decode(road_output,lane_output,transform,model,workspace=workspace)
                np.testing.assert_array_equal(actual,expected)
                if previous is not None:np.testing.assert_array_equal(*previous)
                previous=(actual,actual.copy())
                self.assertEqual(set(workspace),{'shape','planes'})
                self.assertEqual(sum(p.nbytes for p in workspace['planes']),2*height*width*4)
                if old_shape==(height,width):self.assertIs(workspace['planes'],old_planes)
                # Full-plane ties must still choose background, with no stale pixels.
                road_output.fill(0);lane_output.fill(0)
                empty=road.decode(road_output,lane_output,transform,model,workspace=workspace)
                self.assertFalse(empty.any());np.testing.assert_array_equal(*previous)

    def test_letterbox_only_and_zero_area_detections_do_not_reject_whole_frame(self):
        rows=np.array([[[20,0,80,60,.8,2],[20,580,80,640,.8,2],
                        [80,200,80,240,.8,2],[90,200,80,240,.8,2],
                        [20,90,80,140,.8,2],[30,200,90,260,.7,2]]],np.float32)
        transform=(.5,0,100,1280,880)
        meta={'names':{'2':'car'},'classes':[2],'conf':.25}
        detections=native_trt.decode(rows,transform,meta)
        self.assertEqual(len(detections),2)
        self.assertEqual(detections[0]['box'],[40.,0.,160.,80.])
        self.assertEqual(detections[1]['box'],[60.,200.,180.,320.])
        # A malformed numeric tensor remains a hard error, never silently accepted.
        rows[0,0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'Non-finite'):native_trt.decode(rows,transform,meta)

    def test_resize_reuse_is_exact_and_separate_for_different_input_shapes(self):
        rng=np.random.default_rng(79)
        for width,height in ((1928,1208),(641,417),(640,640),(73,129),(964,546)):
            image=rng.integers(0,256,(height,width,3),dtype=np.uint8)
            expected_detector,expected_transform=native_trt.prepare(image,640)
            expected_road,expected_road_transform=road.prepare(image,'yolop')
            with patch.object(cv2,'resize',wraps=cv2.resize) as resize:
                cache={}
                detector,transform=native_trt.prepare(image,640,resize_cache=cache)
                road_input,road_transform=road.prepare(image,'yolop',resize_cache=cache)
            np.testing.assert_array_equal(detector,expected_detector)
            np.testing.assert_array_equal(road_input,expected_road)
            self.assertEqual(transform,expected_transform)
            self.assertEqual(road_transform,expected_road_transform)
            self.assertEqual(resize.call_count,len(cache))
            self.assertEqual(len(cache),1 if (width,height) in ((1928,1208),(964,546)) else 2)

    def test_direct_plane_normalization_matches_legacy_full_camera_path(self):
        rng=np.random.default_rng(61)
        for width,height in ((1928,1208),(641,417),(73,129),(964,546)):
            image=rng.integers(0,256,(height,width,3),dtype=np.uint8)
            tensor,transform=native_trt.prepare(image,640)
            ratio,left,top,_,_=transform
            nw,nh=round(width*ratio),round(height*ratio)
            resized=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_LINEAR)
            padded=cv2.copyMakeBorder(resized,top,640-nh-top,left,640-nw-left,
                cv2.BORDER_CONSTANT,value=(114,114,114))
            original=cv2.LUT(padded,native_trt._PIXELS)[:,:,::-1].transpose(2,0,1)
            np.testing.assert_array_equal(tensor[0],original)
            for model in ('yolop','yolopv2'):
                tensor,t=road.prepare(image,model)
                canvas=np.full((t.input_height,t.input_width,3),114,np.uint8)
                canvas[t.top:t.top+t.resized_height,t.left:t.left+t.resized_width]=cv2.resize(
                    image,(t.resized_width,t.resized_height),interpolation=cv2.INTER_LINEAR)
                original=cv2.LUT(canvas,road._NORMALIZED_BGR if model=='yolop' else road._PIXELS)
                np.testing.assert_array_equal(tensor[0],original[:,:,::-1].transpose(2,0,1))

    def test_every_uint8_value_matches_original_normalization_exactly(self):
        channel=np.tile(np.arange(256,dtype=np.uint8),(256,1))
        bgr=np.stack([channel,np.flipud(channel.T),255-channel],axis=-1)
        rgb=bgr[:,:,::-1].astype(np.float32)/255.
        value,_=native_trt.prepare(bgr,256)
        np.testing.assert_array_equal(value,np.ascontiguousarray(rgb.transpose(2,0,1)[None]))
        for model in ('yolop','yolopv2'):
            expected=rgb
            if model=='yolop':expected=(rgb-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            tensor,_=road.prepare(bgr,model,(256,256))
            np.testing.assert_array_equal(tensor,np.ascontiguousarray(expected.transpose(2,0,1)[None]))

    def test_direct_buffers_match_allocated_path_after_resize_and_padding(self):
        image=np.random.default_rng(5).integers(0,256,(91,123,3),dtype=np.uint8)
        for model in ('detector','yolop','yolopv2'):
            call=(lambda out=None:native_trt.prepare(image,128,out=out)) if model=='detector' else (lambda out=None:road.prepare(image,model,(96,128),out=out))
            expected,transform=call()
            storage=np.full_like(expected,np.nan)
            actual,actual_transform=call(storage)
            self.assertIs(actual,storage)
            self.assertEqual(transform,actual_transform)
            np.testing.assert_array_equal(actual,expected)
            with self.assertRaises(ValueError):call(storage.astype(np.float16))
            with self.assertRaises(ValueError):call(storage[:,:,:,:-1])
            storage.flags.writeable=False
            with self.assertRaises(ValueError):call(storage)

    def test_two_class_masks_match_argmax_with_padding_resize_and_ties(self):
        rng=np.random.default_rng(42)
        for dtype in (np.float16,np.float32):
            t=road.Transform(93,61,32,22,0,5,32,32)
            logits=rng.normal(size=(1,2,32,32)).astype(dtype)
            logits[:,:,12:15]=.5
            restored=np.stack([cv2.resize(c.astype(np.float32),(93,61),interpolation=cv2.INTER_LINEAR) for c in logits[0,:,5:27]])
            expected=restored.argmax(0)==1
            masks=road.decode(logits,logits,t,'yolop')
            np.testing.assert_array_equal(masks,np.stack([expected,expected]))
        tied=np.ones((1,2,32,32),np.float32)
        self.assertFalse(road.decode(tied,tied,t,'yolop').any())


if __name__=='__main__':unittest.main()
