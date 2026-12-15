"""Recognition-preserving image path regressions for CPU latency changes."""
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np

from . import native_trt,road


class PerceptionGraphTests(unittest.TestCase):
    def chain(self):
        types = SimpleNamespace(cudaGraphNodeTypeKernel=1, cudaGraphNodeTypeMemcpy=2)
        return SimpleNamespace(cudaGraphNodeType=types,
            cudaGraphGetNodes=lambda g,n=0:(list(reversed(range(n))),183),
            cudaGraphGetEdges=lambda g,n=0:(list(range(n)),list(range(1,n+1)),182),
            cudaGraphNodeGetType=lambda n:1)

    def test_capture_order_is_reconstructed_and_only_a_known_chain_is_accepted(self):
        from . import perception_graphs as graph
        rt = self.chain()
        self.assertEqual(graph._chain(rt,lambda x:x,0),list(range(183)))
        for name,replacement in (
                ('cudaGraphGetNodes',lambda g:([],182)),
                ('cudaGraphGetEdges',lambda g,n=0:([0]*n,list(range(n)),182)),
                ('cudaGraphNodeGetType',lambda n:2)):
            with patch.object(rt,name,replacement):
                self.assertIsNone(graph._chain(rt,lambda x:x,0))

    def test_disjoint_graphs_are_released_if_the_probe_rejects_them(self):
        from . import perception_graphs as graph
        from unittest.mock import Mock
        rt = self.chain()
        disabled = [set(),set()]
        rt.cudaGraphNodeSetEnabled = lambda part,node,flag:disabled[part].add(node)
        cuda = Mock(_rt=rt,check=lambda x:x)
        cuda.graph_instantiate.side_effect = (0,1)
        image = np.ones(4,dtype=np.float32)
        obj = Mock(bindings={},outputs={'out':None},stream=1,input_shapes={'images':(1,3,640,640)},
                   slices=None,graph_exec=10,host_input=lambda _:image)
        with patch.object(graph,'_probe',return_value=False):
            self.assertFalse(graph.prepare_slices(obj,cuda))
        self.assertIsNone(obj.slices)
        self.assertFalse(image.any())
        self.assertEqual(obj.graph_exec,10)
        obj.run.assert_called_once()
        self.assertEqual(cuda.graph_exec_destroy.call_count,2)
        self.assertEqual(disabled,[set(range(graph.CUT,183)),set(range(graph.CUT))])

    def test_output_mismatch_and_slow_graph_are_rejected(self):
        from . import perception_graphs as graph
        image = np.empty(8,dtype=np.float32)
        result = np.empty_like(image)
        obj = SimpleNamespace(outputs={'out':SimpleNamespace(host=result)},stream=1,graph_exec=0,
                              host_input=lambda _:image)
        clock = [0]
        def launch(part,stream):
            result[:] = image
            if part == 1 and corrupt:
                result.view(np.uint8)[-1] ^= 1
            clock[0] += 8200000 if part == 0 else duration
        cuda = SimpleNamespace(graph_launch=launch,stream_sync=lambda _:None)
        with patch.object(graph,'time',SimpleNamespace(perf_counter_ns=lambda:clock[0])):
            for corrupt,duration,ok in [(True,7800000,False),(False,8400000,False),(False,7800000,True)]:
                self.assertEqual(graph._probe(obj,cuda,(1,),split=False),ok)

    def test_direct_detector_accepts_only_identical_faster_graph_and_retires_center(self):
        from . import perception_graphs as graph
        from unittest.mock import Mock
        for accepted in (False,True):
            cuda=Mock()
            cuda.graph_instantiate.return_value=12
            obj=Mock(direct_detector=False,graph_exec=10,_letterbox_graph=11,_edges_valid=True,
                     context='warm',input_shapes={'images':(1,3,640,640)},
                     output_shapes={'output0':(1,300,6)})
            with patch.object(graph,'_mapped_graph',return_value=('mapped',4)), \
                    patch.object(graph,'_probe',return_value=accepted):
                self.assertEqual(graph.prepare_detector(obj,cuda),accepted)
            self.assertFalse(obj._edges_valid)
            self.assertEqual(obj.direct_detector,accepted)
            self.assertEqual((obj.context,obj.graph_exec,obj._letterbox_graph),
                             ('mapped',12,None) if accepted else ('warm',10,11))
            self.assertEqual([c.args[0] for c in cuda.graph_exec_destroy.call_args_list],
                             [11,10] if accepted else [12])
            obj.run.assert_called_once()

    def test_unavailable_mapped_memory_preserves_warm_context(self):
        from . import perception_graphs as graph
        from unittest.mock import Mock
        image = np.ones(8,dtype=np.float32)
        cuda = Mock(check=lambda ptr:None)
        obj = Mock(outputs={'lane':None,'road':None},input_shapes={'images':(1,3,416,640)},
                   bindings={'images':SimpleNamespace(host_ptr=1)},context='warm',graph_exec=1,
                   direct_road=False,host_input=lambda _:image)
        self.assertFalse(graph.prepare_road(obj,cuda))
        self.assertEqual((obj.context,obj.graph_exec,obj.direct_road),('warm',1,False))
        obj.run.assert_called_once()
        cuda.graph_exec_destroy.assert_not_called()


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


class DetectorGeometryTests(unittest.TestCase):
    def test_legacy_and_explicit_geometry(self):
        self.assertEqual(native_trt.detector_size({'imgsz':640}),640)
        self.assertEqual(native_trt.detector_size({'imgsz':640,'input_height':416}),(416,640))
        for invalid in (True,0,416.,'416',384,None):
            with self.assertRaises(ValueError):
                native_trt.detector_size({'imgsz':640,'input_height':invalid})

    def test_rectangle_preserves_entire_image_and_inverse_mapping(self):
        rng=np.random.default_rng(209)
        tensor=np.empty((1,3,416,640),np.float32)
        pad={}
        for h,w in ((604,964),(546,964),(604,964),(799,431),(416,640)):
            pixels=rng.integers(0,256,(h,w,3),np.uint8)
            cache={}
            _,rt=road.prepare(pixels,'yolop',resize_cache=cache)
            with patch.object(cv2,'resize',side_effect=AssertionError('repeated camera resize')):
                _,tf=native_trt.prepare(pixels,(416,640),out=tensor,
                                         resize_cache=cache,padding_cache=pad)
            r,x,y,src_w,src_h=tf
            nw,nh=round(w*r),round(h*r)
            self.assertEqual((x,y,nw,nh),(rt.left,rt.top,rt.resized_width,rt.resized_height))
            self.assertEqual((src_w,src_h),(w,h))
            expected=np.full((416,640,3),114,np.uint8)
            expected[y:y+nh,x:x+nw]=cv2.resize(pixels,(nw,nh))
            np.testing.assert_array_equal(tensor[0],expected[:,:,::-1].transpose(2,0,1).astype(np.float32)/255)
            rows=np.array([[[x+r*3,y+r*4,x+r*(w-2),y+r*(h-5),.7,2]]],np.float32)
            result=native_trt.decode(rows,tf,{'names':{'2':'car'},'classes':[2],'conf':.25})
            np.testing.assert_allclose(result[0]['box'],[3,4,w-2,h-5],atol=.0002)
        with self.assertRaises(ValueError):
            native_trt.prepare(pixels,(416,640),out=np.empty((1,3,640,640),np.float32))


class ParallelSegmentationTests(unittest.TestCase):
    def test_parallel_restore_is_lossless_and_joins_on_failure(self):
        from concurrent.futures import ThreadPoolExecutor
        from .track_bridge import compact_masks
        rng=np.random.default_rng(189)
        workspace={}
        class Pool(ThreadPoolExecutor):
            def submit(self,*args,**kwargs):
                self.last=super().submit(*args,**kwargs)
                return self.last
        with Pool(max_workers=1) as lane:
            for h in (546,604,604,546):
                _,t=road.prepare(np.zeros((h,964,3),np.uint8),'yolop')
                a,b=rng.random((2,1,2,416,640),dtype=np.float32)
                expected=road.decode(a,b,t,'yolop')
                actual=road.decode(a,b,t,'yolop',workspace,lane_executor=lane)
                np.testing.assert_array_equal(actual,expected)
                self.assertTrue(lane.last.done())
                self.assertFalse(np.shares_memory(workspace['planes'][0],workspace['lane_planes'][0]))
                self.assertEqual(compact_masks(actual,964,h),compact_masks(expected,964,h))
                for head in (a,b):
                    head[0,0,0,0]=np.nan
                    with self.assertRaisesRegex(ValueError,'Non-finite'):
                        road.decode(a,b,t,'yolop',workspace,lane_executor=lane)
                    self.assertTrue(lane.last.done())
                    head[0,0,0,0]=0.
                np.testing.assert_array_equal(actual,expected)

    def test_partial_blocks_retain_single_edge_pixels(self):
        import base64
        from .track_bridge import compact_masks
        for h,w in ((16,2048),(16,17),(97,160),(101,161),(546,964),(604,964),(1208,1928)):
            a=np.zeros((2,h,w),np.bool_)
            a[0,::13,::17]=True
            a[1,-1,-1]=True
            step=max(1,(w+159)//160,(h+99)//100)
            padded=np.pad(a,((0,0),(0,-h%step),(0,-w%step)))
            packed=compact_masks(a,w,h)
            by_block=padded.reshape(2,packed['height'],step,packed['width'],step).any(axis=(2,4))
            for name,expected in zip(('road','lane'),by_block):
                self.assertEqual(base64.b64decode(packed[name]),np.packbits(expected,bitorder='little').tobytes())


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

    def test_mask_work_overlaps_object_inference_and_never_outlives_the_frame(self):
        from threading import Event, get_ident
        from .gpu_schedule import GpuDeferred
        from .resident_inference import Pixels
        pixels = Pixels(bytes(964*546*3),964,546)
        owner = get_ident()
        for fail in (False, True):
            d = self.detector()
            d.engine.close = d.road_engine.close = lambda:None
            self.addCleanup(d.close)
            started, release, finished = Event(), Event(), Event()
            restored_by, calls, delivered = [], [], []
            decode = road.decode
            def restore(*args, **kwargs):
                restored_by.append(get_ident())
                started.set()
                self.assertTrue(release.wait(2))
                result = decode(*args, **kwargs)
                finished.set()
                return result
            def infer(engine):
                self.assertEqual(get_ident(), owner)
                calls.append(engine)
                if engine is d.engine:
                    try:
                        self.assertTrue(started.wait(2))
                        self.assertFalse(finished.is_set())
                        if fail:
                            raise GpuDeferred('expired')
                    finally:
                        release.set()
                return engine.run()
            with patch.object(road, 'decode', restore):
                if fail:
                    with self.assertRaisesRegex(GpuDeferred, 'expired'):
                        d._process(pixels, 'cam', 10., infer, delivered.append)
                    self.assertEqual(delivered, [])
                    self.assertIsNone(d.brightness)
                else:
                    d._process(pixels, 'cam', 10., infer, delivered.append)
                    self.assertEqual(len(delivered), 1)
                    self.assertGreater(delivered[0]['_input_timing']['worker_overlap_ms'], 0)
            self.assertTrue(finished.is_set())
            self.assertEqual(calls, [d.road_engine, d.engine])
            self.assertNotIn(owner, restored_by)

    def test_bad_masks_do_not_publish_or_poison_the_next_frame(self):
        from .resident_inference import Pixels
        d = self.detector()
        d.engine.close = d.road_engine.close = lambda:None
        self.addCleanup(d.close)
        pixels = Pixels(bytes(964*604*3),964,604)
        delivered = []
        lane = d.road_engine.run()['lane']
        lane[0,0,0,0] = np.nan
        with self.assertRaisesRegex(ValueError, 'Non-finite'):
            d._process(pixels, 'cam', 10., d.infer, delivered.append)
        self.assertEqual(delivered, [])
        self.assertIsNone(d.brightness)
        lane.fill(0.)
        d._process(pixels, 'cam', 11., d.infer, delivered.append)
        self.assertEqual(len(delivered), 1)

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

    def test_both_engines_run_in_order_without_time_grants_or_partial_observations(self):
        from .gpu_schedule import GpuDeferred
        from .resident_inference import Pixels
        pixels=Pixels(bytes(964*546*3),964,546)
        for stop in ('road','object',None):
            d=self.detector()
            d.cooperative_prepared=True
            for engine in (d.engine,d.road_engine):engine.close=lambda:None
            self.addCleanup(d.close)
            calls,delivered=[],[]
            def infer(engine):
                calls.append('road' if engine is d.road_engine else 'object')
                if calls[-1]==stop:raise GpuDeferred('expired')
                return engine.run()
            if stop:
                with self.assertRaises(GpuDeferred):d._process(pixels,'camera',123.,infer,delivered.append)
                self.assertEqual(delivered,[])
                self.assertIsNone(d.brightness)
            else:
                d._process(pixels,'camera',123.,infer,delivered.append)
                self.assertEqual(len(delivered),1)
            self.assertEqual(calls,['road'] if stop=='road' else ['road','object'])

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

    def test_batched_restore_exact_for_export_and_custom_thresholds(self):
        rng=np.random.default_rng(1512)
        for dtype in (np.float16,np.float32,np.float64):
            rows=rng.random((1,300,6),dtype=np.float32).astype(dtype)
            rows[:,:,:4]*=720
            rows[:,:,5]=rng.integers(0,8,(1,300))
            rows[0,0]=[20,200,600,500,.25,2]
            original=rows.copy()
            for conf in (.25,.37):
                names={str(i):str(i) for i in range(8)}
                meta={'classes':[0,1,2,3,5,7],'names':names,'conf':conf}
                for top in (7,23,119):
                    transform=(640/964,0,top,964,604)
                    expected=[]
                    for row in rows[0]:
                        cls=int(row[5])
                        if row[4]<conf or cls not in meta['classes']:
                            continue
                        box=row[:4].astype(np.float32).copy()
                        box[[0,2]]=np.clip((box[[0,2]]-0)/transform[0],0,964)
                        box[[1,3]]=np.clip((box[[1,3]]-top)/transform[0],0,604)
                        if box[0]<box[2] and box[1]<box[3]:
                            expected.append(dict(box=box.tolist(),confidence=float(row[4]),
                                                 class_id=cls,label=str(cls)))
                    self.assertEqual(native_trt.decode(rows,transform,meta),expected)
                    np.testing.assert_array_equal(rows,original)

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
