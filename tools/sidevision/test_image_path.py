"""Recognition-preserving image path regressions for CPU latency changes."""
import unittest
import sys
import threading
from types import SimpleNamespace
from unittest.mock import patch
import cv2
import numpy as np

from . import native_trt,road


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
