"""Recognition-preserving image path regressions for CPU latency changes."""
import unittest
from unittest.mock import patch
import cv2
import numpy as np

from . import native_trt,road


class ImagePathTests(unittest.TestCase):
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
        for width,height in ((1928,1208),(641,417),(640,640),(73,129)):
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
            self.assertEqual(len(cache),1 if (width,height)==(1928,1208) else 2)

    def test_direct_plane_normalization_matches_legacy_full_camera_path(self):
        rng=np.random.default_rng(61)
        for width,height in ((1928,1208),(641,417),(73,129)):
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
