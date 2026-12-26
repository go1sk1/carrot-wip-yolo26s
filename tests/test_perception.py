import unittest

import cv2
import numpy as np

from yolop.geometry import Calibration, load_calibrations
from yolop.vision import prepare, restore_mask, turn_crop
from yolop.guides import extract_guide
from yolop.wide_pose import WidePose
from tests.helpers import turn_model, profile, synthetic_view, pair


def calibration():
    return Calibration('road', (640,400), [[400,0,320],[0,400,200],[0,0,1]], [0]*5, 'pinhole',
                       [[0,0,1],[-1,0,0],[0,-1,0]], [0,0,1.3], True, 'test')


class PerceptionTests(unittest.TestCase):
    def test_example_is_unvalidated(self):
        c = load_calibrations('config/calibration.example.json')
        self.assertFalse(c['road'].validated or c['wide'].validated)

    def test_projection_and_horizon(self):
        c = calibration()
        points = c.ground([[320,300],[200,300],[320,100]], (640,400))
        np.testing.assert_allclose(points[0], [5.2,0], atol=1e-5)
        self.assertGreater(points[1,1], 0)
        self.assertTrue(np.isnan(points[2]).all())

    def test_reject_bad_rotation(self):
        c = calibration()
        with self.assertRaises(ValueError):
            Calibration(c.camera, c.image_size, c.K, c.distortion, c.distortion_model,
                        np.eye(3)*2, c.translation_m, True, 'bad')

    def test_rgb_normalization_and_letterbox(self):
        image = np.zeros((100,200,3), np.uint8)
        image[:,:,2] = 255
        tensor, tx = prepare(image, (320,320))
        self.assertEqual(tensor.shape, (1,3,320,320))
        self.assertAlmostEqual(float(tensor[0,0,160,160]), (1-.485)/.229, places=5)
        self.assertEqual(tx.top, 80)
        scores = np.zeros((1,2,320,320), np.float32)
        scores[0,1,80:240] = 1
        restored = restore_mask(scores, tx)
        self.assertEqual(restored.shape, (100,200))
        self.assertTrue(restored.all())

    def test_segmentation_must_be_finite(self):
        image = np.zeros((400,640,3),np.uint8)
        _, tx = prepare(image,(320,320))
        bad = np.zeros((1,2,320,320),np.float32)
        bad[0,1,0,0] = np.nan
        with self.assertRaises(ValueError):
            restore_mask(bad,tx)

    def test_turn_crop_follows_native_path_in_correct_image_direction(self):
        for direction in ("left","right"):
            m = turn_model(direction)
            roi,(x,y,w,h) = turn_crop(pair(m).wide.image, m)
            self.assertEqual((160,256,3),roi.shape)
            self.assertEqual(x<192,direction=="left")
            self.assertEqual((120,640,400),(y,w,h))

    def test_all_eight_perspective_cases(self):
        cal = WidePose(profile()).base
        for direction in ("left","right"):
            m = turn_model(direction)
            for mode in ("both","left","right","virtual"):
                for offset in (-.23,.23):
                    with self.subTest(direction=direction,mode=mode,offset=offset):
                        guide,reason = extract_guide(synthetic_view(m,mode,offset),cal,m)
                        self.assertIsNone(reason)
                        self.assertEqual(guide.mode,mode)
                        self.assertGreater(guide.offset*offset,0.)
                        self.assertGreaterEqual(guide.bands,5)
                        self.assertTrue(np.all(np.diff(guide.x)>0))
                        self.assertTrue(np.isfinite(guide.pixels).all())

    def test_virtual_needs_visible_two_sided_road_and_native_support(self):
        m=turn_model()
        cal=WidePose(profile()).base
        for width in (1.65, 5.5, 7.5):
            with self.subTest(width=width):
                v=synthetic_view(m,"virtual",width=width)
                self.assertIsNone(extract_guide(v,cal,m)[0])
        for value in (0,1):
            v=synthetic_view(m,"virtual")
            v["drive_mask"].fill(value)
            self.assertIsNone(extract_guide(v,cal,m)[0])
        for boundary in (0, 1):
            v=synthetic_view(m,"virtual")
            v["drive_mask"][:,:320]=boundary
            self.assertIsNone(extract_guide(v,cal,m)[0])

    def test_out_of_view_cannot_create_virtual_edges(self):
        v=synthetic_view(turn_model(),"virtual")
        v["roi"]=(300,140,50,100)
        self.assertIsNone(extract_guide(v,WidePose(profile()).base,turn_model())[0])

    def test_road_fragment_or_crosswalk_cannot_be_a_line(self):
        cal=WidePose(profile()).base
        for disruption in ("crosswalk","occluded","two_exits"):
            v=synthetic_view(turn_model(),"both")
            if disruption=="crosswalk":
                v["lane_mask"][:]=1
            elif disruption=="occluded":
                v["drive_mask"][:]=0
            else:
                v["drive_mask"][:,280:335]=0
            self.assertIsNone(extract_guide(v,cal,turn_model())[0])

    def test_do_not_treat_unclear_mark_as_missing(self):
        v=synthetic_view(turn_model(),"virtual")
        v["lane_mask"][:,270:360]=1
        self.assertIsNone(extract_guide(v,WidePose(profile()).base,turn_model())[0])

    def test_only_matching_wide_engine_can_override_legacy(self):
        from pathlib import Path
        import json
        import tempfile
        from yolop.tensorrt_backend import digest, select_engine
        with tempfile.TemporaryDirectory() as tmp:
            original = Path(tmp, "yolop.engine")
            wide = Path(tmp, "yolop-wide.engine")
            original.write_bytes(b"legacy")
            meta = dict(model="hustvl/YOLOP", onnx_sha256="a"*64, precision="fp16", tensorrt="10")
            original.with_suffix(".json").write_text(json.dumps(meta))
            self.assertEqual(select_engine(original),original)
            wide.write_bytes(b"two outputs")
            candidate = dict(meta,variant="wide-seg-v1",engine_sha256=digest(wide))
            for key in candidate:
                wide.with_suffix(".json").write_text(json.dumps(dict(candidate, **{key:"wrong"})))
                self.assertEqual(select_engine(original),original)
            wide.with_suffix(".json").write_text(json.dumps(candidate))
            self.assertEqual(select_engine(original),wide)
            wide.write_bytes(b"corrupt")
            self.assertEqual(select_engine(original),original)

    def test_lut_is_bit_identical_to_normalized_dnn_input_on_reused_memory(self):
        from yolop.vision import MEAN, STD
        workspace = np.full((1,3,320,320), np.nan, dtype=np.float32)
        rng = np.random.default_rng(246)
        for h, w in ((160,256), (402,640), (111,100), (320,320), (141,264), (256,160)):
            image = rng.integers(0,256,size=(h,w+8,3),dtype=np.uint8)[:,4:-4]
            tensor, tx = prepare(image, (320,320), workspace)
            x, y = tx.left, tx.top
            rw, rh = tx.resized
            original = np.full((320,320,3), 114, dtype=np.uint8)
            original[y:y+rh,x:x+rw] = cv2.resize(image, (rw,rh))
            ref = cv2.dnn.blobFromImage(original, 1./255., (320,320), tuple(float(v)*255 for v in MEAN),
                                        swapRB=True, crop=False)
            ref /= STD[None,:,None,None]
            self.assertIs(tensor, workspace)
            np.testing.assert_array_equal(tensor, ref)
        with self.assertRaises(ValueError):
            prepare(image, (320,320), workspace[:,:,:,:-1])
