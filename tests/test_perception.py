import unittest

import cv2
import numpy as np

from yolop.data import Detection
from yolop.geometry import Calibration, load_calibrations
from yolop.vision import decode_detections, extract_lane, fuse_detections, fuse_lanes, prepare, restore_mask
from tests.helpers import lane, model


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

    def test_detection_decode_nms_and_bad_output(self):
        _, tx = prepare(np.zeros((400,640,3),np.uint8),(640,416))
        p = np.array([[[320,260,60,80,.9,.9],[321,260,60,80,.8,.9]]], np.float32)
        d = decode_detections(p, tx, calibration())
        self.assertEqual(len(d), 1)
        self.assertGreater(d[0].x, 0)
        with self.assertRaises(ValueError):
            decode_detections(np.ones((1,6,2)), tx, calibration())

    def test_measured_lane_extraction(self):
        mask = np.zeros((400,640),np.uint8)
        for side in (-1.8,1.8):
            x = np.linspace(3,42,300)
            points = np.column_stack((320-400*side/x,200+400*1.3/x)).round().astype(np.int32)
            cv2.polylines(mask,[points],False,1,3)
        result = extract_lane(mask,np.ones_like(mask),calibration(),model())
        self.assertIsNotNone(result)
        self.assertGreater(result.confidence,.55)
        self.assertLess(abs(float(np.median(result.left))-1.8),.25)

    def test_grouped_bands_exclude_edges_and_never_copy_the_other_side(self):
        mask = np.ones((40,40),np.uint8)
        cal = calibration()
        data = []
        for x in range(3,41,2):
            for lateral in (1.6,2.,-2.,-1.6,5.,5.2,5.4,-5.,-5.2):
                data.append((x,lateral))
            # Larger numbers of misleading measurements at exact boundaries.
            data.extend([(x+1,1.05),(x-1,-1.05),(x,.8),(x,3.),(x,-.8),(x,-3.)]*8)
        data.extend([(np.nan,np.nan),(40.,1.6),(2.,-1.6)])
        values = np.asarray(data)
        np.random.default_rng(99).shuffle(values)
        cal.ground = lambda *args: values
        actual = extract_lane(mask,mask,cal,model())
        np.testing.assert_array_equal(actual.x,np.arange(3.,41.,2.))
        np.testing.assert_allclose(actual.left,1.7)
        np.testing.assert_allclose(actual.right,-1.7)
        np.testing.assert_allclose(actual.left_outer,5.1)
        self.assertTrue(np.isnan(actual.right_outer).all())
        self.assertIsNone(extract_lane(mask,mask,cal,model(path_y=(2.,)*21)))

    def test_conflicting_cameras_veto_lane(self):
        a, b = lane(), lane()
        b.left += 1
        self.assertIsNone(fuse_lanes(a,b))

    def test_cross_camera_duplicate_is_one_car(self):
        a=Detection((0,0,10,10),.9,'road',20,3)
        b=Detection((0,0,10,10),.8,'wide',20.5,3.1)
        self.assertEqual(len(fuse_detections([a],[b])),1)
