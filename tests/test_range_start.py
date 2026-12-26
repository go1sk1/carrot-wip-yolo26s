"""A projected textured plane exercises real feature tracking, not a mocked clock."""
from dataclasses import replace
import unittest

import cv2
import numpy as np

from tests.helpers import model, profile, pair
from yolop.wide_pose import WidePose, live_projection


class OpticalRegistration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(35)
        pixels = rng.integers(0, 256, (400, 640), dtype=np.uint8)
        texture = cv2.GaussianBlur(pixels, (3, 3), .75)
        camera = live_projection(WidePose(profile()).base, model())
        g = np.array([[5., 1.5], [5., -1.5], [13., -3.], [13., 3.]])
        uv = camera.pixels(g, (640, 400)).astype(np.float32)
        cls.images = []
        for i in range(12):
            src = camera.pixels(g+[.30*i, 0], (640, 400)).astype(np.float32)
            H = cv2.getPerspectiveTransform(src, uv)
            gray = cv2.warpPerspective(texture, H, (640, 400))
            cls.images.append(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
        cls.road = np.zeros((400, 640), np.uint8)
        cls.road[200:234, 200:440] = 1

    def feed(self, w, i, image=None, road=None, **changes):
        m = model(model_frame_id=10+i, road_frame_id=10+i, wide_frame_id=11+i,
                  timestamp_ns=1_000_000_000+i*50_000_000)
        m = replace(m, **changes)
        frame = pair(m, self.images[i] if image is None else image).wide
        w.update(frame, m, self.road if road is None else road)

    def verified(self):
        w = WidePose(profile())
        for i in range(5):
            self.feed(w, i)
            self.assertEqual(w.ready, i == 4)
        return w

    def test_two_measured_motion_baselines(self):
        w = self.verified()
        self.assertEqual(2, w.count)
        self.assertGreaterEqual(w.matches, 10)
        self.assertLess(w.residual, 1.)
        self.assertGreater(w.projector.max_radius, .2)
        self.assertLess(w.projector.max_radius, .85)

    def test_frozen_pixels_and_narrow_patch_are_not_motion(self):
        for case in ("frozen", "patch", "dark", "bonnet"):
            with self.subTest(case=case):
                w = WidePose(profile())
                road = self.road.copy()
                if case == "patch":
                    road[:, 248:] = 0
                elif case == "bonnet":
                    road[:235] = 0
                    road[235:282] = 1
                for i in range(8):
                    image = self.images[0] if case == "frozen" else self.images[i]
                    self.feed(w, i, image*0 if case == "dark" else image, road)
                    self.assertFalse(w.ready)

    def test_geometry_change_or_large_gap_clears_registration(self):
        for i, changed in ((5, dict(session="other")), (5, dict(model_id="new")),
                           (5, dict(wide_frame_id=17)), (5, dict(camera_motion=())), (7, {})):
            w = self.verified()
            self.feed(w, i, **changed)
            self.assertFalse(w.ready)
            self.assertIsNone(w.projector)

    def test_one_skipped_auxiliary_slot_does_not_extend_validity(self):
        w = self.verified()
        measured = w.checked_ns
        self.feed(w, 6)
        self.assertTrue(w.ready)
        self.assertEqual(measured, w.checked_ns)
        self.assertEqual(w.travel, 0.)
        for i in range(7, 22):
            self.feed(w, i, self.images[0]*0, self.road*0)
        self.assertFalse(w.ready)
        self.assertEqual(w.count, 0)

    def test_partial_check_never_survives_a_skipped_slot(self):
        w = WidePose(profile())
        for i in (0, 1, 2):
            self.feed(w, i)
        self.assertEqual(1, w.count)
        self.feed(w, 4)
        self.assertEqual(0, w.count)

    def test_unapproved_profile_cannot_be_promoted_by_motion(self):
        w = WidePose(dict(profile(), control_approved=False))
        for i in range(8):
            self.feed(w, i)
        self.assertFalse(w.ready)
        self.assertEqual("profile_unapproved", w.reason)
