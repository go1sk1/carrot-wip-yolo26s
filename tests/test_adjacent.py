"""Regression tests for removal of the legacy adjacent-vehicle channel."""
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tests.helpers import candidate, pair, turn_model
from yolop.config import Config
from yolop.consumer import Consumer, validate_result
from yolop.openpilot_hooks import OpenpilotHooks
from yolop.protocol import encode, decode, pack_camera, pack_pair, unpack_pair


class LateralOnly(unittest.TestCase):
    def setUp(self):
        self.m = turn_model()
        self.p = pair(self.m)
        self.now = self.m.timestamp_ns + 44_000_000

    def test_authenticated_input_has_one_image_and_no_objects(self):
        data = decode(encode(pack_pair(self.p)))
        self.assertEqual({"wide"}, set(data["cameras"]))
        self.assertNotIn("radar", data["model"])
        self.assertNotIn("native_lead", data["model"])
        rebuilt = unpack_pair(data)
        self.assertEqual(self.p.model, rebuilt.model)
        self.assertIsNone(rebuilt.road.image)
        self.assertEqual(rebuilt.wide.image.shape, (400, 640, 3))
        self.assertEqual(rebuilt.road.capture_ns, self.p.road.capture_ns)

    def test_reject_ambiguous_images_and_old_packets(self):
        data = pack_pair(self.p)
        with self.assertRaises(ValueError):
            pack_camera(replace(self.p.wide, camera="road"))
        with self.assertRaises(ValueError):
            unpack_pair(data, {"wide": self.p.wide})
        with self.assertRaises(ValueError):
            unpack_pair(dict(data, cameras=dict(data["cameras"], road=data["cameras"]["wide"])))
        for name in ("radar", "radar_motion", "radar_fault", "radar_stamp_ns", "native_lead"):
            with self.assertRaises(ValueError):
                unpack_pair(dict(data, model=dict(data["model"], **{name: []})))

    def test_accel_unchanged_even_with_retired_control_fields(self):
        consumer = Consumer(Config(), application_path=None)
        for key, value in (("cutin", {}), ("accel_request", -2.), ("decel", -3.), ("version", 1)):
            packet = dict(candidate(self.m), **{key: value})
            with self.assertRaises(ValueError):
                validate_result(packet, self.m, Config(), self.now)
            for accel in (-2.4, 0., 1.3):
                out, path, receipt = consumer.apply(accel, self.m.path_y, self.m, self.now, packet)
                self.assertEqual(accel, out)
                np.testing.assert_array_equal(path, self.m.path_y)
                self.assertFalse(receipt["longitudinal_applied"] or receipt["lateral_applied"])

    def test_longitudinal_hook_only_selects_project(self):
        class NoAccess:
            def __getattribute__(self, name):
                raise AssertionError("unexpected planner access: " + name)
        with TemporaryDirectory() as tmp:
            hooks = OpenpilotHooks("longitudinal", tmp, session="test")
            for selected in (False, True):
                hooks.selected = lambda: selected
                self.assertEqual(selected, hooks.longitudinal(NoAccess(), NoAccess(), reset_state=True))
