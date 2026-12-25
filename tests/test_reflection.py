"""Synthetic, non-vehicle regression checks for the two display-only paths."""
from __future__ import annotations

import hashlib
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

from yolop import reflection as fx
from yolop.config import Config
from yolop.data import Frame
from yolop.reflection_shader import WideShader
from yolop.viewer import ViewerState


class ReflectionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / fx.FILENAME
        profile = np.zeros(fx.SHAPE, np.uint8)
        pattern = np.arange(1696) % 20 < 6
        profile[258:319, :, 0] = pattern * 43
        profile[258:319, :, 3] = pattern * 112
        self.path.write_bytes(profile.tobytes())
        pin = patch.object(fx, "PROFILE_SHA256", hashlib.sha256(profile).hexdigest())
        pin.start()
        self.addCleanup(pin.stop)
        self.sensor = np.full((1208, 2048), 173, np.uint8)
        self.sensor[fx.REGION] += profile[:, :, 0]
        self.sensor[:, 1928:] = 0
        self.buf = SimpleNamespace(height=1208, width=1928, stride=2048, uv_offset=self.sensor.size,
                                   data=memoryview(self.sensor))
        self.image = cv2.cvtColor(cv2.resize(self.sensor[:, :1928], (640, 400)), cv2.COLOR_GRAY2BGR)

    def test_optional_private_profile_and_integrity(self):
        self.assertTrue(fx.WidePreview(self.path).ready)
        self.assertIsNone(fx.load_profile(None))
        self.assertIsNone(fx.load_profile(self.path.parent / "missing"))
        for bad in (b"", b"wrong", bytes(1696 * 360 * 4)):
            self.path.write_bytes(bad)
            self.assertFalse(fx.WidePreview(self.path).ready)
            self.assertIsNone(fx.WidePreview(self.path).render(self.image))

    def test_padded_luma_is_only_sampled_from_matching_sensor(self):
        sig = fx.sensor_signature(fx.load_profile(self.path))
        saved = self.sensor.copy()
        self.assertGreater(fx.frame_levels(self.buf, sig)[0], .9)
        np.testing.assert_array_equal(self.sensor, saved)
        for change in (dict(data=b"short"), dict(width=1920), dict(height=1080), dict(stride=1000),
                       dict(uv_offset=10), dict(data=saved // 5), dict(data=np.roll(saved, 9, axis=1))):
            self.assertIsNone(fx.frame_levels(SimpleNamespace(**{**vars(self.buf), **change}), sig))

    def test_preview_never_writes_to_source_or_applies_to_unmatched_frames(self):
        view = fx.WidePreview(self.path)
        self.image.flags.writeable = False
        corrected = view.render(self.image)
        self.assertLess(corrected[241:249].mean(), self.image[241:249].mean() - 5)
        np.testing.assert_array_equal(corrected[:175], self.image[:175])
        np.testing.assert_array_equal(corrected[268:], self.image[268:])
        for other in (self.image[:350], self.image // 6, self.image.astype(float),
                      np.full_like(self.image, 180), np.roll(self.image, 3, axis=1)):
            self.assertIsNone(view.render(other))

    def test_viewer_preserves_road_overlays_and_source(self):
        capture = time.monotonic_ns()
        state = ViewerState(Config(), self.path)
        state.update(connected=True, heartbeat=time.monotonic(), last_frame_at=time.monotonic())
        lane = np.zeros((400, 640), np.uint8)
        lane[240:250, 290:320] = 255
        item = {"drive_mask": np.zeros_like(lane), "lane_mask": lane}
        image = self.image.copy()
        for name in ("road", "wide"):
            state.pending_images[name] = (Frame(name, 1, capture, "test", image), item)
        road = state.image("road")
        self.assertFalse(state.snapshot()["wide_reflection_active"])
        normal = self.image.copy()
        normal[lane > 0] = [0, 230, 255]
        self.assertEqual(road, cv2.imencode(".jpg", normal, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes())
        wide = state.image("wide")
        self.assertNotEqual(road, wide)
        self.assertTrue(state.snapshot()["wide_reflection_active"])
        self.assertIs(state.image("wide"), wide)
        decoded = cv2.imdecode(np.frombuffer(wide, np.uint8), cv2.IMREAD_COLOR)
        self.assertGreater(int(decoded[245, 301, 2]), 240)
        np.testing.assert_array_equal(image, self.image)
        state.update(connected=False)
        self.assertFalse(state.snapshot()["wide_reflection_active"])

    def test_gpu_fallback_and_cleanup(self):
        gl = MagicMock()
        gl.rl_get_shader_id_default.return_value = 1
        gl.load_shader_from_memory.return_value.id = 1
        self.assertFalse(WideShader(gl, "", self.path).begin(self.buf))
        gl.unload_shader.assert_not_called()
        gl.load_shader_from_memory.return_value.id = 2
        gl.get_shader_location.return_value = 3
        gl.load_texture_from_image.return_value.id = 4
        shader = WideShader(gl, "", self.path)
        self.assertTrue(shader.begin(self.buf))
        gl.end_shader_mode()
        self.sensor[:] = 32
        self.assertFalse(shader.begin(self.buf))
        gl.begin_shader_mode.assert_called_once()
        shader.close()
        shader.close()
        gl.unload_shader.assert_called_once()
        gl.unload_texture.assert_called_once()
