"""Real CPU conversion checks; never opens a camera or a GPU."""
import base64
import io
import unittest
from collections import deque

import av
import cv2
import numpy as np
from av.video.reformatter import VideoReformatter
from PIL import Image

from .viewer_video import CameraPreview, _converters, encode, encode_masks


class MaskEncoderTests(unittest.TestCase):
    def check_masks(self, masks):
        original = masks.copy()
        layers = encode_masks(masks)
        h, w = masks.shape[1:]
        width = min(w, 640)
        height = max(2, round(h * width / w))
        self.assertEqual(set(layers), {'width', 'height', 'road', 'lane'})
        self.assertEqual((layers['width'], layers['height']), (width, height))
        for i, name, bgr, opacity in ((0, 'road', (30, 180, 20), 85), (1, 'lane', (0, 220, 255), 220)):
            data = base64.b64decode(layers[name], validate=True)
            self.assertEqual(data[24:26], bytes((1, 3)))  # 1-bit indexed PNG
            self.assertLessEqual(len(data), 512 * 1024)
            # Reconstruct the old BGRA pixels, including RGB under transparent pixels.
            expected = np.empty((height, width, 4), dtype=np.uint8)
            expected[:, :, :3] = bgr
            expected[:, :, 3] = cv2.resize(masks[i].astype(np.uint8), (width, height),
                                            interpolation=cv2.INTER_NEAREST) * opacity
            decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            np.testing.assert_array_equal(decoded, expected)
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                np.testing.assert_array_equal(np.asarray(image.convert('RGBA')), expected[:, :, [2, 1, 0, 3]])
        np.testing.assert_array_equal(masks, original)

    def test_mask_pixels_after_scaling_and_row_padding(self):
        rng = np.random.default_rng(807)
        for h, w in ((1, 1), (5, 7), (6, 8), (7, 9), (101, 639), (360, 640), (604, 964)):
            with self.subTest(width=w, height=h):
                self.check_masks(rng.integers(0, 2, size=(2, h, w), dtype=np.uint8).astype(bool))

    def test_uniform_layers_and_strided_views(self):
        masks = np.zeros((2, 11, 38), dtype=bool)
        masks[1] = True
        self.check_masks(masks[:, :, ::2])
        self.check_masks(masks[::-1])

    def test_absent_and_invalid_masks(self):
        self.assertIsNone(encode_masks(None))
        for masks in (np.zeros((3, 6, 7), bool), np.zeros((2, 6, 7), np.uint8),
                      np.zeros((6, 7), bool), np.zeros((2, 0, 7), bool)):
            with self.assertRaises(ValueError):
                encode_masks(masks)


class EncoderTests(unittest.TestCase):
    def test_private_reused_converter_is_pixel_identical_to_original(self):
        converter = None
        for width, height in [(1280, 720), (1280, 720), (960, 540), (1280, 720), (640, 480)]:
            pixels = np.random.default_rng(width).integers(0, 256, (height, width, 3), dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format='bgr24').reformat(format='yuv420p')
            w, h, actual = encode(frame)
            expected_pixels = VideoReformatter().reformat(frame, width=w, height=h, format='bgr24').to_ndarray()
            ok, expected = cv2.imencode('.jpg', expected_pixels, [cv2.IMWRITE_JPEG_QUALITY, 72])
            self.assertTrue(ok)
            self.assertEqual(actual, expected.tobytes())
            if converter is not None:
                self.assertIs(_converters.video, converter)
            converter = _converters.video
            self.assertEqual(w, min(960, width))

    def test_measured_rate_counts_real_frames_and_expires_old_samples(self):
        samples = deque(maxlen=120)
        self.assertEqual(CameraPreview.rate(samples, 1), 0)
        self.assertEqual(CameraPreview.rate(samples, 1.05), 20)
        self.assertEqual(CameraPreview.rate(samples, 1.10), 20)
        self.assertEqual(CameraPreview.rate(samples, 4), 0)


if __name__ == '__main__':
    unittest.main()
