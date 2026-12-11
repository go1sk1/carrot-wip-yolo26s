"""Real CPU conversion checks; never opens a camera or a GPU."""
import unittest
from collections import deque

import av
import cv2
import numpy as np
from av.video.reformatter import VideoReformatter

from .viewer_video import CameraPreview, _converters, encode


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
