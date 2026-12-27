"""Optional, vehicle-specific K5 wide-view correction. Never writes a camera buffer."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

FILENAME = "wide-reflection.rgba"
PROFILE_SHA256 = "d4ef97e638b1a90c0f9f86a98fbad0dfa6f4a6db18a3e6230c8bba14afa451ef"
SENSOR = (1208, 1928)
PREVIEW = (400, 640)
REGION = (slice(448, 808), slice(96, 1792))
SHAPE = (360, 1696, 4)


def load_profile(path):
    """Local data only. Devices without this exact calibration retain the default display."""
    if path is None:
        return None
    try:
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size != 360 * 1696 * 4:
            return None
        with path.open("rb") as f:
            raw = f.read(360 * 1696 * 4 + 1)
        if hashlib.sha256(raw).hexdigest() == PROFILE_SHA256:
            return np.frombuffer(raw, np.uint8).reshape(SHAPE)
    except OSError:
        pass
    return None


def _ramp(v, a, b):
    t = min(1., max(0., (v - a) / (b - a)))
    return t * t * (3. - 2. * t)


class Signature:
    """Measure vent contrast only where the calibrated pattern matches this frame."""
    def __init__(self, red, preview=False):
        if preview:
            self.roi = (slice(238, 251), slice(246, 409))
            self.light = (slice(272, 283), slice(322, 333))
            self.dash = (slice(288, 331, 2), slice(252, 398, 2))
            self.step = 2
        else:
            self.roi = (slice(718, 759, 3), slice(740, 1234, 2))
            self.light = (slice(820, 856, 3), slice(969, 1004, 3))
            self.dash = (slice(870, 1000, 6), slice(760, 1198, 6))
            self.step = 3
        self.ref = self._edges(red[self.roi]) / np.float32(.93)
        self.norm = max(1., float((self.ref * self.ref).sum()))

    def _edges(self, a):
        n = self.step
        v = a.astype(np.float32)
        return v[:, n:-n] - .5 * (v[:, :-2*n] + v[:, 2*n:])

    def estimate(self, y, limited):
        scale, offset = (255 / 219, 16) if limited else (1., 0)
        bright = (float(y[self.light].mean()) - offset) * scale
        if bright <= 42.:
            return None
        edges = self._edges(y[self.roi])
        dot = float((edges * self.ref).sum())
        similarity = dot / (self.norm * max(1., float((edges * edges).sum()))) ** .5
        confidence = _ramp(similarity, .18, .55) * _ramp(dot * scale / self.norm, .06, .3)
        if confidence <= .01:
            return None
        tone = (float(y[self.dash].mean()) - offset) * scale
        gain = min(1.14, dot * scale * .98 / self.norm) * _ramp(bright, 42., 111.) * confidence
        haze = _ramp(tone, 53., 94.) * _ramp(bright, 45., 120.) * confidence
        if max(gain, haze) < .015:
            return None
        return gain, haze, _ramp(bright, 139., 172.)


def sensor_signature(profile):
    red = np.zeros(SENSOR, np.uint8)
    red[REGION] = profile[:, :, 0]
    return Signature(red)


def frame_levels(frame, signature):
    """Sample padded NV12 Y in place. Discard the view before returning to the renderer."""
    h, w = int(frame.height), int(frame.width)
    stride = int(frame.stride)
    if (h, w) != SENSOR or stride < w or frame.uv_offset < h * stride:
        return None
    data = np.frombuffer(frame.data, np.uint8)
    if data.size < h * stride:
        return None
    y = data[:h * stride].reshape(h, stride)
    return signature.estimate(y[:, :w], limited=True)
