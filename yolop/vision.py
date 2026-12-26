"""Official YOLOP RGB/ImageNet input; wide camera segmentation only."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import cv2
import numpy as np


MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


@dataclass(frozen=True)
class Letterbox:
    original: tuple[int, int]
    resized: tuple[int, int]
    left: int
    top: int
    scale: float


def normalization():
    # Use the platform's existing conversion to keep all 256 byte values
    # bit-identical to the DNN preprocessing pipeline.
    raw = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
    ref = cv2.dnn.blobFromImage(raw, 1./255., (256, 1), tuple(float(v)*255. for v in MEAN),
                                swapRB=True, crop=False)
    ref /= STD[None, :, None, None]
    return ref.reshape(3,256)


_NORM = normalization()


def prepare(bgr, size, tensor=None):
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("expected uint8 BGR image")
    w, h = size
    ih, iw = bgr.shape[:2]
    scale = min(w / iw, h / ih)
    rw, rh = round(iw * scale), round(ih * scale)
    left, top = (w-rw)//2, (h-rh)//2
    if tensor is None:
        tensor = np.empty((1,3,h,w), np.float32)
    elif tensor.shape != (1,3,h,w) or tensor.dtype != np.float32 or not tensor.flags.c_contiguous:
        raise ValueError("invalid preprocessing workspace")
    resized = cv2.resize(bgr, (rw, rh))
    for c, plane in enumerate(cv2.split(resized)[::-1]):
        channel = tensor[0, c]
        pad = _NORM[c, 114]
        if top or rh < h:
            channel[:top] = pad
            channel[top+rh:] = pad
        if left or rw < w:
            channel[:, :left] = pad
            channel[:, left+rw:] = pad
        cv2.LUT(plane, _NORM[c], dst=channel[top:top+rh, left:left+rw])
    return tensor, Letterbox((iw, ih), (rw, rh), left, top, scale)

def restore_mask(scores, tx):
    if scores.ndim != 4 or scores.shape[:2] != (1, 2) or not np.isfinite(scores).all():
        raise ValueError("invalid YOLOP segmentation output")
    mask = (scores[0, 1] > scores[0, 0]).astype(np.uint8)
    rw, rh = tx.resized
    crop = mask[tx.top:tx.top + rh, tx.left:tx.left + rw]
    if crop.shape != (rh, rw):
        raise ValueError("segmentation shape does not match input")
    return cv2.resize(crop, tx.original, interpolation=cv2.INTER_NEAREST)


def turn_crop(image, model):
    """One wide ROI. Follow the native look-ahead without losing the near field."""
    h, w = image.shape[:2]
    shift = 0.
    if model.path_usable:
        x = min(13., model.path_x[-1])
        if x >= 5.:
            shift = np.clip(.295 * np.interp(x, model.path_x, model.path_y) / x, -.11, .11)
    cx = round((.5 - shift) * w)
    width, height = w*2//5, h*2//5
    x, y = cx - width//2, (h-height)//2
    return image[y:y+height, x:x+width], (x, y, w, h)


class Perception:
    """A single wide frame. No boxes, contact points, or object tracking."""

    def __init__(self, backend, calibrations, cfg):
        self.backend, self.cfg = backend, cfg
        self.calibrations = {"wide": calibrations["wide"]}
        self.cache = None
        self.cache_hits = 0
        self.input_tensor = None
        self.last_preparation = None
        self.require_prepared = False

    def prepared(self, pair):
        entry = self.cache
        return (entry is not None and entry[0] is pair.wide and entry[1] == self.cfg and
                entry[2] is self.calibrations["wide"])

    def prefetch(self, images, before_launch):
        self.cache = None
        self.last_preparation = None
        if set(images) != {"wide"} or images["wide"].camera != "wide":
            raise ValueError("expected one wide frame")
        frame = images["wide"]
        current = before_launch()
        if not current:
            return
        start = perf_counter_ns()
        roi, region = turn_crop(frame.image, current)
        # Single inference owner. CPU preprocessing never starts GPU work.
        tensor, tx = prepare(roi, self.backend.size, self.input_tensor)
        self.input_tensor = tensor
        prepared_at = perf_counter_ns()
        if before_launch() is not current:
            return
        launched = perf_counter_ns()
        masks = self._pixels(tensor, tx, region)
        self.cache = (frame, self.cfg, self.calibrations["wide"], masks)
        elapsed = prepared_at - start + perf_counter_ns() - launched
        self.last_preparation = (frame, elapsed / 1e6)

    def _pixels(self, tensor, tx, region):
        outputs = getattr(self.backend, "infer_borrowed", self.backend)(tensor)
        keys = {"drive_area_seg", "lane_line_seg"}
        if set(outputs) not in (keys, keys | {"det_out"}):
            raise ValueError("YOLOP segmentation names mismatch")
        # The two restored masks own their memory before the next GPU job.
        x, y, w, h = region
        def restore(name):
            part = restore_mask(outputs[name], tx)
            result = np.zeros((h, w), np.uint8)
            result[y:y+part.shape[0], x:x+part.shape[1]] = part
            return result
        return {"drive_mask": restore("drive_area_seg"), "lane_mask": restore("lane_line_seg"),
                "roi": (x, y, *tx.original)}

    def infer(self, frame, model):
        if frame.camera != "wide":
            raise ValueError("wide camera only")
        entry, self.cache = self.cache, None
        if entry is not None and entry[0] is frame and entry[1] == self.cfg and entry[2] is self.calibrations["wide"]:
            self.cache_hits += 1
            return entry[3]
        if self.require_prepared:
            raise ValueError("drive_priority")
        roi, region = turn_crop(frame.image, model)
        return self._pixels(*prepare(roi, self.backend.size), region)
