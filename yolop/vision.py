"""Official YOLOP RGB/ImageNet input; three named outputs, Python postprocessing."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter_ns

import cv2
import numpy as np

from .data import Detection, Lane, Model
from .geometry import Calibration, interp

MEAN = np.array([.485, .456, .406], np.float32)
STD = np.array([.229, .224, .225], np.float32)


@dataclass(frozen=True)
class Letterbox:
    original: tuple[int, int]
    resized: tuple[int, int]
    left: int
    top: int
    scale: float


def prepare(bgr, size):
    if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("expected uint8 BGR image")
    w, h = size
    ih, iw = bgr.shape[:2]
    scale = min(w / iw, h / ih)
    rw, rh = round(iw * scale), round(ih * scale)
    left, top = (w - rw) // 2, (h - rh) // 2
    image = np.full((h, w, 3), 114, np.uint8)
    image[top:top + rh, left:left + rw] = cv2.resize(bgr, (rw, rh))
    tensor = cv2.dnn.blobFromImage(image, 1. / 255., (w, h), tuple(float(v) * 255. for v in MEAN),
                                  swapRB=True, crop=False)
    tensor /= STD[None, :, None, None]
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


def nms(boxes, scores, threshold=.45, limit=64):
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size and len(keep) < limit:
        i = int(order[0])
        keep.append(i)
        rest = order[1:]
        lo = np.maximum(boxes[i, :2], boxes[rest, :2])
        hi = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        wh = np.maximum(0., hi - lo)
        intersection = wh[:, 0] * wh[:, 1]
        area = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        iou = intersection / np.maximum(area[i] + area[rest] - intersection, 1e-6)
        order = rest[iou <= threshold]
    return keep


@dataclass(frozen=True)
class ContactBox:
    box: tuple[float, float, float, float]
    confidence: float


def decode_detections(prediction, tx, calibration, confidence=.45, contacts=None):
    p = np.asarray(prediction)
    # Official export contains one traffic-object class, raw decoded xywh + obj + class.
    if p.ndim != 3 or p.shape[0] != 1 or p.shape[2] != 6 or not np.isfinite(p).all():
        raise ValueError("expected official YOLOP det_out [1,N,6]")
    p = p[0]
    scores = p[:, 4] * p[:, 5]
    select = (scores >= confidence) & (p[:, 2] > 2) & (p[:, 3] > 2)
    p, scores = p[select], scores[select]
    if not len(p):
        return []
    boxes = np.column_stack((p[:, :2] - p[:, 2:4] / 2, p[:, :2] + p[:, 2:4] / 2))
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - tx.left) / tx.scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - tx.top) / tx.scale
    w, h = tx.original
    # Truncated tyre-contact pixels are unreliable ground range estimates.
    valid = (boxes[:, 0] > 1) & (boxes[:, 2] < w - 1) & (boxes[:, 3] < h - 2) & (boxes[:, 1] >= 0)
    boxes, scores = boxes[valid], scores[valid]
    keep = nms(boxes, scores)
    boxes, scores = boxes[keep], scores[keep]
    if contacts is not None:
        contacts.extend(ContactBox(tuple(map(float, box)), float(score)) for box, score in zip(boxes, scores))
    points = calibration.contacts(np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3])), tx.original)
    return [Detection(tuple(map(float, box)), float(score), calibration.camera, float(x), float(y))
            for box, score, (x, y) in zip(boxes, scores, points) if np.isfinite([x, y]).all()]


def extract_lane(mask, drive, calibration: Calibration, model: Model):
    """Estimate both measured lane boundaries around the current model corridor."""
    coords = cv2.findNonZero(mask)
    if coords is None or len(coords) < 30 or not model.path_usable:
        return None
    stride = max(1, len(coords) // 6000)
    pixels = coords[::stride, 0]
    ground = calibration.ground(pixels, (mask.shape[1], mask.shape[0]))
    center = interp(ground[:, 0], model.path_x, model.path_y)
    offset = ground[:, 1] - center
    rows = []
    for x in np.arange(3., 41., 2.):
        band = (abs(ground[:, 0] - x) < 1.) & np.isfinite(offset)
        left = offset[band & (offset > .8) & (offset < 3.)]
        right = offset[band & (offset < -.8) & (offset > -3.)]
        if len(left) < 2 or len(right) < 2:
            continue
        # Favor the nearest visible marking; other intersection branches are excluded.
        l, r = _quartile(left, .25), _quartile(right, .75)
        if not 2.4 <= l - r <= 4.8:
            continue
        base = float(interp(x, model.path_x, model.path_y))
        # Measure the next marking on each side independently. A missing
        # marking never creates an adjacent lane by copying the ego width.
        outer_left = offset[band & (offset > l + 2.4) & (offset < l + 4.6)]
        outer_right = offset[band & (offset < r - 2.4) & (offset > r - 4.6)]
        ll = _quartile(outer_left,.25) + base if len(outer_left) >= 3 else np.nan
        rr = _quartile(outer_right,.75) + base if len(outer_right) >= 3 else np.nan
        rows.append((x, base + l, base + r, ll, rr))
    if len(rows) < 5:
        return None
    a = np.asarray(rows)
    if np.max(np.diff(a[:, 0])) > 6:
        return None
    # A segmentation line without a supporting road region cannot define a corridor.
    region = drive[mask.shape[0] // 2:]
    road_support = cv2.countNonZero(region) / region.size
    confidence = min(1., len(rows) / 12) * min(1., road_support / .20)
    return Lane(a[:, 0], a[:, 1], a[:, 2], confidence, a[:, 3], a[:, 4])


def _quartile(values, q):
    index = (len(values) - 1) * q
    lo, hi = int(index), min(int(index) + 1, len(values) - 1)
    values.partition((lo, hi))
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def fuse_lanes(road, wide):
    if road is None:
        return wide
    if wide is None:
        return road
    x = np.union1d(road.x, wide.x)
    a = np.column_stack((interp(x, road.x, road.left), interp(x, road.x, road.right)))
    b = np.column_stack((interp(x, wide.x, wide.left), interp(x, wide.x, wide.right)))
    common = np.isfinite(a).all(1) & np.isfinite(b).all(1)
    if common.any() and np.max(np.abs(a[common] - b[common])) > .65:
        return None
    both = (a + b) / 2
    use = np.where(np.isfinite(both), both, np.where(np.isfinite(a), a, b))
    valid = np.isfinite(use).all(1)
    if valid.sum() < 5:
        return None
    def outer(name):
        def project(lane):
            values = getattr(lane, name)
            return interp(x, lane.x, values) if values is not None else np.full_like(x, np.nan)
        r, w = project(road), project(wide)
        both = np.isfinite(r) & np.isfinite(w)
        merged = np.where(both, (r+w)/2, np.where(np.isfinite(r), r, w))
        conflict = np.isinf(r) | np.isinf(w)
        conflict[both] |= abs(r[both]-w[both]) > .55
        merged[conflict] = np.inf  # explicit conflict, veto this side
        return merged[valid]
    return Lane(x[valid], use[valid, 0], use[valid, 1], min(road.confidence, wide.confidence),
                outer("left_outer"), outer("right_outer"))


def fuse_detections(road, wide):
    result = []
    for d in sorted([*road, *wide], key=lambda d: d.confidence, reverse=True):
        if not any(abs(d.x - r.x) < max(1.5, d.x * .10) and abs(d.y - r.y) < 1. for r in result):
            result.append(d)
    return result[:64]


class Perception:
    def __init__(self, backend, calibrations, cfg):
        self.backend, self.calibrations, self.cfg = backend, calibrations, cfg
        self.cache = {}
        self.cache_hits = 0
        self.last_preparation = None

    def prefetch(self, images, before_launch=None):
        # Only pixel-dependent work may run before modelV2. Keep at most one
        # result per camera, and require the very same Frame object at use.
        start = perf_counter_ns()
        prepared = {name: prepare(images[name].image, self.backend.size) for name in ("road", "wide")}
        prepared_at = perf_counter_ns()
        if before_launch is not None and not before_launch():
            return
        launched = perf_counter_ns()
        if hasattr(self.backend, "infer_pair"):
            def decode(camera, outputs):
                return self._decode(images[camera], prepared[camera][1], outputs)
            results = self.backend.infer_pair(prepared["road"][0], prepared["wide"][0], decode)
        else:
            results = tuple(self._pixels(images[k], prepared[k]) for k in ("road", "wide"))
        for camera, result in zip(("road", "wide"), results, strict=True):
            self.cache[camera] = (images[camera], self.cfg, self.calibrations[camera], result)
        # Queueing for a shared GPU is wall time, not inference work.
        elapsed = prepared_at - start + perf_counter_ns() - launched
        self.last_preparation = (images["road"], images["wide"], elapsed / 1e6)

    def _pixels(self, frame, prepared=None):
        tensor, tx = prepared if prepared is not None else prepare(frame.image, self.backend.size)
        # Masks, boxes and contact coordinates all own their data before
        # the next camera overwrites the TensorRT staging buffers.
        outputs = getattr(self.backend, "infer_borrowed", self.backend)(tensor)
        return self._decode(frame, tx, outputs)

    def _decode(self, frame, tx, outputs):
        if set(outputs) != {"det_out", "drive_area_seg", "lane_line_seg"}:
            raise ValueError("YOLOP output names mismatch")
        drive = restore_mask(outputs["drive_area_seg"], tx)
        lane = restore_mask(outputs["lane_line_seg"], tx)
        cal = self.calibrations[frame.camera]
        contacts = []
        objects = decode_detections(outputs["det_out"], tx, cal, self.cfg.min_confidence, contacts)
        return objects, drive, lane, contacts

    def infer(self, frame, model):
        cache = self.cache.pop(frame.camera, None)
        if cache is not None and cache[0] is frame and cache[1] == self.cfg and cache[2] is self.calibrations[frame.camera]:
            objects, drive, lane, contacts = cache[3]
            self.cache_hits += 1
        else:
            objects, drive, lane, contacts = self._pixels(frame)
        corridor = extract_lane(lane, drive, self.calibrations[frame.camera], model) if model.path_usable else None
        return {"detections": objects, "lane": corridor, "drive_mask": drive, "lane_mask": lane,
                "alignment_contacts": contacts}

