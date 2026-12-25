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
LANE_CENTERS_M = np.arange(3., 41., 2.)
LANE_CENTERS_M.flags.writeable = False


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


def _lane_pixels(mask, calibration):
    """Project only this frame. No road model, tracking or approval is inferred here."""
    coords = cv2.findNonZero(mask)
    if coords is None or len(coords) < 30:
        return None
    stride = max(1, len(coords) // 6000)
    pixels = coords[::stride, 0]
    ground = calibration.ground(pixels, (mask.shape[1], mask.shape[0]))
    forward = ground[:, 0]
    # Each two-metre band excludes the even-metre points at both ends.
    valid = np.isfinite(ground).all(axis=1) & (forward > 2.) & (forward < 40.)
    points = ground[valid]
    band = (points[:, 0] * .5).astype(np.intp) - 1
    valid = abs(points[:, 0] - LANE_CENTERS_M[band]) < 1.
    return points[valid], band[valid]


def _band_quartiles(bands, offset, use, q, required):
    result = np.full(len(LANE_CENTERS_M), np.nan)
    group, values = bands[use], offset[use]
    counts = np.bincount(group, minlength=len(result))
    ok = counts >= required
    if not np.any(ok):
        return result
    # Sort by distance band, then by lateral position within the band.
    ordered = values[np.lexsort((values, group))]
    starts = np.cumsum(counts) - counts
    ranks = (counts[ok] - 1) * q
    lo = ranks.astype(np.intp)
    a = ordered[starts[ok] + lo]
    b = ordered[starts[ok] + lo + 1]
    result[ok] = a + (b - a) * (ranks - lo)
    return result


def _lane_from_pixels(points, mask, drive, model):
    if points is None or not model.path_usable:
        return None
    ground, band = points
    offset = ground[:, 1] - interp(ground[:, 0], model.path_x, model.path_y)
    left = _band_quartiles(band, offset, (offset > .8) & (offset < 3.), .25, 2)
    right = _band_quartiles(band, offset, (offset < -.8) & (offset > -3.), .75, 2)
    width = left - right
    valid = (width >= 2.4) & (width <= 4.8)
    x = LANE_CENTERS_M[valid]
    if len(x) < 5 or np.max(np.diff(x)) > 6.:
        return None
    base = interp(x, model.path_x, model.path_y)
    # Missing outer markings remain unknown on each side independently.
    l, r = left[band], right[band]
    ll = _band_quartiles(band, offset, (offset > l + 2.4) & (offset < l + 4.6), .25, 3)
    rr = _band_quartiles(band, offset, (offset < r - 2.4) & (offset > r - 4.6), .75, 3)
    region = drive[mask.shape[0] // 2:]
    road_support = cv2.countNonZero(region) / region.size
    confidence = min(1., len(x) / 12) * min(1., road_support / .20)
    return Lane(x, base + left[valid], base + right[valid], confidence, ll[valid] + base, rr[valid] + base)


def extract_lane(mask, drive, calibration: Calibration, model: Model):
    """Estimate measured lane boundaries around the current model corridor."""
    if not model.path_usable:
        return None
    return _lane_from_pixels(_lane_pixels(mask, calibration), mask, drive, model)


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
        self.require_prepared = False

    def prepared(self, pair):
        for frame in (pair.road, pair.wide):
            entry = self.cache.get(frame.camera)
            if (entry is None or entry[0] is not frame or entry[1] != self.cfg or
                    entry[2] is not self.calibrations[frame.camera]):
                return False
        return True

    def prefetch(self, images, before_launch=None, *, before_wide=None):
        # Only pixel-dependent work may run before modelV2. Keep at most one
        # result per camera, and require the very same Frame object at use.
        self.cache.clear()
        self.last_preparation = None
        start = perf_counter_ns()
        prepared = {name: prepare(images[name].image, self.backend.size) for name in ("road", "wide")}
        prepared_at = perf_counter_ns()
        if before_launch is not None and not before_launch():
            return
        launched = perf_counter_ns()
        if hasattr(self.backend, "infer_pair"):
            def decode(camera, outputs):
                return self._decode(images[camera], prepared[camera][1], outputs)
            checks = {} if before_wide is None else {"before_wide": before_wide}
            results = self.backend.infer_pair(prepared["road"][0], prepared["wide"][0], decode, **checks)
            if results is None:
                return
        else:
            first = self._pixels(images["road"], prepared["road"])
            if before_wide is not None and not before_wide():
                return
            results = first, self._pixels(images["wide"], prepared["wide"])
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
        return objects, drive, lane, contacts, _lane_pixels(lane, cal)

    def infer(self, frame, model):
        cache = self.cache.pop(frame.camera, None)
        if cache is not None and cache[0] is frame and cache[1] == self.cfg and cache[2] is self.calibrations[frame.camera]:
            objects, drive, lane, contacts, points = cache[3]
            self.cache_hits += 1
        elif self.require_prepared:
            # A model or calibration change cannot queue extra work outside the allotted slot.
            raise ValueError("drive_priority")
        else:
            objects, drive, lane, contacts, points = self._pixels(frame)
        corridor = _lane_from_pixels(points, lane, drive, model)
        return {"detections": objects, "lane": corridor, "drive_mask": drive, "lane_mask": lane,
                "alignment_contacts": contacts}
