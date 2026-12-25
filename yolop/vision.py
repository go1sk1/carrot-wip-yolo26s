"""Official YOLOP RGB/ImageNet input; three named outputs, Python postprocessing."""
from __future__ import annotations

from dataclasses import dataclass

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
    rgb = image[:, :, ::-1].astype(np.float32) / 255.
    tensor = np.ascontiguousarray(((rgb - MEAN) / STD).transpose(2, 0, 1)[None])
    return tensor, Letterbox((iw, ih), (rw, rh), left, top, scale)


def restore_mask(scores, tx):
    if scores.ndim != 4 or scores.shape[:2] != (1, 2) or not np.isfinite(scores).all():
        raise ValueError("invalid YOLOP segmentation output")
    mask = scores[0].argmax(0).astype(np.uint8)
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


def decode_detections(prediction, tx, calibration, confidence=.45):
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
    points = calibration.ground(np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3])), tx.original)
    return [Detection(tuple(map(float, box)), float(score), calibration.camera, float(x), float(y))
            for box, score, (x, y) in zip(boxes, scores, points) if np.isfinite([x, y]).all()]


def extract_lane(mask, drive, calibration: Calibration, model: Model):
    """Estimate both measured lane boundaries around the current model corridor."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return None
    stride = max(1, len(xs) // 6000)
    pixels = np.column_stack((xs[::stride], ys[::stride]))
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
        l, r = np.percentile(left, 25), np.percentile(right, 75)
        if not 2.4 <= l - r <= 4.8:
            continue
        base = float(interp(x, model.path_x, model.path_y))
        rows.append((x, base + l, base + r))
    if len(rows) < 5:
        return None
    a = np.asarray(rows)
    if np.max(np.diff(a[:, 0])) > 6:
        return None
    # A segmentation line without a supporting road region cannot define a corridor.
    road_support = float(np.mean(drive[mask.shape[0] // 2:]))
    confidence = min(1., len(rows) / 12) * min(1., road_support / .20)
    return Lane(a[:, 0], a[:, 1], a[:, 2], confidence)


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
    return Lane(x[valid], use[valid, 0], use[valid, 1], min(road.confidence, wide.confidence)) if valid.sum() >= 5 else None


def fuse_detections(road, wide):
    result = []
    for d in sorted([*road, *wide], key=lambda d: d.confidence, reverse=True):
        if not any(abs(d.x - r.x) < max(1.5, d.x * .10) and abs(d.y - r.y) < 1. for r in result):
            result.append(d)
    return result[:64]


class Perception:
    def __init__(self, backend, calibrations, cfg):
        self.backend, self.calibrations, self.cfg = backend, calibrations, cfg

    def infer(self, frame, model):
        tensor, tx = prepare(frame.image, self.backend.size)
        outputs = self.backend(tensor)
        if set(outputs) != {"det_out", "drive_area_seg", "lane_line_seg"}:
            raise ValueError("YOLOP output names mismatch")
        drive = restore_mask(outputs["drive_area_seg"], tx)
        lane = restore_mask(outputs["lane_line_seg"], tx)
        cal = self.calibrations[frame.camera]
        objects = decode_detections(outputs["det_out"], tx, cal, self.cfg.min_confidence)
        corridor = extract_lane(lane, drive, cal, model)
        return {"detections": objects, "lane": corridor, "drive_mask": drive, "lane_mask": lane}

