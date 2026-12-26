"""Metric guide extraction in the local normal frame of the native turn path."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


# Positive lateral distances are left of the native path.
OFFSETS = np.arange(-72, 73, dtype=float) * .05
STATIONS = np.arange(4., 25.)
ZERO = len(OFFSETS) // 2
OFFSETS.flags.writeable = STATIONS.flags.writeable = False


@dataclass(frozen=True)
class Guide:
    mode: str
    x: np.ndarray
    center: np.ndarray
    clearance: np.ndarray
    confidence: float
    bands: int
    width: float
    offset: float
    pixels: np.ndarray

    def evidence(self):
        return dict(mode=self.mode, bands=self.bands, width=float(self.width),
                    confidence=float(self.confidence), offset=float(self.offset),
                    start=float(self.x[0]), end=float(self.x[-1]))


def _sections(model):
    x, y = np.asarray(model.path_x), np.asarray(model.path_y)
    if not model.path_usable or abs(x[0]) > 1. or abs(y[0]) > 1.:
        return None
    arc = np.r_[0., np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    distance = STATIONS[STATIONS + .75 <= arc[-1]]
    if len(distance) < 6:
        return None
    def coords(s):
        return np.column_stack((np.interp(s, arc, x), np.interp(s, arc, y)))
    base = coords(distance)
    tangent = coords(distance + .75) - coords(distance - .75)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    # Stop at a fold. Do not sample across a different arm of the junction.
    good = (tangent[:, 0] >= .55) & (base[:, 0] >= 2.5)
    good[1:] &= np.linalg.norm(np.diff(tangent, axis=0), axis=1) <= .19
    length = int(np.argmax(~good)) if not good.all() else len(good)
    if length < 6:
        return None
    normals = tangent[:length, ::-1] * [-1., 1.]
    return base[:length], normals


def _sample(camera, view, base, normals):
    import cv2
    drive, lines = view["drive_mask"], view["lane_mask"]
    if drive.ndim != 2 or drive.shape != lines.shape or drive.dtype != np.uint8 or lines.dtype != np.uint8:
        raise ValueError("invalid masks")
    h, w = drive.shape
    x, y, width, height = view.get("roi", (0, 0, w, h))
    grid = base[:, None, :] + normals[:, None, :] * OFFSETS[None, :, None]
    uv = camera.pixels(grid.reshape(-1, 2), (w, h)).reshape(grid.shape)
    seen = ((uv[..., 0] >= x+2) & (uv[..., 0] < x+width-2) &
            (uv[..., 1] >= y+2) & (uv[..., 1] < y+height-2))
    uv[~seen] = -1.
    uv = uv.astype(np.float32)
    road = cv2.remap(drive, uv, None, cv2.INTER_NEAREST).astype(bool)
    marks = cv2.remap(lines, uv, None, cv2.INTER_NEAREST).astype(bool)
    return road, marks, seen


def _road_side(road, seen):
    # Each row starts at the native path, increasing outwards. A one-cell
    # hole cannot define an edge. An unobserved image border never counts.
    continuous = road.copy()
    continuous[:, 1:-1] |= road[:, :-2] & road[:, 2:]
    length = np.sum(np.logical_and.accumulate(continuous, axis=1), axis=1)
    edge = np.full(len(length), np.nan)
    i = np.flatnonzero((length >= 21) & (length <= 54))
    after = length[i, None] + np.arange(9)
    outside = np.all(seen[i[:, None], after] & ~road[i[:, None], after], axis=1)
    # Another drivable arm immediately outside the edge is ambiguous.
    opposite = (np.arange(road.shape[1]) >= length[:, None]+4) & road
    outside &= opposite[i].sum(axis=1) < 8
    use = i[outside]
    edge[use] = (length[use] - .5) * .05
    return (length - .5) * .05, edge


def _mark_side(side):
    # A band with two plausible markings, a crosswalk or a large blob
    # cannot be used as a missing side or as a virtual road boundary.
    section = side[:, 19:54]
    count = section.sum(axis=1)
    first = section.argmax(axis=1)
    last = section.shape[1] - 1 - section[:, ::-1].argmax(axis=1)
    ambiguous = (count > 0) & ((last-first > 11) | (last-first+1 > count+2))
    distance = np.where((count > 0) & ~ambiguous, (19. + (first+last)*.5)*.05, np.nan)
    return distance, ambiguous


def _interval(eligible, stop, gap=2):
    chosen = np.flatnonzero(eligible & ~stop)
    if len(chosen) < 5:
        return None
    cuts = (np.diff(chosen) > gap) | (np.diff(np.cumsum(stop)[chosen]) > 0)
    runs = np.split(chosen, np.flatnonzero(cuts)+1)
    return max(runs, key=len)


def _width(model, left, right, edge_left, edge_right, prior):
    widths = left+right
    valid = widths[(widths >= 2.7) & (widths <= 4.1)]
    if len(valid) >= 4 and np.ptp(valid) <= .6:
        return float(np.median(valid)), "lines"
    if prior is not None:
        return prior, "entry"
    if model.lane_x and min(model.lane_probs[1:3]) >= .7:
        values = np.asarray(model.lane_ys[1])-np.asarray(model.lane_ys[2])
        xs = np.asarray(model.lane_x)
        values = values[(xs >= 3.) & (xs <= 12.)]
        if len(values) >= 3 and np.min(values) >= 2.7 and np.max(values) <= 4.1 and np.ptp(values) < .55:
            return float(np.median(values)), "native"
    widths = edge_left+edge_right
    valid = widths[(widths >= 2.7) & (widths <= 4.1)]
    if len(valid) >= 5 and np.ptp(valid) <= .6:
        return float(np.median(valid)), "edges"
    return 3.4, "interval"

def _fit(mode, idx, offsets, widths, clearance, base, normals, camera, size):
    minimum = {"both": 5, "left": 6, "right": 6, "virtual": 8}[mode]
    if idx is None or len(idx) < minimum or idx[0] > 5 or idx[-1]-idx[0] < minimum-1:
        return None
    interval = np.arange(idx[0], idx[-1]+1)
    if (np.min(clearance[interval]) < 1.05 or np.ptp(widths[idx]) > .7 or
            np.max(abs(offsets[idx])) > .7 or np.ptp(offsets[idx]) > .65):
        return None
    # Fit *only the residual* within the observed interval. The original
    # model retains its turn, including the path before and after the guide.
    u = idx - np.mean(idx)
    slope = np.dot(u, offsets[idx]) / np.dot(u, u)
    intercept = np.mean(offsets[idx])
    error = np.abs(offsets[idx] - (slope*u + intercept))
    if abs(slope) > .065 or error.max() > .25 or np.mean(error) > .105:
        return None
    center = slope*(interval-np.mean(idx)) + intercept
    path = base[interval]+normals[interval]*center[:, None]
    if np.any(np.diff(path[:, 0]) < .35):
        return None
    # An x-preserving displacement corresponds to delta_y * tangent_x
    # metres along the normal. Keep both boundaries conservative.
    safe = np.minimum(clearance[interval], np.min(widths[idx])*.5 - abs(center))
    if np.min(safe) < 1.02:
        return None
    confidence = min(1., len(idx)/len(interval)) * (1. - np.mean(error))
    if confidence < (.86 if mode == "virtual" else .7):
        return None
    uv = camera.pixels(path, size)
    if not np.isfinite(uv).all():
        return None
    return Guide(mode, path[:, 0], path[:, 1], safe, float(confidence),
                 len(idx), float(np.median(widths[idx])), float(intercept), uv)


def extract_guide(view, camera, model, prior=None, *, require_edges=False):
    """Prefer markings. An unmarked junction needs two real, continuous edges."""
    sections = _sections(model)
    if sections is None:
        return None, "model_path_invalid"
    base, normals = sections
    road, markings, seen = _sample(camera, view, base, normals)
    left_road, left_edge = _road_side(road[:, ZERO:], seen[:, ZERO:])
    right_road, right_edge = _road_side(road[:, ZERO::-1], seen[:, ZERO::-1])
    road_margin = np.minimum(left_road, right_road)
    left, split_l = _mark_side(markings[:, ZERO:])
    right, split_r = _mark_side(markings[:, ZERO::-1])
    center_mark = np.any(markings[:, ZERO-18:ZERO+19], axis=1)
    stop = (road_margin < 1.05) | center_mark | split_l | split_r
    if (~stop).sum() < 5:
        return None, "road_or_branch_unclear"
    a, b = np.isfinite(left), np.isfinite(right)
    stop |= (a & (left > left_road+.30)) | (b & (right > right_road+.30))
    width = left + right
    stop |= a & b & ((width < 2.6) | (width > 4.25))
    size = view["drive_mask"].shape[1::-1]

    def fit(mode, idx, center, widths):
        return _fit(mode, idx, center, widths, road_margin, base, normals, camera, size)

    if require_edges:
        # A lane marker by itself can be a separator in a multi-lane road.
        # Require the indicated road edge and an independently observed
        # opposite boundary. Never infer the latter from an assumed width.
        lo, ro = left_edge, right_edge
        if model.indicator == "left":
            ro = np.where(b, right, right_edge)
        elif model.indicator == "right":
            lo = np.where(a, left, left_edge)
        else:
            return None, "no_unique_exit"
        width = lo + ro
        boundary = np.isfinite(width) & (width >= 2.7) & (width <= 4.1)
        conflict = (stop | (a & (abs(left-lo) > .30)) | (b & (abs(right-ro) > .30)))
        if prior is not None:
            boundary &= abs(width-prior) <= .45
        # Never bridge a gap, cropping boundary, branch or obstacle.
        valid = boundary & ~conflict
        # Use the near field (4–15 m). Do not join two disconnected runs.
        count = int(np.logical_and.accumulate(valid[:12]).sum())
        if count < 8:
            return None, "no_unique_exit"
        idx = np.arange(count)
        if (np.any(valid[count+1:12]) or np.any(center_mark[:12]) or
                np.max(abs(np.diff(lo[idx]))) > .30 or np.max(abs(np.diff(ro[idx]))) > .30):
            return None, "road_or_branch_unclear"
        guide = fit("virtual", idx, .5*(lo-ro), width)
        return (guide, None) if guide is not None else (None, "no_unique_exit")

    guide = fit("both", _interval(a & b, stop), .5*(left-right), width)
    if guide is not None:
        return guide, None
    measured = ((a | b | split_l | split_r | center_mark) & (road_margin >= 1.05))
    if measured.any():
        lane_width, source = _width(model, left, right, left_edge, right_edge, prior)
        candidates = []
        for mode, distance, other, direction in (("left", left, right, 1), ("right", right, left, -1)):
            # A second observed side is a cross-check, never silently ignored.
            conflict = np.isfinite(other) & (abs(distance+other-lane_width) > .35)
            idx = _interval(np.isfinite(distance), stop | conflict)
            if idx is None:
                continue
            center = direction*(distance - lane_width*.5)
            if source == "interval":
                # Unknown lane width: only the correction shared by the full
                # 3.0–3.8 m interval is admissible. Do not chase its midpoint.
                center = np.sign(center)*np.maximum(0., abs(center)-.2)
            guide = fit(mode, idx, center, np.full_like(distance, lane_width))
            if guide is not None:
                candidates.append(guide)
        if len(candidates) == 1:
            return candidates[0], None
        return None, "markings_ambiguous"
    # No paint. There must be an observed transition to non-drivable
    # pavement on both sides, with no fork, gap or out-of-ROI boundary.
    width = left_edge+right_edge
    valid = np.isfinite(width) & (width >= 2.7) & (width <= 4.1)
    if prior is not None:
        valid &= abs(width-prior) <= .45
    idx = _interval(valid, stop, gap=1)
    guide = fit("virtual", idx, .5*(left_edge-right_edge), width)
    return (guide, None) if guide is not None else (None, "no_unique_exit")
