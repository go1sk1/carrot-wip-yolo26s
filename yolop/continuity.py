"""Bounded evidence for C3X to replay the adjacent vehicle history on its own scans."""
from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

from .adjacent import LIMITED_SOURCES, limited_expiry
from .cutin import CutInDetector, select_requests
from .data import Lane, finite
from .planning import control_hold
from .tracking import Track


def context(lane, tracks):
    """Use the camera observations before range refinement. Never send images here."""
    if lane is None or len(tracks) > 64 or not 5 <= len(lane.x) <= 40:
        return None

    def outside(row):
        # Preserve missing samples and conflicts as distinct values through strict JSON.
        if row is None:
            return None
        return [None if math.isnan(v) else "conflict" if math.isinf(v) else float(v) for v in row]

    return dict(x=list(map(float,lane.x)), left=list(map(float,lane.left)), right=list(map(float,lane.right)),
                confidence=float(lane.confidence), left_outer=outside(lane.left_outer),
                right_outer=outside(lane.right_outer), tracks=[asdict(t) for t in tracks])


def observations(data, model):
    if not isinstance(data, dict):
        raise ValueError("missing observations")
    samples, rows, confidence = data["x"], data["tracks"], data["confidence"]
    if (not isinstance(samples,list) or not 5 <= len(samples) <= 40 or
            not isinstance(rows,list) or len(rows) > 64 or not finite(confidence) or not .55 <= confidence <= 1.):
        raise ValueError("invalid context")

    def column(name, outer=False):
        values = data[name]
        if outer and values is None:
            return None
        if not isinstance(values,list) or len(values) != len(samples):
            raise ValueError("invalid lane column")
        col = []
        for value in values:
            if outer and value is None:
                col.append(np.nan)
            elif outer and value == "conflict":
                col.append(np.inf)
            elif finite(value) and abs(value) <= 100:
                col.append(float(value))
            else:
                raise ValueError("invalid lane point")
        return np.array(col)

    lane = Lane(column("x"), column("left"), column("right"), confidence,
                column("left_outer", True), column("right_outer", True))
    steps = np.diff(lane.x)
    if lane.x[0] <= 0 or np.any(steps <= 0) or np.any(steps > 6.):
        raise ValueError("invalid lane range")
    tracks, ids = [], set()
    for row in rows:
        if not isinstance(row,dict):
            raise ValueError("invalid track")
        t = Track(**row)
        if (type(t.id) is not int or t.id < 1 or t.id in ids or t.observed is not True or
                type(t.timestamp_ns) is not int or t.timestamp_ns != model.timestamp_ns or
                type(t.hits) is not int or t.hits < 1 or not finite(t.x,t.y,t.vx,t.vy,t.confidence) or
                not 0 <= t.confidence <= 1 or max(abs(t.x),abs(t.y),abs(t.vx),abs(t.vy)) > 120):
            raise ValueError("invalid observed track")
        tracks.append(t)
        ids.add(t.id)
    return lane, tracks


class ContinuityGuard:
    """A sender cannot establish continuity by supplying a single claimed history."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.identity = self.last = self.detector = None

    def observe(self, result, model, cfg, now):
        source = result.get("cutin_source")
        limited = source in LIMITED_SOURCES
        if (result.get("hold") or control_hold(model,cfg,result.get("calibrated_projection")) or
                model.lane_change or not model.long_active or model.turn != "none" or not cfg.cutin_enabled):
            self.reset()
            if limited:
                raise ValueError("inactive continuity")
            return None
        try:
            lane, tracks = observations(result.get("cutin_context"),model)
            identity = (cfg,model.session,model.model_id,model.sensor,result.get("calibration"))
            if (self.identity != identity or self.last is None or
                    self.last != (result["sequence"]-1, model.model_frame_id-1)):
                self.detector = CutInDetector(cfg)
                self.identity = identity
            self.last = (result["sequence"],model.model_frame_id)
            events = select_requests(self.detector.update(tracks,lane,model))
        except (TypeError, ValueError, KeyError, IndexError, OverflowError):
            self.reset()
            if limited:
                raise ValueError("missing continuity history")
            return None
        if not limited:
            return None
        if (len(events) != 1 or events[0].evidence["source"] != source or
                result["control_cutins"] != [asdict(events[0])]):
            raise ValueError("unverified continuation")
        until = limited_expiry(events[0].evidence, model, cfg)
        if now > until:
            raise ValueError("expired joint scan")
        return until
