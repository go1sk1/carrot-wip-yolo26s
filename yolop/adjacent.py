"""Immediate neighbouring lanes and signed motion, shared by Jetson and C3X."""
from __future__ import annotations

import math

import numpy as np

from .data import finite
from .geometry import interp

MIN_FORWARD_MPS = .8
HALF_CAR = .85


def native_bounds(model, side, x):
    """Signed primary and neighbouring markings. Never extend beyond their samples."""
    if not model.lane_x:
        return None, None
    inner, outer, sign = (1, 0, 1) if side == "left" else (2, 3, -1)
    def line(index):
        if model.lane_probs[index] < .60:
            return None
        value = sign * float(interp(x, model.lane_x, model.lane_ys[index]))
        return value if math.isfinite(value) else None
    return line(inner), line(outer)


def boundaries(lane, model, x, y):
    """All distances below are positive toward the candidate's side of the lane."""
    if lane is None or lane.confidence < .55 or not 3. <= x <= 45.:
        return None
    left = float(interp(x, lane.x, lane.left))
    right = float(interp(x, lane.x, lane.right))
    width = left-right
    if not 2.4 <= width <= 4.8:
        return None
    side, sign = ("left",1) if y > (left+right)/2 else ("right",-1)
    inner = left if sign == 1 else -right
    outside = lane.left_outer if sign == 1 else lane.right_outer
    visual = None
    if outside is not None:
        index = int(np.searchsorted(lane.x,x))
        first, last = max(0,index-2), min(len(lane.x),index+2)
        samples = np.asarray(outside)[first:last]
        if np.isinf(samples).any():
            return None
        if np.isfinite(samples).sum() >= 2:
            value = sign * float(interp(x,lane.x,outside))
            if math.isfinite(value):
                visual = value
    shared, native = native_bounds(model,side,x)
    if shared is not None and abs(shared-inner) > .55:
        return None
    if native is not None and visual is not None and abs(native-visual) > .55:
        return None
    if visual is None and (native is None or shared is None):
        return None
    outer = min(v for v in (native,visual) if v is not None)
    if not 2.4 <= outer-inner <= min(4.6,width+.75):
        return None
    return side,sign,inner,outer


def radar_match(model, x, y):
    """No predicted points, stale scans, ambiguous IDs or unconfirmed directions."""
    if not model.radar_motion or not 0 <= model.timestamp_ns-model.radar_stamp_ns < 90_000_000:
        return None
    nearby = [(tid,d,lat) for tid,d,lat in model.radar
              if abs(d-x) <= min(3.,max(1.3,.15*d)) and abs(y-lat) <= .75]
    if len(nearby) != 1:
        return None
    tid,d,lat = nearby[0]
    velocity = [(v,vy) for rid,v,vy in model.radar_motion if rid==tid]
    if len(velocity) != 1:
        return None
    v,vy = velocity[0]
    # Closing speed alone cannot distinguish a slow preceding car from oncoming traffic.
    forward = model.speed_mps + v
    if not MIN_FORWARD_MPS <= forward <= 55. or abs(vy) > min(4.5, max(1., .70*forward)):
        return None
    return tid,d,lat,forward


def verified_cutins(result, model):
    """Recheck the actual scan on C3X. Never trust a claimed direction or an old ID."""
    try:
        if model.turn != "none" or model.lane_change or abs(model.yaw_rate) > .15:
            return False
        events = result["control_cutins"]
        if not isinstance(events,list) or not 1 <= len(events) <= 8:
            return False
        seen = set()
        for ev in events:
            side, evidence = ev["side"],ev["evidence"]
            if side not in ("left","right") or not isinstance(evidence,dict):
                return False
            sign = 1 if side=="left" else -1
            x,y = evidence["x"],evidence["y"]
            inner,outer = evidence["inner"],evidence["outer"]
            first,far,origin = evidence["first_inner"],evidence["first_outer"],evidence["origin"]
            if not finite(x,y,inner,outer,first,far,origin,ev["distance_m"],ev["closing_mps"]):
                return False
            if (type(evidence["first_ns"]) is not int or not 0 < evidence["first_ns"] <= model.timestamp_ns-200_000_000 or
                    type(evidence["scans"]) is not int or evidence["scans"] < 4 or
                    evidence["stamp_ns"] != model.radar_stamp_ns or
                    not 2.4 <= far-first <= 4.6 or not first+HALF_CAR+.10 <= origin <= far-.65 or
                    not 2.4 <= outer-inner <= 4.6 or not 3. <= x <= 45. or
                    not inner+.05 <= sign*y < inner+HALF_CAR+.60 or sign*y > outer-.65 or
                    abs(ev["distance_m"]-x) > .50001):
                return False
            shared, edge = native_bounds(model,side,x)
            if ((shared is not None and abs(shared-inner) > .55) or
                    (edge is not None and abs(edge-outer) > .55)):
                return False
            match = radar_match(model,x,y)
            if match is None:
                return False
            tid,d,lat,forward = match
            if (tid in seen or type(evidence["radar_id"]) is not int or tid != evidence["radar_id"] or
                    not inner-.25 <= sign*lat <= outer-.35 or abs(ev["distance_m"]-d) > min(3.,max(1.3,.15*d)) or
                    abs(ev["closing_mps"]-max(0.,model.speed_mps-forward)) > .01):
                return False
            seen.add(tid)
        return True
    except (TypeError,ValueError,KeyError,IndexError,OverflowError):
        return False
