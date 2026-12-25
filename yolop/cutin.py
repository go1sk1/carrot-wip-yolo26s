from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .adjacent import HALF_CAR, MIN_FORWARD_MPS, boundaries, radar_match
from .data import CutIn, finite


@dataclass
class History:
    side: str
    radar_id: int
    first_ns: int
    first_inner: float
    first_outer: float
    origin: float
    margin: float
    inner: float
    outer: float
    at: int
    stamp: int
    x: float
    count: int = 0
    outside_hits: int = 1
    scans: int = 1
    rate: float = 0.


class CutInDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.history = {}
        self.visible = set()

    def clear(self):
        self.history.clear()
        self.visible.clear()

    def update(self, tracks, lane, model):
        c = self.cfg
        self.visible.clear()
        if (not c.cutin_enabled or model.speed_mps * 3.6 > c.max_cutin_speed_kph or
                model.lane_change or model.turn != "none" or abs(model.yaw_rate) > .15 or
                not model.can_valid or not model.radar_motion or lane is None or lane.confidence < .55):
            self.clear()
            return []
        # If two camera tracks could claim the same radar return, neither qualifies.
        matches = {t.id: radar_match(model,t.x,t.y) for t in tracks if t.observed}
        counts = Counter(r[0] for r in matches.values() if r is not None)
        previous, self.history = self.history, {}
        events = []
        for t in tracks:
            match = matches.get(t.id)
            if (match is None or counts[match[0]] != 1 or t.timestamp_ns != model.timestamp_ns or
                    not finite(t.x,t.y,t.vx,t.vy,t.confidence) or t.confidence < c.min_confidence):
                continue
            tid, distance, lat, forward = match
            if (t.hits > 1 and (t.vx < MIN_FORWARD_MPS or abs(t.vx-forward) > 6. or
                                abs(t.vy) > min(6., max(1.5, forward)))):
                continue
            measured = boundaries(lane,model,t.x,t.y)
            if measured is None:
                continue
            side,sign,inner,outer = measured
            center = sign*t.y
            if (not inner+.05 <= center <= outer-.65 or
                    not inner-.25 <= sign*lat <= outer-.35):
                continue
            margin = center - HALF_CAR - inner
            h = previous.get(t.id)
            if h is None:
                # A track from two lanes away must first establish a new
                # history wholly inside the immediate neighbour, on both sensors.
                if margin >= .15 and sign*lat >= inner+.65:
                    self.history[t.id] = History(side,tid,model.timestamp_ns,inner,outer,center,
                                                 margin,inner,outer,model.timestamp_ns,model.radar_stamp_ns,t.x)
                continue
            dt = (model.timestamp_ns-h.at)/1e9
            if (h.side != side or tid != h.radar_id or not .01 <= dt <= min(.12,c.track_timeout_ms/1000) or
                    model.radar_stamp_ns < h.stamp or abs(inner-h.inner) > .5 or abs(outer-h.outer) > .60 or
                    abs(margin-h.margin) > min(.8, .20+5.*dt) or
                    abs(t.x-h.x-(forward-model.speed_mps)*dt) > max(1.2,.08*distance)):
                continue
            if model.radar_stamp_ns > h.stamp:
                h.scans += 1
            rate = .5*h.rate + .5*(margin-h.margin)/dt
            if margin >= .15 and sign*lat >= inner+.65:
                h.outside_hits += 1
            stable = (h.scans >= 4 and h.outside_hits >= 3 and t.hits >= c.min_track_hits and
                      model.timestamp_ns-h.first_ns >= 200_000_000)
            if stable:
                self.visible.add(t.id)
            entered = -.8 < margin < -.05
            predicted = rate < -.15 and margin < .6 and margin + rate*c.cutin_prediction_s < -.05
            # The target itself must move inwards, not just the projected lane line.
            inward = h.origin - center >= .18 and sign*lat <= h.origin-.10
            credible = stable and inward and (entered or predicted)
            h.count = h.count+1 if credible else 0
            h.margin,h.at,h.rate = margin,model.timestamp_ns,rate
            h.inner,h.outer,h.x,h.stamp = inner,outer,t.x,model.radar_stamp_ns
            self.history[t.id] = h
            if h.count >= c.cutin_confirm_frames:
                proof = dict(radar_id=tid, stamp_ns=h.stamp, first_ns=h.first_ns, scans=h.scans,
                             first_inner=h.first_inner, first_outer=h.first_outer, origin=h.origin,
                             inner=inner,outer=outer,x=t.x,y=t.y)
                events.append(CutIn(t.id,side,t.x,max(0.,model.speed_mps-forward),
                                    min(t.confidence,lane.confidence),entered,proof))
        return events
