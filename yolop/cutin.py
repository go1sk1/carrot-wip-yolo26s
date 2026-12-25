from dataclasses import dataclass

import numpy as np

from .data import CutIn
from .geometry import interp


@dataclass
class History:
    side: str
    margin: float
    at: int
    count: int = 0
    outside_hits: int = 1
    rate: float = 0.


class CutInDetector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.history = {}

    def clear(self):
        self.history.clear()

    def update(self, tracks, lane, model):
        c = self.cfg
        if (not c.cutin_enabled or model.speed_mps * 3.6 > c.max_cutin_speed_kph or
                model.lane_change or lane is None or lane.confidence < .55):
            self.clear()
            return []
        alive = {t.id for t in tracks}
        self.history = {k: v for k, v in self.history.items() if k in alive}
        events = []
        for t in tracks:
            if not t.observed or not 3 <= t.x <= 45:
                continue
            left, right = interp(t.x, lane.x, lane.left), interp(t.x, lane.x, lane.right)
            if not np.isfinite([left, right]).all() or not 2.4 <= left - right <= 4.8:
                self.history.pop(t.id, None)
                continue
            # Fixed conservative half-width; require an observed approach from outside.
            margins = {"left": t.y - .85 - left, "right": right - t.y - .85}
            h = self.history.get(t.id)
            if h is None:
                for side, margin in margins.items():
                    if .15 <= margin <= 3.8:
                        self.history[t.id] = History(side, float(margin), model.timestamp_ns)
                        break
                continue
            margin = float(margins[h.side])
            dt = (model.timestamp_ns - h.at) / 1e9
            if not .01 <= dt <= c.track_timeout_ms / 1000 or abs(margin - h.margin) > .8:
                self.history.pop(t.id, None)
                continue
            rate = .5 * h.rate + .5 * (margin - h.margin) / dt
            if margin >= .15:
                h.outside_hits += 1
            predicted = margin + rate * c.cutin_prediction_s < -.05
            entered = -.8 < margin < -.05
            approach = rate < -.15 and margin < .6
            credible = (t.hits >= c.min_track_hits and t.confidence >= c.min_confidence and
                        h.outside_hits >= 2 and (entered or (predicted and approach)))
            h.count = h.count + 1 if credible else 0
            h.margin, h.at, h.rate = margin, model.timestamp_ns, rate
            if h.count >= c.cutin_confirm_frames:
                events.append(CutIn(t.id, h.side, t.x, max(0., model.speed_mps - t.vx),
                                    min(t.confidence, lane.confidence), entered))
        return events

