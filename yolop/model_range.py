"""Estimate the active driving model's current lead distance in the camera coordinate frame.

Only measured K5 front radar is a metric reference. The native model and
radar publications remain immutable. No estimates survive an identity change.
"""
from __future__ import annotations

from collections import deque
from dataclasses import replace

import numpy as np


class ModelRange:
    def __init__(self):
        self.identity = None
        self.last = 0
        self.clear()

    def clear(self, reason="waiting_model_lead"):
        self.samples = deque(maxlen=100)
        self.factor = 1.
        self.span = None
        self.last_fit = self.last_ref = self.disagreement = 0
        self.before = self.after = self.p90 = None
        self.issue = reason
        self.current = self.match = None
        self.fused_id = None

    @staticmethod
    def reference(lead, radar):
        if not lead:
            return None
        x, y, probability, sx, sy = lead
        if not (4 <= x <= 45 and probability >= .85 and sx <= max(1.2, .20*x) and sy <= .9):
            return None
        choices = [(tid, d, lat) for tid, d, lat in radar
                   if 4 <= d <= 45 and abs(y-lat) <= .8 and abs(x-d) <= max(1., .22*d)]
        return choices[0] if len(choices) == 1 else None

    def fit(self):
        rows = list(self.samples)
        if len(rows) < 20 or rows[-1][0] - rows[0][0] < 900_000_000:
            return
        middle = len(rows)*2//3
        train = np.array([row[1:] for row in rows[:middle]])
        check = np.array([row[1:] for row in rows[middle:]])
        ratios = train[:, 1] / train[:, 0]
        factor = float(np.median(ratios))
        if not .88 <= factor <= 1.12 or np.median(abs(ratios - factor)) > .035:
            self.issue = "unstable_model_range"
            return
        low, high = np.percentile(train[:, 0], [5, 95])
        lo, hi = max(4., float(low)*.88), min(45., float(high)*1.12)
        check = check[(check[:, 0] >= lo) & (check[:, 0] <= hi)]
        if len(check) < 6:
            self.issue = "checking_model_range"
            return
        x, reference = check.T
        before = abs(x - reference)/reference
        if abs(factor-1.) < .01:
            factor = 1.
        after = abs(x*factor - reference)/reference
        prior = float(np.median(before))
        median = float(np.median(after))
        p90 = float(np.percentile(after, 90))
        if (median > .05 or p90 > .09 or (factor != 1. and
                (median > .90*prior or p90 > np.percentile(before, 90)))):
            self.issue = "model_range_disagreement"
            return
        self.factor, self.span = factor, (lo, hi)
        self.before, self.after, self.p90 = prior, median, p90
        self.issue = None

    def observe(self, model):
        identity = (model.session, model.model_id, model.sensor)
        now = model.timestamp_ns
        if identity != self.identity or not 0 < now-self.last <= 300_000_000:
            self.clear()
        self.identity, self.last = identity, now
        self.match = self.current = self.fused_id = None
        if not model.calibrated or not model.can_valid or not model.mount:
            self.clear("waiting_live_pose")
            return
        if self.last_ref and now - self.last_ref > 5_000_000_000:
            self.clear("no_recent_reference")
        while self.samples and now-self.samples[0][0] > 5_000_000_000:
            self.samples.popleft()
        lead = model.native_lead
        if not lead:
            return
        choice = self.reference(lead, model.radar)
        x, y, *_ = lead
        if choice is None or abs(model.yaw_rate) > .15 or model.lane_change:
            return
        tid, distance, lat = choice
        if self.span and not self.span[0] <= x <= self.span[1]:
            self.clear("checking_model_range")
        self.last_ref = now
        self.samples.append((now, x, distance))
        if self.span is None:
            if self.issue in ("waiting_model_lead", "no_recent_reference", "waiting_live_pose"):
                self.issue = "checking_model_range"
            if now - self.last_fit >= 200_000_000:
                self.last_fit = now
                self.fit()
            if self.span is None:
                return
            if not self.span[0] <= x <= self.span[1]:
                self.clear("checking_model_range")
                return
        corrected = x * self.factor
        if (not self.span[0] <= x <= self.span[1] or abs(corrected-x) > 2. or
                abs(corrected-distance) > .09*distance or abs(corrected-distance) > abs(x-distance)+.10):
            self.disagreement += 1
            if self.disagreement >= 3:
                self.clear("model_range_drift")
            return
        self.disagreement = 0
        self.current = (x, corrected)
        self.match = (tid, distance, lat, y)

    def adjust_tracks(self, tracks):
        """Refine only the range of a single unambiguous current lead.

        Never change track identity, lateral position, velocity history, lane
        crossing evidence, or introduce a new detection from a model hypothesis.
        """
        if not self.current or not self.match or self.factor == 1.:
            return tracks
        _, distance, lat, y = self.match
        _, corrected = self.current
        possible = [t for t in tracks if t.observed and t.hits >= 3 and t.confidence >= .55 and
                    t.timestamp_ns == self.last and abs(t.y-lat) <= .65 and abs(t.y-y) <= .70
                    and abs(t.x-distance) <= min(2.5, distance*.15)]
        if len(possible) != 1:
            return tracks
        target = possible[0]
        if abs(corrected-distance) >= abs(target.x-distance):
            return tracks
        adjustment = max(-.5, min(.5, .25*(corrected-target.x)))
        if abs(adjustment) < .005:
            return tracks
        self.fused_id = target.id
        return [replace(t, x=t.x+adjustment) if t is target else t for t in tracks]

    def report(self):
        return dict(model_id=self.identity[1] if self.identity else None, ready=self.span is not None,
                    frames=len(self.samples), reason=self.issue, scale=self.factor, range_m=self.span,
                    before_median_relative_error=self.before, median_relative_error=self.after,
                    p90_relative_error=self.p90, corrected_lead_m=self.current[1] if self.current else None,
                    raw_lead_m=self.current[0] if self.current else None, fused_track_id=self.fused_id)
