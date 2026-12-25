"""Automatic C3X pose and K5 forward-radar consistency checks for a paired camera profile.

Only the central, observed ground region can contribute to control. Calibration
does not create detections, issue commands, or grant authority to a radar track.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np

from .model_range import ModelRange


def rotation(rpy):
    a, b, c = rpy
    x, y, z = math.cos(a), math.cos(b), math.cos(c)
    u, v, w = math.sin(a), math.sin(b), math.sin(c)
    return np.array([[z*y, z*v*u - w*x, z*v*x + w*u],
                     [w*y, w*v*u + z*x, w*v*x - z*u], [-v, y*u, y*x]])


def pose(mount, camera):
    device = rotation(mount[:3])
    if camera == "wide":
        device = rotation(mount[3:6]) @ device
    view = np.array([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
    return np.diag([1., -1., -1.]) @ (view @ device).T


def revision(desc, device, sensor):
    fields = {k: v for k, v in desc.items() if k != "revision"}
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()[:12]
    return f'{device}-{sensor}-{desc["camera"]}-{digest}'


def matched_points(detections, radar, base, size):
    """Conservative 1:1 association of bottom contacts to contemporaneous physical returns."""
    if not radar or not detections:
        return []
    boxes = [d.box for d in detections if d.confidence >= .55]
    if not boxes:
        return []
    pixels = np.array([[(l+r)*.5, b] for l, _, r, b in boxes])
    xy = base.ground(pixels, size)
    matches, counts = [], {}
    for pixel, (x, y) in zip(pixels, xy):
        if not 3.5 <= x <= 42. or abs(y) > 6.0:
            continue
        choices = [(i, d, lat) for i, d, lat in radar if 4. <= d <= 40. and
                   abs(x - d) <= max(2.5, .35*d) and abs(y - lat) <= .95]
        if len(choices) != 1:
            continue
        tid, d, lat = choices[0]
        p = pixel * (np.asarray(base.image_size) / size)
        u, v = (p - base.K[:2, 2]) / (base.K[0, 0], base.K[1, 1])
        expected = np.array([d, lat, -base.translation_m[2]]) @ base.R_camera_to_vehicle
        if expected[2] <= 0:
            continue
        ex, ey = expected[:2] / expected[2]
        counts[tid] = counts.get(tid, 0) + 1
        matches.append((tid, float(x), float(d), float(y - lat), float(u), float(ex), float(ex*ex+ey*ey),
                        float(p[0]), float(p[1]), float(ey), float(lat)))
    return [m for m in matches if counts[m[0]] == 1]


class RangeCheck:
    def __init__(self, base):
        self.base = base
        self.samples = deque(maxlen=100)
        self.bad_frames = 0
        self.last_match = self.checked_at = self.tried_at = 0
        self.bias, self.k1, self.support = 0., 0., 0.
        self.p90, self.median, self.last_issue = None, None, "collecting"
        self.ready = False
        self.projector = self.base
        self.unclipped = self.base

    def invalidate(self, reason):
        self.samples.clear()
        self.ready = False
        self.bad_frames = 0
        self.last_issue = reason
        self.bias, self.k1, self.support = 0., 0., 0.
        self.p90, self.median = None, None
        self.projector = self.unclipped = self.base

    def calibration(self):
        return self.projector

    def edge_samples(self, rows):
        # The narrow OX03C10 lens reaches only x/f ≈ 0.36 horizontally.
        limit = min(.40, .60*self.base.image_size[0]/(2*self.base.K[0, 0]))
        return rows[(rows[:, 6] > limit**2) & (rows[:, 6] < .85) & (abs(rows[:, 5]) > .75*limit)]

    def radial_candidate(self, train):
        # Estimate one first-order radial coefficient only when measured
        # bearings constrain it. Never extrapolate this into the outer lens.
        edge = self.edge_samples(train)
        span = min(.10, .30*(self.base.image_size[0]/(2*self.base.K[0, 0]))**2)
        if (len(edge) < 10 or len(set(edge[:, 0])) < 2 or np.ptp(edge[:, 6]) < span or
                not (np.any(edge[:, 5] > 0) and np.any(edge[:, 5] < 0))):
            return 0.
        estimates = (edge[:, 4] / edge[:, 5] - 1.) / edge[:, 6]
        median = float(np.median(estimates))
        if abs(median) > .15 or np.median(abs(estimates-median)) > .04:
            return 0.
        return median

    def _fit(self, now, lens_only=False):
        frames = list(self.samples)
        if len(frames) < 20 or frames[-1][0] - frames[0][0] < 900_000_000:
            return
        # Separate complete later frames for an independent-in-time check.
        split = len(frames) * 2 // 3
        train, check = (np.array([r for _, rows in subset for r in rows])
                        for subset in (frames[:split], frames[split:]))
        if len(train) < 12 or len(check) < 6:
            return
        k1 = self.radial_candidate(train)
        if k1:
            edge = self.edge_samples(check)
            if (len(edge) < 4 or not (np.any(edge[:, 5] < 0) and np.any(edge[:, 5] > 0)) or
                    np.median(abs(edge[:, 4] - edge[:, 5]*(1+k1*edge[:, 6]))) >=
                    .9*np.median(abs(edge[:, 4]-edge[:, 5]))):
                k1 = 0.
        if lens_only and not k1:
            return
        distortion = self.base.distortion.copy()
        distortion[0] = k1
        h = self.base.image_size[1]
        projected_rows = self.base.K[1, 2] + self.base.K[1, 1] * train[:, 9] * (1 + k1 * train[:, 6])
        bias = float(np.median(projected_rows - train[:, 8]) / h)
        if not lens_only:
            self.last_issue = "range_disagreement"
        if not -.012 <= bias <= .012:
            return
        projected = replace(self.base, distortion=distortion, contact_bias=bias)
        val = projected.contacts(check[:, 7:9], self.base.image_size)
        error = np.abs(val[:, 0] - check[:, 2]) / check[:, 2]
        lateral = abs(val[:, 1] - check[:, 10])
        if not np.isfinite(error).all() or not np.isfinite(lateral).all():
            return
        median, p90 = float(np.median(error)), float(np.percentile(error, 90))
        if median > .08 or p90 > .15 or np.percentile(lateral, 90) > .75:
            return
        self.median, self.p90 = median, p90
        self.bias, self.k1 = bias, k1
        self.support = float(np.sqrt(np.percentile(train[:, 6], 95)))
        # Limit control to the central field. Unclipped contacts are used for
        # collecting further evidence only, never for tracking or planning.
        self.unclipped = projected
        self.projector = replace(projected, max_radius=max(.30, min(.85, self.support + .05)))
        self.checked_at, self.ready, self.last_issue = now, True, None

    def observe(self, rows, now):
        while self.samples and now - self.samples[0][0] > 5_000_000_000:
            self.samples.popleft()
        if self.ready and now - self.last_match > 20_000_000_000:
            self.invalidate("no_recent_reference")
        if not rows or now <= self.last_match:
            return
        self.last_match = now
        self.samples.append((now, rows))
        if self.ready:
            evidence = np.asarray(rows)
            current = self.unclipped.contacts(evidence[:, 7:9], self.base.image_size)
            consistent = ((np.abs(current[:, 0] - evidence[:, 2]) <= .20 * evidence[:, 2]) &
                          (np.abs(current[:, 1] - evidence[:, 10]) <= .85))
            if not consistent.any():
                self.bad_frames += 1
            else:
                self.bad_frames = 0
            if self.bad_frames >= 3:
                self.invalidate("range_drift")
            elif not self.k1 and now - self.tried_at >= 500_000_000 and len(self.edge_samples(evidence)):
                self.tried_at = now
                self._fit(now, lens_only=True)
            return
        if now - self.tried_at >= 200_000_000:
            self.tried_at = now
            self._fit(now)

    def report(self):
        return dict(ready=self.ready, frames=len(self.samples), issue=self.last_issue, contact_bias=self.bias,
                    contact_offset_px_402=self.bias*402, k1=self.k1,
                    median_relative_error=self.median, p90_relative_error=self.p90, observed_radius=self.support,
                    radial_adjusted=bool(self.k1))


class AutoAlignment:
    def __init__(self, path, calibrations):
        payload = json.loads(Path(path).read_bytes())
        self.sensor = payload.get("sensor", "")
        self.approved = (set(calibrations) == {"road", "wide"} and
                         payload.get("control_approved") is True and payload.get("device") == "tizi" and
                         isinstance(payload.get("approval_revisions"), dict) and
                         self.sensor in ("ox03c10", "ar0231", "os04c10") and
                         all(c.distortion_model == "pinhole" and not np.any(c.distortion) and
                             payload["approval_revisions"].get(n) == c.revision ==
                             revision(payload[n], "tizi", self.sensor) for n, c in calibrations.items()))
        self.calibrations = calibrations
        self.original = dict(calibrations)
        self.session, self.last = None, 0
        self.reset()

    def reset(self):
        self.calibrations.update(self.original)
        self.checks = {n: RangeCheck(c) for n, c in self.original.items()}
        self.model_range = ModelRange()
        self.ready = False
        self.reason = "waiting_live_pose" if self.approved else "profile_unapproved"

    def observe(self, pair, observations):
        m = pair.model
        key = (m.session, m.model_id)
        if key != self.session or not 0 < m.timestamp_ns - self.last <= 300_000_000:
            self.reset()
        self.session, self.last = key, m.timestamp_ns
        if not self.approved:
            return False
        if not m.calibrated or not m.mount or m.sensor != self.sensor:
            self.reset()
            return False
        for n, c in self.original.items():
            if (np.max(abs(pose(m.mount, n) - c.R_camera_to_vehicle)) > .025 or
                    abs(m.mount[6] - c.translation_m[2]) > .10):
                self.reset()
                self.reason = "mount_changed"
                return False
        self.model_range.observe(m)
        changed = False
        for n, frame in (("road", pair.road), ("wide", pair.wide)):
            obj = observations[n]
            refs = obj.get("alignment_contacts", obj["detections"])
            rows = matched_points(refs, m.radar, self.original[n], frame.image.shape[1::-1])
            check = self.checks[n]
            check.observe(rows, m.timestamp_ns)
            if self.calibrations[n] is not check.calibration():
                self.calibrations[n] = check.calibration()
                changed = True
        ready = all(c.ready for c in self.checks.values())
        # New coefficients take effect on the next fully reprojected pair.
        valid = ready and self.ready and not changed
        self.ready = ready
        self.reason = None if valid else "checking_range" if m.radar else "waiting_radar_reference"
        return valid

    def report(self):
        return {"approved": self.approved, "ready": self.ready and self.reason is None, "reason": self.reason,
                "model_range": self.model_range.report(),
                **{name: c.report() for name, c in self.checks.items()}}
