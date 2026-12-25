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


def matched_points(detections, radar, base, size, corroborated=(), *, links=None):
    """Conservative 1:1 association of bottom contacts to contemporaneous physical returns."""
    if not radar or not detections:
        return []
    boxes = [d for d in detections if d.confidence >= .55 or (corroborated and d.confidence >= .45)]
    if not boxes:
        return []
    pixels = np.array([[(l+r)*.5, b] for l, _, r, b in (d.box for d in boxes)])
    xy = base.ground(pixels, size)
    matches, counts = [], {}
    # A small contact-pixel error on the wide camera can create a large
    # error in metres. Project the physical returns into the image instead.
    # Test uniqueness among ALL returns before consulting the narrow camera.
    projected = []
    for tid, d, lat in radar:
        if not 4. <= d <= 40.:
            continue
        ray = np.array([d, lat, -base.translation_m[2]]) @ base.R_camera_to_vehicle
        if ray[2] > 0:
            projected.append((tid, d, lat, ray[0]/ray[2], ray[1]/ray[2]))
    for box, pixel, (x, y) in zip(boxes, pixels, xy):
        if not math.isfinite(x) or not math.isfinite(y):
            continue
        choices = [r for r in projected if 3.5 <= x <= 42. and abs(y) <= 6. and
                   abs(x - r[1]) <= max(2.5, .35*r[1]) and abs(y - r[2]) <= .95]
        if len(choices) > 1:
            continue
        p = pixel * (np.asarray(base.image_size) / size)
        u, v = (p - base.K[:2, 2]) / (base.K[0, 0], base.K[1, 1])
        if choices and box.confidence >= .55:
            tid, d, lat, ex, ey = choices[0]
        elif corroborated and base.camera == "wide":
            scale = base.K[1, 1]/base.image_size[1]
            nearby = [r for r in projected if abs(u-r[3])*r[1] < .85 and abs(v-r[4])*scale <= .015]
            if len(nearby) != 1:
                continue
            tid, d, lat, ex, ey = nearby[0]
            if (tid not in corroborated or (choices and choices[0][0] != tid) or
                    ex*ex+ey*ey > .30**2 or abs(u-ex)*d > .55 or abs(v-ey)*scale > .012):
                continue
        else:
            continue
        counts[tid] = counts.get(tid, 0) + 1
        row = (tid, float(x), float(d), float(y - lat), float(u), float(ex), float(ex*ex+ey*ey),
               float(p[0]), float(p[1]), float(ey), float(lat))
        matches.append((tuple(box.box), row))
    unique = [(box, row) for box, row in matches if counts[row[0]] == 1]
    if links is not None:
        links.update(unique)
    return [row for _, row in unique]


class RangeCheck:
    FAST_FRAMES = 12
    CENTER_RADIUS = .30

    def __init__(self, base):
        self.base = base
        self.samples = deque(maxlen=100)
        self.measured = deque(maxlen=100)
        self.last_scan = 0
        self.mode = None
        # Below ten pixels of parallax at preview resolution, one pixel
        # of contact jitter can change the apparent range by over 10%.
        self.center_limit = min(40., float(base.K[1, 1] * base.translation_m[2] * 40 / base.image_size[1]))
        self.bad_frames = 0
        self.excluded = 0
        self.last_match = self.checked_at = self.tried_at = 0
        self.bias, self.k1, self.support = 0., 0., 0.
        self.p90, self.median, self.last_issue = None, None, "collecting"
        self.ready = False
        self.projector = self.base
        self.unclipped = self.base

    def invalidate(self, reason):
        self.samples.clear()
        self.measured.clear()
        self.mode = None
        self.tried_at = self.checked_at = 0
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

    def _center(self, row):
        return row[6] <= self.CENTER_RADIUS**2 and row[2] <= self.center_limit

    def _fast_fit(self, frames, now, center=False):
        # One vote per distinct physical scan, even if it contains many
        # vehicles. Keep six complete, later scans out of the fit.
        if len(frames) < self.FAST_FRAMES:
            return
        frames = frames[-self.FAST_FRAMES:]
        if frames[-1][0] - frames[0][0] < 500_000_000:
            return
        c = self.base
        train, check = frames[:-6], frames[-6:]
        votes = [np.median([(c.K[1, 2] + c.K[1, 1]*r[9] - r[8])/c.image_size[1]
                            for r in rows]) for _, rows in train]
        bias = float(np.median(votes))
        training = np.asarray([r for _, rows in train for r in rows])
        validation = np.asarray([r for _, rows in check for r in rows])
        self._verify(now, training, validation, bias, 0., "center" if center else "recent")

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
        h = self.base.image_size[1]
        projected_rows = self.base.K[1, 2] + self.base.K[1, 1] * train[:, 9] * (1 + k1 * train[:, 6])
        bias = float(np.median(projected_rows - train[:, 8]) / h)
        self._verify(now, train, check, bias, k1, "standard")

    def _verify(self, now, train, check, bias, k1, mode):
        # The accelerated path uses the same physical bounds and validation
        # thresholds as the longer lens fit. Never clip an out-of-bounds fit.
        if not -.012 <= bias <= .012:
            if not self.ready:
                self.last_issue = "bias_limit"
            return
        if not self.ready:
            self.last_issue = "range_disagreement"
        distortion = self.base.distortion.copy()
        distortion[0] = k1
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
        radius = self.CENTER_RADIUS if mode == "center" else max(.30, min(.85, self.support + .05))
        self.projector = replace(projected, max_radius=radius,
                                 max_contact_m=self.center_limit if mode == "center" else None)
        self.mode = mode
        self.checked_at, self.ready, self.last_issue = now, True, None

    def observe(self, rows, now, stamp=0, measured=False):
        for samples in (self.samples, self.measured):
            while samples and now - samples[0][0] > 5_000_000_000:
                samples.popleft()
        if self.ready and now - self.last_match > 20_000_000_000:
            self.invalidate("no_recent_reference")
        if not rows or now <= self.last_match or (stamp and stamp <= self.last_scan):
            return
        fresh = bool(stamp and measured)
        if stamp:
            self.last_scan = stamp
            if fresh:
                self.measured.append((now, rows))
        self.samples.append((now, rows))
        if self.ready:
            # Off-axis returns cannot validate or revoke a central-only
            # correction. They remain available for independent lens fitting.
            relevant = [r for r in rows if self._center(r)] if self.mode == "center" else rows
            if relevant:
                evidence = np.asarray(relevant)
                current = self.unclipped.contacts(evidence[:, 7:9], self.base.image_size)
                consistent = ((np.abs(current[:, 0] - evidence[:, 2]) <= .20 * evidence[:, 2]) &
                              (np.abs(current[:, 1] - evidence[:, 10]) <= .85))
                if not consistent.any():
                    self.bad_frames += 1
                else:
                    self.bad_frames = 0
                    self.last_match = now
            if self.bad_frames >= 3:
                self.invalidate("range_drift")
            elif (relevant and not self.bad_frames and not self.k1 and now - self.tried_at >= 500_000_000
                  and len(self.edge_samples(np.asarray(rows)))):
                self.tried_at = now
                self._fit(now, lens_only=True)
            return
        self.last_match = now
        first_window = fresh and len(self.measured) == self.FAST_FRAMES
        if not first_window and now - self.tried_at < (90_000_000 if fresh else 200_000_000):
            return
        self.tried_at = now
        self._fit(now)
        if not self.ready and fresh and len(self.measured) >= self.FAST_FRAMES:
            frames = list(self.measured)
            central = [(t, [r for r in group if self._center(r)]) for t, group in frames]
            if central[-1][1]:
                self._fast_fit([(t, group) for t, group in central if group], now, center=True)
            if not self.ready:
                self._fast_fit(frames, now)

    def filter_contacts(self, detections, links, radar):
        """A distance correction cannot silently move a box onto another radar return."""
        kept, blocked = [], set()
        for det in detections:
            row = links.get(tuple(det.box))
            if row is None or ((self.mode != "center" or self._center(row)) and
                               abs(det.x-row[2]) <= .20*row[2] and abs(det.y-row[10]) <= .85):
                kept.append(det)
                continue
            # Explicit disagreement must not turn into a missing-camera
            # continuation for the original or the apparent nearer target.
            blocked.add(row[0])
            blocked.update(tid for tid, x, y in radar
                           if abs(x-det.x) <= max(2., min(4., .16*x)) and abs(y-det.y) <= 1.)
        self.excluded = len(detections)-len(kept)
        return kept, blocked

    def report(self, now=0):
        return dict(ready=self.ready, frames=len(self.samples), issue=self.last_issue, contact_bias=self.bias,
                    mode=self.mode, scans=len(self.measured), min_scans=self.FAST_FRAMES,
                    contact_limit_m=self.projector.max_contact_m, drift_count=self.bad_frames,
                    excluded_contacts=self.excluded,
                    reference_age_ms=(now-self.last_match)/1e6 if self.ready and now >= self.last_match else None,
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

    def reset(self, *, keep_training=False):
        previous = self.checks if keep_training else {}
        self.calibrations.update(self.original)
        self.checks = {n: RangeCheck(c) for n, c in self.original.items()}
        for camera, prior in previous.items():
            # Only raw training observations may span a short standstill
            # gap. Six fresh complete scans must still validate both cameras.
            check = self.checks[camera]
            check.measured.extend(list(prior.measured)[-6:])
            check.last_scan = prior.last_scan
        self.model_range = ModelRange()
        self.conflicts = set()
        self.stopped = False
        self.ready = False
        self.reason = "waiting_live_pose" if self.approved else "profile_unapproved"

    def observe(self, pair, observations):
        m = pair.model
        self.conflicts.clear()
        key = (m.session, m.model_id)
        gap = m.timestamp_ns - self.last
        stopped = (m.speed_mps <= .10 and abs(m.yaw_rate) <= .02 and m.gear == "drive" and
                   m.can_valid and bool(m.radar_motion) and not m.radar_fault)
        if key != self.session or not 0 < gap <= 250_000_000:
            self.reset(keep_training=key == self.session and self.stopped and stopped and
                       250_000_000 < gap <= 500_000_000)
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
        self.stopped = stopped
        self.model_range.observe(m)
        changed = False
        corroborated = set()
        radar = m.radar if m.can_valid and not m.radar_fault else ()
        for n, frame in (("road", pair.road), ("wide", pair.wide)):
            obj = observations[n]
            refs = obj.get("alignment_contacts", obj["detections"])
            links = {}
            rows = matched_points(refs, radar, self.original[n], frame.image.shape[1::-1], corroborated,
                                  links=links)
            if n == "road" and m.radar_motion:
                corroborated = {r[0] for r in rows if abs(r[1]/r[2]-1.) <= .18 and abs(r[3]) <= .65}
            check = self.checks[n]
            check.excluded = 0
            if check.ready and links and m.radar_motion:
                obj["detections"], blocked = check.filter_contacts(obj["detections"], links, radar)
                self.conflicts.update(blocked)
            check.observe(rows, m.timestamp_ns, m.radar_stamp_ns, bool(m.radar_motion))
            if self.calibrations[n] is not check.calibration():
                self.calibrations[n] = check.calibration()
                changed = True
        ready = all(c.ready for c in self.checks.values())
        # New coefficients take effect on the next fully reprojected pair.
        valid = ready and self.ready and not changed
        self.ready = ready
        self.reason = None if valid else ("reprojecting" if ready else
                                         "checking_range" if radar else "waiting_radar_reference")
        return valid

    def report(self):
        return {"approved": self.approved, "ready": self.ready and self.reason is None, "reason": self.reason,
                "model_range": self.model_range.report(),
                **{name: c.report(self.last) for name, c in self.checks.items()}}
