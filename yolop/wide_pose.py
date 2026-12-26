"""Wide-only calibration. Pose and camera approval do not prove ground registration."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .geometry import Calibration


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


def approved_wide(profile):
    try:
        if (profile.get("device") != "tizi" or profile["control_approved"] is not True or
                profile["sensor"] not in ("ox03c10", "ar0231", "os04c10")):
            return None
        desc = profile["wide"]
        camera = Calibration(**desc)
        name = revision(desc, "tizi", profile["sensor"])
        if (camera.camera != "wide" or camera.revision != name or
                profile["approval_revisions"].get("wide") != name):
            return None
        return camera
    except (AttributeError, ValueError, TypeError, KeyError, OverflowError):
        return None


def live_projection(camera, model):
    if not model.calibrated or not model.mount:
        return None
    R = pose(model.mount, "wide")
    t = camera.translation_m.copy()
    if np.max(abs(R - camera.R_camera_to_vehicle)) > .025 or abs(model.mount[6] - t[2]) > .10:
        return None
    t[2] = model.mount[6]
    # Cap even an unrestricted static profile. Live registration narrows the
    # usable area further. Contact offsets belong to object detection only.
    return replace(camera, R_camera_to_vehicle=R, translation_m=t, contact_bias=0.,
                   max_radius=min(.85, camera.max_radius or .85))


class WidePose:
    """Test a measured ground-plane warp on real wide pixels and native motion.

    Track only textured drivable ground. Prediction uses C3X speed / yaw and
    actual exposure intervals. No steering signal, vehicle box, lead or range
    value can establish projection readiness.
    """

    def __init__(self, profile):
        if not isinstance(profile, dict):
            profile = json.loads(Path(profile).read_bytes())
        self.sensor = profile.get("sensor")
        self.base = Calibration(**profile["wide"])
        self.approved = approved_wide(profile) is not None
        self.reset()

    def reset(self):
        self.last = self.anchor = self.projector = None
        self.travel = 0.
        self.orientation = np.eye(3)
        self.shift = np.zeros(3)
        self.checked_ns = self.count = self.matches = 0
        self.residual = self.radius = 0.
        self.reason = "waiting_live_pose" if self.approved else "profile_unapproved"

    def _drop(self, reason):
        self.reset()
        self.reason = reason
        return None

    @property
    def ready(self):
        return self.reason is None and self.projector is not None

    def report(self):
        return dict(approved=self.approved, ready=self.ready, reason=self.reason,
                    matches=self.matches, checks=self.count, residual_px=round(self.residual, 3),
                    radius=round(self.radius, 3), camera="wide")

    def _new_anchor(self, gray, drive, camera, stamp):
        import cv2
        self.anchor = None
        self.travel = 0.
        self.next_check = .40
        self.orientation = np.eye(3)
        self.shift.fill(0.)
        h, w = gray.shape
        # Restrict corner detection to the projected ground band. Exclude
        # the dashboard, hood and sky also from the feature detector itself.
        # On the approved 640-wide K5 stream, the windscreen reflection
        # and near bonnet contaminate flow below the useful road band.
        # Use interior points and keep room for a forward consistency check.
        x, y = w//4, h//2 - 1
        region = drive[y:y+21, x:x+w//2]
        if cv2.countNonZero(region) < 400:
            return
        points = cv2.goodFeaturesToTrack(gray[y:y+21, x:x+w//2], 150, .005, 2.75, mask=region, blockSize=3)
        if points is None:
            return
        uv = points.reshape(-1, 2)
        uv += (x, y)
        xy = camera.ground(uv, (w, h))
        keep = (xy[:, 0] >= 3.) & (xy[:, 0] <= 18.) & (abs(xy[:, 1]) <= 8.)
        if keep.sum() >= 10:
            self.anchor = gray[150:310, 112:528], uv[keep], xy[keep], stamp

    def _check(self, gray, drive, camera, stamp):
        import cv2
        previous, uv, ground, _ = self.anchor
        h, w = gray.shape
        xyz = np.column_stack((ground, np.zeros(len(ground))))
        moved = (xyz - self.shift) @ self.orientation
        predicted = camera.pixels(moved, (w, h))
        valid = np.isfinite(predicted).all(1) & (moved[:, 0] >= 2.8)
        if valid.sum() < 10:
            return None
        old, expect = uv[valid], predicted[valid]
        patch = gray[150:310, 112:528]
        shift = np.array([112., 150.], np.float32)
        new, ok, _ = cv2.calcOpticalFlowPyrLK(previous, patch, old-shift, None, winSize=(13, 13), maxLevel=1)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(patch, previous, new, None, winSize=(13, 13), maxLevel=1)
        new += shift
        back += shift
        good = ((ok.ravel() == 1) & (back_ok.ravel() == 1) & (np.linalg.norm(back-old, axis=1) < .65) &
                np.isfinite(new).all(1) & (new >= 1.).all(1) & (new < [w-1, h-1]).all(1))
        i = np.flatnonzero(good)
        pixels = np.rint(new[i]).astype(int)
        i = i[(drive[pixels[:, 1], pixels[:, 0]] != 0) & (new[i,1] <= h//2+22)]
        if len(i) < 10:
            return None
        err = np.linalg.norm(new[i] - expect[i], axis=1)
        residual = float(np.median(err))
        inliers = err < 2.5
        matches = int(inliers.sum())
        if residual > 1.6 or matches < .75 * len(i):
            return False
        used = i[inliers]
        pts = new[used]
        # Require spread and parallax. A single moving object or a stationary
        # patch must never qualify the entire lens.
        if (matches < 10 or np.ptp(pts[:, 0]) < 55. or np.ptp(pts[:, 1]) < 9. or
                np.median(np.linalg.norm(old[used]-pts, axis=1)) < 2.):
            return None
        ray = (pts * (np.asarray(camera.image_size) / (w, h)) - camera.K[:2, 2]) / (
            camera.K[0, 0], camera.K[1, 1])
        support = float(np.partition(np.linalg.norm(ray, axis=1), -3)[-3])
        bound = min(camera.max_radius, support + .035)
        if not self.count:
            self.radius = bound
        else:
            self.radius = min(bound, self.previous_radius)
        self.matches, self.residual = matches, residual
        self.previous_radius = bound
        self.count += 1
        self.checked_ns = stamp
        return True

    def update(self, frame, model, drive):
        import cv2
        stamp = frame.capture_ns
        if not self.approved:
            return self._drop("profile_unapproved")
        if not model.can_valid or not model.mount or not model.calibrated or model.sensor != self.sensor:
            return self._drop("waiting_live_pose")
        camera = live_projection(self.base, model)
        if camera is None:
            return self._drop("mount_changed")
        image = frame.image
        if (frame.camera != "wide" or image.shape[:2] not in ((400, 640), (402, 640)) or
                drive.shape != image.shape[:2] or drive.dtype != np.uint8):
            return self._drop("camera_geometry")
        if self.last:
            prev, ts = self.last
            gap = model.wide_frame_id-prev.wide_frame_id
            if ((model.session, model.model_id) != (prev.session, prev.model_id) or
                    gap != model.model_frame_id-prev.model_frame_id or
                    max(abs(a-b) for a,b in zip(prev.mount, model.mount)) > .008):
                self.reset()
            elif gap == 2 and 80_000_000 <= stamp-ts <= 120_000_000 and self.ready:
                # One auxiliary slot may be skipped for the native GPU. Only
                # preserve a completed camera check up to its original expiry.
                # Never integrate an unobserved interval or keep a guide.
                self.anchor = None
            elif gap != 1 or not 30_000_000 <= stamp-ts <= 80_000_000:
                self.reset()
        if self.checked_ns and stamp-self.checked_ns > 750_000_000:
            self.reset()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if (not model.camera_motion or abs(model.camera_motion[0]-model.speed_mps) > 1.5 or
                abs(model.camera_motion[1]) > 2.5 or abs(model.camera_motion[2]) > 1. or
                abs(model.camera_motion[5]-model.yaw_rate) > .05):
            self._drop("motion_unavailable")
            return camera
        if self.last and self.anchor:
            prev, ts = self.last
            dt = (stamp-ts) * 1e-9
            step = .5 * (np.asarray(prev.camera_motion)+model.camera_motion) * dt
            self.travel += step[0]
            self.shift += self.orientation @ cv2.Rodrigues(step[3:]*.5)[0] @ step[:3]
            self.orientation = self.orientation @ cv2.Rodrigues(step[3:])[0]
            age = stamp-self.anchor[3]
            # Limit each feature track to 700 ms even when the previous
            # attempt could not measure enough motion on a slow launch.
            max_track_ns = 700_000_000
            if age > max_track_ns:
                self.anchor = None
            elif self.travel >= self.next_check:
                checked = self._check(gray, drive, camera, stamp)
                if checked is False:
                    return self._drop("projection_drift")
                # On a slow launch 40 cm can yield less than two pixels
                # of parallax. Retain the very same continuous observation
                # until enough travel, never duplicate a successful check.
                if checked is None and age < max_track_ns and self.travel < .68:
                    self.next_check = self.travel + .10
                else:
                    self.anchor = None
        if self.anchor is None:
            self._new_anchor(gray, drive, camera, stamp)
        self.last = model, stamp
        if self.count >= 2 and self.radius >= .20:
            self.reason = None
            self.projector = replace(camera, max_radius=self.radius)
        else:
            self.reason = "checking_wide_motion"
            self.projector = None
        return camera
