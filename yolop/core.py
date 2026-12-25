from __future__ import annotations

import time
from dataclasses import asdict

from .cutin import CutInDetector
from .planning import Longitudinal, TurnCorrector, control_hold
from .profile import Profiler
from .sync import SyncError, validate_pair
from .tracking import Tracker
from .vision import fuse_detections, fuse_lanes


class Pipeline:
    def __init__(self, cfg, perception):
        self.cfg, self.perception = cfg, perception
        self.tracker = Tracker(cfg.track_timeout_ms)
        self.cutin = CutInDetector(cfg)
        self.longitudinal, self.turn = Longitudinal(cfg), TurnCorrector(cfg)
        self.profiler = Profiler()
        self.session, self.last_ns, self.model_id = None, 0, None

    def reset(self):
        self.tracker.clear()
        self.cutin.clear()
        self.longitudinal.reset()
        self.turn.reset()

    def process(self, pair, source_now_ns, elapsed_ns=lambda: 0):
        m, c = pair.model, self.cfg
        validate_pair(pair, source_now_ns + elapsed_ns(), c)
        if self.session != m.session or self.model_id != m.model_id:
            self.reset()
            self.session, self.last_ns, self.model_id = m.session, 0, m.model_id
        if m.timestamp_ns <= self.last_ns:
            raise SyncError("duplicate_or_reordered_model")
        dt = (m.timestamp_ns - self.last_ns) / 1e9 if self.last_ns else .05
        if dt > c.track_timeout_ms / 1000:
            self.reset()
        self.last_ns = m.timestamp_ns
        start = time.monotonic_ns()
        with self.profiler.stage("road_inference_and_postprocess"):
            road = self.perception.infer(pair.road, m)
        with self.profiler.stage("wide_inference_and_postprocess"):
            wide = self.perception.infer(pair.wide, m)
        # Expiry is checked again after GPU work. Jetson and comma clocks are never subtracted.
        validate_pair(pair, source_now_ns + elapsed_ns(), c)
        with self.profiler.stage("fusion_tracking_planning"):
            lane = fuse_lanes(road["lane"], wide["lane"])
            detections = fuse_detections(road["detections"], wide["detections"])
            calibrations = self.perception.calibrations
            calibrated = all(calibrations[k].validated for k in ("road", "wide"))
            hold = control_hold(m, c, calibrated)
            tracks = self.tracker.update(detections, m.timestamp_ns, m.speed_mps, m.yaw_rate)
            events = self.cutin.update(tracks, lane, m)
            if hold or m.lane_change:
                self.reset()
                events = []
            limit = self.longitudinal.update(events, m, dt, hold is None and c.cutin_enabled and not m.lane_change)
            correction = self.turn.update(wide["lane"], m, dt, hold is None)
        result = {
            "version": 1, "session": m.session, "model_id": m.model_id,
            "model_frame_id": m.model_frame_id, "road_frame_id": m.road_frame_id,
            "wide_frame_id": m.wide_frame_id, "timestamp_ns": m.timestamp_ns,
            "road_capture_ns": pair.road.capture_ns, "wide_capture_ns": pair.wide.capture_ns,
            "control_enabled": c.control_enabled, "max_cutin_speed_kph": c.max_cutin_speed_kph,
            "calibration": {k: calibrations[k].revision for k in ("road", "wide")},
            "hold": hold, "accel_limit_mps2": limit, "path_correction": correction,
            "cutins": [asdict(e) for e in events], "tracks": [asdict(t) for t in tracks],
            "processing_ms": (time.monotonic_ns() - start) / 1e6,
        }
        return result, {"road": road, "wide": wide}
