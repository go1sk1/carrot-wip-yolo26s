from __future__ import annotations

import time
from dataclasses import asdict, replace

from .adjacent import LIMITED_SOURCES, limited_expiry
from .continuity import context
from .cutin import CutInDetector, select_requests
from .planning import Longitudinal, TurnCorrector, control_hold
from .profile import Profiler
from .sync import SyncError, validate_pair
from .tracking import Tracker
from .vision import fuse_detections, fuse_lanes


class Pipeline:
    def __init__(self, cfg, perception, *, continuity=True):
        self.cfg, self.perception = cfg, perception
        self.tracker = Tracker(cfg.track_timeout_ms)
        self.cutin = CutInDetector(cfg,continuity)
        self.control_cutin = CutInDetector(cfg,continuity)
        self.longitudinal, self.turn = Longitudinal(cfg), TurnCorrector(cfg)
        self.profiler = Profiler()
        self.alignment = getattr(perception, "alignment", None)
        self.session, self.last_ns, self.model_id = None, 0, None

    def reset(self, *, keep_alignment=False):
        self.tracker.clear()
        self.cutin.clear()
        self.control_cutin.clear()
        self.longitudinal.reset()
        self.turn.reset()
        if self.alignment is not None and not keep_alignment:
            self.alignment.reset()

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
            # AutoAlignment rechecks both ends of a standstill gap and
            # withdraws every coefficient before considering raw samples.
            self.reset(keep_alignment=.25 < dt <= .50 and m.speed_mps <= .10)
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
            calibrations = self.perception.calibrations
            previous = tuple(calibrations.values())
            calibrated = (self.alignment.observe(pair, {"road": road, "wide": wide}) if self.alignment else
                          all(calibrations[k].validated for k in ("road", "wide")))
            conflicts = self.alignment.conflicts if self.alignment else ()
            detections = fuse_detections(road["detections"], wide["detections"])
            if m.standstill_reference or any(old is not new for old, new in zip(previous, calibrations.values())):
                # Neither static calibration samples nor a coordinate change
                # can start or extend a vehicle motion track.
                self.tracker.clear()
                self.cutin.clear()
                self.control_cutin.clear()
                self.longitudinal.reset()
                detections = []
            hold = control_hold(m, c, calibrated)
            tracks = self.tracker.update(detections, m.timestamp_ns, m.speed_mps, m.yaw_rate)
            if m.standstill_reference or not calibrated or m.lane_change or not m.path_usable:
                self.cutin.clear()
                events = []
            else:
                events = self.cutin.update(tracks, lane, m, conflicts)
            observations = None
            if hold or m.lane_change or not m.long_active or m.turn != "none":
                self.control_cutin.clear()
                self.longitudinal.reset()
                authorized = []
            else:
                authorized = select_requests(self.control_cutin.update(tracks, lane, m, conflicts))
                if self.control_cutin.continuity and self.control_cutin.history:
                    observations = context(lane, tracks)
                if authorized and authorized[0].evidence["source"] in LIMITED_SOURCES:
                    if (not observations or
                            source_now_ns + elapsed_ns() > limited_expiry(authorized[0].evidence,m,c)):
                        authorized = []
            if self.alignment and calibrated:
                # Range-only refinement comes after crossing detection. The
                # tracker retains its unmodified positions for the next velocity.
                refined = self.alignment.model_range.adjust_tracks(tracks)
                if refined is not tracks:
                    distances = {t.id: t.x for t in refined}
                    def adjust(e):
                        if e.evidence["source"] in LIMITED_SOURCES:
                            return e
                        return replace(e, distance_m=distances.get(e.track_id,e.distance_m))
                    events = [adjust(e) for e in events]
                    authorized = [adjust(e) for e in authorized]
                    tracks = refined
            if hold or m.lane_change:
                self.turn.reset()
            limit = self.longitudinal.update(authorized, m, dt, hold is None and c.cutin_enabled and not m.lane_change)
            correction = self.turn.update(wide["lane"], m, dt, hold is None)
            visible = [t for t in tracks if t.id in self.cutin.visible]
            for view in (road,wide):
                view["adjacent_detections"] = [d for d in view["detections"]
                                                if any(abs(d.x-t.x) <= max(1.5,.1*t.x) and
                                                       abs(d.y-t.y) <= .65 for t in visible)]
        result = {
            "version": 1, "session": m.session, "model_id": m.model_id,
            "model_frame_id": m.model_frame_id, "road_frame_id": m.road_frame_id,
            "wide_frame_id": m.wide_frame_id, "timestamp_ns": m.timestamp_ns,
            "road_capture_ns": pair.road.capture_ns, "wide_capture_ns": pair.wide.capture_ns,
            "control_enabled": c.control_enabled, "max_cutin_speed_kph": c.max_cutin_speed_kph,
            "calibration": {k: calibrations[k].revision for k in ("road", "wide")},
            "calibrated_projection": calibrated,
            "lane_confidence": {k: float(v["lane"].confidence) if v["lane"] else 0.
                                for k, v in (("road", road), ("wide", wide))},
            "hold": hold, "accel_limit_mps2": limit, "path_correction": correction,
            "cutins": [asdict(e) for e in events], "tracks": [asdict(t) for t in visible],
            "control_cutins": [asdict(e) for e in authorized] if limit is not None else [],
            "cutin_source": authorized[0].evidence["source"] if limit is not None else None,
            "processing_ms": (time.monotonic_ns() - start) / 1e6,
        }
        if observations is not None:
            result["cutin_context"] = observations
        if self.alignment:
            result["alignment"] = self.alignment.report()
        return result, {"road": road, "wide": wide}
