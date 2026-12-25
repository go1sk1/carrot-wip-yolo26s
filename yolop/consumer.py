"""Authoritative comma-side final guard; use only this module to apply assistance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .data import finite
from .planning import control_hold
from .protocol import atomic_json


def validate_result(result, model, cfg, now_ns):
    if not isinstance(result, dict) or result.get("version") != 1:
        raise ValueError("invalid result version")
    identities = ("session", "model_id", "model_frame_id", "road_frame_id", "wide_frame_id", "timestamp_ns")
    if any(result.get(k) != getattr(model, k) for k in identities):
        raise ValueError("result/model identity mismatch")
    if not 0 <= now_ns - model.timestamp_ns <= cfg.max_source_age_ms * 1_000_000:
        raise ValueError("result expired")
    if result.get("max_cutin_speed_kph") != cfg.max_cutin_speed_kph or result.get("control_enabled") != cfg.control_enabled:
        raise ValueError("settings mismatch")
    r, w = result.get("road_capture_ns"), result.get("wide_capture_ns")
    if not all(type(t) is int and 0 <= now_ns - t <= cfg.max_source_age_ms * 1_000_000 for t in (r, w)):
        raise ValueError("camera expiry")
    if abs(r - w) > cfg.max_pair_skew_ms * 1_000_000:
        raise ValueError("camera skew")
    main = r if model.main_camera == "road" else w
    if abs(main - model.timestamp_ns) > cfg.max_model_skew_ms * 1_000_000:
        raise ValueError("model skew")
    a = result.get("accel_limit_mps2")
    if a is not None and (not finite(a) or not -cfg.max_deceleration_mps2 <= a <= 0):
        raise ValueError("invalid acceleration limit")
    correction = result.get("path_correction")
    if correction is not None:
        if not isinstance(correction, dict) or correction.get("turn") != model.turn or model.turn == "none":
            raise ValueError("turn mismatch")
        x, delta = correction.get("x"), correction.get("delta_y")
        if (not isinstance(x, list) or not isinstance(delta, list) or len(x) != len(model.path_x) or
                len(delta) != len(x) or not finite(*x, *delta) or
                not np.allclose(x, model.path_x, atol=1e-6) or max(map(abs, delta), default=0) > cfg.max_turn_correction_m):
            raise ValueError("invalid path correction")
    return result


class Consumer:
    def __init__(self, cfg, result_path="/dev/shm/yolop-result.json", application_path="/dev/shm/yolop-application.json"):
        self.cfg, self.path = cfg, Path(result_path)
        self.application_path = Path(application_path) if application_path else None
        self.last_limit = 0.
        self.last_at = 0

    def read(self, model, now_ns):
        try:
            with self.path.open("rb") as f:
                data = f.read(65537)
            if len(data) > 65536:
                raise ValueError("result too large")
            return validate_result(json.loads(data), model, self.cfg, now_ns)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return None

    def apply(self, native_accel, native_path_y, model, now_ns, result=None):
        """Return bounded planner outputs. Never publish CAN or replace the driving model."""
        before = float(native_accel)
        path = np.asarray(native_path_y, dtype=float).copy()
        if not finite(before) or len(path) != len(model.path_y) or not np.isfinite(path).all():
            raise ValueError("invalid native plan")
        reason = control_hold(model, self.cfg, True)
        if result is None:
            result = self.read(model, now_ns)
        try:
            if result is not None:
                validate_result(result, model, self.cfg, now_ns)
        except (ValueError, TypeError, KeyError):
            result = None
        if result is None:
            reason = reason or "missing_or_invalid_result"
        elif result.get("hold"):
            reason = reason or result["hold"]
        after, lateral = before, False
        if reason is None:
            limit = result.get("accel_limit_mps2")
            if (limit is not None and self.cfg.cutin_enabled and model.long_active and not model.lane_change and
                    model.speed_mps * 3.6 <= self.cfg.max_cutin_speed_kph):
                dt = (now_ns - self.last_at) / 1e9 if self.last_at else .05
                previous = self.last_limit if self.last_at and 0 < dt <= .2 else model.a_ego
                # Enforce jerk again at the consumer even if a remote result is malformed.
                self.last_limit = float(np.clip(limit, previous - self.cfg.max_jerk_mps3 * min(dt, .1),
                                                previous + self.cfg.max_jerk_mps3 * min(dt, .1)))
                after = min(before, self.last_limit)
            else:
                self.last_limit = 0.
            correction = result.get("path_correction")
            if (correction and self.cfg.turn_enabled and model.lateral_active and not model.lane_change and
                    model.route_confidence >= .8 and model.speed_mps * 3.6 <= self.cfg.max_turn_speed_kph):
                path += np.asarray(correction["delta_y"])
                lateral = bool(np.any(np.asarray(correction["delta_y"]) != 0))
        else:
            self.last_limit = 0.
        self.last_at = now_ns
        application = {"timestamp_ns": now_ns, "source_timestamp_ns": model.timestamp_ns,
                       "session": model.session, "model_frame_id": model.model_frame_id,
                       "longitudinal_applied": after < before, "lateral_applied": lateral,
                       "native_accel": before, "final_accel": after, "hold": reason}
        if self.application_path:
            atomic_json(self.application_path, application)
        return after, path, application

