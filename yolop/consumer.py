"""Authoritative comma-side final guard; use only this module to apply assistance."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .adjacent import LIMITED_DECEL_MPS2, LIMITED_SOURCES, limited_expiry
from .data import finite
from .planning import control_hold
from .protocol import atomic_json


def validate_result(result, model, cfg, now_ns):
    if not isinstance(result, dict) or type(result.get("version")) is not int or result.get("version") != 1:
        raise ValueError("invalid result version")
    identities = ("session", "model_id", "model_frame_id", "road_frame_id", "wide_frame_id", "timestamp_ns")
    if any(type(result.get(k)) is not type(getattr(model, k)) or result.get(k) != getattr(model, k) for k in identities):
        raise ValueError("result/model identity mismatch")
    if not 0 <= now_ns - model.timestamp_ns <= cfg.max_source_age_ms * 1_000_000:
        raise ValueError("result expired")
    if (type(result.get("max_cutin_speed_kph")) is not int or
            result.get("max_cutin_speed_kph") != cfg.max_cutin_speed_kph or result.get("control_enabled") is not cfg.control_enabled):
        raise ValueError("settings mismatch")
    if "hold" not in result or (result["hold"] is not None and (not isinstance(result["hold"], str) or not result["hold"])):
        raise ValueError("invalid hold")
    if model.standstill_reference and (result["hold"] is None or result.get("accel_limit_mps2") is not None
                                       or result.get("path_correction") is not None or result.get("control_cutins")):
        raise ValueError("control on standstill reference")
    if result.get("calibrated_projection") is not True and not result["hold"]:
        raise ValueError("projection not verified")
    r, w = result.get("road_capture_ns"), result.get("wide_capture_ns")
    if not all(type(t) is int and 0 <= now_ns - t <= cfg.max_source_age_ms * 1_000_000 for t in (r, w)):
        raise ValueError("camera expiry")
    if abs(r - w) > cfg.max_pair_skew_ms * 1_000_000:
        raise ValueError("camera skew")
    main = r if model.main_camera == "road" else w
    if ((model.road_frame_id if model.main_camera == "road" else model.wide_frame_id) != model.model_frame_id or
            cfg.model_main_camera != model.main_camera or abs(main - model.timestamp_ns) > cfg.max_model_skew_ms * 1_000_000):
        raise ValueError("model skew")
    a = result.get("accel_limit_mps2")
    if a is not None and (not finite(a) or not -cfg.max_deceleration_mps2 <= a <= 0):
        raise ValueError("invalid acceleration limit")
    source = result.get("cutin_source")
    if source in LIMITED_SOURCES:
        events = result.get("control_cutins")
        if (a is None or a < -LIMITED_DECEL_MPS2 or not isinstance(events,list) or len(events) != 1 or
                not isinstance(events[0],dict) or not isinstance(events[0].get("evidence"),dict) or
                events[0]["evidence"].get("source") != source or result["hold"] is not None or
                model.radar_fault or abs(model.yaw_rate) > .15):
            raise ValueError("invalid limited request")
        expiry = limited_expiry(events[0]["evidence"],model,cfg)
        if now_ns > expiry or ("single_sensor_until_ns" in result and
                              (type(result["single_sensor_until_ns"]) is not int or
                               result["single_sensor_until_ns"] != expiry)):
            raise ValueError("expired limited request")
    elif source not in (None, "dual") or "single_sensor_until_ns" in result:
        raise ValueError("invalid request source")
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
        self.last_limit = None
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
        if not finite(before) or path.shape != (len(model.path_y),) or not np.isfinite(path).all():
            raise ValueError("invalid native plan")
        reason = control_hold(model, self.cfg, True)
        if result is None:
            result = self.read(model, now_ns)
        try:
            if result is not None:
                validate_result(result, model, self.cfg, now_ns)
                if (result.get("cutin_source") in LIMITED_SOURCES and
                        (result.get("adjacent_verified") is not True or "single_sensor_until_ns" not in result)):
                    raise ValueError("limited request not verified by relay")
        except (ValueError, TypeError, KeyError):
            result = None
        if result is None:
            reason = reason or "missing_or_invalid_result"
        elif result.get("hold"):
            reason = reason or result["hold"]
        after, lateral = before, False
        if reason is None:
            limit = result.get("accel_limit_mps2")
            if (limit is not None and self.cfg.cutin_enabled and model.long_active and not model.lane_change and model.turn == "none" and
                    self.cfg.cutin_speed_ok(model.speed_mps)):
                dt = (now_ns - self.last_at) / 1e9 if self.last_at else .05
                previous = self.last_limit if self.last_limit is not None and 0 < dt <= .2 else model.a_ego
                # Enforce jerk again at the consumer even if a remote result is malformed.
                change = self.cfg.max_jerk_mps3 * min(max(dt, 0.), .1)
                bounded = max(-self.cfg.max_deceleration_mps2, float(np.clip(limit, previous-change, previous+change)))
                if result.get("cutin_source") in LIMITED_SOURCES:
                    bounded = max(bounded, -LIMITED_DECEL_MPS2)
                after = min(before, bounded)
                self.last_limit = after if after < before else None
            else:
                self.last_limit = None
            correction = result.get("path_correction")
            if (correction and self.cfg.turn_enabled and model.lateral_active and not model.lane_change and
                    model.route_confidence >= .8 and model.speed_mps * 3.6 <= self.cfg.max_turn_speed_kph):
                path += np.asarray(correction["delta_y"])
                lateral = bool(np.any(np.asarray(correction["delta_y"]) != 0))
        else:
            self.last_limit = None
        self.last_at = now_ns
        application = {"timestamp_ns": now_ns, "source_timestamp_ns": model.timestamp_ns,
                       "session": model.session, "model_frame_id": model.model_frame_id,
                       "longitudinal_applied": after < before, "lateral_applied": lateral,
                       "native_accel": before, "final_accel": after, "hold": reason}
        if self.application_path:
            atomic_json(self.application_path, application)
        return after, path, application
