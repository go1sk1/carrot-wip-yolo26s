"""Strict lateral-only contract shared by the relay and native planner."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .config import WIRE_VERSION
from .data import finite
from .planning import MODES, compatible, control_hold, candidate_hold, limits, path_window
from .protocol import atomic_json

_FIELDS = frozenset("""
version session model_id model_frame_id road_frame_id wide_frame_id timestamp_ns
road_capture_ns wide_capture_ns control_enabled turn_enabled calibration
calibrated_projection alignment guide guide_reason turn hold path_correction
processing_ms prefetch_ms sequence relay_id always_lateral context
""".split())


def validate_result(result, model, cfg, now_ns):
    if (not isinstance(result, dict) or set(result) - _FIELDS or
            type(result.get("version")) is not int or result["version"] != WIRE_VERSION):
        raise ValueError("invalid turn packet")
    identities = ("session", "model_id", "model_frame_id", "road_frame_id", "wide_frame_id", "timestamp_ns")
    if any(type(result.get(k)) is not type(getattr(model, k)) or result.get(k) != getattr(model, k) for k in identities):
        raise ValueError("result/model identity mismatch")
    if not 0 <= now_ns - model.timestamp_ns <= cfg.max_source_age_ms * 1_000_000:
        raise ValueError("result expired")
    context = result.get("context")
    # Older peers can send a negative acknowledgement. It never counts as
    # a confirmation, never gives the receiver an executable candidate.
    if context is None and "context" not in result and (
            not model.evaluation_only or (result.get("path_correction") is None and
                                 result.get("hold") not in (None, "confirming_guide", "native_centered"))):
        context = list(model.context)
    if (not isinstance(context, list) or len(context) != 3 or
            any(a is not b for a, b in zip(context, model.context)) or
            result.get("turn") != model.direction or result.get("always_lateral", False) is not model.always_lateral or
            result.get("control_enabled") is not cfg.control_enabled or
            result.get("turn_enabled") is not cfg.turn_enabled):
        raise ValueError("turn or settings mismatch")
    r, w = result.get("road_capture_ns"), result.get("wide_capture_ns")
    if not all(type(t) is int and 0 <= now_ns - t <= cfg.max_source_age_ms * 1_000_000 for t in (r, w)):
        raise ValueError("camera expiry")
    if abs(r - w) > cfg.max_pair_skew_ms * 1_000_000:
        raise ValueError("camera skew")
    if (model.road_frame_id != model.model_frame_id or cfg.model_main_camera != model.main_camera or
            abs(r - model.timestamp_ns) > cfg.max_model_skew_ms * 1_000_000):
        raise ValueError("model skew")
    hold = result["hold"]
    correction = result["path_correction"]
    if hold is not None:
        if not isinstance(hold, str) or not hold or correction is not None:
            raise ValueError("invalid hold")
        if hold not in ("confirming_guide", "native_centered"):
            return result
    # Confirmation-only messages count toward authorization on the C3X.
    # Apply the exact same projection and evidence checks to them.
    alignment, guide = result.get("alignment"), result.get("guide")
    if (candidate_hold(model, cfg, result.get("calibrated_projection") is True) or
            not isinstance(alignment, dict) or alignment.get("approved") is not True or
            alignment.get("ready") is not True or alignment.get("camera") != "wide" or alignment.get("reason") or
            type(alignment.get("checks")) is not int or alignment["checks"] < 2 or
            not finite(alignment.get("radius"), alignment.get("residual_px")) or
            not .20 <= alignment["radius"] <= .85 or not 0. <= alignment["residual_px"] <= 1.6 or
            not isinstance(result.get("calibration"), dict) or set(result["calibration"]) != {"wide"} or
            not result["calibration"]["wide"] or not model.mount or not model.camera_motion or
            abs(model.camera_motion[0]-model.speed_mps) > 1.5 or abs(model.camera_motion[1]) > 2.5 or
            abs(model.camera_motion[2]) > 1. or abs(model.camera_motion[5]-model.yaw_rate) > .05 or
            not isinstance(guide, dict) or result.get("guide_reason") is not None):
        raise ValueError("unverified wide projection")
    if guide.get("mode") not in MODES or (model.turn == "none" and guide["mode"] != "virtual"):
        raise ValueError("invalid mode")
    cap, _, extra, bands, confidence = limits(model, guide["mode"])
    if (type(guide.get("bands")) is not int or not bands <= guide["bands"] <= 21 or
            not finite(*(guide.get(k) for k in ("confidence", "start", "end", "width", "offset"))) or
            not confidence <= guide["confidence"] <= 1. or not 2.6 <= guide["width"] <= 4.25 or
            not 1. <= guide["start"] < guide["end"] <= 30. or abs(guide["offset"]) > .7):
        raise ValueError("guide evidence")
    if hold is not None:
        return result
    if (not isinstance(correction, dict) or set(correction) != {"turn","x","delta_y","mode","confirmed"} or
            correction["turn"] != model.direction or correction["mode"] != guide["mode"] or
            type(correction["confirmed"]) is not int or correction["confirmed"] < cfg.turn_confirm_frames+extra):
        raise ValueError("turn mismatch")
    x, delta = correction.get("x"), correction.get("delta_y")
    if (not isinstance(x, list) or not isinstance(delta, list) or len(x) != len(model.path_x) or
            len(delta) != len(x) or not finite(*x, *delta) or tuple(x) != model.path_x or
            not .002 <= max(map(abs, delta), default=0.) <= min(cfg.max_turn_correction_m, cap)):
        raise ValueError("invalid path correction")
    xs, ys, dy = np.asarray(x), np.asarray(model.path_y), np.asarray(delta)
    valid = (xs >= max(5., guide["start"])) & (xs <= guide["end"])
    window = path_window(xs, max(5., guide["start"]), guide["end"])
    if (window is None or np.any(dy[~valid]) or
            not compatible(model, xs[window], ys[window], (ys+dy)[window])):
        raise ValueError("native path disagrees")
    return result


class Consumer:
    def __init__(self, cfg, result_path="/dev/shm/yolop-result.json", application_path="/dev/shm/yolop-application.json"):
        self.cfg, self.path = cfg, Path(result_path)
        self.application_path = Path(application_path) if application_path else None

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
        """Leave native acceleration untouched, even for old or malformed packets."""
        before = float(native_accel)
        path = np.asarray(native_path_y, dtype=float).copy()
        if not finite(before) or path.shape != (len(model.path_y),) or not np.isfinite(path).all():
            raise ValueError("invalid native plan")
        reason = control_hold(model, self.cfg, True)
        lateral, mode = False, None
        if result is None:
            result = self.read(model, now_ns)
        try:
            validate_result(result, model, self.cfg, now_ns)
            reason = reason or result["hold"]
            if not np.allclose(path, model.path_y, rtol=0., atol=.10):
                reason = "native_path_disagrees"
            if reason is None:
                change = result["path_correction"]
                path += np.asarray(change["delta_y"])
                mode, lateral = change["mode"], True
        except (TypeError, ValueError, KeyError, OverflowError):
            reason = reason or "missing_or_invalid_result"
        application = {"timestamp_ns": now_ns, "source_timestamp_ns": model.timestamp_ns,
                       "session": model.session, "model_frame_id": model.model_frame_id,
                       "longitudinal_applied": False, "lateral_applied": lateral, "mode": mode,
                       "native_accel": before, "final_accel": before, "hold": reason}
        if self.application_path:
            atomic_json(self.application_path, application)
        return before, path, application
