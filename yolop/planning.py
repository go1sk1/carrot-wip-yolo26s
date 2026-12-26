"""Native-model-relative turn residuals. No longitudinal channel."""
from __future__ import annotations

import numpy as np


# (maximum lateral displacement, maximum blend, extra confirmation frames,
#  minimum sections, minimum guide confidence)
MODES = {"both": (.35, .25, 0, 5, .70),
         "left": (.18, .15, 1, 6, .75),
         "right": (.18, .15, 1, 6, .75),
         "virtual": (.10, .10, 2, 8, .86)}


def _common_hold(model, cfg, calibration_ok):
    if not cfg.control_enabled or not cfg.turn_enabled:
        return "disabled"
    if model.standstill_reference:
        return "standstill_reference"
    if not model.path_usable:
        return "model_path_invalid"
    if not model.can_valid or not model.calibrated or not calibration_ok:
        return "calibration_or_vehicle_invalid"
    if not (model.active or model.always_lateral) or not model.lateral_active or model.gear != "drive":
        return "inactive"
    if (model.brake_pressed or model.steering_pressed or
            (model.steering_torque is not None and abs(model.steering_torque) >= 150.)):
        return "driver_override"
    if model.lane_change or model.turn_intent == "lane_change":
        return "lane_change"
    if model.turn_intent == "conflict":
        return "turn_conflict"
    return None


def control_hold(model, cfg, calibration_ok):
    held = _common_hold(model, cfg, calibration_ok)
    if held:
        return held
    if model.gas_pressed:
        return "driver_override"
    if not 2. <= model.speed_mps <= cfg.max_turn_speed_kph / 3.6:
        return "turn_speed"
    if model.turn == "none" or model.route_confidence < .8:
        return "turn_not_confirmed"
    return None


def native_bend(model, direction):
    """Require a sustained same-way change in heading, not a lateral shift."""
    sign = 1 if direction == "left" else -1
    if (direction not in ("left", "right") or not model.path_usable or
            model.path_x[0] > 1. or model.path_x[-1] < 12. or
            not .025 <= sign*model.yaw_rate <= .65 or len(model.camera_motion) != 6 or
            not .015 <= sign*model.camera_motion[5] <= .65 or
            abs(model.camera_motion[5] - model.yaw_rate) > .05):
        return False
    # Sample at fixed distance intervals so a dense, slow start cannot
    # dominate the shape check. A parallel exit or a return bend vetoes it.
    end = min(float(model.path_x[-1]), 24.)
    x = np.linspace(1., end, 13)
    y = sign*np.interp(x, model.path_x, model.path_y)
    heading = np.arctan2(np.diff(y), np.diff(x))
    bend = np.diff(heading)
    return bool(np.min(heading) >= -.035 and np.min(bend) >= -.035 and
                np.max(np.maximum.accumulate(heading)-heading) <= .055 and
                np.mean(heading[-2:])-np.mean(heading[:2]) >= .21 and
                np.mean(heading[-2:]) >= .26 and np.count_nonzero(bend > .008) >= 5)


def assessment_hold(model, cfg, calibration_ok):
    """Assess the residual without inferring turn direction from a pedal or lamp."""
    held = _common_hold(model, cfg, calibration_ok)
    if held:
        return held
    if model.steering_torque is None or abs(model.steering_torque) >= 100.:
        return "driver_override"
    if model.gas_pressed and (not model.always_lateral or model.long_active or model.active):
        return "driver_override"
    if not 1. <= model.speed_mps <= cfg.max_turn_speed_kph / 3.6:
        return "turn_speed"
    if not -2. <= model.a_ego <= 2.:
        return "vehicle_intervention"
    if model.indicator == "none" or model.turn_intent != model.indicator:
        return "turn_conflict" if model.turn_intent == "conflict" else "turn_not_confirmed"
    if model.turn != "none" and (model.route_confidence < .8 or model.turn != model.indicator):
        return "turn_conflict"
    if not native_bend(model, model.indicator):
        return "native_path_disagrees"
    return None


def candidate_hold(model, cfg, calibration_ok):
    if model.evaluation_only:
        return assessment_hold(model, cfg, calibration_ok)
    return control_hold(model, cfg, calibration_ok)


def limits(model, mode):
    cap, gain, extra, bands, confidence = MODES[mode]
    if model.evaluation_only:
        return min(cap, .05), min(gain, .08), max(extra, 2), max(bands, 8), max(confidence, .86)
    return MODES[mode]


def follows_turn(x, y, direction, minimum_bend=.012):
    if direction not in ("left", "right") or len(x) < 5:
        return False
    sign = 1 if direction == "left" else -1
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.min(np.diff(x)) < .1:
        return False
    angle = np.arctan2(np.diff(y), np.diff(x))
    ds = np.hypot(np.diff(y), np.diff(x))
    curve = np.diff(angle) * 2. / (ds[1:] + ds[:-1])
    return bool(sign*(y[-1]-y[0]) > .1 and sign*angle[-1] > .06 and
                sign*(np.mean(angle[-2:])-np.mean(angle[:2])) > minimum_bend and
                np.min(sign*angle) > -.06 and np.max(abs(curve)) <= .18 and
                np.max(abs(np.diff(y))) <= 3.)


def compatible(model, x, y, target):
    direction = model.direction
    if direction not in ("left", "right"):
        return False
    sign = 1 if direction == "left" else -1
    return (sign*model.yaw_rate >= -.035 and abs(model.yaw_rate) <= .65 and
            follows_turn(x, y, direction, minimum_bend=.035) and follows_turn(x, target, direction))


def path_window(x, lower, upper):
    """Test both joins against unchanged native samples flanking the edit."""
    indices = np.flatnonzero((x >= lower) & (x <= upper))
    if len(indices) < 3 or indices[0] == 0 or indices[-1] == len(x)-1:
        return None
    window = slice(int(indices[0])-1, int(indices[-1])+2)
    span = x[window]
    # The native path is time-spaced. A short image interval can contain
    # many independent paint observations and only three editable knots.
    if span[-1]-span[0] < 3.5 or np.max(np.diff(span)) > 2.75:
        return None
    return window


class TurnCorrector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.reset()

    def reset(self, reason="waiting_guide"):
        self.count, self.key = 0, None
        self.previous = self.offset = self.width = None
        self.reason = reason

    def update(self, guide, model, dt, allowed):
        if (not allowed or candidate_hold(model, self.cfg, True) or guide is None or guide.mode not in MODES or
                (model.turn == "none" and guide.mode != "virtual")):
            return self.reset()
        cap, gain, extra, bands, confidence = limits(model, guide.mode)
        if (guide.confidence < confidence or guide.bands < bands or
                not 2.6 <= guide.width <= 4.25 or not .03 <= dt <= .08):
            return self.reset("guide_unstable")
        x = np.asarray(model.path_x, dtype=float)
        native = np.asarray(model.path_y, dtype=float)
        lower, upper = max(5., guide.x[0]), min(30., guide.x[-1])
        valid = (x >= lower) & (x <= upper)
        sx, sy = x[valid], native[valid]
        target = np.interp(sx, guide.x, guide.center)
        clearance = np.interp(sx, guide.x, guide.clearance)
        window = path_window(x, lower, upper)
        if (window is None or guide.x[0] < x[0] or guide.x[-1] > x[-1] or
                not compatible(model, guide.x, np.interp(guide.x, x, native), guide.center) or
                not np.all(np.isfinite(clearance))):
            return self.reset("native_path_disagrees")
        key = (model.session, model.model_id, model.always_lateral, model.direction, guide.mode, model.context)
        if (key != self.key or abs(guide.offset-self.offset) > .16 or abs(guide.width-self.width) > .35):
            self.reset("confirming_guide")
            self.key = key
        self.offset, self.width = guide.offset, guide.width
        self.count += 1
        if self.count < self.cfg.turn_confirm_frames+extra:
            self.reason = "confirming_guide"
            return None
        # Taper both ends to zero. No continuation outside known support.
        cap = min(cap, self.cfg.max_turn_correction_m)
        gain = min(gain, self.cfg.max_turn_blend)
        fade = np.clip(np.minimum(sx-lower, upper-sx) / 3., 0., 1.)
        delta = np.zeros_like(native)
        delta[valid] = np.clip((target-sy)*gain, -cap, cap)*fade
        previous = self.previous if self.previous is not None and self.previous.shape == x.shape else np.zeros_like(delta)
        step = (.10 if model.evaluation_only else .25)*dt
        delta = np.clip(delta, previous-step, previous+step)
        delta[~valid] = 0.
        if (not np.isfinite(delta).all() or np.any(abs(delta[valid])+.95 > clearance) or
                np.any((target-sy)*delta[valid] < -1e-6) or
                not compatible(model, x[window], native[window], (native+delta)[window])):
            return self.reset("native_path_disagrees")
        self.previous = delta
        if np.max(abs(delta)) < .002:
            self.reason = "native_centered"
            return None
        self.reason = None
        return dict(x=x.tolist(), delta_y=delta.tolist(), turn=model.direction,
                    mode=guide.mode, confirmed=self.count)
