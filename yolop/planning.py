from __future__ import annotations

import numpy as np

from .adjacent import LIMITED_DECEL_MPS2, LIMITED_SOURCES
from .geometry import interp


def control_hold(model, cfg, calibration_ok):
    if not cfg.control_enabled:
        return "disabled"
    if model.standstill_reference:
        return "standstill_reference"
    if not model.path_usable:
        return "model_path_invalid"
    if not model.can_valid or not model.calibrated or not calibration_ok:
        return "calibration_or_vehicle_invalid"
    if not model.active or model.gear != "drive":
        return "inactive"
    if model.brake_pressed or model.gas_pressed or model.steering_pressed:
        return "driver_override"
    return None


class Longitudinal:
    def __init__(self, cfg):
        self.cfg, self.previous = cfg, 0.

    def reset(self):
        self.previous = 0.

    def update(self, events, model, dt, allowed):
        c = self.cfg
        if not allowed or not model.long_active or not c.cutin_speed_ok(model.speed_mps) or not events:
            self.reset()
            return None
        demand = 0.
        for e in events:
            distance = max(.5, e.distance_m * .8 - 4.)
            closing_demand = e.closing_mps ** 2 / (2 * distance)
            gap_demand = max(0., 4. + model.speed_mps * 1.5 - e.distance_m) * .12
            demand = max(demand, min(c.max_deceleration_mps2, max(.2, closing_demand, gap_demand)))
        desired = -demand
        change = c.max_jerk_mps3 * min(.1, max(.001, dt))
        self.previous = float(np.clip(desired, self.previous - change, self.previous + change))
        if any((e.evidence or {}).get("source") in LIMITED_SOURCES for e in events):
            self.previous = max(self.previous,-LIMITED_DECEL_MPS2)
        return self.previous


class TurnCorrector:
    def __init__(self, cfg):
        self.cfg = cfg
        self.count = 0
        self.direction = None
        self.previous = None

    def reset(self):
        self.count, self.direction, self.previous = 0, None, None

    def update(self, wide_lane, model, dt, allowed):
        c = self.cfg
        if (not allowed or not c.turn_enabled or not model.lateral_active or model.lane_change or
                model.turn == "none" or model.route_confidence < .8 or model.speed_mps * 3.6 > c.max_turn_speed_kph or
                wide_lane is None or wide_lane.confidence < .7):
            self.reset()
            return None
        x = np.asarray(model.path_x, float)
        native = np.asarray(model.path_y, float)
        center = (np.asarray(wide_lane.left) + np.asarray(wide_lane.right)) / 2
        target = interp(x, wide_lane.x, center)
        valid = np.isfinite(target) & (x >= 5) & (x <= 30)
        if valid.sum() < 5:
            self.reset()
            return None
        sx, sy = x[valid], target[valid]
        direction = 1 if model.turn == "left" else -1
        slope = np.gradient(sy, sx)
        curvature = np.gradient(slope, sx) / (1 + slope * slope) ** 1.5
        # Avoid a discontinuous branch, implausible bend, or a corridor turning against the route.
        if direction * (sy[-1] - sy[0]) < .1 or np.max(abs(curvature)) > .18 or np.max(abs(np.diff(sy))) > 3.:
            self.reset()
            return None
        if self.direction != model.turn:
            self.reset()
            self.direction = model.turn
        self.count += 1
        if self.count < c.turn_confirm_frames:
            return None
        delta = np.zeros_like(native)
        fade = np.minimum(1., np.maximum(0., (x - 5) / 5)) * np.minimum(1., np.maximum(0., (30 - x) / 5))
        delta[valid] = np.clip((target[valid] - native[valid]) * c.max_turn_blend,
                               -c.max_turn_correction_m, c.max_turn_correction_m) * fade[valid]
        previous = self.previous if self.previous is not None and len(self.previous) == len(delta) else np.zeros_like(delta)
        delta = np.clip(delta, previous - .25 * min(dt, .1), previous + .25 * min(dt, .1))
        # Corrected path must remain within the observed lane, with an ego-width margin.
        left, right = interp(x, wide_lane.x, wide_lane.left), interp(x, wide_lane.x, wide_lane.right)
        if np.any((native[valid] + delta[valid] > left[valid] - .9) |
                  (native[valid] + delta[valid] < right[valid] + .9)):
            self.reset()
            return None
        self.previous = delta
        return {"x": x.tolist(), "delta_y": delta.tolist(), "turn": model.turn}
