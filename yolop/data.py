from __future__ import annotations

import math
from numbers import Real
from dataclasses import dataclass, field
from typing import Any


def finite(*values):
    # Hundreds of points per model are plain Cap'n Proto floats. Keep
    # the same checks for other Real implementations, including NumPy.
    return all((type(x) is float or type(x) is int or
                (isinstance(x, Real) and not isinstance(x, bool))) and math.isfinite(x)
               for x in values)


@dataclass(frozen=True)
class Frame:
    camera: str
    frame_id: int
    capture_ns: int
    session: str
    image: Any = field(repr=False, compare=False)

    def __post_init__(self):
        if self.camera not in ("road", "wide") or type(self.frame_id) is not int or self.frame_id < 0:
            raise ValueError("invalid camera/frame ID")
        if type(self.capture_ns) is not int or self.capture_ns <= 0 or not self.session:
            raise ValueError("missing source clock/session")


@dataclass(frozen=True)
class Model:
    session: str
    model_frame_id: int
    road_frame_id: int
    wide_frame_id: int
    timestamp_ns: int
    main_camera: str
    model_id: str
    path_x: tuple[float, ...]
    path_y: tuple[float, ...]
    speed_mps: float
    a_ego: float = 0.
    yaw_rate: float = 0.
    active: bool = False
    long_active: bool = False
    lateral_active: bool = False
    can_valid: bool = False
    calibrated: bool = False
    gas_pressed: bool = False
    brake_pressed: bool = False
    steering_pressed: bool = False
    lane_change: bool = False
    gear: str = "unknown"
    turn: str = "none"
    route_confidence: float = 0.
    mount: tuple[float, ...] = ()
    sensor: str = ""
    # Calibrated-frame motion of the camera, forward/left/up and roll/pitch/yaw.
    camera_motion: tuple[float, ...] = ()
    lane_x: tuple[float, ...] = ()
    lane_ys: tuple[tuple[float, ...], ...] = ()
    lane_probs: tuple[float, ...] = ()
    # A tiny negative filtered speed may be used only for static geometry.
    standstill_reference: bool = False
    # True only for verified native steering with selfdrive disabled.
    always_lateral: bool = False
    # The physical lamps, guidance, model intent and driver input are distinct.
    indicator: str = "none"
    turn_intent: str = "unknown"
    steering_torque: float | None = None

    def __post_init__(self):
        for name in ("model_frame_id", "road_frame_id", "wide_frame_id", "timestamp_ns"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError("invalid " + name)
        if not self.timestamp_ns or not self.session or not self.model_id or self.main_camera not in ("road", "wide"):
            raise ValueError("invalid model identity")
        if len(self.path_x) != len(self.path_y) or len(self.path_x) < 4:
            raise ValueError("invalid model path")
        if not finite(*self.path_x, *self.path_y, self.speed_mps, self.a_ego, self.yaw_rate, self.route_confidence):
            raise ValueError("non-finite model")
        if self.speed_mps < 0:
            raise ValueError("invalid path/speed")
        if type(self.standstill_reference) is not bool:
            raise ValueError("invalid standstill flag")
        if self.standstill_reference and (self.speed_mps != 0. or self.gear != "drive" or not self.can_valid or
                                          self.active or self.long_active or self.lateral_active or
                                          abs(self.yaw_rate) > .02 or abs(self.a_ego) > .2):
            raise ValueError("invalid standstill reference")
        if type(self.always_lateral) is not bool or (self.always_lateral and (
                self.active or self.long_active or not self.lateral_active or self.standstill_reference)):
            raise ValueError("invalid always lateral authority")
        if self.turn not in ("left", "right", "none") or not 0 <= self.route_confidence <= 1:
            raise ValueError("invalid turn")
        if (self.indicator not in ("left", "right", "none") or
                self.turn_intent not in ("unknown", "conflict", "lane_change", "left", "right", "none") or
                (self.steering_torque is not None and not finite(self.steering_torque))):
            raise ValueError("invalid driver or turn evidence")
        if self.mount and (len(self.mount) != 7 or not finite(*self.mount)
                           or max(map(abs, self.mount[:6])) > .30 or not .7 <= self.mount[6] <= 2.5):
            raise ValueError("invalid mounting pose")
        if self.camera_motion and (len(self.camera_motion) != 6 or not finite(*self.camera_motion) or
                                   max(map(abs, self.camera_motion[:3])) > 85. or
                                   max(map(abs, self.camera_motion[3:])) > 3.):
            raise ValueError("invalid camera motion")
        if self.lane_x or self.lane_ys or self.lane_probs:
            if (not 4 <= len(self.lane_x) <= 64 or len(self.lane_ys) != 4 or len(self.lane_probs) != 4 or
                    not finite(*self.lane_x, *self.lane_probs) or any(not 0 <= p <= 1 for p in self.lane_probs) or
                    any(a >= b for a,b in zip(self.lane_x, self.lane_x[1:])) or
                    any(len(ys) != len(self.lane_x) or not finite(*ys) for ys in self.lane_ys)):
                raise ValueError("invalid lane data")
        for name in ("active", "long_active", "lateral_active", "can_valid", "calibrated", "gas_pressed", "brake_pressed", "steering_pressed", "lane_change"):
            if type(getattr(self, name)) is not bool:
                raise ValueError("invalid boolean " + name)

    @property
    def evaluation_only(self):
        """Supplemental conditions must not be mistaken for a guided turn."""
        return any(self.context)

    @property
    def direction(self):
        return self.turn if self.turn != "none" else self.indicator

    @property
    def context(self):
        """Wire order: missing guidance, accelerator input, below 7.2 km/h."""
        return (self.turn == "none", self.gas_pressed, self.speed_mps < 2.)

    @property
    def path_usable(self):
        # At a standstill modelV2 can repeat/reverse longitudinal samples.
        # Keep original points for display and identity, never sort them.
        return all(b - a > 1e-5 for a, b in zip(self.path_x, self.path_x[1:]))


@dataclass(frozen=True)
class Pair:
    road: Frame
    wide: Frame
    model: Model
