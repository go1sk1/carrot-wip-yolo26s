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
    radar: tuple[tuple[int, float, float], ...] = ()
    radar_motion: tuple[tuple[int, float, float], ...] = ()
    radar_stamp_ns: int = 0
    lane_x: tuple[float, ...] = ()
    lane_ys: tuple[tuple[float, ...], ...] = ()
    lane_probs: tuple[float, ...] = ()
    # Current (not predicted) native lead, in camera-origin metres, positive left.
    native_lead: tuple[float, ...] = ()
    # An explicit device/bus/data error must not look like a temporarily missed object.
    radar_fault: bool = False
    # A tiny negative filtered speed may be used only for static geometry.
    standstill_reference: bool = False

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
        if self.turn not in ("left", "right", "none") or not 0 <= self.route_confidence <= 1:
            raise ValueError("invalid turn")
        if self.mount and (len(self.mount) != 7 or not finite(*self.mount)
                           or max(map(abs, self.mount[:6])) > .30 or not .7 <= self.mount[6] <= 2.5):
            raise ValueError("invalid mounting pose")
        if len(self.radar) > 32 or any(type(t) is not int or not 0 <= t <= 65535 or not finite(x, y)
                                       or not 1. <= x <= 65 or abs(y) > 8 for t, x, y in self.radar):
            raise ValueError("invalid radar measurement")
        ids = {row[0] for row in self.radar}
        if len(ids) != len(self.radar):
            raise ValueError("ambiguous radar ids")
        if (type(self.radar_stamp_ns) is not int or self.radar_stamp_ns < 0 or
                (self.radar_stamp_ns and not 0 <= self.timestamp_ns-self.radar_stamp_ns < 90_000_000)):
            raise ValueError("invalid radar timestamp")
        if self.radar_motion:
            if (not self.radar_stamp_ns or
                    len(ids) != len(self.radar_motion) or {row[0] for row in self.radar_motion} != ids or
                    any(type(t) is not int or not finite(v, vy) or abs(v) >= 75 or abs(vy) >= 20
                        for t, v, vy in self.radar_motion)):
                raise ValueError("invalid radar motion")
        if self.lane_x or self.lane_ys or self.lane_probs:
            if (not 4 <= len(self.lane_x) <= 64 or len(self.lane_ys) != 4 or len(self.lane_probs) != 4 or
                    not finite(*self.lane_x, *self.lane_probs) or any(not 0 <= p <= 1 for p in self.lane_probs) or
                    any(a >= b for a,b in zip(self.lane_x, self.lane_x[1:])) or
                    any(len(ys) != len(self.lane_x) or not finite(*ys) for ys in self.lane_ys)):
                raise ValueError("invalid lane data")
        if self.native_lead:
            if len(self.native_lead) != 5 or not finite(*self.native_lead):
                raise ValueError("invalid native lead")
            x, y, probability, sx, sy = self.native_lead
            if not (2. <= x <= 65. and abs(y) <= 8. and 0 <= probability <= 1 and 0 < sx <= 30 and 0 < sy <= 8):
                raise ValueError("invalid native range")
        for name in ("active", "long_active", "lateral_active", "can_valid", "calibrated", "gas_pressed", "brake_pressed", "steering_pressed", "lane_change", "radar_fault"):
            if type(getattr(self, name)) is not bool:
                raise ValueError("invalid boolean " + name)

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


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    confidence: float
    camera: str
    x: float
    y: float


@dataclass
class Lane:
    x: Any
    left: Any
    right: Any
    confidence: float
    left_outer: Any = None
    right_outer: Any = None


@dataclass(frozen=True)
class CutIn:
    track_id: int
    side: str
    distance_m: float
    closing_mps: float
    confidence: float
    observed_entry: bool
    evidence: dict | None = None
