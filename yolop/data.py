from __future__ import annotations

import math
from numbers import Real
from dataclasses import dataclass, field
from typing import Any


def finite(*values):
    return all(isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x) for x in values)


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
        if any(b <= a for a, b in zip(self.path_x, self.path_x[1:])) or self.speed_mps < 0:
            raise ValueError("invalid path/speed")
        if self.turn not in ("left", "right", "none") or not 0 <= self.route_confidence <= 1:
            raise ValueError("invalid turn")
        for name in ("active", "long_active", "lateral_active", "can_valid", "calibrated", "gas_pressed", "brake_pressed", "steering_pressed", "lane_change"):
            if type(getattr(self, name)) is not bool:
                raise ValueError("invalid boolean " + name)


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


@dataclass(frozen=True)
class CutIn:
    track_id: int
    side: str
    distance_m: float
    closing_mps: float
    confidence: float
    observed_entry: bool

