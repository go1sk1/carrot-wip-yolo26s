from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path


# Active Jetlink contract, independent of the viewer's pending selection.
N16_NAV = "01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a"
N16_PHASE_LIMIT_NS = 5_000_000
DRIVE_SILENCE_NS = 80_000_000
DRIVE_BUSY_S = .045


@dataclass(frozen=True)
class Config:
    control_enabled: bool = True
    cutin_enabled: bool = True
    turn_enabled: bool = True
    max_cutin_speed_kph: int = 50
    max_turn_speed_kph: int = 30
    max_source_age_ms: int = 200
    max_pair_skew_ms: int = 8
    max_model_skew_ms: int = 12
    track_timeout_ms: int = 250
    min_track_hits: int = 3
    min_confidence: float = .45
    max_deceleration_mps2: float = 1.5
    max_jerk_mps3: float = 1.
    cutin_prediction_s: float = .7
    cutin_confirm_frames: int = 2
    max_turn_correction_m: float = .35
    max_turn_blend: float = .25
    turn_confirm_frames: int = 3
    model_main_camera: str = "road"

    def cutin_speed_ok(self, speed_mps):
        # Compare in the native unit. A round trip to km/h moves 15 and 30
        # just above their inclusive caps in double precision.
        return 0 <= speed_mps <= self.max_cutin_speed_kph / 3.6

    def __post_init__(self):
        for name in ("control_enabled", "cutin_enabled", "turn_enabled"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(name + " must be bool")
        if type(self.max_cutin_speed_kph) is not int or self.max_cutin_speed_kph not in range(5, 51, 5):
            raise ValueError("max_cutin_speed_kph must be 5,10,...,50")
        limits = {
            "max_turn_speed_kph": (5, 40), "max_source_age_ms": (50, 200),
            "max_pair_skew_ms": (1, 8), "max_model_skew_ms": (1, 12),
            "track_timeout_ms": (50, 300), "min_track_hits": (3, 20),
            "min_confidence": (.1, .95), "max_deceleration_mps2": (.1, 2),
            "max_jerk_mps3": (.1, 2), "cutin_prediction_s": (.1, 1),
            "cutin_confirm_frames": (2, 10), "max_turn_correction_m": (.01, .5),
            "max_turn_blend": (.01, .3), "turn_confirm_frames": (3, 20),
        }
        integral = {f.name for f in fields(self) if f.type == "int"}
        for name, (lo, hi) in limits.items():
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError("invalid " + name)
            if name in integral and type(value) is not int:
                raise ValueError(name + " must be integer")
        if self.model_main_camera not in ("road", "wide"):
            raise ValueError("invalid model_main_camera")

    @classmethod
    def load(cls, path: str | Path | None = None):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8"))) if path else cls()

    def to_dict(self):
        return asdict(self)
