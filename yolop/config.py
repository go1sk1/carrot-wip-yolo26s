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
DRIVE_PUBLISH_NS = 50_000_000


# The camera ID in modelV2 continues to identify the native primary stream.
# YOLOP consumes pixels from wideRoadCamera only.
WIRE_VERSION = 2
# Lateral eligibility only. Does not change a longitudinal target, speed
# limit, planner curvature constraint or driver override.
MAX_TURN_SPEED_KPH = 50
LEGACY_SETTINGS = frozenset((
    "cutin_enabled", "max_cutin_speed_kph", "track_timeout_ms", "min_track_hits",
    "min_confidence", "max_deceleration_mps2", "max_jerk_mps3",
    "cutin_prediction_s", "cutin_confirm_frames",
))


@dataclass(frozen=True)
class Config:
    control_enabled: bool = True
    turn_enabled: bool = True
    max_turn_speed_kph: int = MAX_TURN_SPEED_KPH
    max_source_age_ms: int = 200
    max_pair_skew_ms: int = 8
    max_model_skew_ms: int = 12
    max_turn_correction_m: float = .35
    max_turn_blend: float = .25
    turn_confirm_frames: int = 3
    model_main_camera: str = "road"

    def __post_init__(self):
        for name in ("control_enabled", "turn_enabled"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(name + " must be bool")
        limits = {
            "max_turn_speed_kph": (5, MAX_TURN_SPEED_KPH), "max_source_age_ms": (50, 200),
            "max_pair_skew_ms": (1, 8), "max_model_skew_ms": (1, 12),
            "max_turn_correction_m": (.01, .35), "max_turn_blend": (.01, .25),
            "turn_confirm_frames": (3, 20),
        }
        integral = {f.name for f in fields(self) if f.type == "int"}
        for name, (lo, hi) in limits.items():
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
                raise ValueError("invalid " + name)
            if name in integral and type(value) is not int:
                raise ValueError(name + " must be integer")
        if self.model_main_camera != "road":
            raise ValueError("expected native road/extra wide mapping")

    @classmethod
    def load(cls, path: str | Path | None = None):
        if not path:
            return cls()
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("invalid settings")
        # Disk migration only. Never reactivate a retired feature from a saved
        # 0.2.x setting. Neither the network nor the viewer accepts these keys.
        return cls(**{k: v for k, v in data.items() if k not in LEGACY_SETTINGS})

    def to_dict(self):
        return asdict(self)
