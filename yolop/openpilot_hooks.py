"""Planner hooks for the user's Carrot fork. No CAN publisher is created."""
from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .comma_source import CommaSource
from .config import Config
from .consumer import Consumer
from .protocol import source_clock_ns


class OpenpilotHooks:
    def __init__(self, axis):
        self.axis = axis
        self.cfg = Config()
        self.consumer = Consumer(self.cfg, application_path='/dev/shm/yolop-' + axis + '-application.json')
        self.source = CommaSource(SimpleNamespace(cfg=self.cfg))
        self.last_config = 0.

    def model(self, sm):
        now = source_clock_ns()
        if time.monotonic() - self.last_config > 1:
            path = Path('/data/yolop-project/settings.json')
            if path.exists():
                self.cfg = Config.load(path)
                self.consumer.cfg = self.cfg
                self.source.relay.cfg = self.cfg
            self.last_config = time.monotonic()
        return self.source.model_from_sm(sm, now), now

    def longitudinal(self, planner, sm, reset_state=False):
        if reset_state or not planner.CP.openpilotLongitudinalControl:
            return
        try:
            model, now = self.model(sm)
            after, _, applied = self.consumer.apply(planner.output_a_target, model.path_y, model, now)
            if applied['longitudinal_applied']:
                planner.output_a_target = after
                planner.output_v_target_now = min(planner.output_v_target_now,
                                                  max(0., model.speed_mps + after * planner.dt))
                planner.coasting_target = 0.
                planner.coasting.reset()
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            self.consumer.last_limit = 0.

    def lateral(self, planner, sm):
        try:
            model, now = self.model(sm)
            if not np.allclose(planner.path_xyz[:, 0], model.path_x, atol=.01):
                return False
            _, corrected, applied = self.consumer.apply(0., planner.path_xyz[:, 1], model, now)
            if applied['lateral_applied']:
                planner.path_xyz[:, 1] = corrected
                # The fork recalculates yaw and yaw rate with its existing function.
                return True
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            pass
        return False

