"""Optional same-frame planner adapters. No camera, socket, wait or CAN transmission in plannerd."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .comma_source import CommaSource
from .config import Config, DRIVE_BUSY_S, DRIVE_SILENCE_NS
from .consumer import Consumer
from .data import finite
from .protocol import atomic_json, source_clock_ns


class OpenpilotHooks:
    def __init__(self, axis, root="/dev/shm", clock_ns=source_clock_ns, session=None):
        if axis not in ("longitudinal", "lateral"):
            raise ValueError("unknown axis")
        self.axis, self.clock_ns = axis, clock_ns
        self.owner_path = Path(root) / "yolop-owner.json"
        self.receipt = Path(root) / ("yolop-" + axis + "-application.json")
        self.cfg = Config()
        self.consumer = Consumer(self.cfg, result_path=Path(root) / "yolop-result.json", application_path=None)
        self.source = CommaSource(SimpleNamespace(cfg=self.cfg), session)
        self.owner = None
        self.last_at = 0

    def selected(self):
        try:
            with self.owner_path.open("rb") as f:
                raw = f.read(4097)
            if len(raw) > 4096:
                raise ValueError("owner size")
            lease = json.loads(raw)
            identity = lease["relay_id"]
            if (not isinstance(identity, str) or len(identity) != 32 or type(lease["at"]) is not int or
                    not 0 <= self.clock_ns() - lease["at"] < 1_000_000_000):
                raise ValueError("expired owner")
            if identity != self.owner or lease["at"] != self.last_at:
                new = Config(**lease["cfg"])
                if identity != self.owner or new != self.cfg:
                    self.consumer.last_limit = None
                self.source.relay.cfg = self.consumer.cfg = self.cfg = new
                self.owner, self.last_at = identity, lease["at"]
            return True
        except (OSError, TypeError, ValueError, KeyError, OverflowError):
            self.owner, self.consumer.last_limit = None, None
            return False

    @staticmethod
    def _drive_current(sm, now):
        # A stalled relay cannot withdraw a file on time. Use the native
        # publication clock independently on the planner side.
        return (0 <= now - int(sm.logMonoTime["modelV2"]) < DRIVE_SILENCE_NS and
                0 < sm["modelV2"].modelExecutionTime < DRIVE_BUSY_S and
                not CommaSource.takeover_alert(sm["selfdriveState"]) and
                all(CommaSource.fresh(sm, k, now, 110)
                    for k in ("livePose", "cameraOdometry", "selfdriveState")))

    def _current(self, sm):
        # During a priority pause the relay withdraws this file. Avoid
        # copying 33-point paths and lanes on either planner's critical path.
        # Existence alone never authorizes anything. Re-open and validate
        # the exact result after constructing the current model as usual.
        if not self.consumer.path.is_file():
            raise ValueError("no auxiliary result")
        if (not sm.all_checks(["modelV2", "carState", "carControl", "selfdriveState", "controlsState",
                               "livePose", "cameraOdometry"]) or sm["controlsState"].forceDecel):
            raise ValueError("invalid current state")
        now = self.clock_ns()
        if not self._drive_current(sm, now):
            raise ValueError("native driving model unavailable")
        model = self.source.model_from_sm(sm, now)
        result = self.consumer.read(model, now)
        if result is None or result.get("relay_id") != self.owner:
            raise ValueError("no exact result")
        return model, result, now

    def _record(self, app):
        try:
            atomic_json(self.receipt, dict(app, relay_id=self.owner))
        except OSError:
            pass

    def longitudinal(self, planner, sm, reset_state=False):
        if not self.selected():
            return False  # Return ownership to the original YOLO26s consumer.
        try:
            if reset_state or not planner.CP.openpilotLongitudinalControl or not self.cfg.control_enabled:
                self.consumer.last_limit = None
                return True
            model, result, now = self._current(sm)
            cs = sm["carState"]
            if result.get("accel_limit_mps2") is not None and result.get("adjacent_verified") is not True:
                self.consumer.last_limit = None
                return True
            if cs.leftBlinker or cs.rightBlinker or abs(model.yaw_rate) > .15:
                self.consumer.last_limit = None
                return True
            before = float(planner.output_a_target)
            after, _, app = self.consumer.apply(before, model.path_y, model, now, result)
            if app["longitudinal_applied"]:
                dt = float(planner.dt)
                if not 0 < dt <= .1 or not finite(planner.output_v_target_now, planner.output_j_target_now, planner.a_desired):
                    raise ValueError("invalid native dynamics")
                target_v = min(planner.output_v_target_now, max(0., model.speed_mps + after * dt))
                target_j = min(planner.output_j_target_now, max(-self.cfg.max_jerk_mps3, (after - before) / dt))
                # The relay may have withdrawn or replaced the packet while
                # the plan was computed. Recheck only on an actual reduction.
                if self.consumer.read(model, now) != result:
                    raise ValueError("withdrawn")
                commit_ns = self.clock_ns()
                if (not self._drive_current(sm, commit_ns) or
                        not 0 <= commit_ns - model.timestamp_ns <= self.cfg.max_source_age_ms * 1_000_000 or
                        commit_ns > result.get("single_sensor_until_ns",commit_ns)):
                    raise ValueError("expired")
                planner.coasting.reset()
                planner.coasting_target = 0.
                planner.output_a_target = after
                planner.a_desired = min(planner.a_desired, after)
                planner.output_v_target_now = target_v
                planner.output_j_target_now = target_j
            self._record(dict(app, lateral_applied=False))
        except Exception:
            # Auxiliary I/O and optional signals must never stop plannerd.
            self.consumer.last_limit = None
        return True

    def lateral_candidate(self, planner, sm):
        if not self.selected() or not self.cfg.control_enabled or not self.cfg.turn_enabled:
            return False
        try:
            model, result, now = self._current(sm)
            path = planner.path_xyz
            if (path.shape != (len(model.path_y), 3) or not np.allclose(path[:, 0], model.path_x, atol=.01, rtol=0.)
                    or not np.allclose(-path[:, 1], model.path_y, atol=.10, rtol=0.)):
                return False
            _, corrected, app = self.consumer.apply(0., -path[:, 1], model, now, result)
            if app["lateral_applied"]:
                if not 0 <= self.clock_ns() - model.timestamp_ns <= self.cfg.max_source_age_ms * 1_000_000:
                    return False
                path[:, 1] = -corrected  # Convert left-positive back to openpilot right-positive.
            return dict(app, longitudinal_applied=False, native_accel=None, final_accel=None) if app["lateral_applied"] else None
        except Exception:
            return False
