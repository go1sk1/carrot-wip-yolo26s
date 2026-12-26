"""Optional same-frame planner adapters. No camera, socket, wait or CAN transmission in plannerd."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .comma_source import CommaSource
from .config import Config, DRIVE_BUSY_S, DRIVE_PUBLISH_NS, DRIVE_SILENCE_NS
from .consumer import Consumer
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
                self.source.relay.cfg = self.consumer.cfg = self.cfg = new
                self.owner, self.last_at = identity, lease["at"]
            return True
        except (OSError, TypeError, ValueError, KeyError, OverflowError):
            self.owner = None
            return False

    @staticmethod
    def _drive_current(sm, now):
        # A stalled relay cannot withdraw a file on time. Use the native
        # publication clock independently on the planner side.
        published = int(sm.logMonoTime["modelV2"])
        return (0 <= now - published < DRIVE_SILENCE_NS and
                0 <= published-int(sm["modelV2"].timestampEof) < DRIVE_PUBLISH_NS and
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
            path = (self.receipt.with_name("yolop-lateral-hold.json")
                    if app.get("stage") == "lateralHold" else self.receipt)
            atomic_json(path, dict(app, relay_id=self.owner))
        except OSError:
            pass

    def longitudinal(self, planner, sm, reset_state=False):
        # This hook is ownership only. While YOLOP is selected, the legacy
        # project must not be given an opportunity to apply a cut-in either.
        return self.selected()

    def lateral_candidate(self, planner, sm):
        if not self.selected() or not self.cfg.control_enabled or not self.cfg.turn_enabled:
            return False
        try:
            model, result, now = self._current(sm)
            path = planner.path_xyz
            if (path.shape != (len(model.path_y), 3) or not np.allclose(path[:, 0], model.path_x, atol=.01, rtol=0.)
                    or not np.allclose(-path[:, 1], model.path_y, atol=.10, rtol=0.)):
                return False
            # _current() reads and validates this exact file against the
            # current model and all driver, geometry and freshness gates.
            # Do not validate the same in-memory copy a third time here.
            if result["hold"] is not None or not self._drive_current(sm, self.clock_ns()):
                return False
            if not 0 <= self.clock_ns()-model.timestamp_ns <= self.cfg.max_source_age_ms * 1_000_000:
                return False
            change = result["path_correction"]
            receipt = dict(session=model.session, model_id=model.model_id, source_timestamp_ns=model.timestamp_ns,
                           model_frame_id=model.model_frame_id, longitudinal_applied=False,
                           lateral_applied=True, always_lateral=model.always_lateral, mode=change["mode"], native_accel=None,
                           final_accel=None, hold=None, candidate_sequence=result["sequence"],
                           _checked=change, _context=model.context)
            path[:, 1] -= np.asarray(change["delta_y"])  # left-positive to right-positive
            return receipt
        except Exception:
            return False
