"""Read-only admission for displaying and accepting a phone registration."""
from __future__ import annotations

import time

from .paired_models import Refused

VEHICLE = ('carState', 'carControl', 'selfdriveState')


def mode(sm, now):
    """Return a positively observed parking mode. Never infer park from 0 km/h."""
    def require(name, age_ms):
        stamp = sm.logMonoTime[name]
        if not sm.valid[name] or not 0 < stamp <= now <= stamp + age_ms * 1_000_000:
            raise Refused('signals')
        return sm[name]

    started = require('deviceState', 1400).started
    boards = require('pandaStates', 400)
    if not boards or any(str(p.pandaType) == 'unknown' for p in boards):
        raise Refused('signals')
    ignition = any(p.ignitionLine or p.ignitionCan for p in boards)
    if any(p.controlsAllowed for p in boards) or started != ignition:
        raise Refused('park_required')
    if not started:
        return 'offroad'
    car, control, state = (require(name, 200) for name in VEHICLE)
    if not car.canValid or car.canTimeout:
        raise Refused('signals')
    if (str(car.gearShifter) != 'park' or not car.standstill or not abs(car.vEgo) < .01
            or not abs(car.vEgoRaw) < .01 or state.active or state.enabled or str(state.state) != 'disabled'
            or control.enabled or control.latActive or control.longActive):
        raise Refused('park_required')
    return 'park'


class PairGuard:
    """Check once at issue and independently just before pairing. No publishers."""
    def __init__(self):
        from openpilot.cereal import messaging
        from openpilot.common.params import Params
        self.params = Params()
        self.sm = messaging.SubMaster(['deviceState', 'pandaStates', *VEHICLE])
        deadline = time.monotonic_ns() + 2_000_000_000
        while time.monotonic_ns() < deadline:
            self.sm.update(100)
            if self.sm.logMonoTime['deviceState'] and self.sm.logMonoTime['pandaStates']:
                if not self.sm['deviceState'].started or all(self.sm.logMonoTime[k] for k in VEHICLE):
                    break

    def __call__(self):
        self.sm.update(0)
        current = mode(self.sm, time.monotonic_ns())
        if (any(self.params.get_bool(k) for k in ('IsEngaged', 'DoReboot', 'DoShutdown', 'DoUninstall'))
                or self.params.get_bool('IsOnroad') != (current == 'park')
                or self.params.get_bool('IsOffroad') != (current == 'offroad')):
            raise Refused('park_required')
        return current
