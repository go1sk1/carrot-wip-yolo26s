"""Offline KIA_K5_DL3_24 torque steering replica. No messaging, CAN or device I/O.

Reference carrot-wip-hybrid d40b3dafeca8b44c71b86b8eaf11d22822027c95.
See K5_CONTROL.md and K5_NOTICES.txt. Model/right curvature positive, wheel
and integer steering output left positive. All control steps are 10 ms.
"""
from __future__ import annotations

import math
import numpy as np

DT = .01
MAX = 409
BASE = 2.8499999046325684
FRONT = 1.1399999856948853
CF, CR = 110992.25, 116970.7578125
SLIP = 1689. * (CF*FRONT - CR*(BASE-FRONT)) / (BASE**2 * CF * CR)
G = 9.81
FACTOR = float(np.float32(3.3))
FRICTION = float(np.float32(.05))
LIVE_RATIO = 13.55
RATIO_RATE = .87
MODEL = 'K5-DL3-24-torque-v1'


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _single(x):
    return float(np.float32(x))


def _array32(x):
    return np.asarray(x, dtype='f').astype(float)


def _low(v):
    if v < 10.:
        return 15. - .2 * v
    if v < 20.:
        return 13. - .3 * (v - 10.)
    return max(5., 10. - .5 * (v - 20.))


def plan_target(speed, heading, distance, current):
    """get_lag_adjusted_curvature after interpolation at lateralDelay + LatSmoothSec."""
    diff = .25 / max(1., speed)**2
    return _clip(2. * heading / max(.001, distance) - current, current-diff, current+diff)


def lane_target(speed, times, headings, distances, current, delay=.352, tau=.13):
    t = max(.01, delay + tau)
    return plan_target(speed, float(np.interp(t, times, headings)),
                       float(np.interp(t, times, distances)), current)


def limit_torque(requested, last, driver=0., lane_change=False, *, batch=False):
    """K5 CAN-FD driver limits followed by asymmetric integer slew limits."""
    lo, hi, clip = (np.minimum, np.maximum, np.clip) if batch else (min, max, _clip)
    lower = lo(hi(-MAX, -MAX + 2. * (driver - 250.)), 0.)
    upper = hi(lo(MAX, MAX + 2. * (driver + 250.)), 0.)
    val = clip(requested, lower, upper)
    if batch:
        up, down = np.where(lane_change, 1, 3), np.where(lane_change, 3, 4)
        a = np.where(last > 0, hi(last-down, -up), last-up)
        b = np.where(last > 0, last+up, lo(last+down, up))
        return np.rint(clip(val, a, b)).astype(np.int32)
    up, down = (1, 3) if lane_change else (3, 4)
    if last > 0:
        val = clip(val, max(last-down, -up), last+up)
    else:
        val = clip(val, last-up, min(last+down, up))
    return round(float(val))


class Geometry:
    """VM and speed-dependent coefficients. Supports scalars and independent batches."""

    def __init__(self, speed, *, ratio=LIVE_RATIO, stiffness=1., roll=0., offset=0., batch=False):
        self.batch = batch
        clip, upper = (np.clip, np.maximum) if batch else (_clip, max)
        self.v = speed = np.asarray(speed, float) if batch else float(speed)
        self.v2 = speed**2
        self.offset = offset
        self.bank = G * roll
        slip = SLIP / upper(.1, stiffness)
        self.slope = math.pi / 180. / ((1. - slip*self.v2)*BASE*upper(.1, ratio*RATIO_RATE))
        self.gravity = self.bank / (1. / slip - self.v2)
        self.low2 = (np.interp(speed, [0,10,20,30], [15,13,10,5]) if batch else _low(speed))**2
        self.extra = .16 * clip((30./3.6-speed)/(30./3.6-3.), 0., 1.)
        v2 = upper(self.v2, 1.)
        self.change = .05 / v2
        accel = 4.5 - 1.5 * clip((speed-80./3.6)/(40./3.6), 0., 1.)
        self.left = (-accel+self.bank) / v2
        self.right = (accel+self.bank) / v2

    def actual(self, wheel):
        return -(wheel-self.offset)*self.slope-self.gravity

    def angle(self, curvature):
        return (-curvature-self.gravity)/self.slope+self.offset

    def filtered(self, target, previous, correction=0., lane_tau=None, *, lane=False):
        """The assist sees the native filter's alpha. Clipping is always last."""
        clip, upper, exp = (np.clip, np.maximum, np.exp) if self.batch else (_clip, max, math.exp)
        if lane_tau is None:
            straight = clip((.015-upper(abs(target),abs(previous)))/.009, 0., 1.)
            tau = .1 + self.extra * straight
            if self.batch:
                tau = np.where(lane, .13, tau)
            elif lane:
                tau = .13
            alpha = 1. - exp(-DT / tau)
        else:
            alpha = 1. - math.exp(-DT / lane_tau) if lane_tau > 0. else 1.
        raw = alpha*target + (1.-alpha)*previous + alpha*correction
        val = clip(raw, previous-self.change, previous+self.change)
        return clip(clip(val, self.left, self.right), -.2, .2)


def pid(vm, desired, wheel, integral, limited=False, pressed=False):
    """LatControlTorque, linear tuning, angle feedback, zero angle deadzone.

    The capnp error field is single precision even before PID.update.
    The configured derivative gain multiplies the default error_rate of zero.
    """
    clip, f32 = (np.clip, _array32) if vm.batch else (_clip, _single)
    actual = vm.actual(wheel)
    a, b = vm.v2*desired, vm.v2*actual
    error = f32((a+vm.low2*desired)/FACTOR - (b+vm.low2*actual)/FACTOR)
    p = 1.4 * error
    ff = (a-vm.bank)/FACTOR + FRICTION*clip((a-b)/.3, -1., 1.)
    freeze = limited | pressed | (vm.v < 5.)
    if vm.batch or not freeze:
        no_i = clip(p+ff, -1., 1.)
        nxt = clip(integral+error*.30*DT, -1.-no_i, 1.-no_i)
        integral = np.where(freeze, integral, nxt) if vm.batch else nxt
    return -clip(p+integral+ff, -1., 1.), integral, p, ff


class Control:
    """Stateful 100 Hz controlsd -> carControl -> K5 CarController replica.

    For the saturation check carOutput is the last published output available
    at controlsd, before sending this tick. Enable and driver state are inputs,
    never inferred from a model prediction.
    """
    def __init__(self, desired=0., integral=0., output=0):
        self.desired = desired
        self.integral = integral
        self.output = output
        self.requested = output
        self.limited = False
        self.high_frames = 0
        self.request = False
        self.torque = 0.

    def tick(self, vm, wheel, target, *, correction=0., driver=0., pressed=False, lane_change=False,
             active=True, enabled=True, lane_tau=None, lane=False):
        if not active:
            self.__init__(vm.actual(wheel))
            return 0
        # Never inject an advisory correction on an override. Base torque
        # control itself can remain active during a driver input.
        if vm.batch:
            correction = np.where(pressed, 0., correction)
        elif pressed:
            correction = 0.
        self.desired = vm.filtered(target, self.desired, correction, lane_tau, lane=lane)
        val, self.integral, _, _ = pid(vm, self.desired, wheel, self.integral, self.limited, pressed)
        if vm.batch:
            self.torque = _array32(val)
            self.requested = np.rint(self.torque * MAX).astype(np.int32)
            self.high_frames = np.where(abs(wheel) >= 85., self.high_frames+1, 0)
            self.request = self.high_frames <= 89
            self.high_frames = np.where(self.high_frames >= 91, 0, self.high_frames)
        else:
            self.torque = _single(val)
            self.requested = round(self.torque * MAX)
            self.high_frames = self.high_frames+1 if abs(wheel) >= 85. else 0
            self.request = self.high_frames <= 89
            if self.high_frames >= 91:
                self.high_frames = 0
        if enabled:
            f32 = _array32 if vm.batch else _single
            self.limited = abs(self.torque-f32(self.output / MAX)) > .01
        self.output = limit_torque(self.requested, self.output, driver, lane_change, batch=vm.batch)
        # The numeric field persists while the request bit is suppressed.
        if vm.batch:
            return np.where(self.request, self.output, 0)
        return self.output if self.request else 0
