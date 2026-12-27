"""Offline comparisons. Handwheel angles follow carState (+left), paths are +right.

The measured angle is a target only. A comma equivalent is a model-derived
estimate using only the forecast and the calibration available at exposure.
No controller outputs, extrapolation, or future car speeds enter this estimate.
"""
from __future__ import annotations
from bisect import bisect_right
import math

import numpy as np
from trajectory import TIMES
import turn_scene


def measured(state, t):
    """Interpolate the logged CAN angle after the continuous motion check."""
    start = np.searchsorted(state[:, 0], t, side='right') - 1
    end = np.searchsorted(state[:, 0], t + TIMES[-1])
    if start < 0 or end >= len(state):
        return None
    section = state[start:end+1]
    gaps = np.diff(section[:, 0])
    if (not np.isfinite(section[:, [0, 3]]).all() or np.any(gaps > .055)
            or np.any(gaps < 0) or np.any(abs(section[:, 3]) >= 760)):
        return None
    # state uses a right-positive internal convention. Restore raw CAN sign.
    return -np.interp(t + np.r_[0., TIMES], section[:, 0], section[:, 3])


def effective_ratio(live, rate, custom):
    if math.isfinite(custom) and custom > 10.:
        return custom * .1
    return live * (.01 * rate if 30. <= rate <= 200. else 1.)


def equivalent(vehicle, calibration, speed, yaw):
    """K5 VehicleModel inverse with the logged geometry, roll and steer-ratio settings.

    Approximate the wheel an instantaneous steady bend would require. The
    model's speed and yaw-rate are forecasts in right-positive coordinates.
    """
    mass, length, center, rear, front_k, rear_k = vehicle
    sr, stiffness, offset, roll, ratio = calibration
    invalid = np.full(len(TIMES), np.nan)
    if (not np.isfinite((*vehicle, *calibration)).all() or not 500 < mass < 5000
            or not 1.5 < length < 5 or not .3 < center / length < .7
            or not abs(rear) < .5 or min(front_k, rear_k) <= 0.
            or not 1. < sr < 50. or not .1 <= stiffness < 10.
            or abs(offset) >= 20. or abs(roll) >= .5):
        return invalid
    nominal = center / length
    if ratio == 0.:
        ratio = nominal
    if not .3 < ratio < .7:
        return invalid
    front = length * ratio
    cf = stiffness * front_k * (1. - ratio) / (1. - nominal)
    cr = stiffness * rear_k * ratio / nominal
    slip = mass * (cf * front - cr * (length - front)) / (length**2 * cf * cr)
    # Exclude near stops, out-of-domain speed and invalid/singular estimates.
    valid = ((speed >= 1.) & (speed <= 65./3.6) & (abs(yaw) <= 2.)
             & np.isfinite(speed) & np.isfinite(yaw))
    v = np.where(valid, speed, 1.)
    denom = 1. - slip * v**2
    scale = np.degrees(sr * length * denom / (1. - rear))
    with np.errstate(divide='ignore', invalid='ignore'):
        bank = 9.81 * roll * slip / denom if abs(slip) >= 1.e-6 else 0.
        wheel = offset + (-yaw/v - bank) * scale
    valid &= (scale > 100.) & (scale < 20000.) & np.isfinite(wheel) & (abs(wheel) < 760)
    return np.where(valid, wheel, np.nan)


class Signals:
    """Small scalar projection of rlog; never persist the raw parameter map."""
    def __init__(self):
        self.vehicle = self.settings = None
        self.scene = turn_scene.Readings()
        self.history = []
        self.forecasts = {}

    def observe(self, name, event):
        if name == 'initData':
            self.scene.hybrid = event.initData.gitBranch == turn_scene.BRANCH
            try:
                params = {a.key:float(bytes(a.value)) for a in event.initData.params.entries
                          if a.key in ('SteerRatioRate','CustomSR')}
                self.settings = (params['SteerRatioRate'],params['CustomSR'])
            except (KeyError, ValueError, OverflowError):
                self.settings = None
        elif name == 'carParams':
            p = event.carParams
            self.vehicle = (p.mass, p.wheelbase, p.centerToFront, p.steerRatioRear,
                            p.tireStiffnessFront, p.tireStiffnessRear)
        elif name == 'liveParameters':
            p = event.liveParameters
            valid = (p.valid and p.sensorValid and p.posenetValid and p.angleOffsetValid
                     and p.angleOffsetAverageValid and p.steerRatioValid and p.stiffnessFactorValid)
            self.history.append((event.logMonoTime, valid, p.steerRatio, p.stiffnessFactor,
                                 p.angleOffsetDeg, p.roll, p.centerToFrontRatio))
        elif name == 'modelV2':
            self.scene.observe_model(event)
            m = event.modelV2
            yaw, v = m.orientationRate, m.velocity
            if len(yaw.z) == len(yaw.t) == len(v.x) == len(v.t) == 33:
                self.forecasts[m.frameIdExtra] = (m.frameId, m.timestampEof,
                    np.array([list(v.t), list(v.x), list(yaw.t), list(yaw.z)]))

    def finish(self):
        self.history.sort()
        self.times = [row[0] for row in self.history]

    def compare(self, fid, stamp, main, tm):
        """Only invoked after main/extra IDs and exposure times have matched."""
        unknown = np.full(len(TIMES), np.nan)
        if (not self.settings or not self.vehicle or not np.isfinite(self.settings).all()
                or not tm or abs(stamp-tm) > 20_000_000):
            return unknown
        forecast = self.forecasts.get(fid)
        if not forecast or forecast[:2] != (main, tm):
            return unknown
        # Freeze geometry no later than the earlier of the two exposures.
        i = bisect_right(self.times, min(stamp, tm))-1
        if i < 0:
            return unknown
        ns, valid, sr, stiff, offset, roll, ratio = self.history[i]
        if not valid or max(stamp,tm)-ns > 250_000_000:
            return unknown
        vt, vx, wt, wz = forecast[2]
        query = TIMES + (stamp-tm)*1.e-9
        if (not np.isfinite(forecast[2]).all() or np.any(np.diff(vt) <= 0.)
                or np.any(np.diff(wt) <= 0.) or max(vt[0],wt[0]) > query[0]
                or min(vt[-1],wt[-1]) < query[-1]):
            return unknown
        cal = (effective_ratio(sr, *self.settings), stiff, offset, roll, ratio)
        return equivalent(self.vehicle, cal, np.interp(query,vt,vx), np.interp(query,wt,wz))
