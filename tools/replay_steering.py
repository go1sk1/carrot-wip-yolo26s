"""Offline reconstruction from measured steering, motion and native timestamps.

All distances are local. No GPS, controls, CAN sockets, network or live publishers.
Predictions must be frozen before unseen future motion is used for scoring.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import sys

import numpy as np


def integrate(t, forward, left, yaw_rate):
    """Midpoint integration in a left-positive frame, zero heading at t[0]."""
    t, vx, vy, omega = map(lambda a: np.asarray(a, dtype=float), (t, forward, left, yaw_rate))
    dt = np.diff(t)
    if (len(t) < 2 or not all(a.shape == t.shape and np.isfinite(a).all() for a in (vx, vy, omega, t)) or
            np.min(dt) <= 0 or np.max(dt) > .12):
        raise ValueError("invalid or discontinuous motion")
    def mid(a):
        return .5 * (a[:-1] + a[1:])
    def displacement(a):
        return np.r_[0., np.cumsum(a * dt)]
    yaw = displacement(mid(omega))
    c, s = np.cos(mid(yaw)), np.sin(mid(yaw))
    x = displacement(c * mid(vx) - s * mid(vy))
    y = displacement(s * mid(vx) + c * mid(vy))
    return np.column_stack((x, y, yaw))


def local_path(pose, index):
    """Rotate later measurements to the *current* camera origin and heading."""
    yaw = pose[index, 2]
    c, s = math.cos(yaw), math.sin(yaw)
    return (pose[index:, :2] - pose[index, :2]) @ np.array([[c, -s], [s, c]])


def distance_error(reference, predicted, metres):
    """Signed normal error at a common travelled distance, without extrapolation."""
    def at(line):
        steps = np.hypot(*np.diff(line, axis=0).T)
        arc = np.r_[0., np.cumsum(steps)]
        if np.min(steps) < 1e-6 or not 0 < metres <= arc[-1]:
            return None, None
        idx = int(np.searchsorted(arc, metres))
        tangent = (line[idx] - line[idx-1]) / steps[idx-1]
        return line[idx-1] + tangent * (metres - arc[idx-1]), tangent
    if len(reference) < 2 or len(predicted) < 2:
        return None
    actual, unit = at(reference)
    target, _ = at(predicted)
    if actual is None or target is None:
        return None
    return float((target-actual) @ np.array([-unit[1], unit[0]]))


def recorded_turn(directory, first_fid, count, tail=5.):
    """Read one segment. Resample 100 Hz carState and 20 Hz poses at exposure."""
    import zstandard
    from openpilot.cereal import log
    from opendbc.car.vehicle_model import VehicleModel
    from yolop.wide_pose import rotation
    from tools.replay_c3x import complete_prefix

    with (Path(directory) / "rlog.zst").open("rb") as f:
        with zstandard.ZstdDecompressor().stream_reader(f) as stream:
            data = stream.read()
    rows = defaultdict(list)
    frames, cp = [], None
    for ev in log.Event.read_multiple_bytes(complete_prefix(data)):
        if not ev.valid:
            continue
        name, stamp = ev.which(), int(ev.logMonoTime)
        if name == "carParams":
            cp = ev.carParams
        elif name == "modelV2":
            md = ev.modelV2
            if first_fid <= md.frameId < first_fid+count:
                frames.append((int(md.timestampEof), int(md.frameId)))
        elif name == "carState":
            cs = ev.carState
            if cs.canValid and not cs.canTimeout and str(cs.gearShifter) == "drive":
                rows[name].append((stamp, cs.vEgo, cs.yawRate, cs.steeringAngleDeg,
                                   cs.steeringRateDeg, int(cs.steeringPressed)))
        elif name == "livePose":
            p = ev.livePose
            v, w = p.velocityDevice, p.angularVelocityDevice
            if p.inputsOK and p.sensorsOK and p.posenetOK and v.valid and w.valid and p.timestamp:
                rows[name].append((int(p.timestamp), v.x, v.y, v.z, w.x, w.y, w.z))
        elif name == "liveCalibration" and str(ev.liveCalibration.calStatus) == "calibrated":
            rows[name].append((stamp, *ev.liveCalibration.rpyCalib))
        elif name == "liveParameters":
            lp = ev.liveParameters
            if lp.valid and lp.steerRatioValid and lp.angleOffsetValid:
                rows[name].append((stamp, lp.steerRatio, lp.stiffnessFactor, lp.angleOffsetDeg, lp.roll))
        elif name == "carOutput":
            rows[name].append((stamp, float(ev.carOutput.actuatorsOutput.torque)))
        elif name == "carControl":
            rows[name].append((stamp, int(ev.carControl.latActive), int(ev.carControl.enabled)))
        elif name == "selfdriveState":
            rows[name].append((stamp, int(ev.selfdriveState.active), int(ev.selfdriveState.enabled)))
    frames.sort()
    if cp is None or [i for _, i in frames] != list(range(first_fid, first_fid+count)):
        raise ValueError("missing reference frames or vehicle parameters")
    base, end = frames[0][0], frames[-1][0] + int(tail*1e9)
    end = min(end, *(rows[k][-1][0] for k in ("carState", "livePose", "liveParameters", "carControl", "selfdriveState")))
    times = np.asarray(sorted({ts for ts, _ in frames} | {row[0] for row in rows["carState"] if base <= row[0] <= end}))
    if times[-1] < frames[-1][0]:
        raise ValueError("missing end")
    def align(key, max_gap, discrete=False):
        points = np.asarray(sorted(rows[key]), dtype=float)
        if not points.size:
            raise ValueError("missing " + key)
        ts = points[:, 0]
        lo = np.searchsorted(ts, times, side="right") - 1
        hi = np.minimum(len(ts)-1, lo+1)
        if (lo.min() < 0 or np.max(times-ts[lo]) > max_gap*1e9 or
                (not discrete and (times[-1] > ts[-1] or np.max(ts[hi]-ts[lo]) > max_gap*1e9))):
            raise ValueError("sample gap " + key)
        if discrete:
            return points[lo, 1:].T
        return np.array([np.interp(times, ts, col) for col in points[:, 1:].T])
    speed, yaw, wheel, rate, _ = align("carState", .045)
    _, _, _, _, pressed = align("carState", .045, True)
    lat, enabled = align("carControl", .045, True)
    active, sd_enabled = align("selfdriveState", .045, True)
    # Auxiliary lateral control may remain active even when selfdriveState
    # reports disabled. Preserve the normalized output separately; missing
    # packets are unknown, never zero torque or evidence of manual driving.
    torque = np.full(len(times), np.nan)
    if rows["carOutput"]:
        stamps, values = np.asarray(rows["carOutput"]).T
        ids = np.searchsorted(stamps, times, side="right") - 1
        valid = (ids >= 0) & (times-stamps[ids] <= 45_000_000)
        torque[valid] = values[ids[valid]]
    motion = align("livePose", .115)
    angles = align("liveCalibration", 2., True)
    ratio, stiffness, offset, roll = align("liveParameters", .115)
    R = np.array([rotation(a).T for a in angles.T])
    velocity = np.einsum("ijk,ik->ij", R, motion[:3].T)
    rates = np.einsum("ijk,ik->ij", R, motion[3:].T)
    t = (times-base) / 1e9
    axle = integrate(t, speed, np.zeros_like(speed), yaw)
    device = integrate(t, velocity[:, 0], -velocity[:, 1], -rates[:, 2])
    vm = VehicleModel(cp)
    rows_out = []
    for i in np.searchsorted(times, [ts for ts, _ in frames]):
        vm.update_params(float(stiffness[i]), float(ratio[i]))
        steering = None
        if speed[i] >= 2.:
            steering = math.degrees(vm.get_steer_from_yaw_rate(yaw[i], speed[i], roll[i])) + offset[i]
        rows_out.append([t[i], speed[i], yaw[i], wheel[i], rate[i], pressed[i], lat[i],
                         enabled[i], active[i], sd_enabled[i], steering, *axle[i], *device[i], -rates[i, 2],
                         float(torque[i]) if math.isfinite(torque[i]) else None])
    index = np.searchsorted(times, frames[-1][0], side="right")
    return dict(first=first_fid, wheelbase=cp.wheelbase,
                columns="t speed yaw wheel rate pressed lat enabled active sd_enabled estimated_wheel "
                        "x y heading device_x device_y device_heading pose_yaw output_torque".split(),
                rows=rows_out, extra=np.column_stack((t, axle, device))[index::5].tolist())


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--first-fid", type=int, required=True)
    parser.add_argument("--count", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(recorded_turn(args.directory, args.first_fid, args.count), allow_nan=False))
