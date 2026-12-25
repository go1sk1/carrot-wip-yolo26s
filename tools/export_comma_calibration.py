"""Read a calibrated C3X pose. Output is a device-specific projection candidate, never a release approval."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


def candidate(cal, device, sensor, profiles, orientation, view):
    if (str(cal.calStatus) != "calibrated" or cal.calPerc < 100 or cal.validBlocks < 1 or
            len(cal.height) != 1 or not .7 <= cal.height[0] <= 2.5):
        raise ValueError("C3X mounting calibration not ready")
    euler = np.array([cal.rpyCalib, cal.wideFromDeviceEuler], dtype=float)
    if euler.shape != (2, 3) or not np.isfinite(euler).all() or np.max(np.abs(euler)) > .25:
        raise ValueError("invalid camera attitude")
    profile = profiles[(device, sensor)]
    device_from_calib = orientation(euler[0])
    wide_from_calib = orientation(euler[1]) @ device_from_calib
    out = {"note": "Device mounting pose and nominal optical model. Independent lens/ground validation pending.",
           "device": device, "sensor": sensor}
    for name, cam, rot in (("road", profile.fcam, device_from_calib), ("wide", profile.ecam, wide_from_calib)):
        # openpilot calibrated x/y/z = forward/right/down, YOLOP = forward/left/up.
        camera_to_vehicle = np.diag([1., -1., -1.]) @ (view @ rot).T
        desc = {"camera": name, "image_size": list(cam.size), "K": cam.intrinsics.tolist(),
                "distortion_model": "pinhole", "distortion": [0.] * 5,
                "R_camera_to_vehicle": camera_to_vehicle.tolist(),
                "translation_m": [0., 0., float(cal.height[0])], "validated": False}
        sha = hashlib.sha256(json.dumps(desc, sort_keys=True).encode()).hexdigest()[:12]
        out[name] = dict(desc, revision=f"{device}-{sensor}-{name}-{sha}")
    return out


def read_calibration(sensor):
    from openpilot.cereal import log
    from openpilot.common.params import Params
    from openpilot.common.transformations.camera import DEVICE_CAMERAS, view_frame_from_device_frame
    from openpilot.common.transformations.orientation import rot_from_euler
    device = Path("/sys/firmware/devicetree/base/model").read_text().strip("\x00\n ").split()[-1].lower()
    with log.Event.from_bytes(Params().get("CalibrationParams")) as ev:
        return candidate(ev.liveCalibration, device, sensor, DEVICE_CAMERAS, rot_from_euler, view_frame_from_device_frame)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensor", choices=("ox03c10", "ar0231", "os04c10"), required=True,
                        help="Use the sensor recorded by both roadCameraState and wideRoadCameraState.")
    print(json.dumps(read_calibration(parser.parse_args().sensor), indent=2, allow_nan=False))
