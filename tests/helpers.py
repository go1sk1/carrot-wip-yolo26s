from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np

from yolop.data import Frame, Model, Pair
from yolop.wide_pose import WidePose, pose, revision

MOUNT = (0., .02, -.01, 0., .03, -.015, 1.22)


def model(**changes):
    values = dict(session="test-boot", model_frame_id=10, road_frame_id=10, wide_frame_id=11,
                  timestamp_ns=1_000_000_000, main_camera="road", model_id="a"*64,
                  path_x=tuple(np.arange(0., 42., 2.)), path_y=(0.,)*21, speed_mps=6.,
                  active=True, long_active=True, lateral_active=True, can_valid=True,
                  calibrated=True, gear="drive", sensor="ox03c10", mount=MOUNT,
                  camera_motion=(6., 0., 0., 0., 0., 0.))
    values.update(changes)
    return Model(**values)


def turn_model(direction="left", i=0, **changes):
    x = np.arange(33, dtype=float)
    sign = 1 if direction == "left" else -1
    values = dict(model_frame_id=10+i, road_frame_id=10+i, wide_frame_id=11+i,
                  timestamp_ns=1_000_000_000+i*50_000_000, turn=direction, route_confidence=.95,
                  yaw_rate=sign*.12, camera_motion=(6., .22*sign, 0., 0., 0., sign*.12),
                  path_x=tuple(x), path_y=tuple(sign*.012*x*x))
    values.update(changes)
    return model(**values)


def pair(m=None, image=None):
    m = m or model()
    if image is None:
        image = np.zeros((400, 640, 3), np.uint8)
    return Pair(Frame("road", m.road_frame_id, m.timestamp_ns, m.session, None),
                Frame("wide", m.wide_frame_id, m.timestamp_ns + 1_000_000, m.session, image), m)


def profile():
    desc = dict(camera="wide", image_size=[1928, 1208], K=[[567.,0.,964.],[0.,567.,604.],[0.,0.,1.]],
                distortion_model="pinhole", distortion=[0.]*5, R_camera_to_vehicle=pose(MOUNT,"wide").tolist(),
                translation_m=[0.,0.,1.22], validated=False)
    desc["revision"] = revision(desc, "tizi", "ox03c10")
    return dict(sensor="ox03c10", device="tizi", wide=desc, control_approved=True,
                approval_revisions={"wide": desc["revision"]})


def guide_evidence(mode="both"):
    return dict(mode=mode, bands=12, width=3.5, offset=.13, confidence=.96, start=5., end=23.)


def result(m=None, **changes):
    m = m or model()
    values = dict(version=2, session=m.session, model_id=m.model_id, model_frame_id=m.model_frame_id,
                  road_frame_id=m.road_frame_id, wide_frame_id=m.wide_frame_id, timestamp_ns=m.timestamp_ns,
                  road_capture_ns=m.timestamp_ns, wide_capture_ns=m.timestamp_ns+1_000_000,
                  control_enabled=True, turn_enabled=True, turn=m.turn, always_lateral=m.always_lateral, hold="waiting_guide",
                  calibrated_projection=True, path_correction=None, calibration=profile()["approval_revisions"],
                  alignment=dict(approved=True, ready=True, camera="wide", checks=3, radius=.82, residual_px=.45),
                  guide=None, guide_reason=None)
    values.update(changes)
    return values


def candidate(m, mode="both", change=.01, **changes):
    delta = [float(change * max(0., 1.-abs(x-14.)/8.)) for x in m.path_x]
    return result(m, hold=None, guide=guide_evidence(mode),
                  path_correction=dict(x=list(m.path_x), delta_y=delta, mode=mode, confirmed=6, turn=m.turn),
                  **changes)


def synthetic_view(m, mode="both", offset=.25, width=3.45, camera=None):
    """Rasterize a known curved ground corridor through a pinhole camera."""
    cal = camera or WidePose(profile()).base
    x = np.linspace(2., 28., 300)
    y = np.interp(x, m.path_x, m.path_y)
    heading = np.arctan(np.gradient(y, x))
    def edge(distance):
        d = distance+offset
        ground = np.column_stack((x-d*np.sin(heading), y+d*np.cos(heading)))
        uv = cal.pixels(ground, (640, 400))
        return np.rint(uv[np.isfinite(uv).all(1)]).astype(np.int32)
    drive = np.zeros((400,640), np.uint8)
    mask = drive.copy()
    cv2.fillPoly(drive,[np.concatenate((edge(width/2), edge(-width/2)[::-1]))],1)
    if mode in ("both","left"):
        cv2.polylines(mask, [edge(width/2)], False, 1, 2)
    if mode in ("both","right"):
        cv2.polylines(mask, [edge(-width/2)], False, 1, 2)
    return dict(drive_mask=drive,lane_mask=mask)


class Aligned:
    def __init__(self, valid=True):
        self.base = WidePose(profile()).base
        self.ready = valid
        self.reason = None if valid else "waiting_live_pose"
        self.projector = self.base if valid else None

    def reset(self):
        pass

    def update(self, frame, m, drive):
        return self.base

    def report(self):
        return dict(result()["alignment"], ready=self.ready, reason=self.reason)


class FakePerception:
    def __init__(self, cfg, validated=True, mode="both", offset=.25):
        self.cfg = cfg
        self.alignment = Aligned(validated)
        self.mode, self.offset = mode, offset
        self.calls = []

    def infer(self, frame, model):
        self.calls.append(frame.camera)
        if frame.camera != "wide":
            raise AssertionError("unexpected general image")
        return synthetic_view(model, self.mode, self.offset)
