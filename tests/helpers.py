from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from yolop.data import Frame, Lane, Model, Pair


def model(**changes):
    values = dict(session='test-boot', model_frame_id=10, road_frame_id=10, wide_frame_id=11,
                  timestamp_ns=1_000_000_000, main_camera='road', model_id='a' * 64,
                  path_x=tuple(np.arange(0., 42., 2.)), path_y=(0.,) * 21, speed_mps=10.,
                  active=True, long_active=True, lateral_active=True, can_valid=True,
                  calibrated=True, gear='drive')
    values.update(changes)
    return Model(**values)


def pair(m=None):
    m = m or model()
    image = np.zeros((400, 640, 3), np.uint8)
    return Pair(Frame('road', m.road_frame_id, m.timestamp_ns, m.session, image),
                Frame('wide', m.wide_frame_id, m.timestamp_ns + 1_000_000, m.session, image), m)


def lane():
    x = np.arange(2., 42., 2.)
    return Lane(x, np.full_like(x, 1.8), np.full_like(x, -1.8), .95,
                np.full_like(x,5.4),np.full_like(x,-5.4))


def result(m=None, **changes):
    m = m or model()
    values = dict(version=1, session=m.session, model_id=m.model_id, model_frame_id=m.model_frame_id,
                  road_frame_id=m.road_frame_id, wide_frame_id=m.wide_frame_id, timestamp_ns=m.timestamp_ns,
                  road_capture_ns=m.timestamp_ns, wide_capture_ns=m.timestamp_ns + 1_000_000,
                  control_enabled=True, max_cutin_speed_kph=50, hold=None, calibrated_projection=True,
                  accel_limit_mps2=-.2, path_correction=None, calibration={'road':'test','wide':'test'})
    values.update(changes)
    return values


class FakePerception:
    def __init__(self, cfg, validated=True):
        self.cfg = cfg
        self.calibrations = {k: SimpleNamespace(validated=validated, revision='test-' + k) for k in ('road', 'wide')}
        self.detections = []

    def infer(self, frame, model):
        return dict(detections=self.detections, lane=lane(),
                    drive_mask=np.ones(frame.image.shape[:2], np.uint8),
                    lane_mask=np.zeros(frame.image.shape[:2], np.uint8))

