"""Deterministic fixtures for both camera orientations, replay and disengagement."""

from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import time
import unittest  # noqa: TID251  On-device tests run in the stock Jetlink venv without pytest.
from unittest.mock import patch  # noqa: TID251  Same standard-library harness.

from .longitudinal import DecelPlan, Motion
from .pipeline import Pipeline, filter_hood
from .snapshot import HEADER, MAX_BYTES, Hold, Input, driving_health, motion, read_packet
from .tracking import Box, Lane, Tracker, VirtualPath, project, virtual_view

LANE = Lane(((1.0, 0.3, 6.0), (0.5, 0.3, 30.0)), ((1.0, 0.7, 6.0), (0.5, 0.7, 30.0)), ((1.0, 0.5, 6.0), (0.5, 0.5, 30.0)), 1.4)
CAR = Motion(18.0, 0.0, 0.0, 1.2, True, False, 'drive', True)


def sample(i, lag=0):
  from .snapshot import Sample

  ns = 10**10 + i * 10**8
  return Sample(200 + 2 * i, ns, ns - lag, 30 + i * 0.1, ns * 1e-9 + 0.018, 0.0, b'', LANE, False, i >= 3, replace(CAR, active=i >= 3), 24.0, 'wide')


def box(i, right=False, clipped=False):
  left = 0.08 + 0.021 * i
  right_edge = left + 0.16
  left = 0.0 if clipped else left
  bottom = 0.83 + 0.006 * i
  height = 0.24 + 0.006 * i
  x1, x2 = (1 - right_edge, 1 - left) if right else (left, right_edge)
  return Box(x1, bottom - height, x2, bottom, 0.93, 2)


def run_clip(n=9, right=False, clipped=False, lag=0, pipeline=None):
  pipe = pipeline or Pipeline()
  rows = []
  for i in range(n):
    s = sample(i, lag)
    rows.append(pipe.evaluate(s, [box(i, right, clipped)], s.arrival + 0.005))
  return rows


class CrossingTest(unittest.TestCase):
  def test_preview_uses_the_reported_strength_without_changing_observations(self):
    measurements = []
    for level, expected in ((-1, -0.04), (0, -0.05), (1, -0.06)):
      p = Pipeline()
      for i in range(5):
        s = replace(sample(i), strength=level)
        row = p.evaluate(s, [box(i)], s.arrival + 0.005)
      self.assertAlmostEqual(row['plan']['planned_a'], expected)
      self.assertFalse(row['control_output'])
      self.assertTrue(row['measurements'])
      measurements.append(row['measurements'])
    self.assertEqual(measurements[0], measurements[1])
    self.assertEqual(measurements[1], measurements[2])

  def test_cruise_transition_does_not_drop_tracks(self):
    for right in [False, True]:
      rows = run_clip(right=right)
      self.assertEqual([r['tracks'][0]['id'] for r in rows], [1] * 9)
      self.assertEqual(rows[2]['tracks'][0]['state'], 'approach')
      self.assertEqual(rows[4]['tracks'][0]['state'], 'confirmed')
      self.assertEqual(rows[4]['tracks'][0]['side'], 'right' if right else 'left')
      self.assertFalse(any(r['control_output'] for r in rows))
      self.assertFalse(any(r['plan']['would_decelerate'] for r in rows[:4]))
      self.assertAlmostEqual(rows[4]['plan']['planned_a'], -0.05)
      self.assertAlmostEqual(rows[-1]['plan']['planned_a'], -0.25)

  def test_one_tick_alignment(self):
    rows = run_clip(lag=50_000_000)
    self.assertEqual(rows[4]['plan']['reason'], 'awaiting_model')
    self.assertAlmostEqual(rows[5]['plan']['planned_a'], -0.05)
    self.assertAlmostEqual(rows[5]['plan_age_ms'], 123.0)

  def test_pending_contact_never_coasts(self):
    for mode in ('lost', 'late', 'override', 'ego_change', 'switch', 'disabled'):
      pipe = Pipeline()
      run_clip(5, lag=50_000_000, pipeline=pipe)
      s = sample(5, 50_000_000)
      if mode == 'override':
        s = replace(s, motion=replace(CAR, override=True))
      if mode == 'disabled':
        s = replace(s, motion=replace(CAR, active=False))
      if mode == 'ego_change':
        s = replace(s, ego_change=True)
      if mode == 'switch':
        s = replace(s, camera='road')
      r = pipe.evaluate(s, [] if mode == 'lost' else [box(5)], s.arrival + (0.09 if mode == 'late' else 0.005))
      self.assertFalse(r['plan']['would_decelerate'], mode)

  def test_repeat_gap_ego(self):
    p = Pipeline()
    run_clip(5, pipeline=p)
    s = sample(4)
    with self.assertRaisesRegex(Hold, 'repeat'):
      p.evaluate(s, [box(4)], s.arrival)
    for i in (8, 9):
      s = replace(sample(i), ego_change=i == 9)
      self.assertFalse(p.evaluate(s, [box(i)], s.arrival)['tracks'])

  def test_duplicate_class_and_pass(self):
    t = Tracker()
    for i in range(10):
      b = box(0)
      tracks = t.observe(i, 2.0 + 0.1 * i, [b, replace(b, cls=7, score=0.4)], LANE)
      self.assertEqual(len(tracks), 1)
      self.assertEqual(tracks[0]['state'], 'adjacent')
      self.assertIsNone(tracks[0]['entry'])

  def test_no_evidence(self):
    t = Tracker()
    self.assertFalse(t.observe(1, 1.0, [box(0)], None))
    self.assertFalse(t.observe(2, 1.1, [box(0)], LANE, True))
    self.assertFalse(t.observe(3, 1.2, [box(9)], LANE))
    self.assertFalse(t.observe(4, 1.3, [replace(box(0), y2=0.999)], LANE))
    for i in range(10):
      b = replace(box(i), y1=0.59, y2=0.83)
      for track in t.observe(10 + i, 2.0 + i * 0.1, [b], LANE):
        self.assertIsNone(track['entry'])

  def test_clipped_contact(self):
    for right in [False, True]:
      rows = run_clip(11, right=right, clipped=True)
      self.assertTrue(rows[4]['tracks'][0]['entry']['clipped'])
      self.assertEqual(min(r['plan']['planned_a'] for r in rows), -0.25)

  def test_projected_lanes(self):
    def line(y):
      return {'x': [2.0, 5.0, 10.0, 15.0, 22.0], 'y': [y] * 5, 'z': [1.3] * 5}

    model = {'laneLines': [line(y) for y in (-5.0, -1.8, 1.8, 5.0)], 'position': line(0.0), 'laneLineProbs': [0.8] * 4}
    cal = {'calStatus': 'calibrated', 'rpyCalib': [0.0] * 3}
    args = (model, cal, 'ox03c10', (1928, 1208))
    road = project(*args)
    self.assertIsNone(project(*args, wide=True))
    cal['wideFromDeviceEuler'] = [0.0] * 3
    wide = project(*args, wide=True)
    self.assertGreater(road.focal, wide.focal)
    self.assertAlmostEqual(wide.path[2][1], 0.5)
    self.assertAlmostEqual(wide.left[2][1], 0.5 - 567.0 * 0.18 / 1928)
    model['laneLineProbs'][2] = 0.01
    self.assertIsNone(project(*args, wide=True))


class AdjacentTest(unittest.TestCase):
  @staticmethod
  def vehicle(center, kind=2):
    x = .5 + .15 * center
    half = .038 if kind == 2 else .082
    return Box(x-half, .45, x+half, .7, .82, kind)

  def test_second_lane_inward_car_and_truck_are_boxes_only(self):
    for side in (-1, 1):
      for width in (0., 3.2):
        for kind, final in ((2, 2.12), (7, 2.015), (2, 1.50)):
          lane = Lane(((1., .425, 12.), (.5, .425, 12.)), ((1., .575, 12.), (.5, .575, 12.)),
                      LANE.path, .5625, width)
          pipe = Pipeline()
          for i in range(6):
            s = replace(sample(i), lane=lane)
            target = self.vehicle(side*(final + (5-i)*.024), kind)
            row = pipe.evaluate(s, [target], s.arrival+.003)
            self.assertEqual(row['boxes'], 1)
            self.assertEqual(row['tracks'], [])
            self.assertEqual(row['measurements'], [])
            self.assertFalse(row['plan']['would_decelerate'])

  def test_exit_and_reentry_restarts_crossing_history(self):
    lane = Lane(((1., .425, 12.), (.5, .425, 12.)), ((1., .575, 12.), (.5, .575, 12.)),
                LANE.path, .5625)
    for side in (-1, 1):
      tracker = Tracker()
      for i, offset in enumerate((1.44, 1.40, 1.36, 1.51, 1.32)):
        tracks = tracker.observe(i, i*.1, [self.vehicle(side*offset)], lane)
        if i == 2:
          self.assertEqual(tracks[0]['state'], 'approach')
        if i == 3:
          self.assertEqual(tracks, [])
      self.assertEqual(tracks[0]['state'], 'adjacent')
      self.assertEqual(len(tracker.tracks[tracks[0]['id']].contacts), 1)


class VirtualLaneTest(unittest.TestCase):
  calibration = dict(calStatus='calibrated', height=[1.2], rpyCalib=[0.] * 3, wideFromDeviceEuler=[0.] * 3)
  shape = (1928, 1208)

  @staticmethod
  def model(i, width=None):
    xs = [0., 2., 4., 6., 8., 10., 12., 14., 16., 18., 22., 26., 32., 38.]

    def line(y, z=1.2):
      return dict(x=xs, y=[y] * len(xs), z=[z] * len(xs))

    pos = dict(line(0, 0), yStd=[.10] * len(xs), t=[x / 15. for x in xs])
    return dict(frameId=i, timestampEof=10_000_000_000 + i * 50_000_000, position=pos,
                laneLines=[{}, line(-width / 2), line(width / 2), {}] if width else [],
                laneLineProbs=[0., .9, .9, 0.] if width else [])

  def path(self, width=None):
    path = VirtualPath()
    for i in range(3):
      corridor = path.update(self.model(i, width), self.calibration, 1, False)
      if i < 2:
        self.assertIsNone(corridor)
    self.assertIsNotNone(corridor)
    return path, corridor

  @staticmethod
  def car(lane, i, d, right=False):
    # Ground projection of a 1.8 x 1.6 m car moving inward from the left.
    f = lane.focal
    x = .5 - f * (2.18 - .18 * i) / d
    y = .5 + f * 1928 / 1208 * 1.2 / d
    x1, x2 = x - f * 1.8 / d, x
    if right:
      x1, x2 = 1 - x2, 1 - x1
    return Box(x1, y - f * 1928 / 1208 * 1.6 / d, x2, y, .90, 2)

  def test_measured_width_hold_slew_and_reset(self):
    path, corridor = self.path(3.6)
    self.assertAlmostEqual(corridor.width, 3.6)
    for i in range(3, 43):
      self.assertAlmostEqual(path.update(self.model(i), self.calibration, 1, False).width, 3.6)
    self.assertAlmostEqual(path.update(self.model(43), self.calibration, 1, False).width, 3.59)
    self.assertIsNone(path.update(self.model(44), self.calibration, 2, False))
    self.assertEqual(path.width, 3.2)
    self.assertEqual(self.path(4.9)[1].width, 3.2)

  def test_short_unstable_or_missing_plan_does_not_extend(self):
    for key, value in [('yStd', .31), ('y', .18), ('z', -.12), ('x', 16.), ('t', 3.2)]:
      path, _ = self.path()
      now = self.model(3)
      now['position'][key][9] = value
      corridor = path.update(now, self.calibration, 1, False)
      self.assertIsNotNone(corridor)
      self.assertLess(corridor.points[-1][0], 18.1, key)
    for kwargs in ({'height': []}, {'calStatus': 'uncalibrated'}, {'height': [float('nan')]}):
      path, _ = self.path()
      self.assertIsNone(path.update(self.model(3), dict(self.calibration, **kwargs), 1, False))
    for key in ('t', 'yStd', 'z'):
      path, _ = self.path()
      now = self.model(3)
      now['position'][key] = []
      self.assertIsNone(path.update(now, self.calibration, 1, False))
    path, corridor = self.path()
    self.assertIsNone(path.update(self.model(4), self.calibration, 1, False))
    self.assertIsNone(path.update(self.model(5), self.calibration, 1, True))
    self.assertIsNone(corridor.project(self.calibration, 'unknown', self.shape, True))
    self.assertIsNone(corridor.project(dict(self.calibration, wideFromDeviceEuler=[]), 'ox03c10', self.shape, True))

  def test_input_requires_live_aligned_model_even_without_lines(self):
    from .snapshot import Events

    wide, road = Input(None, 'wide'), Input(None, 'road')
    for i in range(1, 9):
      model = self.model(i, 3.4 if i in (4, 6) else None)
      stamp = model['timestampEof']
      capture = stamp * 1e-9
      sent = capture + .04
      camera = dict(frameId=i, timestampEof=stamp, sensor='ox03c10')
      model.update(modelExecutionTime=.03, frameDropPerc=0., frameAge=0, meta={'laneChangeState': 'off'})
      car = dict(gearShifter='drive', vEgo=15., aEgo=0., yawRate=0., steeringAngleDeg=0.,
                 leftBlinker=False, rightBlinker=False, cruiseState={'enabled': True})
      fields = dict(wideRoadCameraState=camera, roadCameraState=camera, modelV2=model, liveCalibration=self.calibration,
                    carState=car, selfdriveState={'enabled': True}, livePose=dict(inputsOK=True, posenetOK=True, sensorsOK=True),
                    cameraOdometry={})
      frame = dict(frame=i, capture_time=capture, capture_ns=stamp, width=384, height=240, jpeg='YQ==',
                   source_width=1928, source_height=1208)
      data = dict(sent=sent, cameras=dict(road=frame, wide=frame), cutin_link=dict(session='s'))
      events = Events(None, data)
      events.get = lambda name, *args: fields[name]
      if i < 3:
        with self.assertRaisesRegex(Hold, 'lane_unavailable'):
          wide.sample(sent, data, sent, events=events)
      elif i <= 6:
        a = wide.sample(sent, data, sent, events=events)
        b = road.sample(sent, data, sent, events=events)
        self.assertEqual(a.lane.virtual_width, b.lane.virtual_width)
        self.assertEqual(bool(a.lane.virtual_width), i in (3, 5))
        self.assertEqual(hasattr(events, 'corridor'), i in (3, 5))
        self.assertGreater(b.lane.focal, a.lane.focal)
        self.assertFalse(a.motion.healthy)
      else:
        if i == 7:
          model['timestampEof'] -= 150_000_000
        else:
          model['frameAge'] = 1
        with self.assertRaisesRegex(Hold, 'unaligned' if i == 7 else 'n16_timing'):
          wide.sample(sent, data, sent, events=events)

  def test_short_reliable_path_has_no_30m_extension(self):
    path, _ = self.path()
    now = self.model(3)
    now['position']['yStd'][4] = .45
    corridor = path.update(now, self.calibration, 1, False)
    lane = corridor.project(self.calibration, 'ox03c10', self.shape, True)
    self.assertEqual(virtual_view(lane, 640, 400)['range_m'], 6)
    self.assertIsNone(lane.measure(self.car(lane, 0, 6.1)))

  def test_visible_limit_in_both_cameras(self):
    _, corridor = self.path()
    for wide in (True, False):
      lane = corridor.project(self.calibration, 'ox03c10', self.shape, wide)
      self.assertEqual(virtual_view(lane, 384, 240)['range_m'], 30)
      self.assertAlmostEqual(lane.measure(self.car(lane, 0, 30.))[2], 30.)
      self.assertIsNone(lane.measure(self.car(lane, 0, 30.01)))
      self.assertIsNone(lane.measure(replace(self.car(lane, 0, 15.), bottom_clipped=True)))
      self.assertAlmostEqual(lane.measure(self.car(lane, 0, 30.))[-1], 3.2)

  def test_one_contact_across_loss_and_return_of_lane_lines(self):
    _, corridor = self.path()
    lane = corridor.project(self.calibration, 'ox03c10', self.shape, True)
    real = replace(lane, virtual_width=0.)
    for mode in ('real', 'loss', 'return', 'virtual'):
      pipe = Pipeline()
      for i in range(6):
        visible = mode == 'real' or (mode == 'loss' and i < 4) or (mode == 'return' and i >= 4)
        item = replace(sample(i), lane=real if visible else lane)
        row = pipe.evaluate(item, [self.car(lane, i, 15. - .3 * i)], item.arrival + .005)
        self.assertEqual(len(row['tracks']), 1)
        self.assertEqual(bool(row['native_lanes']), visible)
        if visible:
          self.assertIsNone(row['virtual_lane'])
        else:
          self.assertEqual(row['virtual_lane']['range_m'], 30)
        self.assertEqual(row['tracks'][0]['basis'], 'real' if visible else 'virtual')
        self.assertEqual(row['tracks'][0]['id'], 1)
        self.assertEqual(len(row['measurements']), int(i == 5))
      self.assertAlmostEqual(row['plan']['planned_a'], -.05)

  def test_no_virtual_geometry_while_visible_then_immediate_loss(self):
    from . import tracking

    path = VirtualPath()
    with patch.object(tracking, '_stations', wraps=tracking._stations) as stations:
      for i in range(6):
        self.assertIsNone(path.update(self.model(i, 3.6), self.calibration, 1, False, needed=False))
      stations.assert_not_called()
      self.assertEqual(len(path.history), 3)
      corridor = path.update(self.model(6), self.calibration, 1, False)
      self.assertAlmostEqual(corridor.width, 3.6)
      self.assertEqual(stations.call_count, 3)
      path.update(self.model(7), self.calibration, 1, False)
      self.assertEqual(stations.call_count, 4)

  def test_changed_boundary_cannot_manufacture_crossing(self):
    lane = self.path()[1].project(self.calibration, 'ox03c10', self.shape, True)
    real = replace(self.path(2.7)[1].project(self.calibration, 'ox03c10', self.shape, True), virtual_width=0.)
    pipe = Pipeline()
    for i in range(6):
      item = replace(sample(i), lane=real if i < 4 else lane)
      row = pipe.evaluate(item, [self.car(lane, i, 14. - .3 * i)], item.arrival + .005)
      self.assertEqual(row['tracks'][0]['id'], 1)
      self.assertFalse(row['measurements'])
    self.assertEqual(len(pipe.tracker.tracks[1].contacts), 2)
    self.assertFalse(pipe.tracker.tracks[1].outside)

  def test_label_change_requires_unambiguous_matching_vehicle(self):
    lane = self.path()[1].project(self.calibration, 'ox03c10', self.shape, True)
    b = self.car(lane, 0, 15.)
    for boxes in ([replace(b, cls=3)], [replace(b, cls=7, x1=b.x1-.011)],
                  [replace(b, cls=5, x1=b.x1-.012, x2=b.x2-.012)],
                  [replace(b, cls=5, x1=b.x1-.002), replace(b, cls=7, x2=b.x2+.002)], []):
      tracker = Tracker()
      tracker.observe(1, 1., [b], lane)
      rows = tracker.observe(2, 1.05, boxes, lane)
      self.assertNotIn(1, tracker.tracks)
      self.assertTrue(all(not r['entry'] for r in rows))

  def test_pending_contact_follows_same_vehicle_across_labels(self):
    pipe = Pipeline()
    for i, kind in enumerate((2, 7, 2, 5, 2, 7)):
      item = sample(i, 50_000_000)
      row = pipe.evaluate(item, [replace(box(i), cls=kind)], item.arrival + .005)
      self.assertEqual(row['tracks'][0]['id'], 1)
      self.assertEqual(len(pipe.tracker.tracks[1].contacts), i + 1)
    self.assertAlmostEqual(row['plan']['planned_a'], -.05)

  def test_visible_boundary_excludes_virtual_crossing(self):
    lane = self.path()[1].project(self.calibration, 'ox03c10', self.shape, True)
    real = self.path(2.7)[1].project(self.calibration, 'ox03c10', self.shape, True)
    real = replace(real, virtual_width=0., left=tuple((y, x + .01, d) for y, x, d in real.left))
    pipe = Pipeline()
    for i in range(6):
      item = replace(sample(i), lane=real)
      row = pipe.evaluate(item, [self.car(lane, i, 15. - .3 * i)], item.arrival + .005)
      self.assertFalse(row['measurements'])

  def test_small_wide_boxes_are_not_admitted_to_real_tracker(self):
    from .detector import Detector

    lane = self.path()[1].project(self.calibration, 'ox03c10', self.shape, True)
    b = self.car(lane, 0, 29.)
    self.assertFalse(b.valid())
    self.assertTrue(b.valid(virtual_wide=True))
    self.assertFalse(replace(b, score=.59).valid(virtual_wide=True))
    cropped = replace(b, y1=(b.y1 - .12) / .48, y2=(b.y2 - .12) / .48)
    detector = Detector(None, (384, 256))
    detector.wide = lambda image: [cropped]
    import numpy as np
    self.assertEqual(len(detector.detect_wide(np.zeros((400, 640, 3), dtype=np.uint8))), 1)
    self.assertFalse(Tracker().observe(1, 1., [b], replace(lane, virtual_width=0.)))
    for step in (0., .1, .6):
      pipe = Pipeline()
      for i in range(7):
        item = replace(sample(i), lane=lane)
        row = pipe.evaluate(item, [self.car(lane, i, 29. - step * i)], item.arrival + .005)
      self.assertEqual(row['plan']['would_decelerate'], step == .6)
      self.assertEqual(bool(row['measurements']), step == .6)

  def test_virtual_entry_through_receipt_and_native_consumer(self):
    from .consumer import Consumer
    from .observe import observation
    from .wire import Receipt

    for right in (False, True):
      lane = self.path()[1].project(self.calibration, 'ox03c10', self.shape, True)
      pipe = Pipeline()
      session = 'a' * 32
      with tempfile.TemporaryDirectory() as directory:
        consumer = Consumer(Path(directory) / 'test', Path(directory) / 'enabled')
        for i in range(6):
          item = replace(sample(i), lane=lane)
          kind = (2, 7, 2, 5, 7, 2)[i] if right else 2
          vehicle = replace(self.car(lane, i, 15. - .3 * i, right), cls=kind)
          row = pipe.evaluate(item, [vehicle], item.arrival + .005)
          self.assertEqual(len(pipe.tracker.tracks[1].contacts), i + 1)
        msg = observation(item, row, session)
        self.assertEqual(len(msg['entries']), 1)
        stamp = item.source_ns
        receipt = Receipt(session, lambda: stamp + 35_000_000)
        receipt.issue(item.frame, stamp)
        packet = receipt.accept(msg)
        with self.assertRaises(ValueError):
          receipt.accept(msg)
        for changes in ({'active': False}, {'healthy': False}, {'gear': 'reverse'}):
          self.assertFalse(consumer.step(0., replace(CAR, **changes), packet, stamp, stamp + 50_000_000, .05)[1])
        self.assertFalse(consumer.step(0., CAR, packet, stamp, stamp + 200_000_000, .05)[1])
        target, applied = consumer.step(0., CAR, packet, stamp, stamp + 50_000_000, .05)
        self.assertTrue(applied)
        self.assertAlmostEqual(target, -.025)
        self.assertEqual(consumer.step(-1., CAR, packet, stamp, stamp + 50_000_000, .05), (-1., False))
        self.assertFalse(consumer.step(0., replace(CAR, override=True), packet, stamp, stamp + 60_000_000, .05)[1])


class HoodTest(unittest.TestCase):
  shape = (1928, 1208)
  reflection = Box(0.344, 0.523, 0.679, 0.852, 0.683, 2)
  sedan = Box(0.165, 0.451, 0.380, 0.612, 0.775, 2)

  @staticmethod
  def wide_lane():
    def scale(points):
      return tuple((0.8 * y, x, d) for y, x, d in points)

    return Lane(scale(LANE.left), scale(LANE.right), scale(LANE.path), LANE.focal)

  def test_filter_before_tracking_and_display_only_on_wide(self):
    original = [self.sedan, self.reflection]
    for camera, expected in [('wide', [self.sedan]), ('road', original)]:
      p = Pipeline()
      s = replace(sample(0), camera=camera, shape=self.shape, lane=self.wide_lane())
      with patch('tools.n16_cutin.pipeline.decode_jpeg', return_value=object()), patch.object(p.tracker, 'observe', return_value=[]) as track:
        result = p.infer(s, lambda _: original, lambda: s.arrival + 0.004)
      self.assertEqual(track.call_args.args[2], expected)
      self.assertEqual(result['boxes'], len(expected))
      self.assertEqual([d['confidence'] for d in result['detections']], [b.score for b in expected])
      self.assertEqual(original, [self.sedan, self.reflection])

  def test_keep_uncertain_geometry_and_real_vehicle_candidates(self):
    b = self.reflection
    lane = self.wide_lane()
    self.assertIsNotNone(LANE.measure(b))
    for other in (None, LANE, replace(lane, left=()), replace(lane, right=LANE.right), replace(lane, left=LANE.left)):
      self.assertEqual(filter_hood([b], 'wide', self.shape, other), [b])
    for shape in ((), (1344, 760), (384, 240)):
      self.assertEqual(filter_hood([b], 'wide', shape, lane), [b])
    keep = [
      self.sedan, replace(b, score=0.75), replace(b, y1=0.29), replace(b, y2=0.81),
      replace(b, x1=0.0, x2=0.34), replace(b, x1=0.66, x2=1.0),
      replace(b, x1=0.12, x2=0.48), replace(b, x1=0.52, x2=0.88),
      replace(b, x1=0.42, x2=0.58), replace(b, x1=0.2, x2=0.8),
      *(replace(b, cls=c) for c in (3, 5, 7)),
    ]
    self.assertEqual(filter_hood([b, *keep, replace(b, y2=0.94)], 'wide', self.shape, lane), keep)

  def test_both_side_entries_and_clipped_contacts_keep_first_frame(self):
    lane = self.wide_lane()
    for right in (False, True):
      for clipped in (False, True):
        before, after = Pipeline(), Pipeline()
        rows = []
        for i in range(9):
          s = replace(sample(i), shape=self.shape, lane=lane)
          b = box(i, right, clipped)
          vehicle = replace(b, y1=b.y1 * 0.8, y2=b.y2 * 0.8)
          raw = [vehicle, self.reflection]
          control = before.evaluate(s, raw, s.arrival + 0.004)
          with patch('tools.n16_cutin.pipeline.decode_jpeg', return_value=object()):
            result = after.infer(s, lambda _: raw, lambda: s.arrival + 0.004)
          for field in ('tracks', 'measurements', 'plan', 'native_path', 'native_lanes'):
            self.assertEqual(result[field], control[field])
          self.assertEqual(result['boxes'], 1)
          rows.append(result)
        self.assertEqual(rows[2]['tracks'][0]['state'], 'approach')
        self.assertTrue(rows[4]['measurements'])

  def test_parked_preview_respects_camera_and_has_no_control_output(self):
    from .observe import preview_infer

    frame = dict(width=384, height=240, source_width=1928, source_height=1208, capture_time=1., jpeg='YQ==', frame=3)
    for camera, count in [('wide', 1), ('road', 2)]:
      with patch('tools.n16_cutin.observe.time.monotonic', return_value=1.), patch('tools.n16_cutin.observe.decode_jpeg'):
        result = preview_infer(frame, 1., {'sent': 1.}, lambda _: [self.sedan, self.reflection], camera)
      self.assertEqual(result['camera'], camera)
      self.assertEqual(result['boxes'], count)
      self.assertEqual(len(result['detections']), count)
      self.assertEqual(result['measurements'], [])
      self.assertFalse(result['control_output'])

  def test_road_only_detection_survives_dual_merge(self):
    from .fusion import Fusion

    s = replace(sample(0), shape=self.shape, lane=self.wide_lane())
    with patch('tools.n16_cutin.pipeline.decode_jpeg', return_value=object()):
      primary = Pipeline().infer(s, lambda _: [self.reflection], lambda: s.arrival + 0.004)
    self.assertFalse(primary['detections'])
    b = self.reflection
    other = dict(frame=s.frame, tracks=[], detections=[dict(box=[b.x1, b.y1, b.x2, b.y2], kind=b.cls, confidence=b.score)])
    merged = Fusion().merge(primary, other, lambda road: road)
    self.assertEqual([d['source'] for d in merged['detections']], ['road'])
    self.assertFalse(merged['measurements'])


class PlannerTest(unittest.TestCase):
  def step(self, car=CAR, dt=0.1, age=45, dist=12.0, closing=2.0, **kwargs):
    entry = {'distance': dist, 'closingSpeed': closing, 'clipped': False}
    return DecelPlan().step(car, [{'entry': entry, 'state': 'confirmed'}], 10**9, 10**9, 10**9 + age * 10**6, dt, **kwargs)

  def test_restore_rate(self):
    for level, expected in [(-1, -0.04), (0, -0.05), (1, -0.06)]:
      self.assertAlmostEqual(self.step(strength=level)['planned_a'], expected)
    self.assertEqual(self.step(replace(CAR, native=-1.0))['planned_a'], -1.0)
    r = self.step(replace(CAR, native_speed=17.0, native_jerk=-0.9))
    self.assertEqual((r['target_speed'], r['target_jerk']), (17.0, -0.9))

  def test_guards(self):
    for opts in (
      {'gear': 'reverse'},
      {'override': True},
      {'healthy': False},
      {'active': False},
      {'accel': float('nan')},
      {'speed': -1.0},
      {'follow': None},
      {'native': None},
    ):
      self.assertFalse(self.step(replace(CAR, **opts))['would_decelerate'])
    for opts in (
      {'dt': 0.101},
      {'dt': 0.0},
      {'age': 200},
      {'age': -1},
      {'closing': 0.39},
      {'closing': 21.0},
      {'dist': 46.0},
      {'dist': 2.0},
      {'dist': 40.0, 'closing': 0.5},
    ):
      self.assertFalse(self.step(**opts)['would_decelerate'])

  def test_no_restore_after_override(self):
    d = DecelPlan()
    entry = {'distance': 11.0, 'closingSpeed': 2.0, 'clipped': False}
    args = [{'entry': entry, 'state': 'confirmed'}]
    d.step(replace(CAR, override=True), args, 100, 102, 150, 0.05)
    d.step(replace(CAR, override=True), args, 110, 112, 120, 0.05)
    self.assertFalse(d.step(CAR, args, 140, 155, 170, 0.05)['would_decelerate'])
    self.assertTrue(d.step(CAR, args, 160, 165, 170, 0.05)['would_decelerate'])
    self.assertFalse(d.step(CAR, args, 160, 165, 180, 0.05)['would_decelerate'])


class InputTest(unittest.TestCase):
  def test_input_deadline_before_gpu(self):
    from .observe import ready

    with patch('tools.n16_cutin.observe.resources'), patch.object(Input, 'sample', return_value=sample(0)):
      self.assertEqual(ready(Input(None), 0.0, {}, 0.0, lambda: 0.010).frame, 200)
      with self.assertRaisesRegex(Hold, 'late_input'):
        ready(Input(None), 0.0, {}, 0.0, lambda: 0.019)

  def test_cruise_and_location(self):
    data = {
      'livePose': {'inputsOK': True, 'posenetOK': True, 'sensorsOK': True},
      'cameraOdometry': {},
      'selfdriveState': {'enabled': True, 'active': True, 'alertStatus': 'normal', 'alertType': ''},
      'modelV2': {'modelExecutionTime': 0.028, 'frameDropPerc': 0.0, 'frameAge': 0},
    }
    self.assertTrue(driving_health(data.__getitem__)[0]['enabled'])
    data['modelV2']['modelExecutionTime'] = 0.0499
    self.assertTrue(driving_health(data.__getitem__)[0]['enabled'])
    data['modelV2']['modelExecutionTime'] = 0.028
    for key, name, val in [
      ('livePose', 'inputsOK', False),
      ('selfdriveState', 'alertType', 'locationdTemporaryError/softDisable'),
      ('modelV2', 'frameDropPerc', 1.0),
      ('modelV2', 'modelExecutionTime', 0.050),
      ('modelV2', 'frameAge', 1),
    ]:
      before = data[key][name]
      data[key][name] = val
      with self.assertRaises(Hold):
        driving_health(data.__getitem__)
      data[key][name] = before
    self.assertFalse(motion(data.__getitem__, {'vEgo': 10.0, 'aEgo': 0.0}, data['selfdriveState']).active)

  def test_stale_and_reconnect(self):
    gate = Input(None, 'wide')
    with self.assertRaisesRegex(Hold, 'no_wide_preview'):
      gate.sample(10.0, {'sent': 3.0}, 10.0)
    cam = {'capture_time': 3.1, 'width': 384, 'height': 240, 'frame': 100}
    with self.assertRaisesRegex(Hold, 'camera_stale'):
      gate.sample(10.3, {'sent': 3.1, 'cameras': {'wide': cam}}, 10.3)
    with self.assertRaisesRegex(Hold, 'hud_expired'):
      gate.sample(11.0, {'sent': 4.0}, 11.3)

  def test_wire_header(self):
    with tempfile.TemporaryDirectory() as tmp:
      path = Path(tmp) / 'frame'
      for payload in (None, b'bad', HEADER.pack(time.monotonic()) + b'x' * (MAX_BYTES + 1), HEADER.pack(time.monotonic() - 1) + b'{}'):
        if payload:
          path.write_bytes(payload)
        with self.assertRaises(Hold):
          read_packet(path)
      path.write_bytes(HEADER.pack(time.monotonic()) + json.dumps({'version': 1}).encode())
      self.assertEqual(read_packet(path)[1]['version'], 1)

  def test_bound_pixel_work(self):
    from PIL import Image
    import numpy as np
    from .detector import decode, prepare

    jpeg = io.BytesIO()
    Image.new('RGB', (384, 240)).save(jpeg, format='JPEG')
    s = replace(sample(0), jpeg=jpeg.getvalue())
    out = np.zeros((1, 100, 6), np.float32)
    out[0, :3] = [[0, 8, 384, 248, 0.9, 2], [0, 8, 384, 248, 0.9, 9], [0, 8, 384, 248, 0.1, 7]]

    def fake(pixels):
      x, transform = prepare(pixels, (384, 256))
      self.assertEqual(x.shape, (1, 3, 256, 384))
      boxes = decode(out, transform)
      self.assertEqual(len(boxes), 1)
      self.assertEqual((boxes[0].x1, boxes[0].y2), (0.0, 1.0))
      return boxes

    r = Pipeline().infer(s, fake, lambda: s.arrival + 0.003)
    self.assertFalse(r['control_output'])
    clock = iter([0.0, 0.0, 0.015, 0.035])
    with self.assertRaisesRegex(Hold, 'detector_late'):
      Pipeline().infer(s, fake, lambda: s.arrival + next(clock))
    with self.assertRaisesRegex(Hold, 'camera_stale'):
      Pipeline().infer(s, fake, lambda: s.arrival + 0.2)


class EgoPathTest(unittest.TestCase):
  """Synthetic full-FOV objects and real Input -> Pipeline -> Receipt -> Consumer."""
  session = 'a' * 32

  def test_capture_age_is_bounded_by_the_current_exchange_even_after_clock_drift(self):
    self.reader = Input(None, 'wide')
    self.scene(1)
    # A 120 ms change in the relative clock offset makes a 50 ms
    # exposure appear 170 ms old. This reply took at most 2 + 3 ms.
    self.reader.last_offset = -.120
    def exchange(fields, data):
      data['cutin_link']['received'] = data['sent']
    sample, _ = self.scene(2, change=exchange)
    self.assertAlmostEqual(sample.age(sample.arrival), .055)
    self.assertEqual(sample.source_ns, 10_100_000_000)
    self.assertEqual(self.reader.timing['offset_over_ms'], 115.)
    self.assertEqual(self.reader.timing['input_ms'], 55.)
    with self.assertRaisesRegex(Hold, 'repeated_frame'):
      self.scene(2, change=exchange)
    with self.assertRaisesRegex(Hold, 'camera_stale'):
      Pipeline().infer(sample, self.fail, lambda: sample.arrival + .096)

  def test_real_delay_and_unverified_exchange_cannot_use_a_new_clock_baseline(self):
    def queued(fields, data):
      data['cutin_link'].update(received=data['sent'], now_ns=round((data['sent'] + .103) * 1e9))

    for change in (dict(received=0.), dict(roundtrip_ms=float('nan')), dict(now_ns=1), dict(session=''),
                   dict(roundtrip_ms=70.)):
      self.reader = Input(None, 'wide')
      self.scene(1)
      self.reader.last_offset = -.120
      def invalid(fields, data, change=change):
        data['cutin_link']['received'] = data['sent']
        data['cutin_link'].update(change)
      with self.subTest(change=change), self.assertRaisesRegex(Hold, 'camera_stale'):
        self.scene(2, change=invalid)
    # Even the very first packet must charge the actual 103 ms queue.
    self.reader = Input(None, 'wide')
    with self.assertRaisesRegex(Hold, 'camera_stale'):
      self.scene(2, change=queued)
    self.assertEqual(self.reader.timing['queue_ms'], 103.)
    self.assertEqual(self.reader.timing['input_ms'], 153.)

  def scene(self, i, *, side=1, yaw=0., speed=15., distance=None, offset=None, closing=3., active=True, lead=True,
            leader=None, session=None, car=None, change=None, angular=None, warning=False, height=1.6):
    from .snapshot import Events
    from .wire import N16

    x = 15. - .05*i*closing if distance is None else distance
    k = yaw / speed if speed else 0.
    y = (1 - (1 - (k*x)**2)**.5) / k if k else 0.
    y += side * (2.40 - .09*i if offset is None else offset)
    stamp = 10**10 + i*50_000_000
    sent = stamp*1e-9 + .050
    camera = dict(frameId=i, timestampEof=stamp, sensor='ox03c10')
    model = VirtualLaneTest.model(i)
    model['position']['yStd'] = [.9]*len(model['position']['x'])
    model.update(modelExecutionTime=.032, frameDropPerc=0., frameAge=0,
                 meta={'laneChangeState': 'off', 'cutinModelSha256': N16})
    if lead:
      model['current_lead'] = leader or (x, y, speed-closing, 1., .2, .25)
    cs = dict(gearShifter='drive', vEgo=speed, aEgo=0., yawRate=-yaw, steeringAngleDeg=-yaw*65,
              leftBlinker=False, rightBlinker=False, cruiseState={'enabled': active}, canTimeout=False, canValid=True,
              gasPressed=False, steeringPressed=False, brakePressed=False)
    cs.update(car or {})
    fields = dict(wideRoadCameraState=camera, modelV2=model, liveCalibration=VirtualLaneTest.calibration,
                  carState=cs, selfdriveState=dict(enabled=active, active=active, alertStatus='critical' if warning else 'normal'),
                  livePose=dict(inputsOK=True, posenetOK=True, sensorsOK=True, yaw=yaw if angular is None else angular),
                  cameraOdometry={}, carControl=dict(longActive=active), controlsState=dict(forceDecel=False, longControlState='pid'),
                  longitudinalPlan=dict(aTarget=0., tFollow=1.2, shouldStop=False))
    frame = dict(frame=i, capture_time=stamp*1e-9, capture_ns=stamp, width=640, height=400, jpeg='YQ==',
                 source_width=1928, source_height=1208)
    link = dict(session=session or self.session, model=N16, roundtrip_ms=3., now_ns=stamp+52_000_000)
    data = dict(sent=sent, cameras=dict(wide=frame), n16_ready=True, preview_only=False, cutin_link=link,
                driving_model=N16, dual_camera=True)
    if change:
      change(fields, data)
    ev = Events(None, data)
    ev.get = lambda name, *args: fields[name]
    self.inputs = ev, data
    s = self.reader.sample(sent, data, sent, events=ev)
    f, fy = 567/1928, 567/1208
    v = .5 + fy*1.2/x
    b = Box(.5+f*(y-.9)/x, v-fy*height/x, .5+f*(y+.9)/x, v, .9, 2)
    return s, b

  def run_series(self, opts=lambda i: {}, count=14, adjust=lambda i, b: [b]):
    self.reader = Input(None, 'wide')
    pipe = Pipeline()
    rows = []
    for i in range(1, count+1):
      s, b = self.scene(i, **opts(i))
      self.assertIsNone(s.lane)
      row = pipe.evaluate(s, adjust(i, b), s.arrival+.002)
      rows.append((s, row))
    return rows

  def test_inward_on_both_sides_and_curves_reaches_native_plan(self):
    from .consumer import Consumer
    from .observe import observation
    from .wire import Receipt

    for side in (-1, 1):
      for yaw in (-.05, 0., .05):
        with self.subTest(side=side, yaw=yaw):
          rows = self.run_series(lambda i: dict(side=side, yaw=yaw))
          self.assertFalse(any(r['measurements'] for _, r in rows[:8]))
          s, row = rows[-1]
          self.assertEqual(len(row['measurements']), 1)
          self.assertEqual(row['tracks'][0]['basis'], 'ego_path')
          self.assertEqual(row['tracks'][0]['side'], 'left' if side < 0 else 'right')
          self.assertTrue(row['plan']['would_decelerate'])
          self.assertEqual(row['native_lanes'], [])
          self.assertIsNone(row['virtual_lane'])
          now = s.source_ns + 85_000_000
          receipt = Receipt(self.session, lambda: now)
          receipt.issue(s.frame, s.source_ns)
          packet = receipt.accept(observation(s, row, self.session))
          self.assertEqual(packet['camera'], 'wide')
          # The straight fixture has a 3 m/s range rate. On an arc the
          # target's tangential velocity also includes its lateral offset.
          closing = packet['entries'][0]['closingSpeed']
          self.assertLessEqual(closing, 3.)
          self.assertAlmostEqual(closing, 3., delta=.25 if yaw else .001)
          control = Consumer()
          self.assertEqual(control.step(0., s.motion, packet, s.model_ns, now, .05), (-.025, True))
          self.assertEqual(control.step(-1., s.motion, packet, s.model_ns, now, .05), (-1., False))
          self.assertEqual(control.step(0., s.motion, packet, s.model_ns, now+150_000_000, .05), (0., False))
          self.assertEqual(control.step(0., replace(s.motion, override=True), packet, s.model_ns, now, .05), (0., False))

  def test_reject_receding_crossing_turning_and_nonmatching_leads(self):
    cases = [
      lambda i: dict(closing=-2.), lambda i: dict(closing=0.),
      lambda i: dict(offset=.8), lambda i: dict(offset=2.5, yaw=.06),
      lambda i: dict(offset=1.5+.08*i), lambda i: dict(offset=2.8-.19*i),
      lambda i: dict(offset=2.4-.09*i, closing=15.),
      lambda i: dict(lead=False), lambda i: dict(lead=i % 2 == 0),
      lambda i: dict(leader=(13., 0., 12., 1., .3, 1.)),
      lambda i: dict(leader=(13., 1.3, 14.95, 1., .3, 1.)),
      lambda i: dict(leader=(13., 1.3, 12., 5., .3, 1.)),
      lambda i: dict(leader=(13., 1.3, -4., 1., .3, 1.)),
      lambda i: dict(height=1.6*(15.-.15*i)/15.),
      lambda i: dict(yaw=.012*i-.08, offset=2.2-(.012*i-.08)*(15.-.15*i)**2/30),
    ]
    for n, opts in enumerate(cases):
      with self.subTest(case=n):
        self.assertFalse(any(r['measurements'] or r['plan']['would_decelerate'] for _, r in self.run_series(opts)))

  def test_loss_occlusion_session_and_enable_do_not_inherit_an_entry(self):
    for adjust in (lambda b: [], lambda b: [b, replace(b, x1=b.x1+.002)],
                   lambda b: [replace(b, bottom_clipped=True)], lambda b: [replace(b, score=.3)]):
      rows = self.run_series(adjust=lambda i, b: adjust(b) if i == 8 else [b])
      self.assertFalse(any(r['measurements'] for _, r in rows))
    for opts in (lambda i: dict(session=('a' if i < 8 else 'b')*32),
                 lambda i: dict(active=i >= 8), lambda i: dict(active=False)):
      rows = self.run_series(opts)
      self.assertFalse(any(r['measurements'] for _, r in rows))
    pipe = Pipeline()
    for i in range(1, 13):
      s, b = self.scene(i)
      if i == 8:
        pipe.evaluate(sample(10), [box(0)], sample(10).arrival + .002)
      self.assertFalse(pipe.evaluate(s, [b], s.arrival + .002)['measurements'])

  def test_monitor_during_turn_or_override_never_grants_or_seeds_a_brake(self):
    from .observe import observation

    for field in ('leftBlinker', 'rightBlinker', 'gasPressed', 'brakePressed', 'steeringPressed', 'laneChangeState'):
      def opts(i, name=field):
        if i >= 12:
          return {}
        if name == 'laneChangeState':
          return dict(change=lambda f, d: f['modelV2']['meta'].update(laneChangeState='laneChangeStarting'))
        return dict(car={name: True})
      rows = self.run_series(opts)
      self.assertIn('approach', [t['state'] for _, r in rows[:11] for t in r['tracks']], field)
      for s, row in rows:
        self.assertEqual(observation(s, row, self.session)['entries'], [], field)
        self.assertFalse(row['plan']['would_decelerate'], field)

  def test_approach_without_lead_or_lines_does_not_authorize_control(self):
    for side in (-1, 1):
      rows = self.run_series(lambda i: dict(lead=False, side=side))
      self.assertIn('approach', [t['state'] for _, row in rows for t in row['tracks']])
      self.assertFalse(any(r['measurements'] for _, r in rows))
      for profile in (lambda i: 2.4, lambda i: 5.7-.06*i, lambda i: 2.4+.09*i):
        rows = self.run_series(lambda i: dict(side=side, yaw=.045, offset=profile(i)))
        self.assertFalse(any(t['state'] != 'adjacent' for _, row in rows for t in row['tracks']))

  def test_flickering_lines_preserve_independent_motion_and_a_single_contact(self):
    for side in (-1, 1):
      self.reader, pipe = Input(None, 'wide'), Pipeline()
      ids = set()
      for i in range(1, 15):
        def paint(fields, data, frame=i):
          model = VirtualLaneTest.model(frame, 3.2)
          fields['modelV2'].update(laneLines=model['laneLines'],
                                   laneLineProbs=model['laneLineProbs'] if frame % 2 else [0.]*4)
        s, b = self.scene(i, side=side, change=paint)
        row = pipe.evaluate(s, [b], s.arrival+.003)
        self.assertEqual(len(row['tracks']), 1)
        t = row['tracks'][0]
        ids.add(t.get('motion_id', t['id']))
        self.assertLessEqual(len(row['measurements']), 1)
        if i in (13, 14):
          self.assertEqual(t['state'], 'confirmed')
          self.assertTrue(row['plan']['would_decelerate'])
      self.assertEqual(len(ids), 1)

  def test_motion_respects_narrow_lane_and_measured_outer_boundary(self):
    self.reader = Input(None, 'wide')
    for side in (-1, 1):
      s, b = self.scene(1, side=side, offset=4.2)
      self.assertIsNotNone(s.ego_path.point(b, s.source_ns))
      self.assertIsNone(replace(s.ego_path, width=2.7).point(b, s.source_ns))
      # The metric path alone accepts this distance. A measured second
      # lane must veto both possible tracks even when the two disagree.
      center = .5
      l = Lane(((1., center-.0276, 15.), (.5, center-.0276, 15.)),
               ((1., center+.0276, 15.), (.5, center+.0276, 15.)),
               LANE.path, .294)
      self.assertGreater(abs(l.measure(b)[0]), 1.5)
      r = Pipeline().evaluate(replace(s, lane=l, ego_path=None), [b], s.arrival+.002)
      self.assertFalse(r['tracks'])
      self.assertFalse(r['measurements'])
      self.reader = Input(None, 'wide')

  def test_measured_boundary_can_veto_motion_entry(self):
    self.reader, pipe = Input(None, 'wide'), Pipeline()
    for i in range(1, 15):
      s, b = self.scene(i)
      # The right lane line stays to the left of the box on this exposure.
      l = Lane(((1., .42, 14.), (.5, .42, 14.)), ((1., .5, 14.), (.5, .5, 14.)),
               ((1., .46, 14.), (.5, .46, 14.)), .32)
      if i >= 8:
        s = replace(s, lane=l, ego_path=None)
      r = pipe.evaluate(s, [b], s.arrival+.002)
      self.assertFalse(r['measurements'])
      self.assertFalse(r['plan']['would_decelerate'])

  def test_fallback_only_with_complete_live_motion(self):
    self.reader = Input(None, 'wide')
    for kwargs in [dict(speed=0), dict(yaw=.13), dict(yaw=.04, angular=-.04), dict(warning=True),
                   dict(car=dict(canTimeout=True)),
                   dict(car=dict(gearShifter='reverse')), dict(car=dict(steeringAngleDeg=-21)),
                   dict(change=lambda f, d: d.update(preview_only=True)),
                   dict(change=lambda f, d: d.pop('driving_model')),
                   dict(change=lambda f, d: d.update(driving_model='bad')),
                   dict(change=lambda f, d: f['modelV2']['meta'].update(cutinModelSha256='')),
                   dict(change=lambda f, d: f.update(liveCalibration=dict(f['liveCalibration'], height=[]))),
                   dict(change=lambda f, d: f['livePose'].pop('yaw')),
                   dict(change=lambda f, d: f['modelV2'].update(frameAge=1)),
                   dict(change=lambda f, d: d['cutin_link'].update(roundtrip_ms=20))]:
      self.reader = Input(None, 'wide')
      with self.subTest(kwargs=kwargs), self.assertRaises(Hold):
        self.scene(1, **kwargs)

  def test_no_secondary_entry_and_no_adequate_gap_brake(self):
    from .dual import DualCamera
    s, row = self.run_series()[-1]
    dual = DualCamera(None, None)
    self.assertIsNone(dual.begin(dict(dual_camera=True, road_view=True), s.arrival, s))
    self.assertEqual(dual.reason, 'ego_path')
    self.assertTrue(row['measurements'])
    car = replace(s.motion, speed=5., follow=.5, stop_distance=.5)
    decision = DecelPlan().step(car, row['tracks'], s.source_ns, s.model_ns, s.source_ns+50_000_000, .05)
    self.assertFalse(decision['would_decelerate'])
    self.assertEqual(decision['reason'], 'adequate_gap')

  def test_withdrawal_drops_the_measurement_and_never_coasts(self):
    for opts in (dict(offset=1.50), dict(lead=False), dict(session='b'*32), dict(leader=(14., 1., 7., 1., .3, .3))):
      rows = self.run_series(lambda i: opts if i == 14 else {})
      self.assertTrue(rows[-2][1]['measurements'])
      self.assertFalse(rows[-1][1]['measurements'])
      self.assertFalse(rows[-1][1]['plan']['would_decelerate'])
    rows = self.run_series(adjust=lambda i, b: [] if i == 14 else [b])
    self.assertTrue(rows[-2][1]['measurements'])
    self.assertFalse(rows[-1][1]['measurements'])

  def test_wide_ground_inverse_with_nonzero_calibration(self):
    from .tracking import _camera
    self.reader = Input(None, 'wide')
    cal = dict(calStatus='calibrated', height=[1.214], rpyCalib=[.001, .017, -.01],
               wideFromDeviceEuler=[0., .029, -.018])
    s, _ = self.scene(1, change=lambda f, d: f.update(liveCalibration=cal))
    pixels, _ = _camera(cal, 'ox03c10', (1928, 1208), True)
    points = dict(x=[6., 9., 14., 18.], y=[-1.5, 1.6, -2., 2.2], z=[1.214]*4)
    projected = pixels(points)
    self.assertEqual(len(projected), 4)
    for (v, u, x), lateral in zip(projected, points['y'], strict=True):
      distance, side = s.ego_path.ground(u, v)
      self.assertAlmostEqual(distance, x)
      self.assertAlmostEqual(side, lateral)
    self.assertIsNone(s.ego_path.ground(.5, .1))
    self.assertIsNone(s.ego_path.ground(.1, .54))


if __name__ == '__main__':
  unittest.main()
