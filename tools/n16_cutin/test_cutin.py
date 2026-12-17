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
from .pipeline import Pipeline
from .snapshot import HEADER, MAX_BYTES, Hold, Input, driving_health, motion, read_packet
from .tracking import Box, Lane, Tracker, project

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


if __name__ == '__main__':
  unittest.main()
