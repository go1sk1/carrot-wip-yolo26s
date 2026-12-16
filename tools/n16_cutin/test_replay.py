"""Offline regression fixtures. No device, real footage or model weights required."""

import json
import tempfile
import unittest  # noqa: TID251 - Run alongside the existing dependency-free observer test harness.
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch  # noqa: TID251 - Same harness.

import numpy as np

from .recording import Index, Recording, Scene, check_picture, validate_index
from .replay import Episodes, image_evidence, point_for, replay
from .test_cutin import LANE, box
from .tracking import Tracker

T0 = 100_000_000_000


def index(i):
  return Index(7, i, 800 + i * 2, T0 + i * 100_000_000, 256)


def run_scene(right=True, stop=None):
  recorder, tracker = Episodes(), Tracker()
  for i in range(9):
    row = index(i)
    hold = 'no_lane' if i == stop else None
    tracks = tracker.observe(row.frame, row.eof / 1e9, [box(i, right)], LANE if not hold else None)
    recorder.observe(point_for(row, T0), tracks, hold)
  recorder.interrupt('end_of_segment')
  return recorder


class EventTests(unittest.TestCase):
  def test_distinct_sides_and_one_confirmation_per_crossing(self):
    for right in (False, True):
      events = run_scene(right).events
      self.assertEqual(len(events), 1)
      e = events[0]
      self.assertEqual(e['side'], 'right' if right else 'left')
      self.assertEqual(e['result'], 'confirmed')
      self.assertLessEqual(e['start']['seconds'], e['crossing']['seconds'])
      self.assertLessEqual(e['crossing']['seconds'], e['confirmed']['seconds'])
      self.assertEqual(e['confirmed']['frame'], 808)

  def test_gap_does_not_join_two_vehicles(self):
    log = run_scene(stop=3)
    self.assertEqual(log.holds[0]['frames'], 1)
    self.assertEqual(log.events[0]['reason'], 'no_lane')
    self.assertFalse(any(e['confirmed'] for e in log.events))

  def test_hold_ranges_and_end(self):
    log = Episodes()
    for i, reason in enumerate(['ego_turn', 'ego_turn', None, 'ego_turn', 'stale_model']):
      log.observe(point_for(index(i), T0), [], reason)
    self.assertEqual([s['frames'] for s in log.holds], [2, 1, 1])
    self.assertEqual(log.events, [])

  def test_parallel_traffic_and_expansion_in_place(self):
    samples = [(i * 100_000_000, 0.2 - 0.06 * i, 0.4, 0.3, False) for i in range(6)]
    self.assertEqual(image_evidence(samples), 'weak_corner_motion')
    samples = [(t, g, e + n * 0.01, c, clipped) for n, (t, g, e, c, clipped) in enumerate(samples)]
    self.assertEqual(image_evidence(samples), 'weak_center_motion')
    self.assertEqual(image_evidence(samples[-3:]), 'outside_unverified')
    self.assertIsNone(image_evidence([(t, g, e, c, True) for t, g, e, c, _ in samples]))

  def test_canceled_target_and_loss(self):
    for final, reason in [('canceled', 'approach_stopped'), (None, 'lost_or_ambiguous')]:
      log = Episodes()
      t = {'id': 1, 'side': 'left', 'kind': 'car', 'state': 'approach', 'gap': 0.1, 'clipped': False, 'box': [0, 0.6, 0.3, 0.7]}
      log.observe(point_for(index(0), T0), [t], None)
      log.observe(point_for(index(1), T0), [dict(t, state=final)] if final else [], None)
      self.assertEqual(log.events[0]['reason'], reason)
      self.assertIsNone(log.events[0]['confirmed'])

  def test_no_second_chance_from_a_latched_observer(self):
    log = Episodes()
    for i in range(15):
      x = 0.1 + max(0, i - 5) * 0.012
      track = {
        'id': 8,
        'side': 'left',
        'state': 'adjacent' if i < 5 else 'confirmed',
        'box': [x, 0.5, x + 0.16, 0.78],
        'kind': 'car',
        'gap': 0.10 if i < 5 else -0.08,
        'confidence': 0.8,
        'clipped': False,
        'range_estimate': 36.0,
      }
      log.observe(point_for(index(i), T0), [track], None)
    self.assertEqual([e['reason'] for e in log.events], ['weak_corner_motion'])
    self.assertIsNone(log.events[0]['confirmed'])


class IndexTests(unittest.TestCase):
  def test_missing_duplicate_or_reversed_index(self):
    for items in (
      [],
      [index(1)],
      [index(0)] * 2,
      [index(0), index(2)],
      [index(0), replace(index(1), segment=4)],
      [index(0), replace(index(1), frame=799)],
      [index(0), replace(index(1), eof=T0)],
    ):
      with self.assertRaises(ValueError):
        validate_index(items)
    self.assertEqual(validate_index([index(1), index(0)])[0], index(0))

  def test_pts_wrap_and_other_route(self):
    q = Obj(low_res=True, shape=(1928, 1208))
    f = Obj(is_corrupt=False, pts=9_000_000 + 2**33, time_base=Fraction(1, 90000), width=526, height=330)
    check_picture(index(0), f, q)
    with self.assertRaisesRegex(ValueError, 'timestamps'):
      check_picture(index(1), f, q)
    f.width = 420
    with self.assertRaisesRegex(ValueError, 'aspect'):
      check_picture(index(0), f, q)
    q.low_res = False
    with self.assertRaisesRegex(ValueError, 'resolution'):
      check_picture(index(0), f, q)
    f.width, f.height = q.shape
    check_picture(index(0), f, q)
    f.is_corrupt = True
    with self.assertRaisesRegex(ValueError, 'Corrupt'):
      check_picture(index(0), f, q)

  def fixture(self):
    r = Recording.__new__(Recording)
    model = {'timestampEof': T0, 'modelExecutionTime': 0.025, 'frameDropPerc': 0, 'frameAge': 0, 'laneChangeState': 'off'}
    r.frames = {'roadCameraState': {800: (T0, ('ox03c10', T0))}, 'modelV2': {800: (T0 + 30_000_000, model)}, 'cameraOdometry': {800: (T0, {})}}
    r.series = {
      'carState': [(T0, {'speed': 13, 'yaw': 0, 'steer': 0, 'valid': True, 'blinker': False})],
      'livePose': [(T0, {'inputsOK': True, 'posenetOK': True, 'sensorsOK': True})],
      'selfdriveState': [(T0, {'alertStatus': 'normal', 'alertType': ''})],
      'liveCalibration': [(T0, {'calStatus': 'calibrated', 'rpyCalib': [0, 0, 0]})],
    }
    r.shape = (1928, 1208)
    return r

  def test_no_future_or_stale_input(self):
    for dt in (1, -151_000_000):
      r = self.fixture()
      r.series['carState'][0] = (T0 + dt, r.series['carState'][0][1])
      self.assertEqual(r.scene(index(0)).hold, 'carState_missing_or_stale')
    self.assertEqual(self.fixture().scene(replace(index(0), eof=T0 + 1)).hold, 'frame_mismatch')

  def test_unsafe_or_uncertain_context(self):
    for key, field, value, reason in [
      ('carState', 'blinker', True, 'ego_lane_change'),
      ('carState', 'yaw', -0.19, 'ego_turn'),
      ('carState', 'steer', 34, 'ego_turn'),
      ('carState', 'speed', float('nan'), 'invalid_ego_motion'),
      ('livePose', 'sensorsOK', False, 'pose_unhealthy'),
      ('selfdriveState', 'alertStatus', 'critical', 'driving_warning'),
      ('liveCalibration', 'calStatus', 'uncalibrated', 'uncalibrated'),
    ]:
      r = self.fixture()
      r.series[key][0][1][field] = value
      self.assertEqual(r.scene(index(0)).hold, reason)
    r = self.fixture()
    r.frames['modelV2'][800][1]['laneChangeState'] = 'laneChangeStarting'
    self.assertEqual(r.scene(index(0)).hold, 'ego_lane_change')

  def test_model_timing_and_id(self):
    r = self.fixture()
    with patch(Recording.__module__ + '.project', return_value=LANE):
      for elapsed, hold in ((0.045, None), (0.0499, None), (0.050, 'n16_timing'), (0.051, 'n16_timing')):
        with self.subTest(elapsed=elapsed):
          r.frames['modelV2'][800][1]['modelExecutionTime'] = elapsed
          self.assertEqual(r.scene(index(0)).hold, hold)
    r.frames['modelV2'].clear()
    self.assertEqual(r.scene(index(0)).hold, 'modelV2_missing_or_invalid')


class ReplayTest(unittest.TestCase):
  def test_raw_road_packet_check(self):
    from .recording import pictures

    rec = Obj(low_res=False, index=[index(i) for i in range(2)], shape=(1928, 1208))
    frames = [Obj(is_corrupt=False, width=1928, height=1208) for _ in range(2)]
    packets = [
      Obj(size=300, is_keyframe=True, is_corrupt=False, decode=lambda: frames[:1]),
      Obj(size=256, is_keyframe=False, is_corrupt=False, decode=lambda: frames[1:]),
    ]
    with patch('av.open') as open_av:
      video = open_av.return_value.__enter__.return_value
      video.streams.video = [object()]
      video.demux.return_value = packets
      self.assertEqual(list(pictures('fcamera.hevc', rec)), list(zip(rec.index, frames, strict=True)))
      packets[1].size = 258
      with self.assertRaisesRegex(ValueError, 'HEVC packet'):
        list(pictures('fcamera.hevc', rec))
      video.demux.return_value = packets[:1]
      with self.assertRaisesRegex(ValueError, 'Incomplete segment'):
        list(pictures('fcamera.hevc', rec))

  def test_replay_and_late_failure_are_atomic(self):
    class Detector:
      size = (640, 448)

      def __call__(self, img):
        return [box(int(img[0, 0, 0]))]

    class Picture:
      def __init__(self, i):
        self.i = i

      def to_ndarray(self, **kwargs):
        if kwargs != {'format': 'bgr24'}:
          raise ValueError('Expected BGR input')
        return np.full((2, 2, 3), self.i, np.uint8)

    def pictures(*args):
      for i in range(9):
        yield index(i), Picture(i)
      if broken:
        raise ValueError('truncated')

    rec = Obj(index=[index(i) for i in range(9)], sensor='ox03c10', low_res=True, scene=lambda row: Scene(LANE, None))
    with (
      tempfile.TemporaryDirectory() as td,
      patch.object(Recording, 'read', return_value=rec),
      patch('tools.n16_cutin.replay.pictures', pictures),
      patch('tools.n16_cutin.replay.onnx_detector', return_value=Detector()),
    ):
      base = Path(td)
      out = base / 'review'
      args = [base / f for f in ('qcamera.ts', 'rlog.zst', 'model.onnx')]
      for path in args:
        path.write_bytes(b'fixture')
      broken = True
      with self.assertRaisesRegex(ValueError, 'truncated'):
        replay(*args, out, movie=False)
      self.assertFalse(out.exists())
      broken = False
      result = replay(*args, out, movie=False)
      self.assertFalse(result['control_output'])
      self.assertEqual(result['confirmed_by_side'], {'left': 1})
      self.assertEqual(json.loads((out / 'events.json').read_text())['events'][0]['track'], 1)
      with self.assertRaises(FileExistsError):
        replay(*args, out, movie=False)
      # Frame 3 is not an inference slot at stride 2. A turn there must still break the track.
      rec.scene = lambda row: Scene(None, 'ego_turn') if row.index == 3 else Scene(LANE, None)
      result = replay(*args, base / 'decimated', stride=2, movie=False)
      self.assertEqual(result['confirmed_by_side'], {})


if __name__ == '__main__':
  unittest.main()
