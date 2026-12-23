"""Causal timing, reassociation and alert tests. No vehicle publisher or GPU required."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest  # noqa: TID251
from unittest.mock import patch  # noqa: TID251

import numpy as np

from openpilot.cereal import log
from . import comma, observe
from .camera_entry import Contact, partial_body_motion
from .detector import Detector, decode
from .display_tracks import ApproachFilter, DisplayTracker
from .pipeline import DetectionRows, Pipeline
from .radar import RadarFusion, encode_scan, entering_body
from .snapshot import Events, HEADER, Hold
from .test_cutin import LANE, box, sample
from .test_radar import point, radar
from .tracking import Tracker
from .transport import Receiver
from .wire import N16, atomic, decode_snapshot, mac, verify


class VerifiedClockTest(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.tmp = Path(tmp.name)
    self.now = 1_000_000_000
    self.key = b'k' * 32
    self.tx = comma.Relay(self.key, lambda: self.now, self.tmp / 'result')
    self.rx = Receiver(self.key, root=self.tmp, clock=lambda: self.now * 1e-9)
    self.rx.post = self.post
    self.rx.session = self.tx.session
    self.gate = observe.ModelPriority()

  def post(self, request):
    body, signature = self.tx.exchange(request, mac(self.key, request))
    self.assertTrue(verify(self.key, body, signature))
    self.response_bytes = len(body)
    self.last = decode_snapshot(body)
    self.rx.connection = NS(getresponse=lambda: NS(status=200, read=lambda _: body, getheader=lambda _: signature))

  def publish(self, i, *, pose=True, execution=0.035, drop=0.0, frame=None, age=0, alert='normal', owner=N16, valid=True):
    self.now = 1_000_000_000 + i * 50_000_000
    stamp = self.now - 50_000_000
    values = {
      'livePose': {'inputsOK': pose, 'sensorsOK': True, 'posenetOK': True},
      'cameraOdometry': {},
      'selfdriveState': {'alertStatus': alert},
      'modelV2': {
        'frameId': i if frame is None else frame,
        'timestampEof': stamp,
        'frameAge': age,
        'frameDropPerc': drop,
        'modelExecutionTime': execution,
        'laneLines': [{}] * 4,
        'laneLineProbs': [0.9] * 4,
        'meta': {'cutinModelSha256': owner},
      },
    }
    events = {}
    for name, fields in values.items():
      event = log.Event.new_message(logMonoTime=self.now, valid=True)
      event.init(name)
      getattr(event, name).from_dict(fields)
      events[name] = event.to_bytes()
    image = {'frame': i, 'capture_ns': stamp, 'capture_time': stamp * 1e-9, 'width': 640, 'height': 400, 'jpeg': 'YQ=='}
    self.tx.publish(
      {
        'sent': self.now * 1e-9,
        'mono': dict.fromkeys(values, self.now),
        'events': events,
        'n16_ready': True,
        'alive': dict.fromkeys(values, True),
        'valid': dict.fromkeys(values, valid),
        'driving_model': N16,
        'preview_only': False,
        'cameras': {'wide': image},
      },
      {},
      {},
    )

  def receive(self):
    self.rx.exchange()
    raw = json.loads((self.tmp / 'input.packet').read_bytes()[HEADER.size :])
    return Events(log, raw), raw['cutin_link']

  def primed(self):
    for i in range(1, 4):
      self.publish(i)
      ev, link = self.receive()
      self.assertFalse(self.gate.bridge(ev, link))
      if i < 3:
        with self.assertRaisesRegex(Hold, 'n16_recovery'):
          self.gate.check(ev, self.tx.session, link=link)
      else:
        self.gate.check(ev, self.tx.session, link=link)

  def gap(self, **kw):
    self.primed()
    self.publish(4, **kw)
    self.publish(5)
    return self.receive()

  def test_only_the_missing_cereal_events_are_accepted(self):
    ev, link = self.gap()
    missing = self.last['timing_v1']
    self.assertEqual(set(missing['events']), {'livePose', 'cameraOdometry', 'modelV2', 'selfdriveState'})
    self.assertNotIn('cameras', missing)
    self.assertEqual(ev.raw['cameras']['wide']['frame'], 5)
    self.assertTrue(self.gate.bridge(ev, link))
    self.assertNotIn('timing_v1', link)
    self.assertEqual(self.gate.last[1], 4)
    self.gate.check(ev, self.tx.session, link=link)
    self.assertEqual(self.gate.last[1], 5)
    self.assertFalse((self.tmp / 'result').exists())
    self.assertIsNone(self.tx.snapshot.get('timing_v1'))

  def test_bad_intervening_output_stays_a_gap(self):
    for params in (
      {'pose': False},
      {'execution': 0.051},
      {'drop': 0.3},
      {'frame': 2},
      {'frame': 5},
      {'age': 1},
      {'alert': 'critical'},
      {'owner': ''},
      {'valid': False},
    ):
      with self.subTest(**params):
        self.gate.reset()
        self.tx.snapshot = None
        ev, link = self.gap(**params)
        self.assertFalse(self.gate.bridge(ev, link))
        with self.assertRaisesRegex(Hold, 'n16_gap'):
          self.gate.check(ev, self.tx.session, link=link)

  def test_wrong_sequence_model_time_and_reused_payload_fail_closed(self):
    ev, original = self.gap()
    for change in (
      lambda l: l.update(session='b' * 32),
      lambda l: l.update(mailbox_seq=99),
      lambda l: l.update(now_ns=l['now_ns'] + 200_000_000),
      lambda l: l['timing_v1'].update(seq=0),
      lambda l: l['timing_v1'].update(sent=ev.sent),
      lambda l: l['timing_v1'].update(driving_model=''),
      lambda l: l['timing_v1']['events'].update(livePose='AAAA'),
      lambda l: l['timing_v1']['mono'].update(modelV2=5),
    ):
      link = deepcopy(original)
      change(link)
      self.assertFalse(self.gate.bridge(ev, link))
      self.assertEqual(self.gate.last[1], 3)

  def test_two_missed_outputs_and_reconnect_do_not_recover(self):
    self.primed()
    for i in range(4, 7):
      self.publish(i)
    ev, link = self.receive()
    self.assertNotIn('timing_v1', self.last)
    self.assertFalse(self.gate.bridge(ev, link))
    self.publish(7)
    self.publish(8)
    self.rx.failures = 1
    self.receive()
    self.assertNotIn('timing_v1', self.last)

  def test_extra_timing_yields_to_image_budget(self):
    self.primed()
    self.publish(4)
    self.publish(5)
    with patch.object(comma, 'MAX_SNAPSHOT', self.response_bytes + 30):
      ev, link = self.receive()
    self.assertNotIn('timing_v1', self.last)
    self.assertEqual(ev.raw['cameras']['wide']['frame'], 5)
    self.assertFalse(self.gate.bridge(ev, link))

  def test_partial_extra_event_table_is_rejected_at_the_wire_boundary(self):
    from .wire import BINARY_V1

    bad = b'{"timing_v1":{}}'
    with self.assertRaisesRegex(ValueError, 'metadata'):
      decode_snapshot(BINARY_V1 + len(bad).to_bytes(4, 'big') + bad + b'x')

  def test_wait_only_on_unchanged_live_empty_polls(self):
    self.primed()
    self.now += 25_000_000
    req = {'session': self.tx.session}
    seq = self.tx.snapshot_seq
    with patch.object(self.tx.published, 'wait') as pause:
      for field in ('result', 'approach', 'settings'):
        self.tx.wait_for_publication(dict(req, **{field: {}}), seq, self.now)
      self.tx.wait_for_publication(req, seq - 1, self.now)
      self.tx.wait_for_publication(req, seq, self.now + 50_000_000)
      self.tx.wait_for_publication({'session': 'previous'}, seq, self.now)
      self.tx.parked = lambda: True
      self.tx.wait_for_publication(req, seq, self.now)
      self.tx.parked = lambda: False
      self.tx.road_source = NS(latest_road={'capture_ns': self.now})
      self.tx.road_stream = True
      self.tx.wait_for_publication(dict(req, road_after=self.now - 100), seq, self.now)
      pause.assert_not_called()
      self.tx.wait_for_publication(dict(req, road_after=self.now), seq, self.now)
      pause.assert_called_once_with(0.004)

  def test_new_wide_source_age_includes_the_whole_exchange(self):
    self.rx.session = self.tx.session
    image = {'frame': 15, 'capture_ns': 1_000_000_000, 'width': 640, 'height': 400, 'jpeg': 'YQ=='}
    link = {'session': self.rx.session, 'model': N16, 'received': 2.0, 'now_ns': 1_080_000_000, 'roundtrip_ms': 12.0}
    packet = {'cameras': {'wide': image}, 'sent': 1.06, 'cutin_link': link, 'dual_camera': True, 'n16_ready': True, 'preview_only': False, 'road_stream': True}
    self.rx.publish_video(packet, link['now_ns'], link['received'])
    row = json.loads((self.tmp / 'video.json').read_bytes())
    self.assertAlmostEqual(row['source_age'], 0.092)
    self.assertEqual(row['driving_model'], N16)
    image.update(frame=16, capture_ns=1_050_000_000)
    self.rx.publish_video(dict(packet, preview_only=True), link['now_ns'], link['received'])
    self.assertNotIn('source_age', json.loads((self.tmp / 'video.json').read_bytes()))

  def test_only_precisely_timed_fresh_input_gets_second_poll(self):
    s = NS(camera='wide', model_ns=100_000_000, source_ns=100_000_000, model_ms=39.0, age=lambda t: t - 9.92)
    path = NS(stat=lambda: NS(st_mtime_ns=23))
    for changed in ({'model_ns': 109_000_000}, {'source_ns': 75_000_000}, {'camera': 'road'}, {'model_ms': 45.0}, {'age': lambda t: t - 9.88}):
      candidate = NS(**dict(vars(s), **changed))
      with self.assertRaisesRegex(Hold, 'cooldown'):
        observe.inference_slot(10.009, 9.999, candidate, path, 23, lambda: 10.0, self.fail)
    for tag in (23, 24):
      clock = iter((10.0, 10.009))

      def slot(tag=tag, clock=clock):
        return observe.inference_slot(10.009, 9.999, s, path, tag, lambda: next(clock), lambda _: None)

      if tag == 23:
        self.assertAlmostEqual(slot(), 10.049)
      else:
        with self.assertRaisesRegex(Hold, 'cooldown'):
          slot()


class DisplayPacingTest(unittest.TestCase):
  def test_compact_engine_hold_only_on_a_current_straddling_truck_is_bounded(self):
    b = observe.ViewBudget()
    d = NS(road_small=object())
    packet = {'n16_ready': True, 'preview_only': False, 'dual_camera': True, 'cutin_link': {'session': 'A'}}
    tr = {'camera': 'road', 'kind': 'truck', 'basis': 'real', 'clipped': False, 'gap': -.18, 'confidence': .54}
    self.assertIs(b.select(d, packet, 46., 2.), d.road_small)
    for changed in ({'camera': 'wide'}, {'gap': .03}, {'confidence': .22}, {'clipped': True}, {'kind': 'car'}, {'basis': 'virtual'}):
      b.keep_scale({'dual_active': True, 'tracks': [dict(tr, **changed)]}, 2.74)
      self.assertAlmostEqual(b.until, 2.75)
    view = {'dual_active': True, 'tracks': [tr]}
    for i in range(6):
      start = 2.74 + .05 * i
      self.assertIs(b.select(d, packet, 39., start), d.road_small)
      b.keep_scale(view, start)
    self.assertIsNone(b.select(d, packet, 39., 3.))
    b.keep_scale(view, 3.)
    self.assertIsNone(b.select(d, packet, 39., 3.01))
    self.assertFalse(b.defer(3.01))
    b.pressure(packet, 3.1)
    self.assertIsNone(b.select(d, dict(packet, cutin_link={'session': 'B'}), 39., 3.2))

  def test_short_wait_only_for_checked_current_images_and_a_live_deadline(self):
    from .test_model_priority import WideDisplayTest

    ev, packet = WideDisplayTest().packet(4)
    path = NS(stat=lambda: NS(st_mtime_ns=10))
    now = [10.0]
    screen = observe.WideDisplay(clock=lambda: now[0])

    def run(due, tag=10, *, extra=0.0, data=packet):
      now[0] = 10.0

      def nap(delay):
        self.assertLessEqual(delay, 0.010)
        now[0] += delay + extra

      return screen.prepare(ev, data, 9.998, 9.999, due, True, mailbox=(path, tag), sleep=nap)

    with patch.object(observe, 'resources'), patch.object(observe, 'decode_jpeg') as decode_jpeg:
      self.assertIsNone(run(10.012))
      link = dict(packet['cutin_link'], now_ns=packet['cameras']['wide']['capture_ns'] + 120_000_000)
      self.assertIsNone(run(10.008, data=dict(packet, cutin_link=link)))
      ev.cache['modelV2']['modelExecutionTime'] = 0.045
      self.assertIsNone(run(10.008))
      ev.cache['modelV2']['modelExecutionTime'] = 0.040
      decode_jpeg.assert_not_called()
      self.assertIsNone(run(10.008, 9))
      self.assertIsNone(run(10.008, extra=0.012))
      item = run(10.008)
      self.assertAlmostEqual(now[0], 10.008)
      self.assertEqual(screen.infer(item, lambda _: [], N16, 9.998)['detections'], [])
      self.assertAlmostEqual(screen.until, 10.048)
      self.assertIsNone(run(10.009))


  def test_road_job_missing_its_launch_window_does_not_report_a_gpu_fault(self):
    from concurrent.futures import Future

    display = observe.RoadDisplay(clock=lambda: 3.002)
    for exc, until in ((Hold('late_input'), 0.), (RuntimeError('failed'), 4.002)):
      worker = Future()
      worker.set_exception(exc)
      road = {'frame': 8, 'capture_ns': 400_000_000}
      work = display.submit(NS(submit_display=lambda *_, future=worker: future), road, b'image', 3.010, 3.1)
      self.assertIsNone(display.finish(work, 3., None))
      self.assertEqual(display.until, until)
      self.assertEqual(display.last_frame, 8)


class CurrentDetectionsTest(unittest.TestCase):
  @staticmethod
  def yolo(score, kind=7, *, x=80.0, peer=False):
    raw = np.zeros((1, 100, 6), dtype=np.float32)
    raw[0, 0] = (x, 50, x + 60, 120, score, kind)
    if peer:
      raw[0, 1] = (x + 8, 50, x + 68, 120, 0.19, 2)
    return raw

  def test_current_yolo_not_coasting_on_a_soft_hit(self):
    display = DisplayTracker()
    pipe = Pipeline()
    for f, score in enumerate((0.71, 0.61, 0.28, 0.22, 0.18, 0.17), 1):
      proposals = decode(self.yolo(score, x=80 + f), (320, 192, 0, 0))
      data = DetectionRows(proposals)
      result = {'frame': f, 'source_ns': f * 50_000_000, 'detections': data}
      shown = display.update(result, 'stream')
      if f < 4:
        self.assertTrue(proposals)
        continue
      self.assertFalse(proposals)
      self.assertFalse(data)
      self.assertEqual(json.dumps(data), '[]')
      obs = sample(f)
      self.assertFalse(pipe.evaluate(obs, proposals, obs.arrival + 0.002)['measurements'])
      if f <= 5:
        self.assertTrue(shown[0]['secondary'])
        self.assertAlmostEqual(shown[0]['confidence'], score)
        self.assertAlmostEqual(shown[0]['box'][0], (80 + f) / 320)
        self.assertFalse(shown[0].get('estimated'))
        self.assertIsNone(shown[0]['cutin_state'])
        self.assertEqual(display.live[0].frame, 3)
        self.assertEqual(display.live[0].hits, 3)
      else:
        self.assertFalse(any(r.get('secondary') for r in shown))

  def test_repeated_primary_outline_can_support_a_current_low_score(self):
    def last_row(scores):
      display = DisplayTracker()
      for i, score in enumerate(scores, 1):
        detections = DetectionRows(decode(self.yolo(score), (320, 192, 0, 0)))
        rows = display.update({'frame': i, 'source_ns': i * 50_000_000, 'detections': detections}, 'stream')
      return rows[0] if rows else {}

    supported = last_row([0.31, 0.32, 0.33, 0.38, 0.28, 0.23])
    self.assertTrue(supported['secondary'])
    self.assertAlmostEqual(supported['confidence'], 0.23)
    for scores in (
      [0.38, 0.28, 0.23],
      [0.31, 0.32, 0.33, 0.34, 0.28, 0.23],
      [0.31, 0.32, 0.33, 0.38, 0.28, 0.11],
      [0.31, 0.32, 0.33, 0.38, 0.28, 0.23, 0.21, 0.20],
    ):
      self.assertFalse(last_row(scores).get('secondary'))

  def test_reject_first_sighting_competitors_turns_wrong_kind_and_session(self):
    for raw, stream, turning in (
      (self.yolo(0.11), 1, False),
      (self.yolo(0.21, 3), 1, False),
      (self.yolo(0.20, peer=True), 1, False),
      (self.yolo(0.21, x=170), 1, False),
      (self.yolo(0.20), 1, True),
      (self.yolo(0.20), 2, False),
    ):
      d = DisplayTracker()

      def frame(n, data):
        return {'frame': n, 'source_ns': n * 50_000_000, 'detections': DetectionRows(decode(data, (320, 192, 0, 0)))}

      self.assertFalse(d.update(frame(1, raw), 1))
      for i in (2, 3):
        d.update(frame(i, self.yolo(0.70)), 1)
      shown = d.update(frame(4, raw), stream, turning=turning)
      self.assertFalse(any(r.get('secondary') for r in shown))

  def test_wide_soft_coordinates_and_crop_boundary(self):
    raw = self.yolo(0.21)
    d = Detector(lambda _: raw, (640, 192))
    d.wide = Detector(lambda _: raw, d.size)
    image = np.zeros((400, 640, 3), np.uint8)
    one = d.detect_wide(image)
    self.assertEqual(one, [])
    self.assertAlmostEqual(one.secondary[0].y1, (48 + 50) / 400)
    raw[0, 0, 3] = 191.0
    self.assertFalse(d.detect_wide(image).secondary)

  def test_only_identity_survives_a_miss_or_skipped_road_turn(self):
    for pause in (False, True):
      t = Tracker()
      b = replace(box(2), cls=7)
      for i in range(1, 5):
        t.observe(i, i * 0.05, [b], LANE)
      old = t.tracks[1]
      old.state = 'confirmed'
      old.entered = 0.15
      if pause:
        t.pause()
      else:
        self.assertEqual(t.observe(5, 0.25, [], LANE), [])
        self.assertEqual(t.observe(6, 0.3, [], LANE), [])
      self.assertFalse(t.tracks)
      (row,) = t.observe(7, 0.35, [replace(b, cls=5)], LANE)
      self.assertEqual(row['id'], 1)
      self.assertIsNone(row['entered_at'])
      self.assertIsNone(row['entry'])
      self.assertEqual(row['state'], 'adjacent')
      self.assertEqual(len(t.tracks[1].history), 1)
      self.assertLessEqual(len(t.tracks[1].contacts), 1)

  def test_missing_vehicle_never_hands_its_id_to_an_ambiguous_neighbour(self):
    b = box(2)
    for frame, boxes in (
      (7, [b]),
      (5, [b, replace(b, x1=b.x1 + 0.017, x2=b.x2 + 0.017)]),
      (5, [replace(b, cls=3)]),
      (5, [replace(b, x1=b.x1 + 0.11, x2=b.x2 + 0.11)]),
    ):
      t = Tracker()
      for i in (1, 2, 3):
        t.observe(i, 0.05 * i, [b], LANE)
      t.observe(4, 0.20, [], LANE)
      rows = t.observe(frame, 0.05 * frame, boxes, LANE)
      self.assertFalse(any(r['id'] == 1 or r['entry'] for r in rows))

  def test_verified_gap_discards_every_pending_contact(self):
    p = Pipeline()
    for f in range(6):
      s = sample(f, 50_000_000)
      p.evaluate(s, [box(f)], s.arrival + 0.001)
    self.assertIsNotNone(p.pending)
    p.clear(verified_gap=True)
    self.assertIsNone(p.pending)
    self.assertIsNone(p.previous)
    self.assertFalse(p.tracker.tracks)
    self.assertFalse(p.path_tracker.tracks)


class BodyAndSideTest(unittest.TestCase):
  @staticmethod
  def contacts(sign=1):
    return [
      Contact(
        1_000_000_000 + i * 50_000_000,
        7 if i % 2 else 5,
        False,
        sign,
        38.0 - 0.6 * i,
        3.0 - 0.09 * i,
        3.05 - 0.08 * i,
        -0.36 - 0.14 * i,
        -0.53 + 0.003 * i,
        -0.59 + 0.001 * i,
        0.18 + 0.006 * i,
      )
      for i in range(4)
    ]

  def test_body_needs_current_edge_scale_distance_and_lateral_progress(self):
    points = self.contacts()
    self.assertEqual(partial_body_motion(points, 3.3), 'entering')
    self.assertEqual(partial_body_motion(self.contacts(-1), 3.3), 'entering')
    self.assertIsNone(partial_body_motion(points[1:], 3.3))
    for kw in [
      {'kind': 2},
      {'clipped': True},
      {'stamp': 1_500_000_000},
      {'offset': 3.3},
      {'distance': 38.0},
      {'height': 0.18},
      {'clearance': -0.1},
      {'edge': -0.53},
      {'lateral': 3.2},
    ]:
      with self.subTest(**kw):
        self.assertIsNone(partial_body_motion([*points[:-1], replace(points[-1], **kw)], 3.3))

  def test_radar_cannot_supply_a_missing_camera_or_a_contact(self):
    tr = {
      'kind': 'truck',
      'side': 'right',
      'clipped': False,
      'gap': -0.28,
      'basis': 'real',
      'state': 'adjacent',
      'entry': None,
      'partial_body': 'entering',
      'confidence': 0.62,
    }
    q = [(35.0 - 0.5 * i, -3.25 + 0.05 * i, -10.0, 0.3) for i in range(3)]
    self.assertTrue(entering_body(tr, q, 19.0))
    self.assertTrue(entering_body(dict(tr, side='left'), [(d, -y, v, -vy) for d, y, v, vy in q], 19.0))
    for kw in ({'side': 'left'}, {'basis': 'virtual'}, {'clipped': True}, {'kind': 'car'}, {'confidence': 0.3}, {'state': 'confirmed'}, {'partial_body': None}):
      self.assertFalse(entering_body(dict(tr, **kw), q, 19.0))
    for last in [(34.0, -3.3, -10.0, 0.3), (34.0, -3.15, -10.0, -0.3), (34.0, -3.15, 1.0, 0.3), (34.0, -3.15, -20.0, 0.3)]:
      self.assertFalse(entering_body(tr, [*q[:2], last], 19.0))
    self.assertFalse(entering_body(tr, q[:2], 19.0))

  def fusion(self, t, points, *, intervene=False, duplicate=False, late=None):
    # The real matcher still owns calibration, ambiguity and scan timestamps.
    data = {'preview_only': False, 'n16_ready': True, 'driving_model': N16, 'cutin_link': {'model': N16, 'session': 'x'}}
    calibration = {'calStatus': 'calibrated', 'rpyCalib': [0.0] * 3, 'wideFromDeviceEuler': [0.0] * 3, 'height': [1.4]}
    events = NS(get=lambda k, *_: calibration if k == 'liveCalibration' else {'yawRate': 0.0})
    rf = RadarFusion()
    for i in range(2):
      s = sample(5 + i)
      s = replace(s, shape=(1928, 1208), motion=replace(s.motion, override=intervene))
      scans = []
      for delay, (d, y, v, vy) in zip((120_000_000, 70_000_000, 20_000_000), points, strict=True):
        rows = [point(37, d, y, v, vy)]
        if duplicate:
          rows.append(point(39, d + 0.02, y, v, vy))
        scans.append(encode_scan(s.source_ns - delay, radar(*rows)))
      data['front_radar_v1'] = {'state': 'ok', 'at': s.source_ns, 'scans': scans, 'scan_ns': s.source_ns - 20_000_000}
      current = {'tracks': [t], 'measurements': [], 'frame': s.frame, 'source_ns': s.source_ns, 'boxes': 1, 'detections': [{'box': t['box']}]}
      old = observe.observation(s, current, 'x')
      if late is None:
        result = rf.apply(s, current, data, events, 'x')
      else:
        events.raw = data
        job = NS(pair_entry=False, display_only=False)
        current.update(dual_active=True, road_view={'frame': s.frame, 'mode': 'dual', 'capture_ns': s.source_ns + late})
        immutable = deepcopy(current)
        result = rf.notice_after_pair(s, current, events, 'x', job)
        self.assertEqual(current, immutable)
        self.assertEqual(set(result), set(current))
        self.assertNotIn('radar', result)
      self.assertEqual(old, observe.observation(s, result, 'x'))
      yield s, result

  def test_two_matches_upgrade_warning_only(self):
    t = {
      'id': 2,
      'kind': 'truck',
      'side': 'right',
      'clipped': False,
      'gap': -0.27,
      'basis': 'real',
      'state': 'adjacent',
      'entry': None,
      'partial_body': 'entering',
      'confidence': 0.61,
      'box': [0.49, 0.44, 0.56, 0.52],
      'range_estimate': 36.0,
    }
    pts = [(35.0 - 0.5 * i, -3.25 + 0.05 * i, -10.0, 0.3) for i in range(3)]
    first, last = self.fusion(t, pts)
    self.assertEqual(first[1]['tracks'][0]['state'], 'adjacent')
    self.assertEqual(last[1]['tracks'][0]['state'], 'entering')
    self.assertEqual(last[1]['tracks'][0]['entry_basis'], 'camera_radar_body')
    self.assertFalse(last[1]['measurements'])
    self.assertEqual(t['state'], 'adjacent')
    for offset, expected in ((0, 'entering'), (8_000_001, 'adjacent'), (-8_000_001, 'adjacent')):
      start, end = self.fusion(t, pts, late=offset)
      self.assertEqual(start[1]['tracks'][0]['state'], 'adjacent')
      self.assertEqual(end[1]['tracks'][0]['state'], expected)
    for options in ({'intervene': True}, {'duplicate': True}):
      for _, r in self.fusion(t, pts, **options):
        self.assertEqual(r['tracks'][0]['state'], 'adjacent')

  def test_clipped_outside_truck_moving_away_not_a_new_approach(self):
    t = {
      'id': 3,
      'kind': 'truck',
      'side': 'right',
      'clipped': True,
      'gap': 0.15,
      'basis': 'real',
      'state': 'approach',
      'entry': None,
      'confidence': 0.36,
      'box': [0.553, 0.45, 0.601, 0.534],
      'range_estimate': 10.1,
    }
    pts = [(8.15, -3.10, 0.72, 0.10), (8.20, -3.10, 0.70, 0.10), (8.15, -3.05, 0.23, 0.10)]
    for tr, scans, expected in [
      (t, pts, 'adjacent'),
      (dict(t, gap=-0.01), pts, 'approach'),
      (dict(t, clipped=False), pts, 'approach'),
      (dict(t, state='entering'), pts, 'entering'),
      (dict(t, state='confirmed'), pts, 'confirmed'),
      (t, [*pts[:2], (8.1, -3.05, -0.3, 0.10)], 'approach'),
      (t, [*pts[:2], (8.1, -2.60, 0.3, 0.7)], 'approach'),
    ]:
      s, result = next(self.fusion(tr, scans))
      filtered = ApproachFilter().update(result, s, ('s', N16, True), 0.0)
      self.assertEqual(filtered['tracks'][0]['state'], expected)
      self.assertEqual(result['tracks'][0]['state'], tr['state'])


class PairedFallbackTest(unittest.TestCase):
  def setUp(self):
    from . import viewer

    self.v = viewer
    self.clock = 10.0
    mock = patch.object(viewer.time, 'monotonic', side_effect=lambda: self.clock)
    mock.start()
    self.addCleanup(mock.stop)
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.root = Path(tmp.name)
    replace_root = patch.object(viewer, 'RUNTIME', self.root)
    replace_root.start()
    self.addCleanup(replace_root.stop)
    self.identity = {'session': 'a' * 32, 'driving_model': N16}
    self.worker = viewer.RoadFallback(lambda _: [box(2)], lambda _: None)
    self.wide = viewer.RoadFallback(lambda _: [box(2)], lambda _: None, wide=True)
    self.frame(10)

  def write(self, name, record):
    # Match the receiver's inode replacement. Two in-place writes in the
    # same filesystem tick may otherwise have an identical (ino, mtime).
    atomic(self.root / (name + '.json'), json.dumps(record).encode())

  def frame(self, index):
    self.link = dict(self.identity, updated=self.clock, connected=True, dual_camera=True, road_stream=True, parked=False)
    self.obs = {'state': 'n16_recovery', 'updated': self.clock, 'engine_ready': True, 'started_at': 1.0, 'road_turning': False}
    image = {'frame': index, 'capture_ns': index * 50_000_000, 'width': 640, 'height': 400, 'jpeg': 'YQ==' if index == 10 else 'Yg=='}
    self.video = dict(self.identity, received=self.clock, source_age=0.069, frame=image, camera='wide')
    self.write('video', self.video)
    self.write('road-video', dict(self.identity, received=self.clock, source_age=0.069, road_video=dict(image, width=384, height=240)))
    self.write('link', self.link)
    self.write('status', self.obs)

  def test_one_shared_cpu_slot_and_real_geometry_only(self):
    for i in range(30):
      self.clock = 10.0 + i * 0.050
      self.frame(10 + i)
      self.v.fill_view(self.worker, self.wide, self.obs, self.link)
    self.assertEqual((self.worker.frames, self.wide.frames), (5, 5))
    for name in ('road-cpu', 'wide-cpu'):
      record = self.v.read(name + '.json')
      self.assertTrue(record['cpu'])
      self.assertEqual(len(record['detections']), 1)
      self.assertFalse({'entries', 'tracks', 'plan', 'measurements', 'control_output'} & set(record))
    self.assertFalse((self.root / 'outbound.json').exists())

  def test_recent_wide_pass_does_not_starve_road_or_reuse_old_boxes(self):
    for i, age in enumerate([0.05, 0.08, 0.06, 0.15]):
      self.clock = 10.0 + i * 0.15
      self.frame(10 + i)
      self.obs.update(state='lane_unavailable', last_wide_pass={'session': self.link['session'], 'received': self.clock - age})
      self.v.fill_view(self.worker, self.wide, self.obs, self.link)
      self.assertEqual((self.worker.frames, self.wide.frames), (min(i + 1, 3), int(i == 3)))
      self.assertNotIn('wide_display', self.obs)

  def test_lane_hold_cpu_prefers_a_new_exposure_and_has_a_bounded_wait(self):
    def run():
      state = dict(self.obs, state='lane_unavailable')
      return self.worker.process(self.v.read('road-video.json'), state, self.link)

    self.assertEqual(run()['frame'], 10)
    self.clock += .10
    self.frame(12)
    self.clock += .04
    self.assertIsNone(run())
    self.clock += .01
    self.frame(13)
    self.assertEqual(run()['frame'], 13)
    self.clock += .1
    self.frame(15)
    self.clock += .07
    self.assertEqual(run()['frame'], 15)
    self.assertEqual(self.worker.frames, 3)

  def test_cpu_keeps_serving_road_during_a_road_only_skip(self):
    status = dict(self.obs, state='observing', current={}, road_state='n16_priority')
    self.v.fill_view(self.worker, self.wide, status, self.link)
    self.assertEqual(self.worker.frames, 1)
    self.assertEqual(self.wide.frames, 0)
    self.assertFalse(self.v.missing_road(dict(status, current={'road_view': {'frame': 10}})))
    self.assertFalse(self.v.missing_road(dict(status, road_state='road_fault')))

  def test_cpu_crop_back_projection_and_reject_truncation(self):
    from .tracking import Box

    b = Box(0.25, 0.2, 0.75, 0.8, 0.81, 2)

    def model(image):
      self.assertEqual(image.shape, (192, 384, 3))
      return [b, replace(b, x1=0.0), replace(b, y2=0.99), replace(b, score=0.2)]

    with patch('tools.n16_cutin.pipeline.decode_jpeg', return_value=np.zeros((400, 640, 3), np.uint8)):
      (full,) = self.v.detect_wide_cpu(model, b'')
    self.assertAlmostEqual(full.x1, 0.35)
    self.assertAlmostEqual(full.x2, 0.65)
    self.assertAlmostEqual(full.y1, 0.216)
    self.assertAlmostEqual(full.y2, 0.504)

  def test_cpu_never_relabels_an_expired_disconnected_or_different_exposure(self):
    for change in ({'source_age': 0.152}, {'session': 'other'}, {'driving_model': 'unknown'}, {'camera': 'road'}):
      self.assertIsNone(self.wide.process(dict(self.video, **change), self.obs, self.link))
    self.assertIsNone(self.wide.process(self.video, dict(self.obs, state='no_hud'), self.link))
    result = self.wide.process(self.video, self.obs, self.link)
    self.write('wide-cpu', result)
    current = self.v.wide_cpu_result
    self.assertTrue(current(self.obs, self.link, self.video))
    self.assertIsNone(current(dict(self.obs, started_at=2.0), self.link, self.video))
    self.assertIsNone(current(self.obs, dict(self.link, connected=False), self.video))
    self.assertIsNone(current(self.obs, dict(self.link, parked=True), self.video))
    self.assertIsNone(current(self.obs, self.link, dict(self.video, frame=dict(self.video['frame'], capture_ns=500_000_001))))
    self.clock += 0.132
    self.assertIsNone(current(self.obs, self.link, self.video))

  def test_browser_gets_only_matching_previous_jpeg_without_video_rewind(self):
    import asyncio

    out = NS(frame=None, video=None)
    pub = []

    def publish(record, image):
      out.frame = record
      pub.append((record, image))

    out.publish, out.publish_video = publish, lambda record, image: setattr(out, 'video', record)
    feed = self.v.AdaptedPreview(out)

    def tick():
      asyncio.run(feed.refresh_changed())

    tick()
    result = self.wide.process(self.video, self.obs, self.link)
    self.clock += 0.05
    self.frame(11)
    tick()
    self.assertFalse(pub)
    self.write('wide-cpu', dict(result, received=result['received'] + 0.001))
    tick()
    self.assertFalse(pub)
    self.write('wide-cpu', result)
    tick()
    record, photo = pub[0]
    self.assertEqual(photo, b'a')
    self.assertEqual(out.video['source_frame_id'], 11)
    self.assertEqual(record['source_frame_id'], 10)
    self.assertEqual(record['received_monotonic_s'], 10.0)
    self.assertFalse(record['cutin_observation']['available'])
    self.assertTrue(record['detections'][0]['exact_only'])
    self.clock += 0.05
    self.frame(12)
    tick()
    self.assertEqual(len(pub), 1)

  def test_warning_keeps_the_native_road_geometry_and_does_not_relabel_neighbours(self):
    from .display_tracks import mark_paired_notices
    from .viewer import road_boxes

    b = box(2)
    coords = [round(x, 5) for x in (b.x1, b.y1, b.x2, b.y2)]
    rows = DetectionRows([b])
    rows.local_tracks = {17: {'side': 'left', 'box': coords}}
    for tid, origin, side, stage, expected in [
      (17, 'road', 'left', 'entering', 'entering'),
      (19, 'road', 'left', 'entering', None),
      (17, 'wide', 'left', 'approach', None),
      (17, 'road', 'left', 'adjacent', None),
      (17, 'road', 'right', 'confirmed', None),
    ]:
      track = {'id': tid, 'camera': origin, 'side': side, 'state': stage, 'box': [0.51, 0.3, 0.66, 0.42]}
      view = {'frame': 5, 'mode': 'dual', 'detections': rows, 'capture_ns': 11}
      result = {'frame': 5, 'tracks': [track], 'road_view': view}
      raw = json.dumps(result)
      mark_paired_notices(result)
      self.assertEqual(raw, json.dumps(result))
      (rendered,) = road_boxes(DisplayTracker().road_view(view, 'active'))
      self.assertEqual(rendered.get('cutin_state'), expected)
      self.assertAlmostEqual(rendered['box'][0], round(b.x1 * 384, 2))

  def test_one_vehicle_switching_between_truck_and_bus_keeps_original_class_and_score(self):
    from .viewer import vehicle_label

    tracker = DisplayTracker()
    for i, cls in enumerate([7, 7, 5, 5, 7] + [5] * 20, 1):
      hit = replace(box(2), cls=cls)
      (row,) = tracker.update({'frame': i, 'source_ns': i * 50_000_000, 'detections': DetectionRows([hit])}, 'same')
      self.assertEqual((row['kind'], row['confidence']), (cls, hit.score))
      self.assertEqual(vehicle_label(row), '트럭' if i <= 2 else '대형차' if i <= 21 else '버스')
    (row,) = tracker.update({'frame': 26, 'source_ns': 26 * 50_000_000, 'detections': DetectionRows([replace(box(2), cls=7)])}, 'new')
    self.assertEqual(vehicle_label(row), '트럭')

  def test_unprojectable_occluder_blocks_reassociation(self):
    target = box(2)
    occluder = replace(target, x1=target.x1 + 0.03, x2=target.x2 + 0.03)
    lane = NS(virtual_width=False, measure=lambda b: None if b == occluder else LANE.measure(b))
    t = Tracker()
    for i in (1, 2, 3):
      t.observe(i, 0.05 * i, [target], lane)
    t.pause()
    (row,) = t.observe(5, 0.25, [target, occluder], lane)
    self.assertNotEqual(row['id'], 1)
    self.assertIsNone(row['entry'])

  def test_timeout_diagnostics_distinguish_errors_without_storing_messages(self):
    from .drive_recording import camera_timing

    rx = Receiver(b'x' * 32, root=self.root, clock=lambda: self.clock)
    for phase in ('send', 'headers', 'body', 'elapsed'):

      def blocked(_request, phase=phase):
        rx.io_stage = phase
        raise TimeoutError('private')

      rx.exchange = blocked
      rx.step()
    counts = {'timeout_' + phase: 1 for phase in ('send', 'headers', 'body', 'elapsed')}
    self.assertEqual(rx.transfer_counts, counts)
    measured = camera_timing(
      dict(self.link, transfer_counts=dict(counts, secret=27, slow_replies=-2)), self.obs, self.clock, dict(self.video, reply_ns=555_000_000), {}, {}
    )
    self.assertEqual(measured['transfer_counts'], counts)
    self.assertNotIn('private', (self.root / 'link.json').read_text())
