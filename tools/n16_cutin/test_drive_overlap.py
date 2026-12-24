"""Replay the live camera boundary without vehicle, network or GPU access."""

import base64
from collections import Counter
from concurrent.futures import Future
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest  # noqa: TID251
from unittest.mock import Mock, patch  # noqa: TID251

import numpy as np

from . import comma, observe, test_continuity, test_model_priority, test_observation_history as fixtures, wire
from .camera_entry import Contact, straddling_car
from .pipeline import Pipeline, decode_jpeg
from .snapshot import Hold, WIDE_SIZE
from .test_cutin import LANE, sample
from .tracking import Box, Lane, Tracker
from .wire import NativeBlob, PARALLAX


class PublicationTest(unittest.TestCase):
  def test_new_camera_during_serialization_is_read_once_and_not_mixed(self):
    first = {'wide': {'frame': 4}}
    latest = {'wide': {'frame': 5}, 'road': {'frame': 5}}
    class Camera:
      current, reads = first, 0

      @property
      def latest(self):
        self.reads += 1
        return self.current

    class Source:
      seen = {k: k == 'modelV2' for k in comma.SERVICES}
      logMonoTime, valid = {'modelV2': 500}, {'modelV2': True}

      def __getitem__(self, name):
        return 5

    camera, cache = Camera(), {}
    def serialize():
      camera.current = latest
      return b'event 5'

    log = Mock()
    log.Event.new_message.return_value.to_bytes.side_effect = serialize
    sm = Source()
    self.assertIs(comma.live_images(sm, cache, log, camera), latest)
    self.assertEqual(camera.reads, 1)
    self.assertEqual(cache['modelV2'], ((500, True), b'event 5'))
    comma.live_images(sm, cache, log, camera)
    log.Event.new_message.assert_called_once()
    sm.valid['modelV2'] = False
    comma.live_images(sm, cache, log, camera)
    self.assertEqual(log.Event.new_message.call_count, 2)

  def test_trim_screen_before_real_clock_and_radar_without_oversize_expansion(self):
    original = dict(events={'modelV2': b'x'*120000}, front_radar_v1={'scan_ns': 70},
                    cameras={'wide': {'jpeg': b'a'*14000}}, dual_camera=False)
    timing = dict(events={'modelV2': b'b'*45000}, seq=8)
    reply = dict(snapshot=original, timing_v1=timing, road_frame={'jpeg': b'c'*20000})
    with patch.object(wire.base64, 'b64encode', side_effect=AssertionError('expanded')):
      body = comma.fit_reply(reply, True)
    self.assertLess(len(body), wire.MAX_SNAPSHOT)
    self.assertNotIn('road_frame', reply)
    decoded = wire.decode_snapshot(body)
    self.assertEqual(decoded['timing_v1']['seq'], 8)
    self.assertEqual(decoded['snapshot']['front_radar_v1']['scan_ns'], 70)
    self.assertEqual(original['events']['modelV2'], b'x'*120000)
    self.assertEqual(wire.decode_snapshot(comma.fit_reply(reply, False)), decoded)
    with self.assertRaisesRegex(ValueError, 'budget'):
      comma.fit_reply(dict(snapshot=dict(events={'modelV2': b'a'*220000})), True)


class CpuAndGpuTest(unittest.TestCase):
  def setUp(self):
    self.worker = observe.WideDecode(Counter())
    self.addCleanup(self.worker.close)
    self.blob = NativeBlob(base64.b64decode(fixtures.photo(WIDE_SIZE)))
    self.frame = dict(width=640, height=400, jpeg=self.blob)
    self.data = dict(n16_ready=True, driving_model=PARALLAX, preview_only=False)

  def test_worker_pixels_match_serial_and_identical_bytes_of_new_frame_use_own_decode(self):
    take = self.worker.start(self.frame, self.data, 4., 4.001)
    self.worker.work.result(timeout=2.)
    expected = decode_jpeg(self.blob, WIDE_SIZE)
    np.testing.assert_array_equal(take(self.blob, WIDE_SIZE), expected)
    self.assertEqual(self.worker.counts['cpu_wide_ready'], 1)
    fresh = NativeBlob(self.blob)
    with patch.object(observe, 'decode_jpeg', return_value='new') as decode:
      self.assertEqual(take(fresh, WIDE_SIZE), 'new')
      decode.assert_called_once_with(fresh, WIDE_SIZE)
    s = replace(sample(5), jpeg=self.blob, preview_size=WIDE_SIZE)
    def now():
      return s.arrival + .004

    a = Pipeline().infer(s, lambda _: [], now)
    b = Pipeline().infer(s, lambda _: [], now, decoder=take)
    self.assertEqual(a, b)

  def test_no_decoder_backlog_or_legacy_and_no_gpu_after_deadline(self):
    for changed in ({'n16_ready': False}, {'driving_model': wire.CD210}, {'preview_only': True}):
      self.assertIsNone(self.worker.start(self.frame, dict(self.data, **changed), 4., 4.001))
    self.assertIsNone(self.worker.start(self.frame, self.data, 4., 4.020))
    self.assertIsNone(self.worker.start(dict(self.frame, jpeg=b'YQ=='), self.data, 4., 4.001))
    self.worker.work = Future()
    self.assertIsNone(self.worker.start(self.frame, self.data, 4., 4.001))
    self.assertIsNone(self.worker.pool)
    s = sample(5)
    clock = iter([s.arrival, s.arrival+.16])
    with self.assertRaisesRegex(Hold, 'decode_late'):
      Pipeline().infer(s, self.fail, lambda: next(clock), decoder=lambda *_: None)

  def test_only_optional_pass_yields_to_time_pressure_or_replaced_packet(self):
    fixture = fixtures.ExposureTest()
    fixture.setUp()
    data, view = fixture.p, fixture.wide
    data['cutin_link'].update(received=view['received'], roundtrip_ms=7.)
    data['mono']['modelV2'] = data['cutin_link']['now_ns'] - 35_000_000
    extra = fixture.extra
    extra.measure(data, view, fixture.dual, fixture.status, None, 'stream')
    self.assertEqual(fixture.status.counts['extra_drive_priority'], 1)
    data['mono']['modelV2'] += 26_000_000
    path = NS(stat=lambda: NS(st_mtime_ns=8))
    extra.measure(data, view, fixture.dual, fixture.status, None, 'stream', mailbox=(path, 7))
    self.assertEqual(fixture.status.counts['extra_superseded'], 1)
    fixture.model.assert_not_called()
    self.assertNotIn('center_detections', view)
    self.assertEqual(view['detections'], [])

  def test_lane_free_wide_rechecks_mailbox_and_reserves_next_drive_cycle(self):
    fixture = test_model_priority.WideDisplayTest()
    fixture.setUp()
    self.addCleanup(fixture.doCleanups)
    ev, packet = fixture.packet(3)
    received = fixture.now - .002
    link = packet['cutin_link']
    link['received'] = received
    packet['mono'] = dict(modelV2=link['now_ns'] - 36_000_000)
    self.assertIsNone(fixture.prepare(ev, packet))
    fixture.decode_jpeg.assert_not_called()
    packet['mono']['modelV2'] += 30_000_000
    path = NS(stat=lambda: NS(st_mtime_ns=2))
    for tag in (1, 2):
      image = fixture.screen.prepare(ev, packet, received, fixture.now, 0., True, mailbox=(path, tag))
      self.assertEqual(image is not None, tag == 2)


class MotionTest(unittest.TestCase):
  def series(self, right=False):
    def hit(i):
      x = .10 + .016*i
      x = 1.-x-.10 if right else x
      return Box(x, .60, x+.10, .80, .85, 2)
    return hit

  def test_motion_restores_id_only_with_fresh_geometry(self):
    for right in (False, True):
      for interruption in (False, True):
        t, hit = Tracker(), self.series(right)
        for i in range(3):
          t.observe(i+1, .05*i, [hit(i)], LANE)
        self.assertLess(hit(2).overlap(hit(4)), .60)
        tr = t.tracks[1]
        tr.state, tr.entered = 'confirmed', .11
        if interruption:
          t.interrupt()
        else:
          self.assertEqual(t.observe(4, .15, [], LANE), [])
        row, = t.observe(5, .20, [hit(4)], LANE)
        self.assertTrue(row['motion_id_restored'])
        self.assertEqual((row['id'], row['state'], row['image_hits']), (1, 'adjacent', 1))
        self.assertIsNone(row['entry'])
        self.assertIsNone(row['entered_at'])
        self.assertEqual(len(t.tracks[1].history), 1)

  def test_weak_ambiguous_stale_or_wrong_vehicle_never_resumes_id(self):
    hit = self.series()
    for boxes, frame in (([hit(4), hit(5)], 5), ([replace(hit(4), cls=7)], 5),
                         ([replace(hit(4), score=.53)], 5), ([hit(4)], 8),
                         ([replace(hit(4), bottom_clipped=True)], 5), ([hit(0)], 5)):
      tr = Tracker()
      for i in range(3):
        tr.observe(i+1, .05*i, [hit(i)], LANE)
      tr.pause()
      rows = tr.observe(frame, .05*(frame-1), boxes, LANE)
      self.assertNotIn(1, [r['id'] for r in rows])

  def test_current_car_needs_real_inward_motion_and_scale(self):
    points = [Contact(1_000_000_000+50_000_000*i, 2, False, 1, 36-.55*i, 2.74-.08*i, 2.84-.08*i,
                      -.09-.11*i, -.55+.003*i, -.60+.003*i, .09+.003*i) for i in range(5)]
    self.assertTrue(straddling_car(points, 3.3))
    self.assertFalse(straddling_car(points[1:], 3.3))
    for field in ('offset', 'lateral', 'distance', 'height', 'edge', 'center', 'clearance'):
      self.assertFalse(straddling_car([replace(q, **{field: getattr(points[-1], field)}) for q in points], 3.3))
    for change in ({'kind': 5}, {'clipped': True}, {'side': -1}, {'clearance': .03}, {'stamp': 1_040_000_000}):
      self.assertFalse(straddling_car([*points[:2], replace(points[2], **change), *points[3:]], 3.3))

  def test_first_seen_across_either_line_from_boxes_to_radar_notice(self):
    def line(x):
      return ((.55, x, 26.), (.50, x, 36.))

    lane = Lane(line(.47), line(.53), line(.50), .63)
    for side in (1, -1):
      tracker = Tracker()
      for i in range(5):
        center = .5 + side * .06 * (.77 - .022*i)
        half = .06 * (.32 + .003*i)
        bottom = .50 + .00275*i
        box = Box(center-half, bottom-(.07+.002*i), center+half, bottom, .87, 2)
        track, = tracker.observe(i+1, 1. + .05*i, [box], lane)
        self.assertEqual(bool(track.get('partial_car')), i == 4)
        self.assertIsNone(track['entry'])
      points = [(35.-.5*i, side*(-3.25+.05*i), -10., side*.45) for i in range(3)]
      first, last = test_continuity.BodyAndSideTest().fusion(track, points)
      self.assertNotEqual(first[1]['tracks'][0]['state'], 'entering')
      self.assertEqual(last[1]['tracks'][0]['state'], 'entering')
      self.assertEqual(last[1]['measurements'], [])

  def test_two_radar_matches_for_car_notice_never_make_brake_entry(self):
    t = dict(id=2, kind='car', side='right', clipped=False, gap=-.23, basis='real', state='adjacent',
             entry=None, partial_car=True, confidence=.74, box=[.49, .44, .56, .52], range_estimate=36.)
    pts = [(35.-.5*i, -3.25+.05*i, -10., .45) for i in range(3)]
    harness = test_continuity.BodyAndSideTest()
    first, last = harness.fusion(t, pts)
    self.assertEqual(first[1]['tracks'][0]['state'], 'adjacent')
    self.assertEqual(last[1]['tracks'][0]['state'], 'entering')
    self.assertEqual(last[1]['measurements'], [])
    for kw in ({'intervene': True}, {'duplicate': True}, {'late': 8_000_001}):
      for _, r in harness.fusion(t, pts, **kw):
        self.assertEqual(r['tracks'][0]['state'], 'adjacent')
    for change in ({'basis': 'virtual'}, {'partial_car': False}, {'clipped': True}, {'confidence': .59}, {'motion_id_restored': True}):
      for _, r in harness.fusion(dict(t, **change), pts):
        self.assertEqual(r['tracks'][0]['state'], 'adjacent')
    for _, r in harness.fusion(t, [(d, -3.24, v, 0.) for d, _, v, _ in pts]):
      self.assertEqual(r['tracks'][0]['state'], 'adjacent')
