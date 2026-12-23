"""Only viewer JPEGs may carry visual matches. No new measurement or driving output."""
import asyncio
import base64
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest  # noqa: TID251  Standalone runner uses the standard library.
from unittest.mock import patch  # noqa: TID251  Replace viewer clocks and local mailboxes.

import cv2
import numpy as np

from . import viewer
from .display_tracks import PictureTracker
from .wire import PARALLAX, SPRINGBOCK, atomic, dumps


SIZE = (384, 240)
SESSION = 'd' * 32
BOX = [.25, .30, .50, .60]


def image(frame, **kw):
  return dict(frame=frame, capture_ns=frame * 50_000_000, **kw)


def detection(frame, *, kind=2, score=.7, box=None):
  return {'frame': frame, 'source_ns': frame * 50_000_000,
              'detections': [{'kind': kind, 'confidence': score, 'box': box or BOX}],
              'tracks': [{'id': 4, 'state': 'confirmed', 'box': BOX}]}


def photo(dx=0, dy=0, *, size=SIZE, seed=8):
  w, h = size
  frame = np.full((h, w), 115, dtype=np.uint8)
  if seed is not None:
    x, y, r, b = [round(a*z) for a, z in zip(BOX, size*2, strict=True)]
    vehicle = np.random.default_rng(seed).integers(30, 205, (b-y, r-x), dtype=np.uint8)
    frame[y+dy:b+dy, x+dx:r+dx] = vehicle
  return cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


class TestPictureTracker(unittest.TestCase):
  def setUp(self):
    self.tracker = PictureTracker()
    self.still = photo()

  def send(self, i, result=None, *, jpeg=None, context='s', stopped=True, tag=None, at=None):
    return self.tracker.update(tag or image(i), self.still if jpeg is None else jpeg, SIZE,
                               i*.05 if at is None else at, context, stopped, result)

  def test_follow_measured_patch_without_control_fields_or_clock_renewal(self):
    first = detection(1)
    self.assertIsNone(self.send(1, first))
    output = self.send(2, jpeg=photo(8, 4))
    d, = output['boxes']
    self.assertAlmostEqual(d['box'][0], BOX[0]+8/SIZE[0])
    self.assertAlmostEqual(d['box'][1], BOX[1]+4/SIZE[1])
    self.assertEqual(set(d), {'box', 'kind', 'source_frame', 'limit_ms', 'age_ms', 'confirmed_stop'})
    self.assertEqual(first, detection(1))
    self.assertIsNone(self.send(2, at=.15))
    self.assertEqual(self.send(3, first)['boxes'][0]['age_ms'], 100)

  def test_one_blank_or_different_picture_retires_the_patch_even_if_car_returns(self):
    for changed in (photo(seed=None), photo(seed=22), photo(48)):
      with self.subTest():
        self.setUp()
        self.send(1, detection(1))
        self.assertEqual(self.send(2, jpeg=changed)['boxes'], [])
        self.assertIsNone(self.send(3))
        self.assertIsNone(self.send(4, detection(1)))

  def test_changed_scene_rejects_an_identical_local_pattern_and_old_delayed_result(self):
    changed = cv2.imdecode(np.frombuffer(self.still, np.uint8), cv2.IMREAD_GRAYSCALE)
    changed[:, 240:] = 185
    jpeg = cv2.imencode('.jpg', changed, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    self.send(1, detection(1))
    self.assertTrue(self.send(2)['boxes'])
    self.assertEqual(self.send(3, jpeg=jpeg)['boxes'], [])
    self.assertIsNone(self.send(4, detection(2), jpeg=jpeg))
    self.assertIsNone(self.send(5, detection(5), jpeg=jpeg))
    self.assertEqual(self.send(6, jpeg=jpeg)['boxes'][0]['source_frame'], 5)

  def test_gradual_brightness_changes_use_consecutive_photos_but_never_extend_the_clock(self):
    pixels = cv2.imdecode(np.frombuffer(self.still, np.uint8), cv2.IMREAD_GRAYSCALE)
    self.send(1, detection(1), stopped=False)
    for i in range(2, 10):
      pixels[:, 240:] += 8
      jpeg = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
      result = self.send(i, jpeg=jpeg, stopped=False)
      if i < 9:
        self.assertEqual(result['boxes'][0]['source_frame'], 1)
      else:
        self.assertIsNone(result)

  def test_changed_scene_still_accepts_a_current_measurement_on_the_same_photo(self):
    pixels = cv2.imdecode(np.frombuffer(self.still, np.uint8), cv2.IMREAD_GRAYSCALE)
    pixels[:, 240:] = 36
    jpeg = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    self.send(1, detection(1))
    self.assertEqual(self.send(2, detection(2), jpeg=jpeg)['boxes'], [])
    row, = self.send(3, jpeg=jpeg)['boxes']
    self.assertEqual(row['source_frame'], 2)
    self.assertFalse(row['confirmed_stop'])

  def test_no_unseen_mismatched_or_estimated_anchors(self):
    bad = [detection(1), dict(detection(2), source_ns=101), dict(detection(2), native_only=True),
           dict(detection(2), late_preview=True), detection(2, box=[-.01, .1, .4, .5]), detection(2, score=.05),
           dict(detection(2), display=[dict(detection(2)['detections'][0], estimated=True)])]
    for row in bad:
      with self.subTest(row=row):
        self.setUp()
        self.send(2, row)
        self.assertIsNone(self.send(3))
    self.send(4, detection(4), jpeg=photo(seed=None))
    self.assertIsNone(self.send(5))

  def test_delayed_delivery_binds_to_the_exposure_and_not_the_new_jpeg(self):
    self.send(1)
    row, = self.send(2, detection(1), jpeg=photo(-8))['boxes']
    self.assertAlmostEqual(row['box'][0], BOX[0]-8/SIZE[0])
    self.assertEqual(row['source_frame'], 1)
    self.send(3, dict(detection(2), detections=[]))
    self.assertIsNone(self.send(4, detection(1)))
    self.assertIsNone(self.send(5, detection(5)))
    self.assertIsNone(self.send(5, detection(5)))
    self.assertTrue(self.send(6)['boxes'])

  def test_large_vehicle_touching_edge_needs_a_fresh_visible_match(self):
    top = photo(dy=-72)
    self.send(1, detection(1, box=[.25, 0., .50, .30]), jpeg=top)
    self.assertEqual(self.send(2, jpeg=top)['boxes'][0]['box'], [.25, 0., .50, .30])
    self.assertEqual(self.send(3, jpeg=photo(seed=None))['boxes'], [])
    self.assertIsNone(self.send(4, jpeg=top))

  def test_fresh_checks_can_bridge_1900ms_but_not_restart_the_real_clock(self):
    self.send(1, detection(1, score=.46))
    for i in range(2, 45):
      row, = self.send(i)['boxes']
      self.assertEqual(row['source_frame'], 1)
      self.assertEqual(row['age_ms'], (i-1)*50)
    self.assertIsNone(self.send(45))
    self.assertIsNone(self.send(46))

  def test_moving_clock_does_not_lengthen_after_a_later_stop(self):
    self.send(1, detection(1))
    for i in range(2, 9):
      row, = self.send(i, stopped=i != 3)['boxes']
      if i >= 3:
        self.assertEqual(row['limit_ms'], 360)
    self.assertIsNone(self.send(9))

  def test_confirmed_stop_is_bounded_by_a_real_clock_and_strict_changes(self):
    for shift in (0, 6):
      self.setUp()
      self.send(1, detection(1))
      self.send(2, detection(2))
      for i in range(3, 46):
        self.assertTrue(self.send(i)['boxes'])
      seen = self.send(46, jpeg=photo(shift))
      if shift:
        self.assertEqual(seen['boxes'], [])
        self.assertIsNone(self.send(47))
      else:
        self.assertEqual(seen['boxes'][0]['limit_ms'], 4000)
        for i in range(47, 82):
          self.assertEqual(self.send(i)['boxes'][0]['source_frame'], 2)
        self.assertIsNone(self.send(82))

  def test_readers_share_the_same_check_but_repeats_never_count_as_new_evidence(self):
    self.send(1, detection(1))
    self.send(2, detection(2))
    packet = self.send(3)
    for _ in range(50):
      self.assertEqual(self.send(3), packet)
    self.assertEqual(self.tracker.templates[0].checks, 1)
    self.assertIsNone(self.send(3, dict(detection(3), detections=[])))
    self.assertIsNone(self.send(4))

  def test_one_partial_miss_only_at_rest_after_repeat_then_empty_means_empty(self):
    self.send(1, detection(1))
    self.send(2, detection(2, kind=7))
    self.send(3)
    other = [.60, .30, .80, .55]
    check, = self.send(4, detection(4, box=other))['boxes']
    self.assertTrue(check['confirmed_stop'])
    row, = self.send(5)['boxes']
    self.assertEqual((row['kind'], row['source_frame']), (7, 2))
    self.assertFalse(row['confirmed_stop'])
    self.assertIsNone(self.send(6, dict(detection(6), detections=[])))
    self.assertIsNone(self.send(7))

  def test_full_rate_verified_pair_covers_one_partial_miss_without_restarting_age(self):
    self.send(1, detection(1))
    self.send(2, detection(2))
    other = [.60, .30, .80, .55]
    first, = self.send(3, detection(3, box=other))['boxes']
    self.assertTrue(first['confirmed_stop'])
    self.assertEqual((first['source_frame'], first['age_ms'], first['limit_ms']), (2, 50, 2200))
    second, = self.send(4)['boxes']
    self.assertFalse(second['confirmed_stop'])
    self.assertEqual(second['source_frame'], 2)
    self.assertIsNone(self.send(4, detection(4, box=other)))
    self.assertIsNone(self.send(5))

  def test_full_rate_pair_requires_stationary_high_confidence_matching_exposures(self):
    for previous, current, stopped in [
      (detection(1), detection(2), False),
      (detection(1, score=.45), detection(2), True),
      (detection(1), detection(2, score=.45), True),
      (detection(1), detection(2, kind=7), True),
      (detection(1), detection(3), True),
      (detection(1, box=[.21, .30, .46, .60]), detection(2), True),
    ]:
      with self.subTest(previous=previous, current=current, stopped=stopped):
        self.setUp()
        self.send(1, previous, stopped=stopped)
        self.send(current['frame'], current)
        first, = self.send(current['frame']+1)['boxes']
        self.assertFalse(first['confirmed_stop'])

  def test_dense_pair_retires_on_occlusion_or_explicit_empty_detection(self):
    for changed in (False, True):
      with self.subTest(changed=changed):
        self.setUp()
        self.send(1, detection(1))
        self.send(2, detection(2))
        if changed:
          self.assertEqual(self.send(3, jpeg=photo(seed=None))['boxes'], [])
        else:
          self.assertIsNone(self.send(3, dict(detection(3), detections=[])))
        self.assertIsNone(self.send(4))

  def test_empty_inference_or_restart_or_bad_timing(self):
    for kw in [{'context': 'other'}, {'context': None}, {'at': .31},
               {'tag': image(8)}, {'tag': dict(image(2), capture_ns=45_000_000)},
               {'result': dict(detection(2), detections=[])}]:
      with self.subTest(kw=kw):
        self.setUp()
        self.send(1, detection(1))
        self.assertIsNone(self.send(2, **kw))
        self.assertIsNone(self.send(3))


class TestViewerImages(unittest.TestCase):
  def setUp(self):
    self.now = 10.
    self.vehicle = {'gear': 'drive', 'fresh': True, 'age_ms': 12, 'speed_kph': 0.}
    self.link = {'session': SESSION, 'parked': False, 'connected': True, 'driving_model': PARALLAX, 'road_stream': True,
                     'dual_camera': True, 'application': {'vehicle': self.vehicle}, 'updated': self.now, 'roundtrip_ms': 8}
    self.status = {'engine_ready': True, 'road_turning': False, 'updated': self.now, 'state': 'observing', 'started_at': 1.}
    self.encoded = base64.b64encode(photo()).decode()
    self.clock = NS(monotonic=lambda: self.now)
    self.tracker = PictureTracker()

  def video(self, n, wide=False):
    camera = dict(image(n), width=384, height=240, jpeg=self.encoded)
    return dict(session=SESSION, received=self.now, **{'frame' if wide else 'road_video': camera})

  def send(self, n, row=None):
    with patch.object(viewer, 'time', self.clock):
      return viewer.picture_tracks(self.tracker, self.video(n), self.status, self.link, row)

  def test_require_the_same_live_non_turning_session_and_fresh_vehicle(self):
    cases = [('status', {'road_turning': True}), ('status', {'engine_ready': False}),
             ('status', {'state': 'driving_warning'}), ('status', {'started_at': 2}),
             ('status', {'updated': 9.7}), ('link', {'connected': False}), ('link', {'session': 'old'}),
             ('link', {'updated': 9.7}), ('link', {'road_stream': False}), ('link', {'dual_camera': False}),
             ('link', {'driving_model': SPRINGBOCK}), ('link', {'parked': True}), ('vehicle', {'fresh': False}),
             ('vehicle', {'age_ms': 245}), ('vehicle', {'gear': 'reverse'}), ('vehicle', {'speed_kph': float('nan')})]
    for name, values in cases:
      with self.subTest(values=values):
        self.setUp()
        self.send(1, detection(1))
        self.now += .05
        getattr(self, name).update(values)
        self.assertIsNone(self.send(2))
        self.assertFalse(self.tracker.templates)

  def test_missing_decoder_or_wrong_picture_fails_open_for_the_live_feed(self):
    for corrupt in ('***', base64.b64encode(photo(size=(640, 400))).decode()):
      self.setUp()
      self.send(1, detection(1))
      self.encoded = corrupt
      self.assertIsNone(self.send(2))
      self.assertFalse(self.tracker.templates)
    self.setUp()
    with patch.object(PictureTracker, 'grey', side_effect=ImportError):
      self.assertIsNone(self.send(1, detection(1)))
      self.assertFalse(self.tracker.templates)

  def test_wide_websocket_and_http_share_activity_and_only_video_gets_matches(self):
    video, results = [], []
    original = NS(frame=None, video=None, last_requested=0)
    original.publish_video = lambda record, jpeg: video.append(record)
    original.publish = lambda record, jpeg: results.append(record)
    preview = viewer.AdaptedPreview(original)
    preview.last_requested = self.now
    self.assertEqual(original.last_requested, self.now)
    self.status['current'] = dict(detection(1), elapsed_ms=6, tracks=[])
    stream = {'link.json': self.link, 'status.json': self.status, 'video.json': self.video(1, True)}
    with patch.object(viewer, 'read', side_effect=lambda name: stream[name]), patch.object(viewer, 'time', self.clock):
      asyncio.run(preview.refresh())
      self.now += .05
      self.status.update(current=None, state='n16_gap')
      stream['video.json'] = self.video(2, True)
      before = deepcopy(stream)
      asyncio.run(preview.refresh())
      self.assertEqual(before, stream)
      self.assertEqual(len(results), 1)
      self.assertNotIn('image_tracks', results[0])
      self.assertEqual(video[-1]['detections'], [])
      self.assertEqual(video[-1]['image_tracks']['frame'], 2)
      self.assertEqual(video[-1]['image_tracks']['boxes'][0]['box'], [96, 72, 192, 144])
      original.last_requested = 0
      self.now += .05
      stream['video.json'] = self.video(3, True)
      asyncio.run(preview.refresh())
      self.assertNotIn('image_tracks', video[-1])

  def synchronized(self):
    # One textured road object on the simultaneous wide photo, displaced
    # slightly from the calibrated outline inside the allowed search area.
    patch_data = np.random.default_rng(348).integers(30, 210, size=(20, 24), dtype=np.uint8)
    road = np.full((240, 384), 122, np.uint8)
    road[72:132, 144:216] = cv2.resize(patch_data, (72, 60), interpolation=cv2.INTER_NEAREST)
    wide = np.full((400, 640), 122, np.uint8)
    wide[162:182, 299:323] = patch_data
    jpeg = cv2.imencode('.jpg', wide)[1].tobytes()
    other = self.video(5)
    other['road_video']['jpeg'] = base64.b64encode(cv2.imencode('.jpg', road)[1].tobytes()).decode()
    other['source_age'] = 0.06
    line = {
      'box': [144 / 384, 72 / 240, 216 / 384, 132 / 240],
      'wide_outline': [0.46875, 0.40, 0.50625, 0.45],
      'kind': 2,
      'confidence': 0.89,
      'track_id': 6,
      'cutin_state': 'approach',
    }
    state = {
      'frame': 5,
      'camera': 'wide',
      'source_ns': 250_000_000,
      'session': SESSION,
      'driving_model': PARALLAX,
      'dual_active': True,
      'received': 10.0,
      'display': [],
      'measurements': [],
      'tracks': [],
      'detections': [],
      'road_view': {'frame': 5, 'capture_ns': 250_000_000, 'mode': 'dual', 'display': [line]},
    }
    video = {'session': SESSION, 'frame': image(5), 'received': 10.0, 'driving_model': PARALLAX, 'source_age': 0.06}
    return state, video, jpeg, other

  def test_verified_road_detection_uses_both_current_photos_without_modifying_observations(self):
    current, video, jpeg, other = self.synchronized()
    original = deepcopy(current)
    with patch.object(viewer, 'read', return_value=other), patch.object(viewer, 'time', self.clock):
      combined = viewer.checked_pair(current, video, jpeg, self.link)
      self.assertEqual(current, original)
      self.assertEqual(dict(combined, display=[]), original)
      (row,) = combined['display']
      self.assertTrue(row['road_match'])
      self.assertEqual((row['confidence'], row['cutin_state'], row['track_id']), (0.89, 'approach', 6))
      np.testing.assert_allclose(row['box'], [299 / 640, 162 / 400, 323 / 640, 182 / 400])
      current['display'] = [dict(row, road_match=False)]
      self.assertIs(viewer.checked_pair(current, video, jpeg, self.link), current)
      truck = dict(row, box=[0.46, 0.35, 0.52, 0.455], kind=7, confidence=0.42, cutin_state=None)
      current['display'] = [truck]
      (car,) = viewer.checked_pair(current, video, jpeg, self.link)['display']
      self.assertEqual(car['kind'], 2)
      for changes in [{'confidence': 0.95}, {'cutin_state': 'confirmed'}, {'kind': 2}]:
        current['display'] = [dict(truck, **changes)]
        self.assertIs(viewer.checked_pair(current, video, jpeg, self.link), current)

  def test_paired_patch_only_during_two_skipped_passes_and_never_carries_the_warning(self):
    current, video, jpeg, other = self.synchronized()
    video['frame'].update(width=640, height=400, jpeg=base64.b64encode(jpeg).decode())
    current.update(elapsed_ms=12., tracks=[])
    current['road_view']['detections'] = []
    packets = []
    original = NS(frame=None, video=None, last_requested=10.)
    original.publish_video = lambda record, data: None
    original.publish = lambda record, data: packets.append(record)
    preview = viewer.AdaptedPreview(original)
    self.status['current'] = current
    stream = {'link.json': self.link, 'status.json': self.status, 'video.json': video, 'road-video.json': other}
    with patch.object(viewer, 'time', self.clock), patch.object(viewer, 'read', side_effect=lambda name, *args: stream[name]):
      asyncio.run(preview.refresh())
      first, = packets[-1]['detections']
      self.assertTrue(first['exact_only'])
      self.assertEqual((first['label'], first['cutin_state']), ('일반 승용차', 'approach'))
      current.pop('road_view')
      self.status['road_state'] = 'n16_priority'
      for n in range(6, 9):
        self.now += .05
        current.update(frame=n, source_ns=n*50_000_000, received=self.now, dual_active=False)
        video['frame'].update(image(n))
        video['received'] = self.now
        asyncio.run(preview.refresh())
        if n == 8:
          self.assertEqual(packets[-1]['detections'], [])
        else:
          check, = packets[-1]['detections']
          self.assertTrue(check['image_match'] and check['estimated'] and check['exact_only'])
          self.assertIsNone(check['cutin_state'])
          self.assertNotIn('confidence', check)
        self.assertFalse(current['display'])

  def test_bad_frames_or_unchecked_outlines_do_not_cross_cameras(self):
    state, video, jpeg, other = self.synchronized()

    def reject(current=state, link=None, source=other, picture=jpeg):
      with patch.object(viewer, 'read', return_value=source), patch.object(viewer, 'time', self.clock):
        self.assertIs(viewer.checked_pair(current, video, picture, link or self.link), current)

    for change in [{'parked': True}, {'dual_camera': False}, {'road_stream': False}, {'driving_model': SPRINGBOCK}, {'session': 'b'}]:
      reject(link=dict(self.link, **change))
    for change in [{'dual_active': False}, {'source_ns': 249_999_999}, {'received': 10.1}, {'session': 'b'}]:
      reject(current=dict(state, **change))
    for change in [{'mode': 'display'}, {'capture_ns': 260_000_000}, {'frame': 6}]:
      reject(current=dict(state, road_view=dict(state['road_view'], **change)))
    reject(source=dict(other, source_age=0.201))
    reject(source=dict(other, road_video=dict(other['road_video'], frame=7)))
    reject(source=dict(other, road_video=dict(other['road_video'], capture_ns=249_999_999)))
    reject(picture=photo())
    reject(picture=photo(size=(640, 400), seed=123))
    reject(picture=cv2.imencode('.jpg', np.full((400, 640), 120, np.uint8))[1].tobytes())
    for change in [{'estimated': True}, {'confidence': 0.1}, {'wide_outline': None}, {'box': [0.0, 0.3, 0.5, 0.7]}]:
      current = deepcopy(state)
      current['road_view']['display'][0].update(change)
      reject(current=current)
    self.now = 10.141
    reject()

  def test_previous_cpu_pass_rechecks_already_delivered_road_photo_exactly_once(self):
    with tempfile.TemporaryDirectory() as folder, patch.object(viewer, 'RUNTIME', Path(folder)), patch.object(viewer, 'time', self.clock):
      def put(name, item):
        atomic(Path(folder)/name, dumps(item))
      feed = viewer.RoadFeed()
      put('link.json', self.link)
      put('status.json', self.status)
      put('road-video.json', self.video(7))
      old = feed.next_frame(None, updates=True)
      self.now += .05
      put('road-video.json', self.video(8))
      current = feed.next_frame(old['cursor'], updates=True)
      self.now += .02
      cpu = dict(detection(7), cpu=True, capture_ns=350_000_000, session=SESSION, independent=True, received=10., driving_model=PARALLAX)
      put('road-cpu.json', cpu)
      late = feed.next_frame(current['cursor'], updates=True)
      frame = late['frame']
      self.assertTrue(frame['marks_only'])
      self.assertNotIn('road_video', frame)
      self.assertEqual(frame['road_display']['frame'], 7)
      tracks = frame['image_tracks']
      self.assertEqual((tracks['frame'], tracks['reviewed'], tracks['capture_ns']), (8, 7, 400_000_000))
      self.assertEqual(tracks['boxes'][0]['source_frame'], 7)
      self.assertNotIn('confidence', tracks['boxes'][0])
      self.assertEqual(feed.next_frame(None, updates=True)['frame']['image_tracks'], tracks)
      self.assertEqual(feed.pictures.templates[0].checks, 1)
      put('status.json', dict(self.status, road_display=dict(cpu, frame=8, cpu=False, capture_ns=400_000_000,
                                                           source_ns=400_000_000, detections=[])))
      final = feed.next_frame(late['cursor'], updates=True)['frame']
      self.assertEqual(final['road_display']['detections'], [])
      self.assertNotIn('image_tracks', final)

  def test_road_mark_only_result_seeds_the_next_jpeg_without_duplicate_video(self):
    with tempfile.TemporaryDirectory() as folder, patch.object(viewer, 'RUNTIME', Path(folder)), patch.object(viewer, 'time', self.clock):
      def put(name, item):
        atomic(Path(folder)/name, dumps(item))
      feed = viewer.RoadFeed()
      put('link.json', self.link)
      put('status.json', self.status)
      put('road-video.json', self.video(1))
      first = feed.next_frame(None, updates=True)
      self.assertNotIn('image_tracks', first['frame'])
      self.now += .02
      road = dict(detection(1), capture_ns=50_000_000, session=SESSION, independent=True, received=10.)
      self.status['road_display'] = road
      put('status.json', self.status)
      second = feed.next_frame(first['cursor'], updates=True)
      self.assertTrue(second['frame']['marks_only'])
      self.assertNotIn('road_video', second['frame'])
      self.assertIsNone(feed.next_frame(second['cursor'], updates=True))
      self.now += .03
      put('road-video.json', self.video(2))
      third = feed.next_frame(second['cursor'], updates=True)
      self.assertEqual(third['frame']['image_tracks']['boxes'][0]['source_frame'], 1)
      self.assertEqual(third['frame']['road_display']['frame'], 1)
      self.assertEqual(road, viewer.read('status.json')['road_display'])
