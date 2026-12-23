"""Camera resolution negotiation and short display-only vehicle tracks."""

import asyncio
import base64
from contextlib import ExitStack
from contextvars import Context
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from .display_tracks import ApproachFilter, DisplayTracker, measured
from .observe import Status, observation, publish_approach, road_turning
from .snapshot import Hold, SD_SIZE, WIDE_SIZE, camera_size
from .transport import Receiver
from .wire import N16


def car(x=.4, kind=2):
  return dict(box=[x, .4, x + .125, .55], kind=kind, confidence=.9)


def sample(i, *dets):
  return dict(frame=i, source_ns=1_000_000_000 + i * 50_000_000,
              detections=list(dets), tracks=[], measurements=[])


class ApproachTest(unittest.TestCase):
  def sequence(self, side, closing=30., ego=15., inward=0., grow=True, wide=False):
    from .tracking import Box, Lane, Tracker
    from .test_cutin import sample as drive
    tracker = Tracker()
    for i in range(4):
      # A small change in lane projection can put an outside car in
      # 'approach' even when it remains on the far side of the line.
      d, f = (18.5 if wide else 22.) - i*.05*closing, (567./1928 if wide else .88)
      def y(x):
        return .5 + 1.3*f*1.6/x
      def line(offset):
        return tuple((y(x), .5 + (side*.09*i+offset)*f/x, x) for x in (8., d, 36.))
      lane = Lane(line(-1.75), line(1.75), line(0.), f)
      mid = .5 + side*(3.42-inward*i)*f/d
      box = Box(mid-.9*f/d, y(d)-1.55*f*1.6/(d if grow else 22.), mid+.9*f/d, y(d), .95, 2)
      s = drive(i)
      s = replace(s, source_ns=10**10+i*50_000_000, motion=replace(s.motion, speed=ego), lane=lane)
      tracks = tracker.observe(i+1, s.source_ns*1e-9, [box], lane)
      self.assertEqual(len(tracks), 1)
      detection = dict(box=tracks[0]['box'], confidence=.95, kind=2)
      yield s, dict(tracks=tracks, detections=[detection], boxes=1, measurements=[], frame=s.frame, source_ns=s.source_ns)

  def filtered(self, side=-1, radar=None, change=None, **kw):
    notices = ApproachFilter()
    for i, (s, row) in enumerate(self.sequence(side, **kw)):
      if radar:
        row['radar'] = dict(matches=[dict(track_id=1, side=row['tracks'][0]['side'], y_rel=-side*3., vy_rel=0., **radar)])
      if i == 3:
        self.assertEqual(row['tracks'][0]['state'], 'approach')
        if change:
          row['tracks'][0].update(change)
        row['wide_view'] = dict(tracks=[dict(row['tracks'][0], id=77)], detections=row['detections'])
      alert = notices.update(row, s, ('drive', 'model', True), 0.)
    return s, row, alert

  def test_oncoming_is_still_detected_but_no_viewer_or_hud_approach(self):
    for side in (-1, 1):
      for radar in (None, dict(decision='matched', v_rel=-30.)):
        s, raw, display = self.filtered(side, radar)
        self.assertEqual(display['tracks'][0]['notice_suppressed'], 'oncoming')
        self.assertEqual(display['tracks'][0]['state'], 'adjacent')
        self.assertEqual(raw['tracks'][0]['state'], 'approach')
        self.assertEqual(observation(s, raw, 's'), observation(s, display, 's'))
        self.assertIsNone(measured(display['wide_view'])[0]['cutin_state'])
        self.assertEqual(display['detections'], raw['detections'])
        with tempfile.TemporaryDirectory() as folder:
          path = Path(folder)/'approach.json'
          publish_approach(path, s, display, 's')
          self.assertFalse(path.exists())
          display['tracks'].append(dict(state='entering', id=2))
          publish_approach(path, s, display, 's')
          self.assertTrue(path.exists())

  def test_keep_slow_or_stationary_traffic_ambiguous_motion_and_lane_intrusions(self):
    for kw in (dict(closing=4.), dict(closing=15.), dict(grow=False), dict(inward=.16),
               dict(radar=dict(decision='ambiguous')), dict(radar=dict(decision='matched', v_rel=-12.)),
               dict(change=dict(clipped=True)), dict(change=dict(gap=0.)),
               dict(change=dict(state='entering')), dict(change=dict(state='confirmed'))):
      with self.subTest(kw=kw):
        _, raw, display = self.filtered(**kw)
        self.assertIs(display, raw)

  def test_three_simulated_k5_scans_match_the_same_vehicle_before_notice_filter(self):
    from .radar import RadarFusion, encode_scan
    calibration = dict(calStatus='calibrated', rpyCalib=[0.]*3, wideFromDeviceEuler=[0.]*3, height=[1.3])
    events = NS(get=lambda name, *args: calibration if name == 'liveCalibration' else {'yawRate': 0.})
    for side in (-1, 1):
      notices, fusion = ApproachFilter(), RadarFusion()
      for s, raw in self.sequence(side, wide=True):
        s.shape = (1928, 1208)
        d = raw['tracks'][0]['range_estimate']
        scans = []
        for ms in (125, 75, 25):
          point = NS(trackId=37, measured=True, radarSource='frontRadar', dRel=d-1.52+.03*ms,
                     yRel=-side*3.42, vRel=-30., yvRel=0.)
          scans.append(encode_scan(s.source_ns-ms*1000000, NS(points=[point], errors=NS(to_dict=lambda: {}))))
        data = dict(preview_only=False, n16_ready=True, driving_model=N16, cutin_link=dict(session='s', model=N16),
                    front_radar_v1=dict(state='ok', scans=scans, at=s.source_ns, scan_ns=s.source_ns-25000000))
        row = fusion.apply(s, raw, data, events, 's')
        display = notices.update(row, s, ('s', N16, False), 0.)
      self.assertEqual(row['radar']['matches'][0]['decision'], 'matched')
      self.assertEqual(row['tracks'][0]['state'], 'approach')
      self.assertEqual(display['tracks'][0]['notice_suppressed'], 'oncoming')
      self.assertEqual(observation(s, row, 's'), observation(s, display, 's'))

  def test_never_mix_sources_turns_or_discontinuous_samples(self):
    for mode in ('session', 'turn', 'missing', 'id', 'late', 'yaw'):
      notices = ApproachFilter()
      for i, (s, row) in enumerate(self.sequence(-1)):
        if i == 2 and mode == 'missing':
          continue
        if i == 3 and mode == 'id':
          row['tracks'][0]['id'] += 1
        if i == 3 and mode == 'late':
          s.source_ns += 300_000_000
        stream = ('other' if i == 3 and mode == 'session' else 's',)
        s.ego_change = i == 2 and mode == 'turn'
        yaw = .1 if i == 2 and mode == 'yaw' else 0.
        if mode == 'missing' and i == 1:
          row['tracks'] = []
        self.assertIs(notices.update(row, s, stream, yaw), row)


class RoadFallbackTest(unittest.TestCase):
  def setUp(self):
    from . import viewer
    self.viewer = viewer
    self.clock = 40.
    clock = patch.object(viewer.time, 'monotonic', side_effect=lambda: self.clock)
    clock.start()
    self.addCleanup(clock.stop)
    self.detect = Mock(return_value=[NS(cls=2, score=.84, x1=.3, y1=.3, x2=.5, y2=.5)])
    self.health = Mock()
    self.worker = viewer.RoadFallback(self.detect, self.health)

  def inputs(self, frame, state='n16_timing', session='a'):
    link = dict(connected=True, session=session, updated=self.clock, parked=False, road_stream=True, dual_camera=True, driving_model=N16)
    video = dict(session=session, received=self.clock, source_age=.050,
                 road_video=dict(frame=frame, capture_ns=frame * 50_000_000, jpeg='YQ=='))
    observer = dict(updated=self.clock, state=state, engine_ready=True, current=None, road_turning=False)
    return video, observer, link

  def test_new_detections_without_model_or_wide_packets(self):
    frames = []
    for i in range(1, 42):
      self.clock += .05
      args = self.inputs(i, ('n16_timing', 'n16_gap', 'n16_recovery', 'lane_unavailable', 'no_hud')[i % 5])
      road = self.worker.process(*args)
      if road:
        self.assertEqual(road['frame'], i)
        self.assertTrue(road['cpu'] and road['independent'])
        self.assertEqual(len(road['detections']), 1)
        self.assertFalse({'measurements','entries','tracks','plan','lanes_pixels','control_output'} & road.keys())
        frames.append(i)
    self.assertEqual(frames, list(range(1, 42, 3)))
    self.assertEqual(self.detect.call_count, len(frames))
    self.assertEqual(self.health.call_count, len(frames))

  def test_no_work_without_fresh_session_or_on_health_fault(self):
    for change in (dict(connected=False), dict(session='other'), dict(parked=True), dict(road_stream=False),
                   dict(updated=39.), dict(driving_model='unknown')):
      v, o, l = self.inputs(1)
      self.assertIsNone(self.worker.process(v, o, dict(l, **change)))
    for state in ('observing', 'host_memory', 'host_health', 'preview_observing', 'wrong_model'):
      self.assertIsNone(self.worker.process(*self.inputs(1, state)))
    for ch in (dict(received=39.), dict(source_age=.151), dict(source_age=-1), dict(source_age=float('nan'))):
      self.assertIsNone(self.worker.process(dict(v, **ch), o, l))
    self.health.side_effect = Hold('host_memory')
    with self.assertRaises(Hold):
      self.worker.process(v, o, l)
    self.detect.assert_not_called()

  def test_gpu_result_has_priority_and_cpu_cannot_modify_observation(self):
    v, o, l = self.inputs(11)
    cpu = self.worker.process(v, o, l)
    with patch.object(self.viewer, 'read', return_value=cpu):
      merged = self.viewer.with_cpu(o, l)
      self.assertNotIn('road_display', o)
      self.assertIsNone(merged['current'])
      self.assertTrue(self.viewer.screen_boxes(merged, v)['cpu'])
      same = dict(o, road_display=dict(cpu, cpu=False))
      self.assertIs(self.viewer.with_cpu(same, l), same)
      future = dict(o, road_display=dict(cpu, cpu=False, frame=12, capture_ns=600_000_000))
      self.assertIs(self.viewer.with_cpu(future, l), future)
      self.assertIs(self.viewer.with_cpu(o, dict(l, session='b')), o)
      self.assertIs(self.viewer.with_cpu(o, dict(l, parked=True)), o)
      self.clock += .241
      self.assertIs(self.viewer.with_cpu(o, dict(l, updated=self.clock)), o)
    self.assertIsNone(self.worker.process(*self.inputs(11)))
    self.assertIsNotNone(self.worker.process(*self.inputs(1, session='new')))

  def test_late_cpu_result_and_same_frame_are_discarded(self):
    def slow(_):
      self.clock += .140
      return []
    self.detect.side_effect = slow
    self.assertIsNone(self.worker.process(*self.inputs(5)))
    self.clock += .5
    self.assertIsNone(self.worker.process(*self.inputs(5)))
    v, o, l = self.inputs(6)
    o['road_display'] = dict(v['road_video'], session='a', independent=True, received=self.clock)
    self.assertIsNone(self.worker.process(v, o, l))
    self.detect.assert_called_once()

  def test_cpu_marks_can_wake_a_road_only_poll_without_a_new_model_packet(self):
    from .wire import atomic, dumps
    video, state, link = self.inputs(15)
    with tempfile.TemporaryDirectory() as t, patch.object(self.viewer, 'RUNTIME', Path(t)):
      feed = self.viewer.RoadFeed()
      for name, value in [('link', link), ('road-video', video), ('status', state)]:
        atomic(Path(t) / (name + '.json'), dumps(value))
      first = feed.next_frame('', updates=True)
      self.assertIsNone(first['frame']['road_display'])
      self.assertIsNone(feed.next_frame(first['cursor'], updates=True))
      road = self.worker.process(video, state, link)
      self.clock += .04
      atomic(Path(t) / 'road-cpu.json', dumps(road))
      late = feed.next_frame(first['cursor'], updates=True)
      self.assertTrue(late['frame']['marks_only'])
      self.assertTrue(late['frame']['road_display']['cpu'])
      self.assertEqual(late['frame']['road_display']['frame'], 15)
      self.assertEqual(late['frame']['road_display']['mode'], 'vehicles')
      self.assertNotIn('road_video', late['frame'])
      self.assertIsNone(feed.next_frame(late['cursor'], updates=True))
      self.assertFalse((Path(t) / 'outbound.json').exists())
      self.assertFalse((Path(t) / 'approach.json').exists())
      self.assertEqual(self.viewer.read('status.json'), state)

  def test_cpu_decode_and_native_package_integrity(self):
    import numpy as np
    from .detector import RoadCPU
    rows = np.zeros((1260, 84), dtype=np.float32)
    rows[12, :4] = (32, 20, 240, 112)
    rows[12, 6] = .88
    boxes = RoadCPU.decode(rows, (320, 192, 0, 0))
    self.assertEqual(len(boxes), 1)
    self.assertAlmostEqual(boxes[0].x1, .1)
    rows[:100, 4] = .95
    self.assertEqual(RoadCPU.decode(rows, (320, 192, 0, 0)), [])
    with self.assertRaises(ValueError):
      RoadCPU.decode(rows[:3], (320, 192, 0, 0))
    with tempfile.TemporaryDirectory() as t:
      with self.assertRaises((ValueError, FileNotFoundError)):
        RoadCPU(Path(t))

  def test_late_cpu_boxes_do_not_block_same_exposure_gpu_or_rewind_the_feed(self):
    from .wire import atomic, dumps
    old, observer, link = self.inputs(20)
    cpu = self.worker.process(old, observer, link)
    self.clock += .05
    current, observer, link = self.inputs(21)
    with tempfile.TemporaryDirectory() as t, patch.object(self.viewer, 'RUNTIME', Path(t)):
      for name, obj in [('link', link), ('road-video', current), ('status', observer)]:
        atomic(Path(t) / (name + '.json'), dumps(obj))
      feed = self.viewer.RoadFeed()
      cursor = feed.next_frame('', updates=True)['cursor']
      atomic(Path(t) / 'road-cpu.json', dumps(cpu))
      first = feed.next_frame(cursor, updates=True)
      self.assertEqual(first['frame']['source_frame_id'], 21)
      self.assertEqual(first['frame']['road_display']['frame'], 20)
      self.assertTrue(first['frame']['marks_only'])
      self.assertIsNone(feed.next_frame(first['cursor'], updates=True))
      gpu = dict(cpu, cpu=False, frame=21, capture_ns=21*50_000_000, received=self.clock)
      atomic(Path(t) / 'status.json', dumps(dict(observer, road_display=gpu)))
      exact = feed.next_frame(first['cursor'], updates=True)
      self.assertEqual(exact['frame']['road_display']['frame'], 21)
      self.assertIsNone(feed.next_frame(exact['cursor'], updates=True))


class DisplayTest(unittest.TestCase):
  def setUp(self):
    self.tracker = DisplayTracker()

  def seed(self, x=.4):
    self.tracker.update(sample(1, car(x)), 'a')
    return self.tracker.update(sample(2, car(x)), 'a')[0]['visual_id']

  def test_reacquire_after_three_without_reviving_alert(self):
    uid = self.seed()
    seen = sample(3, car(.41))
    seen['tracks'] = [dict(box=[.41, .4, .535, .55], id=19, state='confirmed')]
    rows = self.tracker.update(seen, 'a')
    self.assertEqual(rows[0]['cutin_state'], 'confirmed')
    self.assertNotIn('visual_id', seen['detections'][0])
    for i in range(4, 7):
      result = sample(i)
      result['display'] = self.tracker.update(result, 'a')
      row, = result['display']
      self.assertGreater(row['box'][0], .41)
      self.assertEqual((row['estimated'], row['visual_id'], row['track_id'], row['age_ms']), (True, uid, 0, (i - 3) * 50))
      self.assertIsNone(row['cutin_state'])
      self.assertEqual(result['detections'], [])
      self.assertEqual(result['tracks'], [])
      packet = observation(NS(camera='wide', source_ns=result['source_ns'], frame=i), result, 'a')
      self.assertEqual(packet['entries'], [])
      self.assertNotIn('display', packet)
    self.assertEqual(self.tracker.update(sample(7, car(.42, 7)), 'a')[0]['visual_id'], uid)

  def test_expiration_and_single_hit(self):
    self.tracker.update(sample(1, car()), 'a')
    self.assertFalse(self.tracker.update(sample(2), 'a'))
    self.tracker.clear()
    uid = self.seed()
    for i in range(3, 6):
      self.assertTrue(self.tracker.update(sample(i), 'a'))
    self.assertFalse(self.tracker.update(sample(6), 'a'))
    self.assertNotEqual(self.tracker.update(sample(7, car()), 'a')[0]['visual_id'], uid)

  def test_turn_gap_restart_edges_and_repeat(self):
    for frame, stream, turning in [(sample(3), 'b', False), (sample(3), 'a', True),
                                   (dict(sample(3), source_ns=1_261_000_000), 'a', False),
                                   (sample(6), 'a', False), (sample(2), 'a', False)]:
      self.tracker.clear()
      self.seed()
      self.assertFalse(self.tracker.update(frame, stream, turning=turning))
    self.tracker.clear()
    self.seed(0.)
    self.assertFalse(self.tracker.update(sample(3), 'a'))

  def test_ambiguous_or_cross_class_cannot_leave_ghost(self):
    uid = self.seed()
    rows = self.tracker.update(sample(3, car(.37), car(.43)), 'a')
    self.assertEqual(len(rows), 2)
    self.assertNotIn(uid, {r['visual_id'] for r in rows})
    self.tracker.clear()
    uid = self.seed()
    row, = self.tracker.update(sample(3, car(kind=3)), 'a')
    self.assertNotEqual(row['visual_id'], uid)

  def test_neighbours_keep_their_ids(self):
    a, b = self.tracker.update(sample(1, car(.23), car(.46)), 'a')
    self.tracker.update(sample(2, car(.46), car(.23)), 'a')
    direct, estimated = self.tracker.update(sample(3, car(.46)), 'a')
    self.assertEqual(direct['visual_id'], b['visual_id'])
    self.assertEqual(estimated['visual_id'], a['visual_id'])


class RoadOverlayTest(unittest.TestCase):
  def setUp(self):
    stack = ExitStack()
    self.addCleanup(stack.close)
    self.path = Path(stack.enter_context(tempfile.TemporaryDirectory())) / 'status.json'
    stack.enter_context(patch('tools.n16_cutin.observe.STATUS', self.path))
    self.now = 10.
    stack.enter_context(patch('time.monotonic', side_effect=lambda: self.now))
    self.status = Status('wide', Path('engine'))

  def feed(self, frame, *detections, session='s', mode='vehicles', preview=False, turning=False, paired=False):
    self.now = 10. + frame * .05
    road = {'frame': frame, 'capture_ns': frame * 50_000_000, 'detections': list(detections), 'mode': mode, 'lanes_pixels': []}
    screen = dict(road, session=session, received=self.now, independent=True)
    current = None
    if paired:
      current = dict(sample(frame, car(.17)), cruise=False, elapsed_ms=4., road_view=road,
                     source_ns=road['capture_ns'] + 1, plan={'would_decelerate': False})
    stream = (session, preview, mode == 'dual', True)
    state = 'preview_observing' if preview else 'observing' if paired else 'lane_unavailable'
    self.status.update(state, current, screen=screen, stream=stream, turning=turning)
    self.assertNotIn('display', road)
    self.assertNotIn('display', screen)
    return json.loads(self.path.read_bytes())

  def render(self, state, frame, delta_ns=0):
    from .viewer import screen_boxes
    self.now = 10. + frame * .05
    image = {'frame': frame, 'capture_ns': frame * 50_000_000 + delta_ns}
    return screen_boxes(state, {'received': self.now, 'session': 's', 'road_video': image})

  def test_five_hz_covers_pending_fourth_image_but_not_an_actual_miss(self):
    first = self.feed(1, car())
    self.assertFalse(self.render(first, 2)['projection']['detections'])
    self.assertEqual(self.render(first, 2)['projection']['recent'], [0])
    self.assertNotIn('recent', self.render(first, 3)['projection'])
    state = self.feed(5, car(.42))
    measured, = self.render(state, 5)['detections']
    self.assertEqual(measured['confidence'], .9)
    previous = measured['box'][0]
    for gap in (1, 2, 3, 4):
      view = self.render(state, 5 + gap)
      self.assertEqual(view['frame'], 5)
      self.assertEqual(view['projection']['frame'], 5 + gap)
      row, = view['projection']['detections']
      self.assertEqual(set(row), {'box', 'estimated', 'age_ms', 'age_frames', 'label', 'between', 'index'})
      self.assertEqual(row['index'], 0)
      self.assertTrue(row['between'])
      self.assertEqual(row['label'], '승용차')
      self.assertEqual((row['estimated'], row['age_frames'], row['age_ms']), (True, gap, gap * 50))
      self.assertGreater(row['box'][0], previous)
      previous = row['box'][0]
      self.assertEqual(self.render(state, 5 + gap), view)
    self.assertFalse(self.render(state, 9, 10_000_001)['projection']['detections'])
    self.assertIsNone(self.render(state, 10))
    self.assertFalse(self.feed(9)['road_display']['display'])
    self.assertEqual(self.status.counts['road_display_boxes'], 2)
    self.assertEqual(self.status.counts['road_display_frames'], 3)

  def test_recent_box_is_one_exposure_only_and_excludes_turns_edges_and_conflicts(self):
    for cars in [(dict(car(), confidence=.5),), (car(0.),), (car(.25), car(.30))]:
      state = self.feed(1, *cars)
      self.assertEqual(self.render(state, 2)['projection']['recent'], [])
      self.status = Status('wide', Path('engine'))
    state = self.feed(1, car())
    self.assertNotIn('recent', self.render(state, 2, 40_000_000)['projection'])
    self.assertNotIn('projection', self.render(dict(state, road_turning=True), 2))
    self.assertNotIn('projection', self.render(dict(state, road_turning=None), 2))
    self.feed(2, car())
    missed = self.feed(3)
    self.assertEqual(self.render(missed, 4)['projection']['recent'], [])
    row, = self.render(missed, 4)['projection']['detections']
    self.assertFalse(row['between'])
    self.assertNotIn('confidence', row)
    self.assertFalse(self.render(missed, 5, 10_000_001)['projection']['detections'])
    self.assertFalse(self.render(missed, 6)['projection']['detections'])

  def test_stream_uses_independent_cursors_and_does_not_strip_the_http_jpeg(self):
    from . import viewer
    from .wire import atomic, dumps
    state = self.feed(21, car())
    video = dict(session='s', received=self.now, road_video=dict(frame=21, capture_ns=21*50_000_000, jpeg='YWJj'))
    link = dict(connected=True, session='s', updated=self.now, road_stream=True, dual_camera=True)
    with patch.object(viewer, 'RUNTIME', self.path.parent):
      for name, value in [('link', link), ('road-video', video), ('status', dict(state, road_display=None))]:
        atomic(self.path.with_name(name+'.json'), dumps(value))
      stream = viewer.RoadStream(viewer.RoadFeed())
      def take():
        return stream.snapshot(None, 'video', binary=True, display=True)
      other = Context()
      a = take()
      self.assertTrue(a['fresh'])
      self.assertNotIn('jpeg', a['frame']['road_video'])
      self.assertEqual(stream.video_jpeg, b'abc')
      self.assertTrue(a['frame']['road_context'])
      self.assertFalse(take()['fresh'])
      self.assertEqual(other.run(take)['cursor'], a['cursor'])
      self.assertEqual(stream.feed.next_frame('')['frame']['road_video']['jpeg'], 'YWJj')
      atomic(self.path, dumps(state))
      self.assertTrue(take()['frame']['marks_only'])
      self.assertEqual(stream.video_jpeg, b'')
      self.assertEqual(other.run(lambda: stream.video_jpeg), b'abc')
      self.assertTrue(other.run(take)['frame']['marks_only'])
      self.assertFalse(take()['fresh'])
      self.assertFalse(other.run(take)['fresh'])
      self.assertFalse((self.path.parent/'outbound.json').exists())

  def test_paired_missing_car_reacquires_without_a_second_hit_or_control(self):
    from . import viewer
    def paired(i, *cars):
      return self.feed(i, *cars, paired=True, mode='dual')
    first = paired(1, car())
    self.assertFalse(first['road_display']['anchors'])
    actual = paired(2, car(.41))
    uid = actual['road_display']['display'][0]['visual_id']
    for frame in (3, 4, 5):
      state = paired(frame)
      current = state['current']
      self.assertEqual(current['road_view']['detections'], [])
      self.assertEqual(current['detections'], [car(.17)])
      self.assertEqual(state['counts']['road_display_boxes'], 2)
      self.assertEqual(state['last_events'], [])
      packet = observation(NS(camera='wide', source_ns=current['source_ns'], frame=frame), current, 's')
      self.assertEqual(packet['entries'], [])
      self.assertNotIn('road_view', packet)
      row, = self.render(state, frame)['detections']
      self.assertTrue(row['estimated'])
      self.assertAlmostEqual(row['box'][0], (.41 + (frame - 2) * .0035) * 384, places=2)
      video = {'received': self.now, 'session': 's',
               'frame': {'frame': frame, 'width': 640, 'height': 400, 'capture_ns': current['source_ns'], 'jpeg': 'YQ=='}}
      original = NS(video=None, frame=None, publish_video=Mock(), publish=Mock())
      adapted = viewer.AdaptedPreview(original)
      with patch.object(viewer, 'read', side_effect=[video, state]):
        asyncio.run(adapted.refresh())
      self.assertEqual(adapted.road[2]['detections'], [row])
      self.assertNotIn('display', adapted.road[2])
    self.assertFalse(self.render(state, 6)['projection']['detections'])
    found = paired(6, car(.43))['road_display']['display']
    self.assertEqual(len(found), 1)
    self.assertEqual(found[0]['visual_id'], uid)
    self.assertNotIn('estimated', found[0])

  def test_no_prediction_across_reset_turn_stale_gap_and_clipping(self):
    for changes in [{'session': 'new'}, {'preview': True}, {'mode': 'dual'}, {'turning': True}]:
      self.feed(1, car())
      self.feed(2, car())
      self.assertFalse(self.feed(3, **changes)['road_display']['display'])
      self.status = Status('wide', Path('engine'))
    self.feed(1, car())
    self.assertFalse(self.feed(6, car())['road_display']['anchors'])
    state = self.feed(7, car())
    self.status.update('n16_gap', stream=self.status.road_stream)
    self.assertFalse(self.feed(8)['road_display']['display'])
    self.feed(9, car(0.))
    edge = self.feed(13, car(0.))
    self.assertFalse(self.render(edge, 14)['projection']['detections'])
    self.assertIsNone(self.render(state, 14))

  def test_preview_keeps_real_anchor_between_inferences_and_drops_it_on_turn(self):
    self.feed(1, car(), preview=True)
    self.feed(5, car(), preview=True)
    self.status.update('preview_observing', stream=self.status.road_stream)
    self.assertTrue(self.render(json.loads(self.path.read_bytes()), 6)['projection']['detections'])
    self.status.update('observing', stream=self.status.road_stream, turning=True)
    self.assertNotIn('road_display', self.status.info)
    self.assertFalse(self.feed(7, preview=True)['road_display']['display'])

  def test_lane_free_road_uses_same_turn_veto(self):
    car_state = {'leftBlinker': False, 'rightBlinker': False, 'yawRate': .0, 'steeringAngleDeg': 0.}
    events = NS(timing_only={'meta': {'laneChangeState': 'off'}}, get=lambda name: car_state)
    self.assertFalse(road_turning(events))
    for key, value in [('leftBlinker', True), ('rightBlinker', True), ('yawRate', -.14), ('steeringAngleDeg', 20.)]:
      with patch.dict(car_state, {key: value}):
        self.assertTrue(road_turning(events))
    events.timing_only['meta']['laneChangeState'] = 'laneChangeStarting'
    self.assertTrue(road_turning(events))
    self.assertTrue(road_turning({}))

  def test_turn_while_waiting_for_next_detection_invalidates_the_published_road_view(self):
    self.feed(1, car())
    self.feed(5, car())
    self.status.update('lane_unavailable', stream=self.status.road_stream, turning=True)
    self.assertNotIn('road_display', json.loads(self.path.read_bytes()))
    self.assertFalse(self.feed(9, car())['road_display']['anchors'])


class WideTest(unittest.TestCase):
  def test_sky_and_dashboard_excluded_before_inference_and_boxes_map_back_to_sensor(self):
    import numpy as np
    from .detector import Detector
    from .tracking import Lane

    for width, height, engine_h in ((640, 400, 192), (640, 400, 256), (640, 400, 448), (384, 240, 256)):
      with self.subTest(width=width, engine=engine_h):
        top, end = (48, 240) if height == 400 else (29, 144)
        rows = end - top
        pad = (engine_h - rows) // 2
        image = np.zeros((height, width, 3), np.uint8)
        image[:top, :, 1] = 255
        image[top:end, :, 2] = 255
        image[end:, :, 0] = 255

        def predict(x):
          self.assertEqual(x.shape, (1, 3, engine_h, width))
          self.assertTrue(np.all(x[0, 0, pad:pad + rows] == 1))
          self.assertTrue(np.all(x[0, 2, pad:pad + rows] == 0))
          np.testing.assert_allclose(x[0, :, :pad], 114 / 255.)
          np.testing.assert_allclose(x[0, :, pad + rows:], 114 / 255.)
          result = np.zeros((1, 100, 6), np.float32)
          result[0, 0] = [width / 4, pad + rows / 4, width * .75, pad + rows * .75, .9, 2]
          result[0, 1] = [0, pad + rows / 2, width / 4, pad + rows + 1, .8, 7]
          result[0, 2] = [0, 0, width, pad - 1, .8, 2]
          return result

        primary = Detector(predict, (384, 256))
        if width == 640:
          primary.wide = Detector(predict, (width, engine_h))
        car, edge = primary.detect_wide(image)
        np.testing.assert_allclose([car.x1, car.y1, car.x2, car.y2],
                                   [.25, (top + .25 * rows)/height, .75, (top + .75 * rows)/height])
        self.assertFalse(car.bottom_clipped)
        self.assertEqual(edge.y2, .6)
        self.assertTrue(edge.bottom_clipped)
        lane = Lane(*[tuple((y, x, d) for y, d in ((.8, 4.), (.3, 30.))) for x in (.3, .7, .5)])
        self.assertIsNotNone(lane.measure(car))
        self.assertIsNone(lane.measure(edge))
        self.assertTrue(np.all(image[end:, :, 0] == 255))
        self.assertTrue(np.all(image[:top, :, 1] == 255))

  def test_regular_camera_keeps_the_bottom_rows_even_with_a_wide_engine(self):
    import numpy as np
    from .detector import Detector

    def predict(x):
      self.assertEqual(x.shape, (1, 3, 256, 384))
      self.assertTrue(np.all(x[0, 2, 152:248] == 1.))
      return np.zeros((1, 100, 6), np.float32)

    primary = Detector(predict, (384, 256))
    primary.wide = Mock(side_effect=AssertionError('unexpected wide inference'))
    image = np.zeros((240, 384, 3), np.uint8)
    image[144:, :, 0] = 255
    self.assertEqual(primary(image), [])
    primary.wide.assert_not_called()

  def test_relay_requires_authenticated_current_session(self):
    from .comma import Relay
    from .wire import dumps, mac
    key = b'x' * 32
    relay = Relay(key)
    for i, session in enumerate(['previous', relay.session, relay.session]):
      request = dict(session=session, request_id=str(i) * 32, snapshot=False)
      if i != 2:
        request['wide_640'] = True
      data = dumps(request)
      if i == 1:
        with self.assertRaises(ValueError):
          relay.exchange(data, mac(b'y' * 32, data))
        self.assertFalse(relay.wide_640)
      relay.exchange(data, mac(key, data))
      self.assertEqual(relay.wide_640, i == 1)
      self.assertFalse(relay.dual)

  def test_viewer_projects_estimated_box_and_lanes_into_current_image(self):
    from . import viewer
    original = NS(video=None, frame=None, publish_video=Mock(), publish=Mock())
    tracker = DisplayTracker()
    tracker.update(sample(1, car()), 'a')
    tracker.update(sample(2, car()), 'a')
    current = dict(sample(3), native_path=[[.25, .5]], native_lanes=[[[.75, .5]]], elapsed_ms=6.)
    current['display'] = tracker.update(current, 'a')
    video = dict(received=time.monotonic(), session='a', frame=dict(frame=3, width=640, height=400,
                 capture_ns=current['source_ns'], jpeg=base64.b64encode(b'jpeg').decode()))
    state = dict(updated=time.monotonic(), state='observing', current=current)
    with patch.object(viewer, 'read', side_effect=[video, state]):
      asyncio.run(viewer.AdaptedPreview(original).refresh())
    frame = original.publish.call_args.args[0]
    row, = frame['detections']
    self.assertEqual((row['estimated'], row['track_id'], row['cutin_state']), (True, 1, None))
    self.assertEqual([round(x) for x in row['box']], [256, 160, 336, 220])
    self.assertEqual(frame['native_comparison']['path_pixels'], [[160, 200]])
    self.assertEqual(frame['native_comparison']['lanes_pixels'], [[[480, 200]]])
    self.assertEqual(frame['cutin_observation']['tracks'], [])

  def test_bad_local_plan_falls_back_but_does_not_ignore_holds(self):
    from . import observe, detector
    import numpy as np
    base = Path('cutin-384x256.plan')
    engine = Mock(size=(384, 256), return_value=np.zeros((1, 100, 6), np.float32))
    with patch.object(observe.RecoveryPacer, 'slot'), patch.object(observe, 'resources'), \
         patch.object(detector, 'wide_plan', return_value=Path('cutin-640x448.plan')), \
         patch.object(detector, 'Trt', side_effect=[engine, ValueError('incompatible'), engine, Hold('host_health')]):
      self.assertIsNone(observe.warm(base).wide)
      with self.assertRaises(Hold):
        observe.warm(base)
      engine.close.assert_called_once()

  def test_capability_expires(self):
    with tempfile.TemporaryDirectory() as root:
      receiver = Receiver(b'x' * 32, root=root)
      status = Path(root) / 'status.json'
      self.assertFalse(receiver.high_resolution(5))
      for now, ready in [(6, False), (7, True)]:
        status.write_text(json.dumps(dict(updated=now, engine_ready=ready, wide_640=True)))
        self.assertEqual(receiver.high_resolution(now), ready)
      self.assertFalse(receiver.high_resolution(9.1))
      status.write_text('[]')
      self.assertFalse(receiver.high_resolution(10))

  def test_only_wide_can_change_and_jpeg_must_match(self):
    from .pipeline import decode_jpeg
    from PIL import Image
    from io import BytesIO
    for size in [SD_SIZE, WIDE_SIZE]:
      frame = dict(zip(('width', 'height'), size, strict=True))
      self.assertEqual(camera_size(frame, 'wide'), size)
      self.assertEqual(camera_size(frame, 'road'), size if size == SD_SIZE else None)
      buf = BytesIO()
      Image.new('RGB', size).save(buf, 'JPEG')
      self.assertEqual(decode_jpeg(buf.getvalue(), size).shape[:2], size[::-1])
      with self.assertRaises(Hold):
        decode_jpeg(buf.getvalue(), WIDE_SIZE if size == SD_SIZE else SD_SIZE)

  def test_slow_model_never_resizes_wide_yolo(self):
    from .pipeline import Pipeline
    from PIL import Image
    from io import BytesIO
    buf = BytesIO()
    Image.new('RGB', WIDE_SIZE).save(buf, 'JPEG')
    for ms in (44.9, 45., 49., 38.):
      shot = NS(jpeg=buf.getvalue(), preview_size=WIDE_SIZE, model_ms=ms, age=lambda t: .01,
                camera='wide', shape=(1928,1208), lane=None)
      detect = Mock(return_value=[])
      with patch.object(Pipeline, 'evaluate', return_value={'plan_age_ms':0., '_evaluated':1.}):
        Pipeline().infer(shot, detect, clock=lambda:1.)
      self.assertEqual(detect.call_args.args[0].shape[:2], WIDE_SIZE[::-1])

  def test_optional_small_road_plan_must_match_the_export_and_device_digest(self):
    import hashlib
    import numpy as np
    from .detector import ROAD_EXPORT_SHA256, prepare, road_plan
    with tempfile.TemporaryDirectory() as d:
      base = Path(d)/'cutin-384x256.plan'
      plan = Path(d)/'cutin-320x192.plan'
      self.assertIsNone(road_plan(base))
      plan.write_bytes(b'fixture')
      meta = dict(source_sha256=ROAD_EXPORT_SHA256, model='yolo26s', precision='fp16', engine=plan.name,
                  size='320x192', sha256=hashlib.sha256(plan.read_bytes()).hexdigest())
      plan.with_suffix('.json').write_text(json.dumps(meta))
      self.assertEqual(road_plan(base),plan)
      plan.write_bytes(b'wrong device file')
      self.assertIsNone(road_plan(base))
      x, transform = prepare(np.zeros((240,384,3),dtype=np.uint8),(320,192))
      self.assertEqual(x.shape,(1,3,192,320))
      self.assertEqual(transform,(307,192,6,0))

  def test_engine_builder_rejects_any_live_vehicle_or_camera_input(self):
    import struct
    from . import build_engine as build
    with tempfile.TemporaryDirectory() as d:
      root = Path(d)
      boot, hud, link = root/'boot', root/'hud', root/'link.json'
      with patch.object(build,'BOOT',boot), patch.object(build,'HUD',hud), patch.object(build,'RUNTIME',root), \
           patch.object(build.time,'monotonic',return_value=5.):
        boot.write_text(json.dumps(dict(received=4.,onroad=False)))
        def packet(events, cameras):
          hud.write_bytes(struct.pack('<d',4.95)+json.dumps(dict(events=events,cameras=cameras)).encode())
        packet({'deviceState':'ok'}, {})
        self.assertIsNone(build.idle(None))
        for parked, updated in [(False,4.9), (True,4.)]:
          link.write_text(json.dumps(dict(connected=True,parked=parked,updated=updated)))
          self.assertIsNone(build.idle(None))
        link.write_text(json.dumps(dict(connected=True,parked=True,updated=4.9)))
        self.assertEqual(build.idle(None),4.)
        packet({'carState':'ok'}, {})
        self.assertIsNone(build.idle(None))
        packet({}, {'road':{}})
        self.assertIsNone(build.idle(None))
        packet({}, {})
        (root/'input.packet').touch()
        self.assertIsNone(build.idle(None))
        boot.write_text(json.dumps(dict(received=4.,onroad=True)))
        self.assertIsNone(build.idle(4.))

  def test_plan_digest_and_letterbox(self):
    from .detector import WIDE_192_SHA256, WIDE_CROP_SHA256, WIDE_EXPORT_SHA256, decode, prepare, wide_plan
    import hashlib
    import numpy as np
    with tempfile.TemporaryDirectory() as root:
      base = Path(root) / 'cutin-384x256.plan'
      self.assertIsNone(wide_plan(base))
      plan = base.with_name('cutin-640x448.plan')
      plan.write_bytes(b'plan')
      meta = dict(size='640x448', source_sha256=WIDE_EXPORT_SHA256, model='yolo26s',
                  engine=plan.name, precision='fp16', sha256=hashlib.sha256(b'plan').hexdigest())
      plan.with_suffix('.json').write_text(json.dumps(meta))
      self.assertEqual(wide_plan(base), plan)
      crop = base.with_name('cutin-640x256.plan')
      crop.write_bytes(b'crop')
      info = dict(meta, size='640x256', engine=crop.name, sha256=hashlib.sha256(b'crop').hexdigest())
      crop.with_suffix('.json').write_text(json.dumps(info))
      self.assertEqual(wide_plan(base), plan)
      crop.with_suffix('.json').write_text(json.dumps(dict(info, source_sha256=WIDE_CROP_SHA256)))
      self.assertEqual(wide_plan(base), crop)
      band = base.with_name('cutin-640x192.plan')
      band.write_bytes(b'band')
      band_meta = dict(info, size='640x192', engine=band.name, sha256=hashlib.sha256(b'band').hexdigest())
      band.with_suffix('.json').write_text(json.dumps(band_meta))
      self.assertEqual(wide_plan(base), crop)
      band.with_suffix('.json').write_text(json.dumps(dict(band_meta, source_sha256=WIDE_192_SHA256)))
      self.assertEqual(wide_plan(base), band)
      band.write_bytes(b'changed')
      self.assertEqual(wide_plan(base), crop)
      crop.write_bytes(b'changed')
      self.assertEqual(wide_plan(base), plan)
      plan.write_bytes(b'changed')
      self.assertIsNone(wide_plan(base))
    _, transform = prepare(np.zeros((400, 640, 3), np.uint8), (640, 448))
    self.assertEqual(transform, (640, 400, 0, 24))
    output = np.zeros((1, 100, 6), np.float32)
    output[0, 0] = [160, 124, 480, 324, .9, 2]
    box, = decode(output, transform)
    self.assertEqual((box.x1, box.y1, box.x2, box.y2), (.25, .25, .75, .75))


class DetailTest(unittest.TestCase):
  """The optional CPU crop can change displayed boxes only."""

  @staticmethod
  def focus(i, **changes):
    t = 5_000_000_000 + i*50_000_000
    x = {'session': 'a', 'model': N16, 'track': 16, 'frame': i, 'camera': 'road', 'received': t*1e-9, 'source_age': .05,
             'road': [t, .5, 484/1208, 20., 12.5], 'wide': [t, .5, .5, 90., 56.], 'scan': t-10_000_000, 'distance': 26., 'speed': -.5}
    x.update(changes)
    return x

  def setUp(self):
    from .display_tracks import LeadDetail
    from .tracking import Box
    self.det = Box(.25, .04, .75, .5, .7, 2)
    self.state = LeadDetail()

  def match(self, i, **changes):
    return self.state.match(self.focus(i, **changes), [self.det])

  def test_same_pixels_are_one_box_but_adjacent_vehicles_are_ambiguous(self):
    from .display_tracks import detail_candidate
    from .tracking import Box
    f = self.focus(10)
    same = Box(.25, .04, .75, .5, .55, 7)
    other = Box(.32, .04, .82, .5, .8, 2)
    box = detail_candidate(f, [self.det, same])
    self.assertEqual(box, Box(868/1928, (364+.04*240)/1208, 1060/1928, 484/1208, .7, 2))
    self.assertIsNone(detail_candidate(f, [self.det, other]))
    self.assertIsNone(detail_candidate(f, [Box(.004, .04, .75, .5, .7, 2)]))
    self.assertIsNone(detail_candidate(f, [Box(.25, .04, .75, .5, .2, 2)]))
    self.assertIsNone(detail_candidate(dict(f, road=[1, .2, .4, 20., 12.5]), [self.det]))

  def test_two_independent_crops_and_matching_radar_are_required(self):
    self.assertIsNone(self.match(4))
    self.assertIsNone(self.match(4))
    self.assertIsNotNone(self.match(8))
    self.assertIsNone(self.match(16))
    self.assertIsNone(self.match(20, session='b'))
    self.assertIsNone(self.match(24, session='b', track=17))
    self.assertIsNone(self.match(28, session='b', track=17, scan=self.focus(24)['scan']))
    self.assertIsNone(self.match(32, session='b', track=17, distance=34.))
    self.assertIsNone(self.state.match(self.focus(36), []))
    self.assertIsNone(self.match(40))
    self.assertEqual(self.state.confirmations, 1)

  def test_each_projection_uses_current_measurements_with_fixed_deadlines(self):
    from .display_tracks import project_detail
    self.match(4)
    result = self.match(8)

    def at(i, boxes=(), lag=.02, **changes):
      f = self.focus(i, **changes)
      return project_detail(result, f, 'road', 'a', i, f['received'], f['received']+lag, boxes, (384, 240))

    current = at(8)
    self.assertTrue(current['detail'])
    self.assertFalse(current['estimated'])
    self.assertTrue(at(9)['estimated'])
    self.assertAlmostEqual(at(10)['age_ms'], 100.)
    self.assertIsNone(at(10, lag=.055))
    self.assertIsNone(at(11, lag=.012))
    self.assertIsNone(at(12))
    self.assertIsNone(at(7))
    self.assertIsNone(at(9, [current]))
    self.assertIsNone(at(9, [{'box': [189, 91, 196, 96]}]))
    for mismatch in ({'session': 'b'}, {'track': 4}, {'model': 'other'}, {'distance': 30.},
                     {'speed': 4.}, {'scan': result['scan']}):
      self.assertIsNone(at(9, **mismatch))
    self.assertNotIn('track_id', current)

  def test_select_only_calibrated_evidence_available_before_exposure(self):
    from .display_tracks import DisplayLeads, detail_focus
    from .radar import encode_scan

    class SM(dict):
      logMonoTime = {}
      alive = dict.fromkeys(('radarState', 'liveTracks', 'liveCalibration', 'carState'), True)
      valid = alive.copy()

    lead = NS(status=True, radar=True, radarTrackId=3, dRel=30., yRel=.1, vRel=-1.)
    errors = NS(to_dict=lambda: {'canError': False})
    calibration = NS(calStatus='calibrated', rpyCalib=[0.]*3, wideFromDeviceEuler=[0.]*3, height=[1.25])
    sm = SM(radarState=NS(leadOne=lead, radarErrors=errors), liveCalibration=calibration,
            carState=NS(canValid=True, yawRate=0., leftBlinker=False, rightBlinker=False))
    p = NS(trackId=3, dRel=30., yRel=.1, vRel=-1., yvRel=0., measured=True, radarSource='frontRadar')
    t = 2_000_000_000
    history = DisplayLeads()
    sm.logMonoTime.update(radarState=t-40_000_000, liveCalibration=t-300_000_000)
    history.update(sm)
    sm['radarState'] = NS(leadOne=NS(status=False))
    sm['liveCalibration'] = NS(calStatus='calibrated', height=[])
    sm.logMonoTime.update(radarState=t+10_000_000, liveCalibration=t+20_000_000)
    history.update(sm)
    radar = {'state': 'ok', 'scans': [encode_scan(t-5_000_000, NS(points=[p], errors=errors))]}
    image = {'frame': 40, 'capture_ns': t, 'source_width': 1928, 'source_height': 1208}
    pair = {'wide': image, 'road': image}
    crop = {'camera': 'road', 'frame': 40, 'capture_ns': t, 'jpeg': 'YQ=='}
    camera = NS(latest_detail=lambda i: crop)

    def check():
      return detail_focus(sm, radar, pair, camera, history)

    q = check()
    self.assertEqual(q['track'], 3)
    self.assertIs(q['sample'], crop)
    crop['capture_ns'] -= 1
    self.assertNotIn('sample', check())
    sm['carState'].leftBlinker = True
    self.assertIsNone(check())
    sm['carState'].leftBlinker = False
    sm.valid['radarState'] = False
    history.update(sm)
    self.assertIsNone(history.at(t))
    self.assertIsNone(history.calibration_at(t+1_100_000_000))
    self.assertIsNone(check())
    history.clear()
    self.assertIsNone(history.calibration_at(t))

  def test_cpu_consumer_never_queues_stale_jobs_or_repeats_a_capture(self):
    from . import viewer
    f = self.focus(4, jpeg='YQ==')
    clock = [f['received']+.005]
    link = {'session': 'a', 'driving_model': N16, 'dual_camera': True, 'connected': True, 'road_stream': True, 'parked': False}
    worker = viewer.RoadFallback(Mock(return_value=[self.det]), Mock())
    with tempfile.TemporaryDirectory() as name, patch.object(viewer, 'RUNTIME', Path(name)), \
         patch.object(viewer.time, 'monotonic', lambda: clock[0]):
      root = Path(name)
      for frame in [4, 4, 8, 9, 12]:
        s = self.focus(frame, jpeg='YQ==')
        clock[0] = s['received'] + (.09 if frame == 12 else .005)
        (root/'link.json').write_text(json.dumps(dict(link, updated=clock[0])))
        (root/'detail-crop.json').write_text(json.dumps(s))
        viewer.run_detail(worker, self.state, link)
      self.assertEqual(worker.detect.call_count, 2)
      self.assertEqual(worker.frames, 0)
      self.assertEqual(self.state.confirmations, 1)
      self.assertEqual(json.loads((root/'detail-lead.json').read_bytes())['frame'], 8)
      self.assertFalse((root/'outbound.json').exists())
      self.assertFalse((root/'input.packet').exists())

  def paired_input(self, i):
    focus = self.focus(i, camera='wide')
    road = {'frame': i, 'capture_ns': focus['road'][0], 'mode': 'dual'}
    obj = {'source': 'road', 'box': [.492, .471, .513, .504], 'kind': 2, 'confidence': .7}
    current = {'driving_model': N16, 'dual_active': True, 'frame': i, 'road_frame': i, 'source_ns': focus['wide'][0],
               'camera': 'wide', 'detections': [obj], 'road_view': road}
    ref = self.focus(8, camera='wide', box=[.490, .466, .511, .499], kind=2, confidence=.6)
    return ref, focus, current

  def paired_run(self, edit=None, frames=range(8, 13), late=.012, shown=()):
    from .display_tracks import PairedLead
    paired = PairedLead()
    item = None
    for i in frames:
      ref, focus, current = self.paired_input(i)
      if edit:
        edit(i, ref, focus, current)
      now = focus['received']
      before = json.dumps((ref, focus, current))
      item = paired.observe(ref, focus, current, 'a', now, now+late, shown, (1., 1.))
      self.assertEqual(before, json.dumps((ref, focus, current)))
    return item

  def test_current_road_box_and_same_exposure_alignment(self):
    def move(i, ref, focus, current):
      if i == 12:
        current['detections'][0]['box'] = [.495, .473, .515, .505]
    item = self.paired_run(move)
    for a, b in zip(item['box'], [.493, .468, .513, .500], strict=True):
      self.assertAlmostEqual(a, b)
    self.assertTrue(item['paired_lead'] and item['estimated'] and item['detail'])
    self.assertEqual((item['age_ms'], item['age_frames']), (0., 0))
    self.assertNotIn('cutin_state', item)
    self.assertIsNone(self.paired_run(move, shown=[item]))

  def test_missing_measurement_or_mixed_session_never_carries_a_box(self):
    self.assertIsNone(self.paired_run(frames=[8, 10, 11, 12]))
    self.assertIsNone(self.paired_run(frames=range(8, 14)))
    self.assertIsNone(self.paired_run(frames=range(8, 11)))
    self.assertIsNone(self.paired_run(late=.051))
    for key, value in [('session', 'new'), ('model', 'new'), ('track', 82), ('source_age', .155)]:
      def edit(i, ref, focus, current, key=key, value=value):
        if i == 10:
          focus[key] = value
      self.assertIsNone(self.paired_run(edit), key)
    for key, value in [('scan', 1), ('received', 2.), ('camera', 'road'), ('kind', 7), ('box', [.55, .46, .58, .50])]:
      def mismatch(i, ref, focus, current, key=key, value=value):
        ref[key] = value
      self.assertIsNone(self.paired_run(mismatch), key)

  def test_only_synchronized_full_dual_results_can_supply_a_box(self):
    for key, value in [('camera', 'road'), ('source_ns', 11), ('road_frame', 11), ('dual_active', False),
                       ('driving_model', 'different'), ('preview_only', True), ('road_limited', True), ('road_view', None)]:
      def edit(i, ref, focus, current, key=key, value=value):
        if i == 12:
          current[key] = value
      self.assertIsNone(self.paired_run(edit), key)
    for key, value in [('frame', 11), ('mode', 'display'), ('capture_ns', 11)]:
      def roadmap(i, ref, focus, current, key=key, value=value):
        if i == 12:
          current['road_view'][key] = value
      self.assertIsNone(self.paired_run(roadmap), key)

  def test_ignore_ambiguous_candidates_predictions_and_low_confidence(self):
    for key, value in [('kind', 7), ('source', 'both'), ('estimated', True), ('confidence', .24),
                       ('box', [.52, .47, .545, .51]), ('source', 'wide')]:
      for index in (8, 12):
        def edit(i, ref, focus, current, key=key, value=value, index=index):
          if i == index:
            current['detections'][0][key] = value
        self.assertIsNone(self.paired_run(edit), key)

    def ambiguous(i, ref, focus, current):
      if i == 12:
        current['detections'].append(dict(current['detections'][0], box=[.488, .470, .51, .500]))
    self.assertIsNone(self.paired_run(ambiguous))

  def test_paired_display_does_not_write_any_observer_or_driving_file(self):
    from . import viewer
    from .display_tracks import PairedLead
    paired = PairedLead()
    with tempfile.TemporaryDirectory() as root, patch.object(viewer, 'RUNTIME', Path(root)):
      for i in range(8, 13):
        ref, focus, current = self.paired_input(i)
        frame = {'frame': i, 'capture_ns': current['source_ns']}
        video = {'session': 'a', 'received': focus['received']}
        (Path(root)/'detail-focus.json').write_text(json.dumps(focus))
        if i > 8:
          (Path(root)/'detail-lead.json').write_text(json.dumps(ref))
        snapshots = {f.name: f.read_bytes() for f in Path(root).iterdir()}
        output = []
        with patch.object(viewer.time, 'monotonic', return_value=focus['received']+.012):
          viewer.add_detail(output, video, 'wide', frame, (640, 400), paired, current)
        self.assertEqual(snapshots, {f.name: f.read_bytes() for f in Path(root).iterdir()})
        self.assertEqual(len(output), int(i > 8))
        if output:
          self.assertIsNone(output[0]['track_id'])
          self.assertIsNone(output[0]['cutin_state'])
          self.assertEqual(bool(output[0].get('paired_lead')), i > 10)
