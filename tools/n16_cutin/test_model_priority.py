"""Replay timing faults without driving publishers, actuators or a GPU."""
from concurrent.futures import Future
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest  # noqa: TID251
from unittest.mock import Mock, patch  # noqa: TID251

from . import observe, viewer
from .dual import DualCamera
from .snapshot import Hold
from .viewer_bridge import Bridge


def events(frame, ms=39, drop=0., age=0, pose=True, eof=None):
  values = {
    'livePose': dict(inputsOK=pose, posenetOK=True, sensorsOK=True),
    'cameraOdometry': {},
    'selfdriveState': dict(alertStatus='normal'),
    'modelV2': dict(frameId=frame, timestampEof=frame * 50_000_000 if eof is None else eof,
                    modelExecutionTime=ms / 1000, frameDropPerc=drop, frameAge=age),
  }
  return values


class HealthEvidenceTest(unittest.TestCase):
  def setUp(self):
    self.status = observe.Status('wide', Path('example.plan'))
    self.link = dict(session='x' * 32, model=observe.SPRINGBOCK, driving_model=observe.SPRINGBOCK, connected=True)
    self.live = events(12, ms=44.25)
    self.live['selfdriveState'].update(alertType='locationdTemporaryError/softDisable', enabled=True, active=True)
    self.raw = dict(valid={'cameraOdometry': False}, alive={'cameraOdometry': True},
                    mono=dict(cameraOdometry=610000000, livePose=611000000, selfdriveState=620000000))
    self.reader = NS(cache=self.live, raw=self.raw, get=self.live.__getitem__)

  def note(self, reason, previous=None):
    with patch.object(observe.time, 'monotonic', return_value=10.):
      self.status.note_health_hold(reason, self.reader, self.link, previous)

  def report(self, now=10.5, updated=None, **kwargs):
    data = {'link.json': dict(self.link, updated=now, **kwargs),
            'status.json': dict(self.status.info, updated=now if updated is None else updated)}
    with patch('tools.n16_cutin.viewer_bridge.time.monotonic', return_value=now):
      return Bridge(None, data.get, Path('.')).input_diagnostics()['n16']

  def test_reports_model_and_separate_bounded_faults_without_raw_payload(self):
    self.note('cameraOdometry_invalid', (self.link['session'], 10, 500000000, .2))
    self.live['livePose']['inputsOK'] = False
    self.note('pose_unhealthy')
    self.note('driving_warning')
    self.live['selfdriveState'].update(enabled=False, active=False)
    self.note('driving_warning')
    self.live['selfdriveState']['alertType'] = 'unrelated/softDisable'
    self.note('driving_warning')
    for i in range(50):
      self.live['modelV2']['frameId'] = 13 + i
      self.note('n16_timing')
    report = self.report()
    self.assertEqual(report['model_name'], 'Springbok')
    rows = report['recent_health_holds']
    self.assertEqual(set(rows), {'odometry', 'pose', 'location_alert', 'location_alert_enabled', 'timing'})
    self.assertEqual(rows['odometry']['frame'], 12)
    self.assertEqual(rows['odometry']['observed_eof_delta_ms'], 100.)
    self.assertTrue(rows['odometry']['odom_alive'])
    self.assertFalse(rows['odometry']['odom_valid'])
    self.assertFalse(rows['pose']['inputs_ok'])
    self.assertEqual(rows['location_alert']['alert_ns'], 620000000)
    self.assertFalse(rows['location_alert']['enabled'])
    self.assertTrue(rows['location_alert_enabled']['enabled'])
    self.assertEqual(rows['timing']['frame'], 62)
    self.assertEqual(rows['timing']['age_ms'], 500.)
    self.assertNotIn(self.link['session'], json.dumps(report))
    self.assertNotIn('softDisable', json.dumps(report))
    self.assertNotIn('at', rows['timing'])
    self.assertFalse(self.status.info['control_output'])
    self.assertEqual(self.report(11.)['recent_health_holds']['timing']['age_ms'], 1000.)

  def test_wide_age_breakdown_and_receive_gaps_are_session_local(self):
    timing = dict(source_ms=123., queue_ms=19., roundtrip_ms=10., local_ms=2., offset_over_ms=40., input_ms=154.)
    with patch.object(observe.time, 'monotonic', return_value=10.):
      self.status.note_camera_hold('camera_stale', dict(self.link, received=9.996), timing)
      self.status.note_camera_hold('decode_late', dict(self.link, received=9.99), dict(timing, input_ms=149.))
    report = self.report(wide_video={'max_gap_ms': 102.})
    self.assertEqual(report['wide_video']['max_gap_ms'], 102.)
    self.assertEqual(report['recent_health_holds']['camera_stale'], dict(timing, age_ms=500., since_receipt_ms=4.))
    self.assertEqual(report['recent_health_holds']['decode_late']['input_ms'], 149.)
    self.assertNotIn(self.link['session'], json.dumps(report))
    self.assertEqual(self.report(session='other')['recent_health_holds'], {})
    self.assertEqual(self.report(now=311.)['recent_health_holds'], {})

  def test_does_not_attribute_old_faults_to_another_model_or_session(self):
    self.note('driving_warning')
    for change in (dict(driving_model=observe.PARALLAX), dict(session='y' * 32), dict(connected=False),
                   dict(updated=8.), dict(now=310.), dict(now=9.), dict(driving_model=None)):
      self.assertEqual(self.report(**change)['recent_health_holds'], {})
    self.link.update(session='y' * 32)
    self.note('pose_unhealthy', ('x' * 32, 10, 500000000, .2))
    rows = self.report()['recent_health_holds']
    self.assertEqual(set(rows), {'pose'})
    self.assertNotIn('previous_observed_frame', rows['pose'])

  def test_damaged_or_unrelated_evidence_never_overwrites_a_good_sample(self):
    self.live['selfdriveState']['alertType'] = 'other/softDisable'
    self.note('driving_warning')
    self.assertEqual(self.report()['recent_health_holds'], {})
    self.note('n16_timing')
    self.live['modelV2']['modelExecutionTime'] = float('nan')
    self.note('n16_timing')
    self.raw['mono']['cameraOdometry'] = 'not numeric'
    self.note('pose_unhealthy')
    self.reader.get = lambda _: 1 / 0
    self.note('n16_timing')
    rows = self.report()['recent_health_holds']
    self.assertEqual(set(rows), {'timing'})
    self.assertEqual(rows['timing']['model_ms'], 44.25)


class RoadDisplayTest(unittest.TestCase):
  def setUp(self):
    self.now = 1.
    self.calls = []
    self.screen = observe.RoadDisplay(lambda: self.now)
    for name in ('resources', 'decode_jpeg'):
      mock = patch.object(observe, name)
      self.addCleanup(mock.stop)
      setattr(self, name, mock.start())

  def step(self, i, *, state='lane_unavailable', session='usb', ms=39, busy=False, cooldown=0., delay=0.,
           age=0., slow=0., pose=True, stale=False, independent=False, **fields):
    self.now = 1. + i * .05
    values = events(i, ms=ms, pose=pose)
    stamp = i * 50_000_000
    values['roadCameraState'] = dict(frameId=i, timestampEof=stamp)
    road = dict(frame=i, width=384, height=240, capture_ns=stamp, capture_time=stamp * 1e-9, jpeg='YQ==')
    packet = dict(n16_ready=True, preview_only=False, road_view=True, dual_camera=True, pair_entry=True,
                  sent=stamp * 1e-9 + (.16 if stale else .043), mono=dict(modelV2=stamp+40_000_000),
                  cutin_link=dict(session=session, now_ns=stamp+42_000_000, roundtrip_ms=delay),
                  cameras={'road':road})
    if independent:
      packet['display_road'] = packet['cameras'].pop('road')
    packet.update(fields)
    def detect(_):
      self.calls.append(i)
      self.now += slow
      return [NS(x1=.1, y1=.1, x2=.3, y2=.3, score=.72, cls=2)]
    return self.screen.on_hold(state, values, packet, self.now - age, detect, busy, cooldown)

  def test_three_healthy_inputs_then_only_screen_boxes_at_most_five_per_second(self):
    for i in range(1, 41):
      result = self.step(i, state='lane_unavailable' if i % 3 == 0 else 'n16_recovery')
      if result:
        self.assertEqual(set(result), {'session','received','frame','capture_ns','elapsed_ms','detections'})
        self.assertEqual(len(result['detections']), 1)
    self.assertTrue(8 <= len(self.calls) <= 10)
    self.assertEqual(self.calls[0], 3)
    self.assertTrue(all(b-a >= 4 for a, b in zip(self.calls, self.calls[1:])))
    self.assertEqual(self.resources.call_count, len(self.calls))
    self.assertEqual(self.decode_jpeg.call_count, len(self.calls))

  def test_faults_cooldown_and_late_input_do_not_launch_yolo(self):
    for fault in (dict(ms=45.), dict(ms=51.), dict(pose=False), dict(busy=True), dict(cooldown=2.),
                  dict(age=.019), dict(delay=17.), dict(stale=True), dict(view_paused=True), dict(road_view=False),
                  dict(n16_ready=False), dict(preview_only=True), dict(state='n16_gap'), dict(state='camera_stale'),
                  dict(session='changed'), dict(cameras={}), dict(state='driving_warning')):
      self.screen.reset()
      self.step(1)
      self.step(2)
      self.assertIsNone(self.step(3, **fault), fault)
    self.assertFalse(self.calls)
    self.screen.reset()
    self.step(1)
    self.step(2)
    self.resources.side_effect = Hold('host_memory')
    self.assertIsNone(self.step(3))
    self.assertFalse(self.calls)

  def test_no_startup_inference_and_no_reuse_after_late_result(self):
    for i in (1, 2, 3):
      self.assertIsNone(self.step(i, state='n16_recovery'))
    self.assertIsNone(self.step(4, independent=True, slow=.031))
    self.assertEqual(self.calls, [4])
    for i in range(5, 25):
      self.assertIsNone(self.step(i))
    self.assertEqual(self.calls, [4])
    self.assertEqual(self.step(25, independent=True)['frame'], 25)

  def test_single_camera_viewer_closed_never_runs_extra_road_inference(self):
    for i in range(1, 81):
      state = 'no_wide_preview' if i % 3 == 0 else 'n16_recovery'
      if not i % 4:
        result = self.step(i, state=state, road_view=False, dual_camera=False, road_stream=True, independent=True)
        self.assertIsNone(result)
      else:
        self.step(i, state=state, road_view=False, dual_camera=False, road_stream=True, cameras={})
    self.assertFalse(self.calls)

  def test_single_camera_background_never_submits_or_enters_fusion(self):
    worker = DualCamera(None, None, clock=lambda: self.now)
    results = []
    for i in range(1, 41):
      self.now = 10. + i * .05
      stamp = i * 50_000_000
      values = events(i)
      values['roadCameraState'] = dict(frameId=i+400, timestampEof=stamp)
      road = dict(frame=i+400, width=384, height=240, capture_ns=stamp, capture_time=stamp * 1e-9, jpeg='YQ==')
      data = dict(n16_ready=True, preview_only=False, road_view=False, dual_camera=False, road_stream=True,
                  sent=stamp * 1e-9 + .043, mono=dict(modelV2=stamp+40_000_000),
                  cutin_link=dict(session='usb', now_ns=stamp+42_000_000, roundtrip_ms=2.),
                  cameras={'wide':dict(road, frame=i)}, display_road=road)
      self.assertIsNone(worker.begin(data, self.now, NS(model_ms=39.), values))
      future = Future()
      future.set_result([NS(x1=.2, y1=.1, x2=.6, y2=.4, score=.91, cls=2)])
      with patch.object(worker, 'submit_display', return_value=future) as submit:
        # A valid dual detection already in progress takes precedence.
        work = self.screen.begin(values, data, self.now, worker, object() if i <= 20 else None)
        submit.assert_not_called()
        result = self.screen.finish(work, self.now, values)
        if result:
          results.append(result['frame'])
          self.assertFalse({'measurements', 'entries', 'tracks', 'plan', 'pair_entry'} & result.keys())
          self.assertFalse(worker.has_road_contact)
    self.assertEqual(results, [])

  def test_no_optional_work_after_late_decode_or_on_unsafe_n16(self):
    worker = DualCamera(None, None, clock=lambda: self.now)
    worker.peer = self.fail
    with patch('tools.n16_cutin.dual.decode_jpeg', return_value=object()):
      with self.assertRaisesRegex(Hold, 'late_input'):
        worker._detect(b'jpeg', self.now)
    for i in range(1, 41):
      self.assertIsNone(self.step(i, state='no_wide_preview', road_stream=True, road_view=False, ms=45.))
    self.assertFalse(self.calls)

  def test_offroad_screen_does_not_grant_a_driving_sample(self):
    stamp = 980_000_000
    road = dict(frame=300, width=384, height=240, capture_ns=stamp, jpeg='YQ==')
    packet = dict(preview_only=True, n16_ready=False, road_stream=True, road_view=True, dual_camera=True, sent=1.,
                  display_road=road, cutin_link=dict(session='test'))
    future = Future()
    future.set_result([])
    worker = DualCamera(None, None, clock=lambda: self.now)
    with patch.object(worker, 'submit_display', return_value=future) as submit:
      for changes in (dict(preview_only=False), dict(n16_ready=True), dict(road_view=False), dict(sent=2.)):
        self.assertIsNone(self.screen.preview(dict(packet, **changes), self.now, worker, None))
      submit.assert_not_called()
      work = self.screen.preview(packet, self.now, worker, None)
      self.assertEqual(self.screen.finish(work, self.now, None)['frame'], 300)
      self.assertIsNone(self.screen.preview(packet, self.now, worker, None))
      submit.assert_called_once()
    self.assertFalse(worker.has_road_contact)

  def test_display_result_is_not_an_observation_or_a_control_event(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'status.json'
      with patch.object(observe, 'STATUS', path), patch.object(observe.time, 'monotonic', side_effect=lambda: self.now):
        status = observe.Status('wide', Path('cutin-384x256.plan'))
        for i in (1, 2, 3):
          status.update('lane_unavailable', screen=self.step(i))
        body = json.loads(path.read_bytes())
        self.assertEqual(body['counts'], dict(lane_unavailable=3, road_display_frames=1, road_display_boxes=1))
        self.assertIsNone(body['current'])
        self.assertFalse(body['control_output'])
        self.assertFalse(body['last_events'])
        self.assertEqual(body['road_display']['frame'], 3)
        status.update('n16_timing')
        self.assertNotIn('road_display', json.loads(path.read_bytes()))
        self.assertEqual(list(path.parent.iterdir()), [path])


class WideDisplayTest(unittest.TestCase):
  def setUp(self):
    self.now = 10.
    self.screen = observe.WideDisplay(lambda: self.now)
    self.box = NS(x1=.2, y1=.4, x2=.3, y2=.5, score=.76, cls=2)
    for name in ('resources', 'decode_jpeg'):
      mock = patch.object(observe, name)
      self.addCleanup(mock.stop)
      setattr(self, name, mock.start())

  def packet(self, i, ms=40., session='a'):
    fields = events(i, ms=ms)
    stamp = fields['modelV2']['timestampEof']
    fields['modelV2'].update(laneLines=[], laneLineProbs=[], position={}, meta=dict(laneChangeState='off'))
    fields.update(wideRoadCameraState=dict(frameId=i, timestampEof=stamp, sensor='ox03c10'),
                  liveCalibration=dict(calStatus='calibrated', height=[1.2]),
                  carState=dict(yawRate=.0, steeringAngleDeg=0., leftBlinker=False, rightBlinker=False))
    ev = NS(cache=fields, get=lambda name, *args: fields[name], sent=stamp * 1e-9 + .055)
    frame = dict(frame=i, capture_time=stamp * 1e-9, capture_ns=stamp, width=640, height=400, jpeg='YQ==')
    frame.update(source_width=1928, source_height=1208)
    link = dict(session=session, model=observe.N16, now_ns=stamp+60_000_000, roundtrip_ms=4.)
    return ev, dict(n16_ready=True, preview_only=False, cutin_link=link, cameras=dict(wide=frame),
                    sent=ev.sent, road_stream=False, road_view=False, dual_camera=False)

  def prepare(self, ev, data, checked=True, cooldown=0.):
    return self.screen.prepare(ev, data, self.now-.002, self.now-.001, cooldown, checked)

  def test_no_viewer_or_lane_inputs_needed_and_no_control_fields(self):
    ev, data = self.packet(3)
    item = self.prepare(ev, data)
    result = self.screen.infer(item, lambda img: [self.box], observe.N16, self.now-.002)
    self.assertEqual(result['detections'][0]['kind'], 2)
    self.assertTrue(result['display_only'])
    self.assertFalse(set(result) & {'measurements', 'plan', 'tracks', 'entries', 'available', 'control_output'})
    self.decode_jpeg.assert_called_once_with(b'a', (640, 400))
    self.now += .05
    self.assertIsNone(self.prepare(ev, data))
    self.assertIsNotNone(self.prepare(*self.packet(1, session='b')))

  def test_missing_arrays_have_independent_timing_and_recovery(self):
    for i in range(1, 7):
      ev, data = self.packet(i, ms=50. if i == 3 else 39.)
      ev.timing_only = ev.cache.pop('modelV2')
      if i < 6:
        with self.assertRaisesRegex(Hold, 'n16_timing' if i == 3 else 'n16_recovery'):
          self.prepare(ev, data, False)
      else:
        self.assertIsNotNone(self.prepare(ev, data, False))
      self.assertNotIn('modelV2', ev.cache)
      self.now += .05

  def test_no_stale_misaligned_or_delayed_images(self):
    for key, value in [('n16_ready', False), ('preview_only', True), ('cameras', {})]:
      ev, data = self.packet(4)
      self.assertIsNone(self.prepare(ev, dict(data, **{key: value})))
    ev, data = self.packet(4)
    with self.assertRaisesRegex(Hold, 'unaligned'):
      self.prepare(ev, dict(data, sent=1.))
    self.assertIsNone(self.prepare(ev, data, cooldown=11.))
    for key, value in [('session', ''), ('now_ns', 399_000_000), ('roundtrip_ms', 18.)]:
      self.assertIsNone(self.prepare(ev, dict(data, cutin_link=dict(data['cutin_link'], **{key:value}))))
    ev.cache['wideRoadCameraState']['frameId'] += 3
    with self.assertRaisesRegex(Hold, 'unaligned'):
      self.prepare(ev, data)
    self.decode_jpeg.assert_not_called()
    def slow(*args):
      self.now += .019
    self.decode_jpeg.side_effect = slow
    self.assertIsNone(self.prepare(*self.packet(5)))

  def test_overrun_discards_result_and_spaces_next_work(self):
    def slow(_):
      self.now += .031
      return [self.box]
    item = self.prepare(*self.packet(8))
    self.assertIsNone(self.screen.infer(item, slow, observe.N16, self.now))
    self.now += .05
    self.assertIsNone(self.prepare(*self.packet(9)))

  def check_observer_display(self, preview, *, path_entry=False):
    """Run past publication into the actual wide display and status update."""
    from .test_cutin import EgoPathTest, box, sample

    class End(BaseException):
      pass

    packets = [self.packet(i) for i in range(1, 7)]
    if path_entry:
      fixture = EgoPathTest()
      fixture.reader = observe.Input(None, 'wide')
      packets, detections = [], {}
      for i in range(1, 15):
        _, detections[i] = fixture.scene(i)
        packets.append(fixture.inputs)
    pipeline = observe.Pipeline()
    infer = pipeline.infer
    def next_frame():
      if not packets:
        raise End
      self.now += .05
      return NS(st_mtime_ns=len(packets))
    def read_packet(_):
      ev, data = packets.pop(0)
      data.update(preview_only=preview, n16_ready=not preview)
      data['events'] = ev
      return self.now, data
    def ready(reader, received, data, start, *, events):
      if path_entry:
        return reader.sample(received, data, received + .001, events=events)
      return sample(events.get('modelV2')['frameId'])
    def detect(s, detector):
      if path_entry:
        detector.return_value = [detections[s.frame]]
      return infer(s, detector, clock=lambda: s.arrival + .005)

    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'status.json'
      with (patch.object(observe, 'STATUS', path), patch.object(observe.os, 'umask'),
            patch.object(observe, 'time', NS(monotonic=lambda: self.now, sleep=lambda _: None)),
            patch.object(observe, 'load_schema'), patch.object(observe, 'host_inactive', return_value=True),
            patch.object(observe, 'read_packet', read_packet), patch.object(observe, 'pause_after_hold'),
            patch.object(observe, 'Events', lambda schema, data: data['events']),
            patch.object(observe, 'ready', ready), patch.object(observe, 'inference_slot', return_value=0.),
            patch.object(observe, 'Pipeline', return_value=pipeline), patch.object(pipeline, 'infer', detect),
            patch('tools.n16_cutin.pipeline.decode_jpeg'), patch.object(observe, 'warm') as warm,
            self.assertRaises(End)):
        warm.return_value.detect_wide.return_value = [box(0)]
        observe.observe(Path('dummy.plan'), 'wide', NS(stat=next_frame), startup_before_host=True)
      status = json.loads(path.read_bytes())
      packet = json.loads(path.with_name('outbound.json').read_bytes())
      if path_entry:
        self.assertEqual(status['counts'].get('observing'), 12, status['counts'])
        self.assertEqual(status['current']['tracks'][0]['basis'], 'ego_path')
        self.assertTrue(status['current']['plan']['would_decelerate'])
        self.assertTrue(packet['available'])
        self.assertEqual(packet['camera'], 'wide')
        self.assertEqual(packet['entries'], status['current']['measurements'])
        self.assertEqual(len(packet['entries']), 1)
        self.assertEqual(json.loads(path.with_name('approach.json').read_bytes())['frame'], 14)
        return
    state = 'preview_observing' if preview else 'observing'
    self.assertEqual(status['state'], state, status['counts'])
    self.assertEqual(status['counts'][state], 6 if preview else 4)
    self.assertEqual(status['current']['display'][0]['visual_id'], 1)
    self.assertEqual(packet['available'], not preview)
    self.assertFalse(packet.get('entries'))
    if not preview:
      self.assertEqual(status['current']['tracks'][0]['id'], 1)

  def test_driving_observer_keeps_the_same_vehicle_after_publication(self):
    self.check_observer_display(False)

  def test_ego_path_publishes_one_live_contact_after_timing_recovery(self):
    self.check_observer_display(False, path_entry=True)

  def test_parked_preview_is_displayed_without_observation_authority(self):
    self.check_observer_display(True)

  def test_observer_cancels_before_inference_and_clears_display_on_warning(self):
    class End(BaseException):
      pass
    calls = []
    packets = [self.packet(i) for i in range(1, 7)]
    packets[-1][0].cache['selfdriveState']['alertStatus'] = 'critical'
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'status.json'
      monitor = observe.Status('wide', Path('example.plan'))
      screens = []
      def next_frame():
        if len(screens) > 10:
          raise End
        if path.exists():
          screens.append(json.loads(path.read_bytes()))
        if not packets:
          raise End
        self.now += .0001
        return NS(st_mtime_ns=len(packets))
      def tick(*args):
        self.now += .05
      ready = observe.ready
      def sample(*args, **kwargs):
        return ready(*args, **kwargs, clock=lambda: self.now)
      def detect(_):
        packet = json.loads(path.with_name('outbound.json').read_bytes())
        self.assertFalse(packet['available'])
        self.assertEqual(packet['hold'], 'lane_unavailable')
        calls.append(packet['frame'])
        return [self.box]
      with (patch.object(observe, 'STATUS', path), patch.object(observe, 'Status', return_value=monitor),
            patch.object(observe.os, 'umask'), patch.object(observe, 'time', NS(monotonic=lambda: self.now, sleep=lambda _: None)),
            patch.object(observe, 'WideDisplay', return_value=self.screen), patch.object(observe, 'load_schema'),
            patch.object(observe, 'pause_after_hold', tick),
            patch.object(observe, 'host_inactive', return_value=True), patch.object(observe, 'warm') as warm,
            patch.object(observe, 'read_packet', lambda path: (self.now, packets[0][1])),
            patch.object(observe, 'Events', side_effect=lambda *args: packets.pop(0)[0]),
            patch.object(observe, 'ready', sample),
            patch.object(observe, 'finish_frame') as finish, patch.object(observe, 'publish_approach') as approach,
            self.assertRaises(End)):
        warm.return_value.detect_wide = detect
        observe.observe(Path('dummy.plan'), 'wide', NS(stat=next_frame), startup_before_host=True)
      self.assertEqual(calls, [3, 4, 5], monitor.counts)
      self.assertEqual(screens[-2]['wide_display']['frame'], 5)
      self.assertEqual(screens[-2]['counts']['wide_display_frames'], 3)
      self.assertEqual(screens[-1]['state'], 'driving_warning')
      self.assertNotIn('wide_display', screens[-1])
      self.assertTrue(all(s['current'] is None and not s['last_events'] for s in screens))
      finish.assert_not_called()
      approach.assert_not_called()


class PriorityTest(unittest.TestCase):
  def test_early_optional_input_waits_at_most_one_poll_then_rechecks(self):
    now = [10.]
    sample = NS(age=lambda at: at - 9.92)
    path = NS(stat=lambda: NS(st_mtime_ns=23))
    def sleep(d):
      self.assertLessEqual(d, .005)
      now[0] += d
    def slot(due, start=9.998, file=path):
      return observe.inference_slot(due, start, sample, file, 23, lambda: now[0], sleep)
    self.assertAlmostEqual(slot(10.004), 10.044)
    self.assertAlmostEqual(now[0], 10.004)
    self.assertAlmostEqual(slot(10.000), 10.044)
    for due, start in ((10.011, 10.), (11., 10.), (10.008, 9.989)):
      with self.assertRaisesRegex(Hold, 'cooldown'):
        slot(due, start)
    self.assertAlmostEqual(now[0], 10.004)
    with self.assertRaisesRegex(Hold, 'cooldown'):
      slot(10.007, file=NS(stat=lambda: NS(st_mtime_ns=24)))
    self.assertAlmostEqual(now[0], 10.007)

  def test_jitter_does_not_accept_expiry_disconnect_or_scheduler_stall(self):
    sample = NS(age=lambda at: at - 9.852)
    path = NS(stat=lambda: NS(st_mtime_ns=23))
    with self.assertRaisesRegex(Hold, 'cooldown'):
      observe.inference_slot(10.004, 10., sample, path, 23, lambda: 10., self.fail)
    def missing():
      raise FileNotFoundError
    for f, wake, reason in ((NS(stat=missing), 10.001, 'no_hud'),
                            (path, 10.0001, 'cooldown'), (path, 10.003, 'camera_stale'), (path, 10.025, 'late_input')):
      clock = iter((10., wake))
      with self.assertRaisesRegex(Hold, reason):
        observe.inference_slot(10.001, 10., sample, f, 23, lambda: next(clock), lambda d: None)

  def setUp(self):
    self.guard = observe.ModelPriority()
    self.resume(1)

  def resume(self, start, session='usb'):
    for i in (start, start + 1):
      with self.assertRaisesRegex(Hold, 'n16_recovery'):
        self.guard.check(events(i), session)
    self.guard.check(events(start + 2), session)

  def test_latest_packet_burst_after_hold_does_not_skip_a_model(self):
    # Compressed *arrival* times on the receiver. Exposures stay at 20 Hz.
    class EndOfStream(BaseException):
      pass

    arrivals = [10.001, 10.004, 10.012, 10.062, 10.112, 10.162]
    now = [10.]
    seen = []
    def stat():
      now[0] = max(now[0], arrivals[0])
      if now[0] > arrivals[-1] + .02:
        raise EndOfStream
      return NS(st_mtime_ns=sum(at <= now[0] for at in arrivals))

    def read(path):
      i = path.stat().st_mtime_ns
      seen.append(i)
      return arrivals[i-1], dict(n16_ready=True, cutin_link=dict(session='usb', mailbox_seq=i, snapshot_seq=i))

    def sleep(delay):
      now[0] += delay

    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / 'status.json'
      monitor = observe.Status('wide', Path('example.plan'))
      with (patch.object(observe, 'Status', return_value=monitor),
            patch.object(observe, 'STATUS', path), patch.object(observe.os, 'umask'),
            patch.object(observe, 'time', NS(monotonic=lambda: now[0], sleep=sleep)),
            patch.object(observe, 'host_inactive', return_value=True), patch.object(observe, 'load_schema'),
            patch.object(observe, 'warm'), patch.object(observe, 'read_packet', read),
            patch.object(observe, 'Events', side_effect=lambda schema, data: events(seen[-1])),
            patch.object(observe, 'ready', side_effect=Hold('lane_unavailable')),
            self.assertRaises(EndOfStream)):
        observe.observe(Path('example.plan'), 'wide', NS(stat=stat), startup_before_host=True)
      counts = monitor.counts
      self.assertEqual(seen, [1, 2, 3, 4, 5, 6])
      self.assertEqual(counts['n16_recovery'], 2)
      self.assertEqual(counts['recovery_after_start'], 2)
      self.assertEqual(counts['lane_unavailable'], 4)
      self.assertNotIn('n16_gap', counts)
      self.assertFalse(json.loads((path.parent / 'outbound.json').read_bytes())['available'])

  def test_gap_diagnosis_does_not_change_recovery(self):
    for numbers, cause in (((4, 5), 'mailbox_seq_gap'), ((3, 5), 'snapshot_seq_gap'),
                           ((3, 4), 'model_frame_gap'), ((3, None), 'frame_gap'), ((1, 9), 'frame_gap')):
      self.guard.reset()
      self.resume(1)
      self.guard.check(events(4), 'usb', link=dict(mailbox_seq=2, snapshot_seq=3))
      with self.assertRaisesRegex(Hold, 'n16_gap'):
        self.guard.check(events(6), 'usb', link=dict(mailbox_seq=numbers[0], snapshot_seq=numbers[1]))
      self.assertEqual(self.guard.cause, cause)
      self.resume(7)
      self.guard.held('camera_stale', checked=True)
      self.assertEqual(self.guard.cause, 'camera_stale')
      self.resume(10)
      self.resume(13, 'replacement')
      self.assertEqual(self.guard.cause, 'session')

  def test_only_short_file_holds_elide_sleep_and_never_after_display_work(self):
    sleeps = []
    def wait(state, path=True, launch=1., screen=None):
      observe.pause_after_hold(state, path, 10., launch, screen, lambda: 10.005, sleeps.append)
    for state in observe.INPUT_HOLDS:
      wait(state)
    self.assertEqual(sleeps, [])
    for state in ('host_memory', 'host_health', 'cooldown', 'detector_late', 'pose_unhealthy', 'n16_not_ready'):
      wait(state)
    wait('n16_recovery', path=False)
    wait('n16_recovery', launch=10.001)
    self.assertEqual(sleeps, [.015] * 8)
    wait('lane_unavailable', launch=10.001, screen={})
    self.assertAlmostEqual(sleeps[-1], .010)

  def test_slow_invalid_and_dropped_inputs_restart_the_streak(self):
    for frame, kwargs in enumerate((dict(ms=50), dict(ms=59.572), dict(ms=float('nan')),
                                    dict(age=1), dict(drop=1), dict(pose=False)), start=1):
      n = frame * 4
      with self.assertRaisesRegex(Hold, 'n16_timing|pose_unhealthy'):
        self.guard.check(events(n, **kwargs), 'usb')
      self.resume(n + 1)

  def test_gap_duplicate_clock_drop_and_session_never_seed_an_immediate_result(self):
    for i, bad in ((5, events(5)), (8, events(8)), (12, events(12, eof=630_000_000)),
                   (16, events(16, drop=.48))):
      with self.assertRaisesRegex(Hold, 'n16_gap'):
        self.guard.check(bad, 'usb')
      self.resume(i + 1)
    self.resume(20, 'reconnected')

  def test_no_old_streak_after_invalid_odometry_or_new_fault_during_recovery(self):
    def get(name):
      if name == 'cameraOdometry':
        raise Hold('cameraOdometry_invalid')
      return events(4)[name]

    with self.assertRaisesRegex(Hold, 'cameraOdometry_invalid'):
      self.guard.check(NS(get=get), 'usb')
    with self.assertRaisesRegex(Hold, 'n16_recovery'):
      self.guard.check(events(5), 'usb')
    with self.assertRaisesRegex(Hold, 'n16_timing'):
      self.guard.check(events(6, 51), 'usb')
    self.resume(7)

  def test_secondary_view_yields_before_starting_a_worker(self):
    worker = DualCamera(None, None)
    self.assertIsNone(worker.begin({'dual_camera': True}, 1., NS(model_ms=45.)))
    self.assertEqual(worker.reason, 'n16_priority')
    self.assertIsNone(worker.pool)

  def test_lane_projection_does_not_discard_verified_model_timing(self):
    self.guard.check(events(4), 'usb')
    self.guard.held('lane_unavailable', checked=True)
    self.guard.check(events(5), 'usb')
    self.guard.held('lane_unavailable', checked=False)
    self.resume(6)
    self.guard.held('camera_stale', checked=True)
    self.resume(9)
    self.guard.held('lane_unavailable', checked=True)
    with self.assertRaisesRegex(Hold, 'n16_gap'):
      self.guard.check(events(13), 'usb')
    self.resume(14)
    with self.assertRaisesRegex(Hold, 'n16_timing'):
      self.guard.check(events(17, 50), 'usb')
    self.resume(18)

  def test_live_pair_pressure_is_bounded_and_session_local(self):
    b = observe.ViewBudget()
    d = NS(road_small=object(), wide=object())
    packet = dict(dual_camera=True, road_stream=True, preview_only=False, n16_ready=True, cutin_link=dict(session='a'))
    self.assertIsNone(b.select(d, packet, 39., 1.))
    self.assertIs(b.select(d, packet, 45., 2.), d.road_small)
    b.last_road = 2.
    self.assertFalse(b.defer(2.05))
    self.assertIs(b.select(d, packet, 39., 2.74), d.road_small)
    self.assertIsNone(b.select(d, packet, 39., 2.75))
    b.pressure(packet, 3.)
    b.last_road = 3.15
    self.assertTrue(b.defer(3.20))
    self.assertFalse(b.defer(3.25))
    self.assertIs(b.select(d, packet, None, 3.25), d.road_small)
    self.assertIsNone(b.select(d, dict(packet, cutin_link=dict(session='b')), 39., 3.3))
    self.assertIsNone(b.select(d, dict(packet, preview_only=True), None, 3.35))
    self.assertIsNone(b.select(d, dict(packet, n16_ready=False), 39., 3.4))
    self.assertIsNone(b.select(d, packet, 39., 3.75))
    d.road_small = None
    b.last_road = 4.
    self.assertIsNone(b.select(d, packet, 46., 4.01))
    self.assertTrue(b.defer(4.05))
    self.assertFalse(b.defer(4.10))
    self.assertIsNone(b.select(d, dict(packet, preview_only=True), None, 4.11))
    self.assertFalse(b.defer(4.11))

  def test_recovery_checks_live_model_before_optional_gpu_work(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'input.packet'
      path.touch()
      pacer = observe.RecoveryPacer(path, object())
      with patch.object(observe, 'wait_for_packet'), patch.object(observe, 'resources'), \
          patch.object(observe, 'read_packet', return_value=(observe.time.monotonic(), {'n16_ready': True})), \
          patch.object(observe, 'Events', return_value=events(8, 56)):
        with self.assertRaisesRegex(Hold, 'n16_timing'):
          pacer.slot()

  def test_recovery_without_lane_arrays_requires_healthy_timing(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'input.packet'
      path.touch()
      values = events(17)
      def get(key):
        if key == 'modelV2':
          raise Hold('lane_unavailable')
        return values[key]
      model = values.pop('modelV2')
      with patch.object(observe, 'wait_for_packet'), patch.object(observe, 'resources'), \
          patch('tools.n16_cutin.bootstrap.prewarm_allowed', return_value=True), \
          patch.object(observe, 'read_packet', return_value=(observe.time.monotonic(), {'n16_ready': True})), \
          patch.object(observe, 'Events', return_value=NS(cache=values, timing_only=model, get=get)):
        observe.RecoveryPacer(path, object()).slot()
        model['frameAge'] = 1
        with self.assertRaisesRegex(Hold, 'n16_timing'):
          observe.RecoveryPacer(path, object()).slot()


class Events(dict):
  def get(self, key, *args):
    return self[key]


class RoadDrawsTest(unittest.TestCase):
  def test_only_recent_same_page_road_draws_are_reported(self):
    session = '0' * 31 + 'a'
    page = dict(session=session, updated=9.5, values=[10, 2, 8000, None, None, [20, 7950, 18, 1, 130], [20, 7960, 15, 2, 140]])
    data = {'link.json': dict(connected=True, updated=10., session=session), 'status.json': {}}
    def draws(p):
      data['screen-timing.json'] = p
      with patch('tools.n16_cutin.viewer_bridge.time.monotonic', return_value=10.):
        return Bridge(None, data.get, Path('.')).input_diagnostics()['n16']['road_draws']
    self.assertEqual(draws(page), dict(images=18, exact=15, gaps_100ms=1, max_gap_ms=130))
    for bad in (None, dict(page, updated=7.), dict(page, session='other'), dict(page, values=[0]),
                dict(page, values=page['values'][:-1]+[[20, 7960, 19, 1, 150]])):
      self.assertFalse(draws(bad))


class NativeRoadDisplayTest(unittest.TestCase):
  def setUp(self):
    self.stamp = 10_000_000_000
    self.road = dict(frame=11, capture_ns=self.stamp, width=384, height=240,
                     source_width=1928, source_height=1208)
    self.packet = dict(dual_camera=False, road_stream=True, preview_only=False, view_paused=False,
                       n16_ready=True, cutin_link=dict(session='test', roundtrip_ms=5),
                       sent=10.02, display_road=self.road)
    self.events = Events(modelV2=dict(frameId=412, timestampEof=self.stamp,
                                      current_lead=(21.2, 0, 0, 0, 0, 0)),
                         roadCameraState=dict(frameId=11, timestampEof=self.stamp, sensor='os04c10'),
                         liveCalibration={})
    self.lane = NS(left=[(.2,.3,1),(.16,.4,2),(.1,.45,3)],
                   right=[(.2,.7,1),(.16,.6,2),(.1,.55,3)],path=[(.2,.5,1),(.16,.5,2),(.1,.5,3)])

  def view(self, packet=None, events=None, now=10.04):
    with patch('tools.n16_cutin.tracking.project', return_value=self.lane):
      return observe.native_road_screen(self.events if events is None else events,
                                       self.packet if packet is None else packet, 10.025,
                                       clock=lambda: now)

  def test_native_exact_capture_without_yolo_boxes(self):
    view = self.view()
    self.assertTrue(view['native_only'])
    self.assertEqual(view['detections'], [])
    self.assertEqual(view['native_lead_m'], 21.2)
    self.assertEqual(len(view['lanes_pixels']), 2)
    # Independent road frame IDs may differ from model frame IDs;
    # camera state identity and matching capture clocks are mandatory.
    self.assertNotEqual(self.events['modelV2']['frameId'], self.road['frame'])
    entry = dict(session='test', received=10.025, road_video=self.road)
    with patch.object(viewer, 'screen_result', return_value=view), patch.object(viewer, 'road_boxes') as yolobox, patch.object(viewer, 'add_detail') as detail:
      marks = viewer.screen_boxes({}, entry)
      self.assertTrue(marks['native_only'])
      self.assertEqual(marks['detections'], [])
      self.assertEqual(marks['native_lead_m'], 21.2)
      yolobox.assert_not_called()
      detail.assert_not_called()
      bad = copy.deepcopy(entry)
      bad['road_video']['capture_ns'] += 1
      self.assertIsNone(viewer.screen_boxes({}, bad))
      bad['road_video']['frame'] += 1
      self.assertIsNone(viewer.screen_boxes({}, bad))

  def test_native_headers_require_the_same_camera_and_model_exposure(self):
    newer = dict(self.road, frame=12, capture_ns=self.stamp+50_000_000)
    packet = dict(self.packet, native_road_headers=[newer,self.road], sent=10.065)
    screen = self.view(packet)
    self.assertEqual((screen['frame'], screen['capture_ns']), (11, self.stamp))
    for headers in ([], [newer], [dict(self.road, capture_ns=self.stamp-9_000_000)]):
      self.assertIsNone(self.view(dict(packet, native_road_headers=headers)))
    self.assertIsNone(self.view(dict(packet, cutin_link=dict(session='s',roundtrip_ms=18))))
    self.assertIsNone(self.view(packet, now=10.130))

  def test_advanced_camera_needs_a_validated_prior_state_in_the_same_stream(self):
    from collections import deque
    packet = dict(self.packet, native_road_headers=[self.road])
    now = self.stamp + 50_000_000
    newer = dict(self.events['roadCameraState'], frameId=12, timestampEof=now)
    for fault in ('none', 'no_history', 'age', 'sensor', 'session', 'gap', 'model', 'stamp', 'image'):
      history = deque(maxlen=1)
      data, events = copy.deepcopy(packet), copy.deepcopy(self.events)
      events['roadCameraState'] = dict(newer)
      data['sent'] = 10.06
      if fault == 'age':
        gap = .11
      else:
        gap = .05
      if fault == 'sensor':
        events['roadCameraState']['sensor'] = 'ox03c10'
      if fault == 'session':
        data['cutin_link']['session'] = 'other'
      if fault == 'gap':
        events['roadCameraState']['frameId'] += 1
      if fault == 'model':
        data['cutin_link']['model'] = 'replacement'
      if fault == 'stamp':
        events['modelV2']['timestampEof'] += 9_000_000
      if fault == 'image':
        data['native_road_headers'][0]['frame'] -= 1
      with patch('tools.n16_cutin.tracking.project', return_value=self.lane):
        if fault != 'no_history':
          observe.native_road_screen(self.events, packet, 10.025, clock=lambda:10.035, camera_history=history)
        view = observe.native_road_screen(events, data, 10.025+gap, clock=lambda:10.035+gap, camera_history=history)
        self.assertEqual(bool(view), fault == 'none', fault)
        if view:
          self.assertEqual((view['frame'], view['capture_ns']), (11, self.stamp))
        self.assertEqual(len(history), 1)

  def test_skipped_camera_state_requires_both_exact_vipc_fields(self):
    current = dict(self.road, frame=12, capture_ns=self.stamp+50_000_000)
    packet = dict(self.packet, road_view=True, native_road_headers=[current,self.road], sent=10.066)
    self.events['roadCameraState'].update(frameId=12, timestampEof=current['capture_ns'])
    model = self.events['modelV2']
    model['frameId'] = 11
    screen = self.view(packet)
    self.assertEqual((screen['frame'], screen['capture_ns']), (11, self.stamp))
    for change in (dict(frameId=10), dict(timestampEof=self.stamp+1), dict(timestampEof=self.stamp-1)):
      self.assertIsNone(self.view(packet, Events(self.events, modelV2=dict(model, **change))))
    for change in (dict(frameId=13),dict(timestampEof=self.stamp+80_000_000)):
      camera = dict(self.events['roadCameraState'], **change)
      self.assertIsNone(self.view(packet, Events(self.events, roadCameraState=camera)))
    self.assertIsNone(self.view(dict(packet, native_road_headers=[current])))
    self.assertIsNone(self.view(dict(packet, road_view=False)))

  def test_paint_and_grounded_lead_are_independent_of_a_complete_path(self):
    x = [2, 10, 20, 30, 40]
    lines = [dict(x=x, y=[y]*5, z=[1.2]*5) for y in (-4.,-1.6,1.6,4.)]
    self.events['roadCameraState']['sensor'] = 'ox03c10'
    self.events['liveCalibration'] = dict(calStatus='calibrated', rpyCalib=[0.,0.,0.], height=[1.2])
    model = self.events['modelV2']
    model.update(laneLines=lines, laneLineProbs=[.8]*4, position=dict(x=[],y=[],z=[]))
    def show():
      return observe.native_road_screen(self.events, self.packet, 10.025, clock=lambda:10.04)
    stopped = show()
    self.assertEqual(len(stopped['lanes_pixels']), 2)
    self.assertIn('native_lead_point', stopped)
    self.assertNotIn('path_pixels', stopped)
    model.update(laneLineProbs=[0]*4, position=dict(x=[0,8,16,24,32], y=[0]*5, z=[0]*5,
                                                  t=[0,.5,1.,1.5,2.], yStd=[.1]*5))
    current = show()
    self.assertNotIn('lanes_pixels', current)
    self.assertIn('path_pixels', current)
    self.assertIn('native_lead_point', current)
    model['current_lead'] = (45., 0.)
    self.assertNotIn('native_lead_point', show())
    model['position']['yStd'] = [.9]*5
    self.assertNotIn('path_pixels', show())
    model.pop('current_lead')
    self.assertIsNone(show())

  def test_missing_and_stale_never_reuse(self):
    for key, value in (('dual_camera',True),('road_stream',False),('preview_only',True),('view_paused',True),('n16_ready',False)):
      self.assertIsNone(self.view(dict(self.packet, **{key:value})))
    bad = copy.deepcopy(self.events)
    bad['modelV2']['timestampEof'] += 9_000_000
    self.assertIsNone(self.view(events=bad))
    bad = copy.deepcopy(self.events)
    bad['roadCameraState']['frameId'] += 1
    self.assertIsNone(self.view(events=bad))
    self.assertIsNone(self.view(now=10.3))
    with patch('tools.n16_cutin.tracking.project', side_effect=RuntimeError('display')):
      self.assertIsNone(observe.native_road_screen(self.events, self.packet, 10.025, clock=lambda:10.04))

  def test_native_lead_marker_only_with_calibrated_visible_ground(self):
    x = [2, 10, 20, 30, 40, 60]
    lines = [dict(x=x, y=[y]*len(x), z=[1.2]*len(x)) for y in (-4., -1.6, 1.6, 4.)]
    model = dict(laneLines=lines, laneLineProbs=[.9]*4, current_lead=(21.2, .5, 0, .5, .1, .1))
    calibration = dict(calStatus='calibrated', rpyCalib=[0, 0, 0])
    point = observe.native_lead_marker(model, calibration, 'ox03c10', (1928, 1208))
    self.assertIsNotNone(point)
    self.assertGreater(point[0], 192)
    self.assertGreater(point[1], 120)
    for bad in (dict(model,current_lead=(21.2, 200)),dict(model,current_lead=(70., 0)),
                dict(model,current_lead=(21.2, float('nan'))),dict(model,laneLineProbs=[0]*4)):
      self.assertIsNone(observe.native_lead_marker(bad, calibration, 'ox03c10', (1928, 1208)))
    self.assertIsNone(observe.native_lead_marker(model, {}, 'ox03c10', (1928, 1208)))
    fixture = self.view()
    fixture['native_lead_point'] = point
    entry = dict(session='test', received=10.025, road_video=self.road)
    with patch.object(viewer, 'screen_result', return_value=fixture):
      self.assertEqual(viewer.screen_boxes({}, entry)['native_lead_point'], point)
      self.assertIsNone(viewer.screen_boxes({}, dict(entry, road_video=dict(self.road, frame=12))))

  def test_miss_counters_are_optional_bounded_and_do_not_relax_matching(self):
    from collections import Counter
    counts = Counter()
    for key, delta, reason in (('modelV2',9_000_000,'model_mismatch'),
                               ('roadCameraState',9_000_000,'camera_mismatch')):
      bad = copy.deepcopy(self.events)
      bad[key]['timestampEof'] += delta
      self.assertIsNone(observe.native_road_screen(bad, self.packet, 10.025, clock=lambda:10.04, counts=counts))
      self.assertEqual(counts['native_road_'+reason], 1)
    self.assertIsNone(observe.native_road_screen(self.events, self.packet, 10.025, clock=lambda:10.3, counts=counts))
    self.assertEqual(counts['native_road_stale'], 1)

  def test_single_camera_never_launches_independent_gpu_or_cpu(self):
    display = observe.RoadDisplay(lambda:10.04)
    dual = NS(fault=False, pending=None, submit_display=Mock())
    self.assertIsNone(display.begin(self.events, self.packet, 10.025, dual, None))
    self.assertIsNone(display.on_hold('lane_unavailable', self.events, self.packet, 10.025, Mock(), False, 0))
    self.assertIsNone(display.preview(dict(self.packet, preview_only=True, n16_ready=False), 10.025, dual, None))
    dual.submit_display.assert_not_called()
    link = dict(connected=True, session='test', updated=10.04, parked=False,
                road_stream=True, dual_camera=False, driving_model=observe.N16)
    detector, check = Mock(), Mock()
    worker = viewer.RoadFallback(detector, check)
    with patch.object(viewer.time, 'monotonic', return_value=10.04):
      self.assertIsNone(worker.process(dict(session='test', received=10.04, source_age=.01, road_video=self.road),
                                       dict(state='n16_recovery', engine_ready=True, updated=10.04), link))
    detector.assert_not_called()
    check.assert_not_called()
