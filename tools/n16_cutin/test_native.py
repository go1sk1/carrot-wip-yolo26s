"""Native cereal/process integration tests. No publishers, CAN or vehicle outputs."""

from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest  # noqa: TID251  Native stock-Python harness.
from unittest.mock import patch  # noqa: TID251  No processes are started.

from openpilot.cereal import log
from .consumer import Consumer
from .comma import application_value
from . import comma as comma_module
from .test_links import packet
from .wire import CD210, LOCAL_MODELS, MODEL_NAMES, N16, SCARAB, SPRINGBOCK, dumps


class NativeTest(unittest.TestCase):
  def test_live_road_marks_without_waiting_for_wide_inference(self):
    from . import observe, viewer
    from .snapshot import HEADER
    from .wire import PARALLAX, atomic, encode_snapshot

    stamp, session = 10_000_000_000, 'a'*32
    x = [2., 10., 20., 30., 40.]
    lines = [dict(x=x, y=[y]*5, z=[1.2]*5) for y in (-4., -1.6, 1.6, 4.)]
    fields = {
      'livePose': dict(inputsOK=True, posenetOK=True, sensorsOK=True),
      'selfdriveState': {}, 'cameraOdometry': {},
      'roadCameraState': dict(frameId=22, timestampEof=stamp+50_000_000, sensor='ox03c10'),
      'liveCalibration': dict(calStatus='calibrated', rpyCalib=[0.,0.,0.], height=[1.2]),
      'modelV2': dict(frameId=21, timestampEof=stamp, modelExecutionTime=.040, laneLineProbs=[.85]*4,
                      laneLines=lines, meta=dict(cutinModelSha256=PARALLAX)),
    }
    mono = stamp+65_000_000
    received = 3.150
    peer = dict(session=session, model=PARALLAX, roundtrip_ms=6., now_ns=mono+2_000_000, received=received)
    data = dict(version=1, dual_camera=False, preview_only=False, road_stream=True, road_view=True, n16_ready=True,
                sent=mono*1e-9, driving_model=PARALLAX, cutin_link=peer, native_road_headers=[],
                alive=dict.fromkeys(fields,True), valid=dict.fromkeys(fields,True), mono=dict.fromkeys(fields,mono))
    link = dict(connected=True, session=session, updated=received, road_stream=True,
                parked=False, driving_model=PARALLAX, dual_camera=False)
    video = dict(session=session, received=3.130, road_size=[1928,1208],
                 road_video=dict(frame=21, capture_ns=stamp, jpeg='YQ=='))

    def packet(**changes):
      payload = {}
      for name, detail in fields.items():
        msg = log.Event.new_message(logMonoTime=mono, valid=True)
        msg.init(name).from_dict(detail)
        payload[name] = msg.to_bytes()
      body = encode_snapshot(dict(snapshot=dict(data, events=payload, **changes)), binary=True)
      atomic(root/'input.packet', HEADER.pack(received) + body)

    with tempfile.TemporaryDirectory() as folder, patch.object(viewer, 'RUNTIME', Path(folder)) as root, \
         patch('tools.n16_cutin.update.vehicle_schema', return_value=log), patch('time.monotonic', return_value=3.16), \
         patch.object(observe, 'native_road_screen', wraps=observe.native_road_screen) as project:
      atomic(root/'road-video.json', dumps(video))
      atomic(root/'link.json', dumps(link))
      atomic(root/'status.json', dumps(dict(updated=3.14, engine_ready=True, road_turning=False, started_at=1)))
      feed = viewer.RoadFeed()
      first = feed.next_frame('', updates=True)
      self.assertIsNone(first['frame']['road_display'])
      self.assertIsNone(feed.next_frame(first['cursor'], updates=True))
      packet()
      late = feed.next_frame(first['cursor'], updates=True)
      self.assertTrue(late['frame']['marks_only'])
      self.assertNotIn('road_video',late['frame'])
      result = late['frame']['road_display']
      self.assertEqual((result['frame'],result['capture_ns'],len(result['lanes_pixels'])), (21,stamp,2))
      self.assertEqual(result['detections'], [])
      self.assertIsNone(feed.next_frame(late['cursor'], updates=True))
      self.assertEqual(feed.next_frame('',updates=True)['frame']['road_display'],result)
      self.assertEqual(project.call_count,1)
      self.assertNotIn('input_deadline', result)
      self.assertEqual(feed.poll_delay(late['cursor']), .010)
      with patch('time.monotonic', return_value=3.23):
        self.assertIsNone(feed.next_frame('',updates=True)['frame']['road_display'])
      self.assertFalse((root/'outbound.json').exists())
      for changes in (dict(cutin_link=dict(peer,session='b'*32)),dict(dual_camera=True),dict(road_view=False),
                      dict(view_paused=True),dict(road_floor=stamp),dict(driving_model=N16),dict(preview_only=True),
                      dict(valid=dict(data['valid'], livePose=False)),dict(cutin_link=dict(peer,roundtrip_ms=18)),
                      dict(cutin_link=dict(peer,now_ns=mono+90_000_000))):
        packet(**changes)
        self.assertIsNone(viewer.RoadFeed().next_frame('', updates=True)['frame']['road_display'],changes)
      fields['modelV2']['meta']['cutinModelSha256'] = N16
      packet()
      self.assertIsNone(viewer.RoadFeed().next_frame('', updates=True)['frame']['road_display'])
      atomic(root/'input.packet',b'bad')
      self.assertIsNone(viewer.RoadFeed().next_frame('', updates=True)['frame']['road_display'])

  def test_ego_path_with_cereal_pose_and_current_lead_reaches_only_a_mock_planner(self):
    self.check_ego_path(False)

  def test_cereal_k5_live_tracks_change_only_fresh_camera_confirmed_mock_plans(self):
    self.check_ego_path(True)

  def test_lane_confidence_changes_reach_the_current_planner_on_both_sides(self):
    for side in (-1, 1):
      self.check_ego_path(False, side=side, flicker=True)

  def check_ego_path(self, radar, *, side=1, flicker=False):
    import base64
    from openpilot.cereal import car
    from .radar import RadarFusion, RadarRelay
    from .observe import observation
    from .pipeline import Pipeline
    from .snapshot import Events, Input
    from .test_cutin import EgoPathTest, VirtualLaneTest
    from .wire import Receipt

    class SM(dict):
      def all_checks(self, names):
        return all(k in self for k in names)

    def event(name, fields, when):
      msg = log.Event.new_message(logMonoTime=when, valid=True)
      msg.init(name)
      getattr(msg, name).from_dict(fields)
      return base64.b64encode(msg.to_bytes())

    fixture = EgoPathTest()
    fixture.reader = Input(None, 'wide')
    reader, pipe = Input(log, 'wide'), Pipeline()
    relay, fusion = RadarRelay(), RadarFusion()
    cp = car.CarParams.new_message(carFingerprint='KIA_K5_DL3_24', radarUnavailable=False, radarDelay=0.)
    raw_cp = cp.to_bytes()
    params = NS(get=lambda name: raw_cp, get_int=lambda name: 3 if name == 'EnableRadarTracks' else 0, get_bool=lambda name: False)
    for i in range(1, 13 if radar else 15):
      original, box = fixture.scene(i, side=side, yaw=0. if radar or flicker else .04)
      ev, data = fixture.inputs
      stamp = original.source_ns
      fields = {k: dict(ev.get(k)) for k in Events.FIELDS if k != 'roadCameraState'}
      pose = fields['livePose']
      pose['angularVelocityDevice'] = dict(valid=True, z=pose.pop('yaw'), zStd=.013)
      model = fields['modelV2']
      if flicker:
        lanes = VirtualLaneTest.model(i, 3.2)
        model.update(laneLines=lanes['laneLines'], laneLineProbs=[0., .9, .9 if i % 2 else .01, 0.])
      lead = dict(prob=.9, probTime=0., t=[0., 2., 4., 6., 8., 10.])
      for k, v in zip(('x', 'y', 'v', 'xStd', 'yStd', 'vStd'), model.pop('current_lead'), strict=True):
        lead[k] = [v]*6
      model['leadsV3'] = [lead, {}, {}]
      data.update(valid=dict.fromkeys(fields, True), alive=dict.fromkeys(fields, True), mono=dict.fromkeys(fields, stamp),
                  events={k: event(k, v, stamp) for k, v in fields.items()})
      if radar:
        radar_ns = stamp-25_000_000
        msg = log.Event.new_message(logMonoTime=radar_ns, valid=True)
        p = msg.init('liveTracks').init('points', 1)[0]
        p.trackId, p.measured, p.radarSource = 37, True, 'frontRadar'
        p.dRel, p.yRel, p.vRel, p.yvRel = lead['x'][0]-1.52-.8+.095, -lead['y'][0]-.045, -3.8, 1.8
        with log.Event.from_bytes(msg.to_bytes()) as decoded:
          stream = SM(liveTracks=decoded.liveTracks)
          stream.updated = stream.alive = stream.valid = dict(liveTracks=decoded.valid)
          stream.logMonoTime = dict(liveTracks=decoded.logMonoTime)
          relay.update(stream, params, fixture.session)
        data['front_radar_v1'] = relay.packet(stamp)
      events = Events(log, data)
      s = reader.sample(data['sent'], data, data['sent'], events=events)
      row = pipe.evaluate(s, [box], s.arrival+.005)
      if radar:
        row = fusion.apply(s, row, data, events, fixture.session)
    self.assertEqual(len(row['measurements']), 1)
    now = stamp+90_000_000
    receipt = Receipt(fixture.session, lambda: now)
    receipt.issue(s.frame, stamp)
    if radar:
      receipt.issue_radar(data['cameras']['wide'], data['front_radar_v1'])
    packet = receipt.accept(observation(s, row, fixture.session))
    sm = SM({k: NS(**v) for k, v in fields.items()})
    sm['modelV2'].meta = NS(**model['meta'])
    carrot = NS(comfort_brake=2.5, stop_distance=6.)
    follow = 1.2
    if radar:
      self.assertEqual(row['radar']['matches'][0]['decision'], 'refined')
      optical, = packet['camera_entries']
      carrot.comfort_brake = 4.5
      follow = (optical['distance']-.25+(15.-optical['closingSpeed'])**2/5.-31.)/15.
    with tempfile.TemporaryDirectory() as folder:
      source, enabled = Path(folder)/'observations', Path(folder)/'enabled'
      source.write_bytes(dumps(packet))
      for switch, gas, native, expected in ((b'1', False, 0., -.025), (b'0', False, 0., 0.),
                                             (b'1', True, 0., 0.), (b'1', False, -.9, -.9)):
        enabled.write_bytes(switch)
        sm['carState'].gasPressed = gas
        planner = NS(output_a_target=native, a_desired=native, output_v_target_now=15., output_j_target_now=0.,
                     coasting_target=0., coasting=NS(reset=lambda: None), CP=NS(openpilotLongitudinalControl=True),
                     mpc=NS(t_follow=follow), dt=.05)
        if flicker and expected < native:
          # Driver starts a lane change after the Jetson's exposure. The
          # same packet must remain retired if the turn signal goes off.
          consumer = Consumer(source, enabled)
          sm['carState'].leftBlinker = True
          turn = consumer.apply(planner, sm, False, carrot, lambda: now)
          self.assertEqual(turn['reason'], 'ego_change')
          self.assertFalse(turn['applied'])
          sm['carState'].leftBlinker = False
          old = consumer.apply(planner, sm, False, carrot, lambda: now+10_000_000)
          self.assertFalse(old['applied'])
          self.assertEqual(planner.output_a_target, native)
        value = Consumer(source, enabled).apply(planner, sm, False, carrot, lambda: now)
        self.assertEqual(value['applied'], expected < native, value)
        self.assertAlmostEqual(planner.output_a_target, expected)
        if radar and expected == -.025:
          self.assertEqual(value['reason'], 'radar_gap_brake')
          # Still inside the camera grant, but the radar scan has expired.
          planner.output_a_target = planner.a_desired = 0.
          late = Consumer(source, enabled).apply(planner, sm, False, carrot, lambda: stamp+180_000_000)
          self.assertEqual(late['reason'], 'adequate_gap')
          self.assertFalse(late['applied'])
          self.assertEqual(planner.output_a_target, 0.)

  def test_viewer_brake_confirmation_requires_matching_native_plan_and_output(self):
    class SM(dict):
      pass

    sm = SM()
    for name in ('longitudinalPlan', 'carControl', 'carOutput', 'controlsState', 'carState'):
      event = log.Event.new_message()
      event.init(name)
      sm[name] = getattr(event, name)
    sm.alive = sm.valid = dict.fromkeys(sm, True)
    sm.logMonoTime = {'longitudinalPlan': 1_000_000_000, 'controlsState': 1_010_000_000,
                         'carControl': 1_010_000_000, 'carOutput': 1_020_000_000, 'carState': 1_020_000_000}
    sm['controlsState'].longitudinalPlanMonoTime = sm.logMonoTime['longitudinalPlan']
    sm['carControl'].longActive = True
    sm['carControl'].actuators.accel = -0.2
    sm['carOutput'].actuatorsOutput.accel = -0.15
    cutin = sm['longitudinalPlan'].n16Cutin
    cutin.applied = True
    cutin.sourceTimestampNs = 930_000_000
    cutin.beforeAcceleration, cutin.afterAcceleration = 0.1, -0.2
    with patch.object(comma_module, 'source_clock_ns', return_value=1_050_000_000):
      value = application_value(sm)
      self.assertTrue(value['controller_confirmed'])
      self.assertAlmostEqual(value['commanded_acceleration'], -0.15, places=5)
      self.assertEqual(comma_module.braking_plan(value, 1_050_000_000), 1_000_000_000)
      sm['controlsState'].longitudinalPlanMonoTime -= 50_000_000
      self.assertIsNone(application_value(sm)['commanded_acceleration'])
      self.assertEqual(comma_module.braking_plan(application_value(sm), 1_050_000_000), 0)
      sm['controlsState'].longitudinalPlanMonoTime = sm.logMonoTime['longitudinalPlan']
      sm.logMonoTime['carOutput'] = 999_000_000
      self.assertFalse(application_value(sm)['controller_confirmed'])
      sm.logMonoTime['carOutput'] = 1_020_000_000
    with patch.object(comma_module, 'source_clock_ns', return_value=1_160_000_000):
      self.assertIsNone(application_value(sm)['commanded_acceleration'])

  def test_only_auxiliary_process_is_optional_and_restartable(self):
    from openpilot.system.manager.process_config import managed_processes
    dead = NS(pid=123, exitcode=1, is_alive=lambda: False)
    auxiliary = managed_processes['n16cutind']
    planner = managed_processes['plannerd']
    self.assertTrue(auxiliary.restart_if_crash)
    with patch.object(auxiliary, 'proc', dead), patch.object(auxiliary, 'shutting_down', False):
      state = auxiliary.get_process_state_msg()
      self.assertFalse(state.running)
      self.assertFalse(state.shouldBeRunning)
    with patch.object(planner, 'proc', dead), patch.object(planner, 'shutting_down', False):
      self.assertTrue(planner.get_process_state_msg().shouldBeRunning)

  def test_real_cereal_cruise_and_steering_only_outputs(self):
    class SM(dict):
      def all_checks(self, names):
        return all(name in self for name in names)

    sm = SM()
    for name in ('carState', 'selfdriveState', 'carControl', 'controlsState', 'modelV2', 'livePose', 'cameraOdometry'):
      event = log.Event.new_message()
      event.init(name)
      sm[name] = getattr(event, name)
    sm['carState'].vEgo = 18.0
    sm['carState'].gearShifter = 'drive'
    sm['selfdriveState'].active = True
    sm['selfdriveState'].enabled = True
    sm['modelV2'].timestampEof = 1_050_000_000
    sm['modelV2'].modelExecutionTime = 0.025
    for name in ('inputsOK', 'posenetOK', 'sensorsOK'):
      setattr(sm['livePose'], name, True)
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      enabled, observation = root / 'enabled', root / 'observation'
      enabled.write_bytes(b'1')
      for sha in MODEL_NAMES:
        self.check_model(sm, observation, enabled, sha)

  def check_model(self, sm, observation, enabled, sha):
    observation.write_bytes(dumps(dict(packet(), model=sha)))
    for actual in (sha, '', N16 if sha != N16 else SPRINGBOCK):
      sm['modelV2'].meta.cutinModelSha256 = actual
      for cruise, elapsed in ((False, 0.04), (True, 0.04), (True, 0.0499), (True, 0.05), (True, 0.06)):
        sm['carControl'].longActive = cruise
        sm['modelV2'].modelExecutionTime = elapsed
        c = Consumer(observation, enabled)
        planner = NS(
          output_a_target=0.1,
          CP=NS(openpilotLongitudinalControl=True),
          mpc=NS(t_follow=1.2),
          dt=0.05,
          a_desired=0.1,
          output_v_target_now=18.0,
          output_j_target_now=0.0,
          coasting_target=0.0,
          coasting=NS(reset=lambda: None),
        )
        value = c.apply(planner, sm, False, NS(comfort_brake=2.5, stop_distance=6.0), lambda: 1_060_000_000)
        allowed = actual == sha and cruise and elapsed < 0.05
        if actual != sha:
          self.assertEqual(value['reason'], 'model_mismatch')
        self.assertEqual(value['applied'], allowed)
        self.assertEqual(c.faults, 0)
        self.assertEqual(planner.output_a_target < 0.1, allowed)

  def test_cereal_identity_follows_output_owner_including_same_frame_fallback(self):
    from openpilot.common.sidevision_split import output_sha256
    from openpilot.selfdrive.modeld.cheddar_model import CheddarModelState

    remote = NS(active=True, client=NS(jetson=True, spec=NS(sha256=SPRINGBOCK)))
    self.assertEqual(output_sha256(remote, False), SPRINGBOCK)
    remote.client.spec.sha256 = 'f' * 64
    self.assertEqual(output_sha256(remote, False), '')
    remote.client.spec.sha256 = SPRINGBOCK
    remote.client.jetson = False
    self.assertEqual(output_sha256(remote, False), '')
    remote.active, remote.client.jetson = False, True
    self.assertEqual(output_sha256(remote, False), '')
    self.assertEqual(output_sha256(CheddarModelState, 'scarab'), SCARAB)
    self.assertEqual(output_sha256(CheddarModelState, False), '')
    self.assertEqual(output_sha256(NS(), 'scarab'), '')
    cd = NS(model_sha256=CD210)
    self.assertEqual(output_sha256(cd, 'cd210'), CD210)
    self.assertEqual(output_sha256(cd, 'scarab'), '')  # failed Scarab boot
    self.assertEqual(output_sha256(cd, None), '')  # automatic fallback
    self.assertEqual(output_sha256(CheddarModelState, 'cd210'), '')
    self.assertEqual(output_sha256(NS(), 'cd210'), '')
    for sha in LOCAL_MODELS:
      remote.active = True
      remote.client.spec.sha256 = sha
      self.assertEqual(output_sha256(remote, None), '')

  def test_active_model_uses_cereal_and_current_jetson_status(self):
    event = log.Event.new_message()
    frame = event.init('modelV2')
    for sha in MODEL_NAMES:
      frame.meta.cutinModelSha256 = sha
      host = dict(state='ready', updated=50., transport='usb', sha256=N16 if sha in LOCAL_MODELS else sha,
                  peer=dict(carrot_host='jetson', backend='trt'))
      status = dict(active=True, updated=50., sha256=sha)
      with patch.object(Path, 'read_bytes', side_effect=[dumps(host), dumps(status)]) as files:
        self.assertEqual(comma_module.active_model(50.1, frame), sha)
        self.assertEqual(files.call_count, 1 if sha in LOCAL_MODELS else 2)
      frame.meta.cutinModelSha256 = ''
      with patch.object(Path, 'read_bytes') as files:
        self.assertIsNone(comma_module.active_model(50.1, frame))
        files.assert_not_called()

  def test_n16_default_and_noo_inputs(self):
    from openpilot.common import big_model_catalog as models

    self.assertEqual(models.DEFAULT, 'n16')
    self.assertTrue(models.noo('n16'))


if __name__ == '__main__':
  unittest.main()
