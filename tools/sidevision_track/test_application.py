"""Control-target telemetry, real consumer integration and rlog serialization."""

import ast
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_track import BASE, Subscriber, native_model, vehicle

from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache, ApplicationMetrics
from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist, LongitudinalAssist

ROOT = Path(__file__).resolve().parents[2]


def inputs():
  model = native_model(BASE, 0.01)
  model.sidevisionTrack = {
    'active': True,
    'lateralActive': True,
    'longitudinalActive': True,
    'curvatureDelta': 0.001,
    'accelerationLimit': -0.5,
    'sourceFrameId': 9,
    'sourceTimestampNs': BASE,
    'decisionMonoTime': BASE + 50_000_000,
    'validUntilNs': BASE + 200_000_000,
    'reason': 'confirmed_cutin',
    'sessionId': 'session-a',
  }
  return model, vehicle(10.0)


def capture(metrics, model, cs, now, before=0.01, after=0.011):
  metrics.capture(model, cs, now, before=before, after=after, requested_active=True, requested_value=0.001, active=True, healthy=True, dt=0.01)


def test_session_counters_count_held_targets_and_preserve_completed_summary():
  model, cs = inputs()
  metrics = ApplicationMetrics('lateral')
  for i in range(101):
    capture(metrics, model, cs, BASE + i * 10_000_000, after=0.011 if i < 100 else 0.01)
  value = metrics.value
  assert value['appliedSeconds'] == pytest.approx(1.0)
  assert value['observedSeconds'] == pytest.approx(1.0)
  assert value['appliedSampleCount'] == 100
  assert value['peakAbsDelta'] == pytest.approx(0.001)
  assert not value['applied'] and value['deltaValue'] == 0.0
  model.sidevisionTrack.sessionId = ''
  capture(metrics, model, cs, BASE + 1_010_000_000, after=0.01)
  assert metrics.value['summarySessionId'] == 'session-a' and metrics.value['appliedSeconds'] == pytest.approx(1.0)
  model.sidevisionTrack.sessionId = 'session-b'
  capture(metrics, model, cs, BASE + 1_020_000_000)
  assert metrics.value['summarySessionId'] == 'session-b' and metrics.value['appliedSeconds'] == 0.0
  assert metrics.value['sampleCount'] == 1


def test_sampling_gap_is_not_fabricated_as_intervention_time():
  model, cs = inputs()
  metrics = ApplicationMetrics('lateral')
  capture(metrics, model, cs, BASE)
  capture(metrics, model, cs, BASE + 2_000_000_000)
  assert metrics.value['observedSeconds'] == metrics.value['appliedSeconds'] == 0.0


def test_invalid_values_cannot_be_reported_as_applied():
  model, cs = inputs()
  metrics = ApplicationMetrics('longitudinal')
  capture(metrics, model, cs, BASE, before=float('nan'), after=-0.5)
  assert not metrics.value['valid'] and not metrics.value['applied']


def lateral_pipeline():
  file = ROOT / 'openpilot/selfdrive/controls/controlsd.py'
  cls = next(n for n in ast.parse(file.read_text(encoding="utf-8")).body if isinstance(n, ast.ClassDef) and n.name == 'Controls')
  method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'state_control')
  first = next(
    i for i, n in enumerate(method.body) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'native_target_curvature' for t in n.targets)
  )
  last = next(
    i
    for i, n in enumerate(method.body[first:], first)
    if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call) and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'capture'
  )
  helper = ROOT / 'openpilot/selfdrive/controls/lib/drive_helpers.py'
  nodes = [n for n in ast.parse(helper.read_text(encoding="utf-8")).body if isinstance(n, ast.FunctionDef) and n.name in ('clip_curvature', 'clamp')]
  ns = {
    'np': np,
    'MIN_SPEED': 1.0,
    'MAX_CURVATURE': 0.2,
    'ACCELERATION_DUE_TO_GRAVITY': 9.81,
    'MAX_LATERAL_JERK': 5.0,
    'MAX_LATERAL_ACCEL_NO_ROLL': 3.0,
    'MAX_LATERAL_ACCEL_NO_ROLL_LOW_SPEED': 4.5,
    'DT_CTRL': 0.01,
    'lateral_enabled': False,
  }
  exec(compile(ast.Module(body=nodes, type_ignores=[]), str(helper), 'exec'), ns)
  return compile(ast.Module(body=method.body[first : last + 1], type_ignores=[]), str(file), 'exec'), ns


@pytest.mark.parametrize('speed', (0.0, 5.0, 15.0, 30.0, 50.0))
@pytest.mark.parametrize('native', (-0.01, 0.01))
def test_real_lateral_consumer_logs_post_limit_delta_without_changing_control(speed, native):
  model, cs = inputs()
  model.action.desiredCurvature = native
  cs.vEgo = speed
  code, ns = lateral_pipeline()
  reference = LateralAssist()
  tested = LateralAssist()
  previous = 0.0
  for i in range(10):
    now = BASE + 50_000_000 + i * 10_000_000
    assisted = reference.apply(native, model, cs, now, active=True, healthy=True, dt=0.01)
    expected = ns['clip_curvature'](speed, previous, assisted, 0.0)[0]
    baseline = ns['clip_curvature'](speed, previous, native, 0.0)[0]
    holder = SimpleNamespace(sidevision_track=tested, desired_curvature=previous, sm=Subscriber(BASE, cs))
    ns.update(
      self=holder,
      model_v2=model,
      CS=cs,
      CC=SimpleNamespace(latActive=True),
      lp=SimpleNamespace(roll=0.0),
      new_desired_curvature=native,
      track_clock_ns=lambda now=now: now,
    )
    exec(code, ns)
    assert holder.desired_curvature == expected
    assert tested.application.value['nativeValue'] == baseline
    assert tested.application.value['finalValue'] == expected
    assert tested.application.value['deltaValue'] == expected - baseline
    assert tested.application.value['lateralAccelerationDelta'] == (expected - baseline) * speed * speed
    previous = expected


def test_gas_is_only_a_longitudinal_override_in_target_telemetry():
  model, cs = inputs()
  cs.gasPressed = True
  for axis, expected in [('lateral', 'native_limits_or_no_increment'), ('longitudinal', 'driver_override')]:
    metrics = ApplicationMetrics(axis)
    capture(metrics, model, cs, BASE+100_000_000, after=.01)
    assert metrics.value['reason'] == expected
    assert not metrics.value['applied']


def test_native_limit_can_erase_a_request_and_is_not_counted_as_intervention():
  model, cs = inputs()
  code, ns = lateral_pipeline()
  assist = LateralAssist()
  ns.update(
    self=SimpleNamespace(sidevision_track=assist, desired_curvature=-0.05, sm=Subscriber(BASE, cs)),
    model_v2=model,
    CS=cs,
    CC=SimpleNamespace(latActive=True),
    lp=SimpleNamespace(roll=0.0),
    new_desired_curvature=0.01,
    track_clock_ns=lambda: BASE + 50_000_000,
  )
  exec(code, ns)
  assert assist.application.value['requested'] and not assist.application.value['applied']
  assert assist.application.value['deltaValue'] == 0.0


@pytest.mark.parametrize('service', ('controlsState', 'longitudinalPlan'))
def test_actual_publishers_persist_values_and_identity_in_rlog_event(service):
  model, cs = inputs()
  axis = 'lateral' if service == 'controlsState' else 'longitudinal'
  metrics = ApplicationMetrics(axis)
  capture(metrics, model, cs, BASE + 50_000_000)
  file = ROOT / ('openpilot/selfdrive/controls/controlsd.py' if axis == 'lateral' else 'openpilot/selfdrive/controls/lib/longitudinal_planner.py')
  cls = next(
    n
    for n in ast.parse(file.read_text(encoding="utf-8")).body
    if isinstance(n, ast.ClassDef) and n.name == ('Controls' if axis == 'lateral' else 'LongitudinalPlanner')
  )
  method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'publish')
  assignment = next(
    n for n in method.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == 'sidevisionApplication' for t in n.targets)
  )
  event = log.Event.new_message()
  builder = event.init(service)
  ns = {'self': SimpleNamespace(sidevision_track=SimpleNamespace(application=metrics)), 'cs': builder, 'longitudinalPlan': builder}
  exec(compile(ast.Module(body=[assignment], type_ignores=[]), str(file), 'exec'), ns)
  with log.Event.from_bytes(event.to_bytes()) as saved:
    value = getattr(saved, service).sidevisionApplication.to_dict()
    assert value == metrics.value
    assert value['sourceFrameId'] == 9 and value['sessionId'] == 'session-a'


def test_simultaneous_errors_preserved_across_polls_and_status_stays_bounded():
  import importlib.util
  import json
  spec = importlib.util.spec_from_file_location('health_api', ROOT/'openpilot/selfdrive/carrot/server/features/sidevision_track.py')
  api = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(api)

  cache = ApplicationCache()
  errors = [log.OnroadEvent.new_message(name=name, softDisable=True, noEntry=True)
            for name in ('commIssue', 'locationdTemporaryError')]
  cache.observe_health('onroadEvents', 100, True, errors)
  cache.observe_health('onroadEvents', 120, True, errors)
  cache.observe_health('onroadEvents', 130, True, [])
  status = cache.health_snapshot(150)
  assert status['events']['codes'] == []
  fault, = status['recent_events']
  assert fault['codes'] == ['commIssue/softDisable', 'locationdTemporaryError/softDisable']
  assert 'recent_events' not in cache.health_snapshot(600_000_000_300)
  status['recent_events'] = [fault]*12
  packet = {'armed': True, 'previous': 'a'*15500, 'comma_status': status}
  raw = api.status_bytes(packet)
  assert len(raw) <= 16384 and json.loads(raw)['comma_status']['history_trimmed']
  assert len(status['recent_events']) == 12
  packet['previous'] = 'a'*16300
  assert json.loads(api.status_bytes(packet)) == {'armed': True, 'previous': packet['previous']}


def test_pose_error_survives_recovery_without_polluting_control_samples():
  cache = ApplicationCache()
  before = cache.snapshot(300)
  odom = log.CameraOdometry.new_message(frameId=123)
  pose = log.LivePose.new_message(inputsOK=False, sensorsOK=True, posenetOK=True)
  cache.observe_health('cameraOdometry', 100, False, odom)
  cache.observe_health('livePose', 101, True, pose)
  cache.observe_health('livePose', 102, True, pose)
  pose.inputsOK = True
  odom.frameId = 124
  cache.observe_health('cameraOdometry', 200, True, odom)
  cache.observe_health('livePose', 201, True, pose)
  health = cache.health_snapshot(300)
  assert health['pose']['inputs_ok'] and health['odometry']['valid']
  odom_error, pose_error = health['recent_pose_faults']
  assert odom_error['frame_id'] == 123 and not odom_error['valid']
  assert not pose_error['inputs_ok'] and pose_error['sensors_ok'] and pose_error['posenet_ok']
  assert 'recent_pose_faults' not in cache.health_snapshot(600_000_000_300)
  assert before == cache.snapshot(300)


def test_handoff_codes_are_bounded_and_separate_from_camera_outcomes():
  cache = ApplicationCache()
  state = log.SelfdriveState.new_message(enabled=True, state='enabled')
  cache.observe_selfdrive(10, True, state)
  state.alertType = 'commIssue/softDisable'
  state.alertStatus = 'critical'
  state.state = 'softDisabling'
  cache.observe_selfdrive(20, True, state)
  cache.observe_selfdrive(30, True, state)
  state.enabled = False
  state.state = 'disabled'
  cache.observe_selfdrive(40, True, state)
  rows = cache.health_snapshot(50)['recent_handoffs']
  assert [r['mono_ns'] for r in rows] == [20, 40]
  assert rows[0]['alert_type'] == 'commIssue/softDisable' and rows[0]['soft_disabling'] and rows[1]['disabled']
  state.alertType = 'not an alert code'
  cache.observe_selfdrive(60, True, state)
  assert cache.health_snapshot(100)['recent_handoffs'][-1]['alert_type'] == ''
  assert 'recent_handoffs' not in cache.health_snapshot(600_000_000_100)
  for i in range(20):
    state.enabled = i % 2 == 0
    cache.observe_selfdrive(100+i, True, state)
  assert len(cache.health_snapshot(200)['recent_handoffs']) == 8


def test_can_and_onroad_event_status_expires_without_affecting_control_snapshot():
  cache = ApplicationCache()
  orig = cache.snapshot(100)
  event = log.OnroadEvent.new_message(name='canError', immediateDisable=True, noEntry=True)
  cache.observe_health('onroadEvents', 50, True, [event])
  cache.observe_health('carState', 60, False, SimpleNamespace(canValid=False, canTimeout=True))
  report = cache.health_snapshot(100)
  assert report['events']['codes'] == ['canError/immediateDisable'] and report['events']['fresh']
  assert not report['can']['fresh'] and report['can']['timeout']
  assert not cache.health_snapshot(3_000_000_000)['events']['fresh']
  assert set(cache.health_snapshot(11_000_000_000)) == {'recent_events', 'recent_can_faults'}
  assert cache.health_snapshot(601_000_000_000) == {}
  assert cache.snapshot(100) == orig


def test_cache_refuses_missing_old_invalid_and_stale_messages():
  model, cs = inputs()
  metrics = ApplicationMetrics('lateral')
  capture(metrics, model, cs, BASE + 50_000_000)
  cache = ApplicationCache()
  assert not cache.snapshot(BASE)['lateral']['fresh']
  cache.add('lateral', BASE + 51_000_000, True, metrics.value)
  assert cache.snapshot(BASE + 100_000_000)['lateral']['fresh']
  assert not cache.snapshot(BASE + 900_000_000)['lateral']['fresh']
  cache.add('lateral', BASE + 51_000_000, False, metrics.value)
  assert not cache.snapshot(BASE + 100_000_000)['lateral']['fresh']
  cache.add('lateral', BASE + 51_000_000, True, {})
  assert not cache.snapshot(BASE + 100_000_000)['lateral']['fresh']


def test_fresh_frames_match_baseline_with_pedal_only_on_speed_axis():
  source = subprocess.check_output(['git', 'show', 'HEAD:openpilot/selfdrive/modeld/sidevision_track/control.py'], cwd=ROOT, text=True)
  ns = {'__name__': 'baseline_control', '__package__': 'openpilot.selfdrive.modeld.sidevision_track'}
  exec(compile(source, 'baseline_control.py', 'exec'), ns)
  model, cs = inputs()
  rng = np.random.default_rng(31)
  old_lat, lat = ns['LateralAssist'](), LateralAssist()
  old_lon, lon = ns['LongitudinalAssist'](), LongitudinalAssist()
  for i in range(150):
    # Advance both clocks. A speed request on a frame older than a pedal
    # press is intentionally ineligible and tested separately on release.
    stamp = BASE + i * 500_000_000
    model.timestampEof = stamp + 50_000_000
    track = model.sidevisionTrack
    track.sourceTimestampNs = stamp
    track.decisionMonoTime = stamp + 50_000_000
    track.validUntilNs = stamp + 200_000_000
    cs.vEgo = float(rng.uniform(0, 55))
    cs.brakePressed = i % 11 == 0
    cs.steeringPressed = i % 13 == 0
    now = stamp + int(rng.uniform(0, 0.4) * 1e9)
    native = float(rng.uniform(-0.03, 0.03))
    kwargs = {'active': i % 3 != 0, 'healthy': i % 5 != 0, 'dt': 0.01}
    cs.gasPressed = False
    reference = old_lat.apply(native, model, cs, now, **kwargs)
    cs.gasPressed = i % 7 == 0
    assert lat.apply(native, model, cs, now, **kwargs) == reference
    speed_result = lon.apply(native, model, cs, now, **kwargs)
    assert speed_result == old_lon.apply(native, model, cs, now, **kwargs)
    if cs.gasPressed:
      assert speed_result == (native, False)


@pytest.mark.parametrize('model_first', [True, False])
def test_invalid_odometry_only_joins_model_timing_on_exact_camera_identity(model_first):
  cache = ApplicationCache()
  before = cache.snapshot(BASE)
  model = log.ModelDataV2.new_message(frameId=52809, timestampEof=BASE, frameDropPerc=0., modelExecutionTime=.068)
  cache.observe_model(model, True)
  model.frameId = 52811
  model.timestampEof += 100_000_000
  model.modelExecutionTime = .039
  model.frameDropPerc = .495
  odom = log.CameraOdometry.new_message(frameId=model.frameId, timestampEof=model.timestampEof)
  if model_first:
    cache.observe_model(model, True)
  cache.observe_health('cameraOdometry', BASE+150_000_000, False, odom)
  if not model_first:
    cache.observe_model(model, True)
  stamp = BASE+200_000_000
  cache.observe_health('cameraOdometry', stamp, True, odom)
  odom.timestampEof += 1
  cache.observe_health('cameraOdometry', stamp+1, False, odom)
  first, other = cache.health_snapshot(stamp+2)['recent_pose_faults']
  assert not first['valid'] and first['model_valid'] and first['model_ms'] == 39
  assert first['previous_model_frame_id'] == 52809 and first['previous_model_ms'] == 68
  assert first['model_eof_interval_ms'] == 100 and first['model_drop_percent'] == .495
  assert 'model_ms' not in other and 'model_ms' not in cache.health_snapshot(stamp+2)['odometry']
  assert cache.snapshot(BASE) == before


def test_transient_vehicle_and_radar_can_faults_do_not_merge_or_repeat():
  cache = ApplicationCache()
  vehicle_state = SimpleNamespace(canValid=False, canTimeout=False)
  radar = log.RadarState.new_message()
  radar.radarErrors.canError = True
  for stamp in (BASE, BASE+10_000_000):
    cache.observe_health('carState', stamp, False, vehicle_state)
    cache.observe_health('radarState', stamp+1, False, radar)
  radar.radarErrors.canError = False
  vehicle_state.canValid = True
  cache.observe_health('radarState', BASE+20_000_000, True, radar)
  cache.observe_health('carState', BASE+20_000_000, True, vehicle_state)
  data = cache.health_snapshot(BASE+30_000_000)
  assert data['can']['can_valid']
  car_fault, radar_fault = data['recent_can_faults']
  assert car_fault['source'] == 'carState' and not car_fault['can_valid'] and not car_fault['timeout']
  assert radar_fault['source'] == 'radarState' and radar_fault['radar_can_error']
  assert 'recent_can_faults' not in cache.health_snapshot(BASE+601_000_000_000)
