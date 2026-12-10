"""Control-target telemetry, real consumer integration and rlog serialization."""

import ast
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_track import BASE, native_model, vehicle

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
    holder = SimpleNamespace(sidevision_track=tested, desired_curvature=previous, sm=SimpleNamespace(all_checks=lambda _: True))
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


def test_native_limit_can_erase_a_request_and_is_not_counted_as_intervention():
  model, cs = inputs()
  code, ns = lateral_pipeline()
  assist = LateralAssist()
  ns.update(
    self=SimpleNamespace(sidevision_track=assist, desired_curvature=-0.05, sm=SimpleNamespace(all_checks=lambda _: True)),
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


def test_existing_control_outputs_are_identical_to_parent_across_gates():
  source = subprocess.check_output(['git', 'show', 'HEAD:openpilot/selfdrive/modeld/sidevision_track/control.py'], cwd=ROOT, text=True)
  ns = {'__name__': 'baseline_control', '__package__': 'openpilot.selfdrive.modeld.sidevision_track'}
  exec(compile(source, 'baseline_control.py', 'exec'), ns)
  model, cs = inputs()
  rng = np.random.default_rng(31)
  old_lat, lat = ns['LateralAssist'](), LateralAssist()
  old_lon, lon = ns['LongitudinalAssist'](), LongitudinalAssist()
  for i in range(150):
    cs.vEgo = float(rng.uniform(0, 55))
    cs.gasPressed = i % 7 == 0
    cs.brakePressed = i % 11 == 0
    cs.steeringPressed = i % 13 == 0
    now = BASE + int(rng.uniform(0, 0.4) * 1e9)
    native = float(rng.uniform(-0.03, 0.03))
    kwargs = {'active': i % 3 != 0, 'healthy': i % 5 != 0, 'dt': 0.01}
    assert lat.apply(native, model, cs, now, **kwargs) == old_lat.apply(native, model, cs, now, **kwargs)
    assert lon.apply(native, model, cs, now, **kwargs) == old_lon.apply(native, model, cs, now, **kwargs)
