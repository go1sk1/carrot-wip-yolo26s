"""Exercise the real planner update with a deterministic native MPC trajectory."""
import ast
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from test_track import cycle, setup as track_runtime  # noqa: F401 -- shared pytest fixture
from openpilot.selfdrive.modeld.sidevision_track.control import LongitudinalAssist

ROOT = Path(__file__).resolve().parents[2]


def planner_functions(now):
  path = ROOT/'openpilot/selfdrive/controls/lib/longitudinal_planner.py'
  tree = ast.parse(path.read_text(encoding='utf-8'))
  cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'LongitudinalPlanner')
  functions = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in ('update', 'apply_sidevision_track')]
  times = np.linspace(0., 10., 33)
  namespace = {'np': np, 'CV': SimpleNamespace(KPH_TO_MS=1/3.6), 'V_CRUISE_MAX': 145., 'V_CRUISE_UNSET': 255.,
    'LongCtrlState': SimpleNamespace(off='off'), 'ACCEL_MIN': -3., 'ACCEL_MAX': 2., 'A_CRUISE_MIN': -2., 'DT_MDL': .05,
    'CONTROL_N_T_IDX': times[:17], 'T_IDXS_MPC': times, 'STOP_BUFFER': 1.,
    'get_future_curvature': lambda *args: 0., 'limit_accel_in_turns': lambda *args, **kwargs: [-2., 2.],
    'get_cutin_predecel_accel_limit': lambda *args: None, 'apply_cutin_predecel_accel_limit': lambda *args: args[0],
    'get_accel_from_plan': lambda *args, **kwargs: (1., False, 5., 5.), 'get_stopping_speed': lambda *args: .05,
    'get_lead_preview_request': lambda *args, **kwargs: SimpleNamespace(offset_s=0., lead_accel_signal=0.),
    'rate_limit_preview': lambda *args: 0., 'clip_preview_offset': lambda *args: 0., 'apply_preview_target': lambda *args: args[0],
    'track_clock_ns': lambda: now}
  exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), 'exec'), namespace)
  return namespace


def planner_setup(model, sm, now, mode):
  sm['modelV2'] = model
  cs = sm['carState']
  cs.vCruise, cs.vCluRatio = cs.vEgo*3.6, 1.
  sm['selfdriveState'].experimentalMode = mode == 'blended'
  sm['selfdriveState'].personality = 1
  sm['carControl'].orientationNED = []
  sm['controlsState'] = SimpleNamespace(longControlState='pid', forceDecel=False, desiredCurvature=0., curvature=0.)
  lead = SimpleNamespace(status=False, radar=False, radarTrackId=-1, aLeadK=0.)
  sm['radarState'] = SimpleNamespace(leadOne=lead, leadTwo=lead)
  ns = planner_functions(now)
  planner = SimpleNamespace(CP=SimpleNamespace(openpilotLongitudinalControl=True), dt=.05,
    coasting_param_time=0., vCluRatio=1., reset_decel_timer=0, a_desired=0., is_vw_meb=False,
    output_should_stop=False, lead_preview=0., tesla_traffic_decision=None,
    sidevision_track=LongitudinalAssist(), coasting_target=0.,
    coasting=SimpleNamespace(reset=lambda: None), params=SimpleNamespace(get_float=lambda *args: 0.),
    v_desired_filter=SimpleNamespace(x=cs.vEgo, update=lambda value: value),
    parse_model=lambda *args: (0., 0., 0., 0., 1.), update_lead_tracks=lambda *args: (0, 0),
    mpc=SimpleNamespace(source='cruise', v_solution=np.full(33, cs.vEgo), a_solution=np.zeros(33), j_solution=np.zeros(32),
      crash_cnt=0, set_accel_limits=lambda *args: None, set_cur_state=lambda *args: None, update=lambda *args, **kwargs: None))
  planner.apply_sidevision_track = MethodType(ns['apply_sidevision_track'], planner)
  planner.update_coasting = lambda *args: None
  planner.apply_signal_stop_prepare = lambda *args: None
  planner.apply_signal_start_guard = lambda *args: None
  carrot = SimpleNamespace(update=lambda *args: cs.vCruise, mode=mode, soft_hold_active=False, get_carrot_accel=lambda *args: 2.,
    leadAccelResponse=0, lane_change_active=False, jerk_factor=1., aChangeCostStarting=1., myDrivingMode=1)
  return planner, carrot, ns


@pytest.mark.parametrize('guidance', ['atc', 'noo', 'atc_noo'])
@pytest.mark.parametrize('speed', [5., 12.5])
@pytest.mark.parametrize('mode,mpc,model_accel,expected', [
  ('acc', -1., .5, -1.), ('blended', -1., .5, -1.),
  ('acc', .5, -1.5, .5), ('blended', .5, -1.5, -1.5),
])
def test_guided_speed_cap_follows_native_selection_and_preserves_stronger_braking(track_runtime, guidance, speed, mode, mpc, model_accel, expected):  # noqa: F811
  from test_turn_guidance import sample
  for i in range(3):
    model, sm, now, _ = sample(track_runtime, i, mode=guidance, kind='both', speed=speed)
  assert model.sidevisionTrack.lateralActive == (speed <= 35./3.6)
  assert model.sidevisionTrack.longitudinalActive == (speed == 12.5)
  model.action.desiredAcceleration = model_accel
  planner, carrot, ns = planner_setup(model, sm, now, mode)
  # The curve request is applied after the native MPC / model selection.
  ns['get_accel_from_plan'] = lambda *args, **kwargs: (mpc, False, speed, speed)
  ns['update'](planner, sm, carrot)
  report = planner.sidevision_track.application.value
  assert report['nativeValue'] == pytest.approx(expected)
  assert report['requested'] == (speed == 12.5)
  assert report['applied'] == (speed == 12.5 and expected > 0)
  assert report['finalValue'] == planner.output_a_target == pytest.approx(min(expected, -.025) if speed == 12.5 else expected)


@pytest.mark.parametrize('mode', ('acc', 'blended'))
@pytest.mark.parametrize('stronger_braking', (False, True))
def test_real_mode_pipeline_cannot_erase_yolo_cap_or_weaken_native_braking(track_runtime, mode, stronger_braking):  # noqa: F811 -- shared pytest fixture
  for i in range(4):
    model, sm, now, _ = cycle(track_runtime, i, object_y=2.5-i*.2)
  assert model.sidevisionTrack.longitudinalActive
  cs = sm['carState']
  planner, carrot, ns = planner_setup(model, sm, now, mode)

  def coasting(*args):
    planner.coasting_target = 1.
    planner.output_a_target = 1.2

  def signal_guard(*args):
    if stronger_braking:
      planner.output_a_target = -3.
      planner.output_should_stop = True

  planner.update_coasting = coasting
  planner.apply_signal_start_guard = signal_guard
  ns['update'](planner, sm, carrot)
  assert planner.output_a_target == pytest.approx(-3. if stronger_braking else -.025)
  if stronger_braking:
    assert planner.output_should_stop
  else:
    assert planner.coasting_target == 0.
  # Feed the final planner target into the actual LongControl.update method.
  # Deterministic PID replaces only the actuator tuning, not the control routing.
  path = ROOT/'openpilot/selfdrive/controls/lib/longcontrol.py'
  cls = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n, ast.ClassDef) and n.name == 'LongControl')
  update = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'update')
  states = SimpleNamespace(off=0, stopping=1, starting=2, pid=3)
  namespace = {'np': np, 'LongCtrlState': states, 'long_control_state_trans': lambda *args: states.pid}
  exec(compile(ast.Module(body=[update], type_ignores=[]), str(path), 'exec'), namespace)
  controller = SimpleNamespace(readParamCount=0, CP=SimpleNamespace(openpilotLongitudinalControl=True),
    pid=SimpleNamespace(i=0., update=lambda *args, **kwargs: kwargs['feedforward']),
    coasting=SimpleNamespace(reset=lambda: None), stopping_accel=-.5, use_accel_pid=False,
    long_control_state=states.pid, last_output_accel=0.)
  plan = SimpleNamespace(aTarget=planner.output_a_target, vTargetNow=planner.output_v_target_now,
    jTargetNow=planner.output_j_target_now, shouldStop=planner.output_should_stop, cruiseCoastingTarget=0., cruiseCoastingPercent=0)
  actual, target, _ = namespace['update'](controller, True, cs, plan, [-4., 2.], 0., sm['radarState'])
  assert actual == target == planner.output_a_target
