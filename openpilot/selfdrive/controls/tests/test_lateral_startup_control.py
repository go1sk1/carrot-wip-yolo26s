import ast
import math
from functools import partial
from numbers import Number
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.cereal import car, log
from openpilot.common.realtime import DT_CTRL
from openpilot.common.constants import CV
from openpilot.selfdrive.car.voice_indicator import set_lane_change_blinkers
from openpilot.selfdrive.selfdrived.vehicle_faults import inhibit_faulted_controls
from opendbc.car.vehicle_model import VehicleModel
from opendbc.car.interfaces import CarInterfaceBase
from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature, get_lag_adjusted_curvature, laneless_curvature_smooth_tau
from openpilot.selfdrive.controls.lib.latcontrol import MIN_LATERAL_CONTROL_SPEED
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.lateral_readiness import LateralStartupGate, lateral_vehicle_parameters
from openpilot.selfdrive.controls.lib.steer_ratio import resolve_vehicle_model_steer_ratio
from openpilot.selfdrive.controls.tests.test_lateral_readiness import Messages
from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist

TRACK_NOW = 1_000_000_000


def control_fixture():
  # Execute the complete production state_control and actual torque controller,
  # replacing only IPC/settings, the longitudinal loop and hardware construction.
  path = Path(__file__).parents[1] / 'controlsd.py'
  tree = ast.parse(path.read_text(encoding='utf8'))
  cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Controls')
  names = {'lateral_control_allowed', 'state_control'}
  nodes = [n for n in tree.body + cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
  ns = {'math': math, 'np': np, 'Number': Number, 'car': car, 'DT_CTRL': DT_CTRL, 'CV': CV,
        'MIN_LATERAL_CONTROL_SPEED': MIN_LATERAL_CONTROL_SPEED, 'LaneChangeState': log.LaneChangeState,
        'LaneChangeDirection': log.LaneChangeDirection, 'ACTUATOR_FIELDS': tuple(car.CarControl.Actuators.schema.fields),
        'clip_curvature': clip_curvature, 'get_lag_adjusted_curvature': get_lag_adjusted_curvature,
        'laneless_curvature_smooth_tau': laneless_curvature_smooth_tau,
        'resolve_vehicle_model_steer_ratio': resolve_vehicle_model_steer_ratio,
        'lateral_vehicle_parameters': lateral_vehicle_parameters, 'track_clock_ns': lambda: TRACK_NOW,
        'set_lane_change_blinkers': set_lane_change_blinkers,
        'inhibit_faulted_controls': inhibit_faulted_controls,
        'cloudlog': NS(error=lambda msg: pytest.fail(msg))}
  exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
  cp = car.CarParams.new_message(brand='hyundai', steerRatio=12.81, wheelbase=2.84, mass=1600,
                                 rotationalInertia=2700, centerToFront=1.136,
                                 tireStiffnessFront=100000, tireStiffnessRear=100000)
  torque = cp.lateralTuning.init('torque')
  torque.kp = 1.0
  torque.ki = 0.1
  torque.kf = 1.0
  torque.latAccelFactor = 2.963873863
  torque.friction = 0.07813665
  torque.useSteeringAngle = True
  cp = cp.as_reader()
  ci = NS(use_nnff=False, use_nnff_lite=False,
          torque_from_lateral_accel=lambda: partial(CarInterfaceBase.torque_from_lateral_accel_linear, None),
          get_pid_accel_limits=lambda *args: (-3.0, 2.0))
  sm = Messages()
  sm.update(longitudinalPlan=NS(), radarState=NS(), carrotMan=NS(vTurnSpeed=100), liveDelay=NS(lateralDelay=0.1))
  sm.frame = 1
  sm.recv_frame = {'longitudinalPlan': 1}
  sm['carState'].gearShifter = 'drive'
  sm['carState'].latEnabled = True
  settings = {'AlwaysLateral': True, 'SteerRatioRate': 88, 'CustomSR': 0, 'LatSmoothSec': 13}
  params = NS(get_float=lambda k: float(settings.get(k, 0)), get_int=lambda k: int(settings.get(k, 0)),
              get_bool=lambda k: bool(settings.get(k, False)))
  with pytest.MonkeyPatch.context() as patch:
    patch.setattr('openpilot.selfdrive.controls.lib.latcontrol_torque.Params', lambda: params)
    lac = LatControlTorque(cp, ci)
  control = NS(CP=cp, CI=ci, sm=sm, params=params, VM=VehicleModel(cp), LaC=lac, sidevision_track=LateralAssist(),
               LoC=NS(reset=lambda: None, update=lambda *args: (0.0, 0.0, 0.0), long_control_state='off'),
               carrot_controls=NS(lat_suspend_control=lambda cs, active: active), is_vw_meb=False,
               desired_curvature=0.0, lateral_startup=LateralStartupGate(), lateral_started=False,
               steer_limited_by_safety=False)
  return control, lambda: ns['state_control'](control)


@pytest.mark.parametrize('fault', ['pandaCanFault', 'stockSccFault'])
def test_confirmed_vehicle_fault_blocks_always_lateral_in_full_control_loop(fault):
  control, step = control_fixture()
  control.sm['selfdriveState'].enabled = control.sm['selfdriveState'].active = True
  step()
  control.sm['onroadEvents'] = [log.OnroadEvent.new_message(name=fault)]
  cc, _ = step()
  assert not cc.enabled and not cc.latActive and not cc.longActive
  assert cc.actuators.torque == 0


@pytest.mark.parametrize('enabled', [False, True])
def test_full_control_loop_waits_only_for_first_readiness(enabled):
  control, step = control_fixture()
  sm = control.sm
  sm['selfdriveState'].enabled = sm['selfdriveState'].active = enabled
  live = sm['liveParameters']
  sm['liveParameters'] = log.LiveParametersData.new_message()
  sm.seen['liveParameters'] = sm.seen['modelV2'] = False
  for _ in range(1500):  # longer than either initialization timeout
    cc, state = step()
    assert not cc.latActive and cc.actuators.torque == 0
    assert control.VM.sR == pytest.approx(12.81 * 0.88, rel=1e-6)
    assert abs(control.curvature) < 0.01
  sm['liveParameters'] = live
  sm.seen['liveParameters'] = sm.seen['modelV2'] = True
  control.desired_curvature = -0.15  # previous geometry/activation must not leak through
  cc, state = step()
  assert cc.latActive
  assert math.isfinite(cc.actuators.torque)
  assert abs(cc.actuators.curvature - control.curvature) < 0.001
  control.LaC.pid.i = 0.8
  sm.alive['modelV2'] = False
  cc, state = step()
  assert cc.latActive and control.LaC.pid.i > 0.7
  # Neither disengagement nor later invalidity rearms startup or nominal fallback.
  sm['carState'].latEnabled = False
  sm.valid['liveParameters'] = False
  live.steerRatio = 15.5
  cc, _ = step()
  assert not cc.latActive
  assert control.VM.sR == pytest.approx(15.5 * 0.88, rel=1e-6)
  assert control.LaC.pid.i > 0.7
  sm['carState'].latEnabled = True
  control.desired_curvature = 0.01
  cc, _ = step()
  assert cc.latActive and control.lateral_startup.ready
  assert cc.actuators.curvature > 0.005  # no new measured-curvature reset on reengagement


@pytest.mark.parametrize('sign', [-1, 1])
def test_gas_keeps_only_engaged_sidevision_steering_with_always_lateral(sign):
  control, step = control_fixture()
  sm = control.sm
  sm['selfdriveState'].active = sm['selfdriveState'].enabled = True
  step()
  sm['carState'].gasPressed = True
  sm['onroadEvents'] = [log.OnroadEvent.new_message(name='gasPressedOverride', overrideLongitudinal=True)]
  model = sm['modelV2']
  model.timestampEof = TRACK_NOW-50_000_000
  model.action.desiredCurvature = control.desired_curvature = sign*.005
  model.sidevisionTrack = {
    'active': True, 'lateralActive': True, 'sessionId': 'gas-test', 'curvatureDelta': sign*.0002,
    'sourceTimestampNs': TRACK_NOW-100_000_000, 'decisionMonoTime': TRACK_NOW-1, 'validUntilNs': TRACK_NOW+100_000_000,
  }
  cc, _ = step()
  applied = control.sidevision_track.application.value
  assert cc.latActive and not cc.longActive
  assert applied['applied'] and sign*applied['deltaValue'] > 0.
  assert cc.actuators.curvature == pytest.approx(applied['finalValue'])
  sm['selfdriveState'].active = sm['selfdriveState'].enabled = False
  cc, _ = step()
  assert cc.latActive and not control.sidevision_track.application.value['applied']
  assert control.sidevision_track.delta == 0.


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('stop', ['none', 'hand', 'stale_events', 'fault', 'cancel', 'hold', 'esp', 'stopped',
                                  'no_authority', 'opposite', 'session', 'expired', 'release', 'no_pedal_event', 'both_pedals',
                                  'pcm', 'soft', 'override', 'aeb', 'no_can', 'sensor', 'no_lateral'])
def test_brake_can_only_continue_an_existing_bounded_lateral_target(sign, stop):
  control, step = control_fixture()
  sm = control.sm
  sm['selfdriveState'].active = sm['selfdriveState'].enabled = True
  step()
  model = sm['modelV2']
  cs = sm['carState']
  model.timestampEof = TRACK_NOW-50_000_000
  model.action.desiredCurvature = control.desired_curvature = sign*.005
  model.sidevisionTrack = {
    'active': True, 'lateralActive': True, 'sessionId': 'session-a', 'curvatureDelta': sign*.0002,
    'sourceTimestampNs': TRACK_NOW-100_000_000, 'decisionMonoTime': TRACK_NOW-1, 'validUntilNs': TRACK_NOW+100_000_000,
  }
  step()
  before = control.sidevision_track.application.value
  assert before['applied'] and sign*before['deltaValue'] > 0.
  cs.brakePressed = True
  sm['selfdriveState'].active = sm['selfdriveState'].enabled = False
  sm['onroadEvents'] = [log.OnroadEvent.new_message(name='pedalPressed', userDisable=True, noEntry=True)]
  model.sidevisionTrack.curvatureDelta *= 2.
  if stop == 'hand':
    cs.steeringPressed = True
  elif stop == 'stale_events':
    sm.alive['onroadEvents'] = False
  elif stop == 'fault':
    sm['onroadEvents'].append(log.OnroadEvent.new_message(name='canError', immediateDisable=True))
  elif stop == 'pcm':
    sm['onroadEvents'].append(log.OnroadEvent.new_message(name='pcmDisable', userDisable=True))
  elif stop == 'soft':
    sm['onroadEvents'].append(log.OnroadEvent.new_message(name='overheat', softDisable=True))
  elif stop == 'override':
    sm['onroadEvents'].append(log.OnroadEvent.new_message(name='steerOverride', overrideLateral=True))
  elif stop == 'aeb':
    cs.stockAeb = True
  elif stop == 'no_can':
    cs.canValid = False
  elif stop == 'sensor':
    cs.vehicleSensorsInvalid = True
  elif stop == 'no_lateral':
    cs.latEnabled = False
  elif stop == 'cancel':
    cs.cruiseCancelState = True
  elif stop == 'hold':
    cs.brakeHoldActive = True
  elif stop == 'esp':
    cs.espActive = True
  elif stop == 'stopped':
    cs.standstill = True
  elif stop == 'no_authority':
    control.params.get_bool = lambda _: False
  elif stop == 'opposite':
    model.sidevisionTrack.curvatureDelta *= -1.
  elif stop == 'session':
    model.sidevisionTrack.sessionId = 'new-session'
  elif stop == 'expired':
    model.sidevisionTrack.validUntilNs = TRACK_NOW
  elif stop == 'release':
    cs.brakePressed = False
  elif stop == 'no_pedal_event':
    sm['onroadEvents'] = []
  elif stop == 'both_pedals':
    cs.gasPressed = True
  cc, _ = step()
  after = control.sidevision_track.application.value
  assert not cc.enabled and not cc.longActive
  if stop == 'none':
    assert cc.latActive and after['applied']
    assert 0. < sign*after['deltaValue'] <= abs(before['deltaValue'])+1e-12
    cs.steeringPressed = True
    step()
    cs.steeringPressed = False
    step()
    assert not control.sidevision_track.application.value['applied']
  else:
    assert not after['applied'] and control.sidevision_track.delta == 0.


def test_normal_torque_reset_preserves_existing_integral_and_nn_history():
  control, _ = control_fixture()
  from collections import deque
  lac = control.LaC
  lac.use_nnff = True
  for name in ('lateral_accel_desired_deque', 'roll_deque', 'error_deque'):
    setattr(lac, name, deque([100.0] * 30, maxlen=30))
  lac.pid.i = 0.8
  lac.reset()
  assert lac.pid.i == 0.8
  assert len(lac.roll_deque) == len(lac.error_deque) == len(lac.lateral_accel_desired_deque) == 30


@pytest.mark.parametrize('meb', [False, True])
@pytest.mark.parametrize('active,lane,points', [(False, True, True), (True, False, True), (True, True, False), (True, True, True)])
def test_lane_tuning_reads_only_when_used_and_remains_live(active, lane, points, meb):
  control, step = control_fixture()
  control.lateral_startup.ready = True
  control.is_vw_meb = meb
  control.calibrated_pose = None
  control.meb_curvature_pid = NS(reset=lambda: None, update=lambda *a, **kw: 0.)
  reads = []
  original = control.params.get_float
  control.params.get_float = lambda key: (reads.append(key), original(key))[1]
  control.sm['carState'].latEnabled = active
  plan = control.sm['lateralPlan']
  plan.useLaneLines = lane
  if points:
    plan.psis = [0.] * 17
    plan.curvatures = [0.001] * 17
    plan.distances = list(range(17))
  for _ in range(2):
    reads.clear()
    step()
    for key in ('LatSmoothSec', 'SteerActuatorDelay'):
      assert reads.count(key) == int(active and lane and points)
    assert 'SteerRatioRate' in reads and 'CustomSR' in reads


def test_laneless_low_speed_smooth_tau_damps_straight_wobble_only():
  assert laneless_curvature_smooth_tau(30.0 / 3.6, 0.001, 0.001) == pytest.approx(0.10)
  assert laneless_curvature_smooth_tau(25.0, 0.001, 0.001) == pytest.approx(0.10)
  assert laneless_curvature_smooth_tau(3.0, 0.002, 0.001) == pytest.approx(0.26)
  mid_tau = laneless_curvature_smooth_tau(20.0 / 3.6, 0.002, 0.002)
  assert 0.15 < mid_tau < 0.22
  assert laneless_curvature_smooth_tau(3.0, 0.020, 0.005) == pytest.approx(0.10)
  assert laneless_curvature_smooth_tau(3.0, 0.002, -0.020) == pytest.approx(0.10)
