"""Closed-track driver-selected turns through the live-schema mailbox and consumer."""
import pytest

from test_track import setup as setup
from test_turn_guidance import final_target, sample
from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist
from openpilot.selfdrive.modeld.sidevision_track.guidance import resolve_guidance


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('kind,frames', [('both', 3), ('left', 4), ('right', 4), ('unmarked', 5), ('inside_edge', 5)])
def test_physical_turn_only_after_visual_confirmation(setup, sign, kind, frames):
  if kind == 'inside_edge':
    kind = 'left_edge' if sign < 0 else 'right_edge'
  for i in range(frames):
    m, sm, now, _ = sample(setup, i, mode='driver', kind=kind, sign=sign)
    assert not m.meta.leverTurn  # Normal low-speed DesireHelper classification, no parameter change.
    assert m.sidevisionTrack.lateralActive == (i == frames-1), m.sidevisionTrack.lateralReason
  with log.ModelDataV2.from_bytes(m.to_bytes()) as wire:
    t = wire.sidevisionTrack
    assert t.driverTurnDirection == sign and t.driverTurnPress == (255 if sign < 0 else 0)
    assert t.steeringSpeedLimited and t.guidanceExpiryNs == now + 50_000_000
    assert t.lateralReason.startswith('driver_turn_')
    assert not t.curveSpeedActive and not t.longitudinalActive
    report = final_target(wire, sm, now)
    assert report['applied'] and sign * report['deltaValue'] > 0.
    assert abs(report['deltaValue'])*sm['carState'].vEgo**2 <= .0030001


@pytest.mark.parametrize('field,value', [
  ('turnSignalDriverValid', False), ('turnSignalDriverDirection', 0), ('turnSignalDriverDirection', 2),
  ('blinkerLever', 1), ('blinkerLever', 0), ('leftBlinker', False), ('rightBlinker', True),
  ('autoTurnSignalDirection', 1), ('canValid', False), ('canTimeout', True), ('vehicleSensorsInvalid', True),
  ('vEgo', 0.), ('vEgo', 35.01/3.6), ('gearShifter', 'reverse'), ('standstill', True),
  ('gasPressed', True), ('regenBraking', True), ('steeringPressed', True), ('brakePressed', True),
  ('steeringAngleDeg', -45.), ('steeringAngleDeg', 15.), ('steeringAngleDeg', float('nan')),
  ('steerFaultTemporary', True), ('steerFaultPermanent', True), ('espActive', True), ('stockAeb', True),
  ('brakeHoldActive', True), ('parkingBrake', True),
])
def test_recheck_physical_turn_before_actuation(setup, field, value):
  for i in range(3):
    m, sm, now, _ = sample(setup, i, mode='driver', kind='both')
  cs, assist, base = sm['carState'], LateralAssist(), m.action.desiredCurvature
  options = {'active': True, 'healthy': True, 'dt': .01, 'brake_lateral': True}
  applied = assist.apply(base, m, cs, now, **options)
  assert applied != base
  assist.remember_target(m, now, base, applied)
  assert assist.previous_steering is None and setup[1].previous_steering is None
  original = getattr(cs, field)
  setattr(cs, field, value)
  assert resolve_guidance(sm, m.meta, now).blocked
  assert assist.apply(base, m, cs, now+1, **options) == base and assist.delta == 0.
  setattr(cs, field, original)
  assert assist.apply(base, m, cs, now+2, **options) == base


@pytest.mark.parametrize('fault', ['direction', 'lane', 'lamp', 'app', 'isolation', 'tbt', 'atc', 'old', 'future', 'expired', 'invalid', 'loss'])
def test_never_infer_turn_from_lamp_or_stale_input(setup, fault):
  m, sm, now, _ = sample(setup, 0, mode='driver', kind='both')
  if fault == 'direction':
    m.meta.desire = 'turnRight'
  elif fault == 'lane':
    m.meta.laneChangeState = 'preLaneChange'
  elif fault == 'lamp':
    m.meta.autoTurnSignal = 'left'
  elif fault == 'app':
    m.meta.assistantLaneSignalId = 'other'
  elif fault == 'isolation':
    m.meta.indicatorIsolationMask = 1
  elif fault == 'tbt':
    sm['carrotMan'].xTurnInfo = 2
  elif fault == 'old':
    sm.logMonoTime['carState'] = now-100_000_000
  elif fault == 'future':
    sm.logMonoTime['carState'] = now+1
  elif fault == 'expired':
    sm.logMonoTime['carrotMan'] = now-350_000_000
  elif fault == 'invalid':
    sm.alive['carrotMan'] = False
  elif fault == 'loss':
    m.meta.desire = 'none'
    m.meta.leverTurn = True
  assert resolve_guidance(sm, m.meta, now, atc_active=fault == 'atc').blocked


def test_new_press_needs_new_evidence_and_expired_lever_cannot_actuate(setup):
  for i in range(3):
    m, sm, now, _ = sample(setup, i, mode='driver', kind='both', speed=35/3.6)
  t = m.sidevisionTrack
  assert t.lateralActive and not t.longitudinalActive and not t.curveSpeedActive
  assert not final_target(m, sm, t.guidanceExpiryNs)['applied']
  sm['carState'].leftBlinkerStalkCount = 0
  assert not final_target(m, sm, now)['applied']
  setup[1].update(m, sm, True, now+1)
  assert not m.sidevisionTrack.lateralActive and setup[1].policy.corridor_count == 0


@pytest.mark.parametrize('fault', ['source', 'current', 'change', 'pedestrian', 'driver', 'blinker', 'shift'])
def test_driver_turn_fails_closed_on_path_or_input_conflict(setup, fault):
  for i in range(4):
    m, sm, now, _ = sample(setup, i, mode='driver', kind='both', fault=fault, y=0. if fault == 'pedestrian' else None)
    assert not m.sidevisionTrack.lateralActive and not final_target(m, sm, now)['applied']


@pytest.mark.parametrize('kind', ['split', 'swap', 'dark', 'blocked', 'wide_crosswalk', 'edge_switch'])
def test_driver_turn_with_no_stable_visible_path(setup, kind):
  for i in range(6):
    m, _, _, _ = sample(setup, i, mode='driver', kind=kind)
    assert not m.sidevisionTrack.lateralActive


@pytest.mark.parametrize('sign,kind', [(-1, 'right_edge'), (1, 'left_edge')])
def test_incomplete_opposite_edge_never_supplies_a_path(setup, sign, kind):
  for i in range(6):
    m, _, _, _ = sample(setup, i, mode='driver', sign=sign, kind=kind)
    assert not m.sidevisionTrack.lateralActive and m.sidevisionTrack.lateralReason == 'visual_boundaries_missing'


@pytest.mark.parametrize('fault', ['opposite', 'approach', 'nan', 'invalid', 'inputs', 'sensors', 'posenet', 'expired', 'missing'])
def test_driver_turn_needs_measured_rotation(setup, fault):
  m, sm, now, _ = sample(setup, 0, mode='driver', kind='both', sign=1)
  pose = sm['livePose']
  if fault == 'opposite':
    pose.angularVelocityDevice.z = -.2
  elif fault == 'approach':
    pose.angularVelocityDevice.z = .01
  elif fault == 'nan':
    pose.angularVelocityDevice.z = float('nan')
  elif fault == 'invalid':
    pose.angularVelocityDevice.valid = False
  elif fault in ('inputs', 'sensors', 'posenet'):
    setattr(pose, fault+'OK', False)
  elif fault == 'expired':
    sm.logMonoTime['livePose'] = now-200_000_000
  else:
    sm.valid['livePose'] = False
  assert resolve_guidance(sm, m.meta, now).blocked


def test_driver_turn_control_can_recover_only_on_fresh_observations(setup):
  assist = LateralAssist()
  for i in range(6):
    m, sm, now, _ = sample(setup, i, mode='driver', kind='both')
    if i < 2:
      continue
    cs, base = sm['carState'], m.action.desiredCurvature
    cs.steeringPressed = i == 2
    result = assist.apply(base, m, cs, now, active=True, healthy=True, dt=.01)
    assert (result != base) == (i >= 4)


@pytest.mark.parametrize('mode,fault', [('atc', 'stale'), ('atc', 'cancel'), ('atc', 'far'), ('noo', 'map'), ('noo', 'straight')])
def test_expired_or_conflicting_route_cannot_fall_back_to_lever(setup, mode, fault):
  m, sm, now, _ = sample(setup, 0, mode='driver', kind='both')
  _, nav, _, options = sample(setup, 1, mode=mode, kind='both', fault=fault)
  if mode == 'atc':
    sm['carrotMan'] = nav['carrotMan']
    sm.logMonoTime['carrotMan'] = nav.logMonoTime['carrotMan'] - 70_000_000
  else:
    for key in ('navInstructionCarrot', 'navRoute'):
      sm[key] = nav[key]
      sm.valid[key] = True
    sm.recv_time = nav.recv_time
  assert resolve_guidance(sm, m.meta, now, **options).blocked


def test_driver_turn_does_not_change_existing_cutin_protection(setup):
  for i in range(3):
    m, _, _, _ = sample(setup, i, mode='driver', kind='both', y=1.95-.22*i)
  track = m.sidevisionTrack
  assert not track.lateralActive and track.lateralReason == 'limited_view_traffic'
  assert track.longitudinalActive and track.reason == 'confirmed_cutin' and not track.curveSpeedActive


@pytest.mark.parametrize('sign', [-1, 1])
def test_driver_turn_classification_and_repeat_do_not_replace_measured_evidence(setup, sign):
  for i in range(3):
    m, sm, now, _ = sample(setup, i, mode='driver', kind='both', sign=sign)
    m.meta.leverTurn = True
    for _ in range(3):
      setup[1].update(m, sm, True, now+1)
      assert m.sidevisionTrack.lateralActive == (i == 2)
      assert setup[1].policy.corridor_count == i+1
  m.meta.desire = 'none'
  setup[1].update(m, sm, True, now+2)
  assert not m.sidevisionTrack.lateralActive and not setup[1].policy.corridor_count
