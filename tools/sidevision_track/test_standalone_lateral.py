"""Cruise off with native steering on, from paired session ingress to the two target consumers."""
from types import SimpleNamespace as NS

import pytest

from test_application import lateral_pipeline
from test_cutin import consume, planner
from test_track import BASE, CONFIG, Subscriber, add_sources, native_model, raw_packet, setup as setup, vehicle
from openpilot.cereal import car, log
from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist


def frame(setup, i, *, cruise=False, main=False, gas=False, sign=1, speed=12.5):
  ingress, hook, _ = setup
  stamp, curve = BASE + i*80_000_000, sign*.01
  now = stamp+100_000_000
  add_sources(ingress.cache, i, stamp, curvature=curve)
  ingress.accept(raw_packet(i, stamp, curvature=curve, center=sign*.25), CONFIG['token'], now)
  cs = vehicle(speed)
  cs.latEnabled = cs.canValid = True
  cs.gasPressed = gas
  cs.cruiseState.available = main or cruise
  cs.cruiseState.enabled = cruise
  cs.cruiseCancelState = main and not cruise
  sm = Subscriber(now-50_000_000, cs)
  sm['carControl'] = car.CarControl.new_message(latActive=True, enabled=cruise, longActive=cruise and not gas)
  sm['selfdriveState'] = log.SelfdriveState.new_message(enabled=cruise, active=cruise, state='enabled' if cruise else 'disabled')
  sm['modelV2'] = native_model(stamp+50_000_000, curve)
  sm['livePose'] = log.LivePose.new_message(inputsOK=True, posenetOK=True, sensorsOK=True)
  sm['driverMonitoringState'] = log.DriverMonitoringState.new_message()
  sm['onroadEvents'] = []
  if not cs.cruiseState.available:
    sm['onroadEvents'].append(log.OnroadEvent.new_message(name='wrongCarMode', userDisable=True, noEntry=True))
  if gas:
    sm['onroadEvents'].append(log.OnroadEvent.new_message(name='gasPressedOverride', overrideLongitudinal=True))
  for service in sm:
    sm.valid[service] = sm.alive[service] = True
    sm.logMonoTime[service] = now-50_000_000
  hook.update(sm['modelV2'], sm, True, now, always_lateral=True)
  return sm, now


def target(sm, now, *, assist=None, enabled=True):
  model = sm['modelV2']
  base = model.action.desiredCurvature
  holder = NS(sidevision_track=assist or LateralAssist(), desired_curvature=base, sm=sm)
  code, env = lateral_pipeline()
  env.update(self=holder, model_v2=model, CS=sm['carState'], CC=sm['carControl'], lp=NS(roll=0.),
             new_desired_curvature=base, track_clock_ns=lambda: now, lateral_enabled=enabled)
  exec(code, env)
  return holder.sidevision_track.application.value


@pytest.mark.parametrize('main', [False, True])
@pytest.mark.parametrize('gas', [False, True])
@pytest.mark.parametrize('sign', [-1, 1])
def test_cruise_off_only_refines_an_existing_turn(setup, main, gas, sign):
  for i in range(3):
    sm, now = frame(setup, i, main=main, gas=gas, sign=sign)
    assert sm['modelV2'].sidevisionTrack.lateralActive == (i == 2)
  model = sm['modelV2']
  with log.ModelDataV2.from_bytes(model.to_bytes()) as wire:
    assert wire.sidevisionTrack.standaloneLateral
    assert not wire.sidevisionTrack.longitudinalActive and not wire.sidevisionTrack.curveSpeedActive
    sm['modelV2'] = wire
    applied = target(sm, now+1)
    assert applied['applied'] and 0. < sign*applied['lateralAccelerationDelta'] <= .150001
    assert not consume(planner(), sm, now+1, .2)['applied']
  assert not sm['selfdriveState'].active and not sm['carControl'].longActive


@pytest.mark.parametrize('key, field, value', [
  ('carControl', 'latActive', False), ('carControl', 'longActive', True), ('carControl', 'enabled', True),
  ('selfdriveState', 'active', True), ('selfdriveState', 'enabled', True), ('selfdriveState', 'state', 'softDisabling'),
  ('selfdriveState', 'alertStatus', 'critical'), ('carState', 'espActive', True), ('carState', 'doorOpen', True),
  ('carState', 'steeringPressed', True), ('carState', 'brakePressed', True), ('carState', 'regenBraking', True),
  ('carState', 'latEnabled', False), ('carState', 'canTimeout', True), ('carState', 'canValid', False),
  ('carState', 'steerFaultTemporary', True), ('carState', 'steerFaultPermanent', True), ('carState', 'accFaulted', True),
  ('carState', 'brakeHoldActive', True), ('carState', 'standstill', True), ('carState', 'gearShifter', 'reverse'),
  ('carState', 'stockAeb', True), ('carState', 'vehicleSensorsInvalid', True), ('carState', 'stockSccFault', True),
  ('livePose', 'inputsOK', False), ('livePose', 'posenetOK', False), ('livePose', 'sensorsOK', False),
  ('driverMonitoringState', 'alertLevel', 'three'), ('driverMonitoringState', 'alwaysOnLockout', True),
  ('liveCalibration', 'calStatus', 'uncalibrated'),
])
def test_veto_at_both_stages_and_no_reuse_between_model_ticks(setup, key, field, value):
  for i in range(3):
    sm, now = frame(setup, i)
  assist = LateralAssist()
  assert target(sm, now, assist=assist)['applied']
  prior = getattr(sm[key], field)
  setattr(sm[key], field, value)
  assert not target(sm, now+1, assist=assist)['applied']
  setattr(sm[key], field, prior)
  assert not target(sm, now+2, assist=assist)['applied']
  setattr(sm[key], field, value)
  setup[1].update(sm['modelV2'], sm, True, now+3, always_lateral=True)
  assert not sm['modelV2'].sidevisionTrack.active


@pytest.mark.parametrize('name, action', [
  ('buttonCancel', 'userDisable'), ('steerOverride', 'overrideLateral'), ('canError', 'immediateDisable'),
  ('locationdTemporaryError', 'softDisable'), ('doorOpen', 'noEntry'), ('pedalPressed', 'userDisable'),
  ('wrongCarMode', 'immediateDisable'),
])
def test_main_off_cannot_mask_another_inhibit(setup, name, action):
  for i in range(3):
    sm, now = frame(setup, i)
  sm['onroadEvents'].append(log.OnroadEvent.new_message(name=name, **{action: True}))
  assert not target(sm, now+1)['applied']
  setup[1].update(sm['modelV2'], sm, True, now+2, always_lateral=True)
  assert not sm['modelV2'].sidevisionTrack.active


@pytest.mark.parametrize('service', ['selfdriveState', 'carState', 'onroadEvents', 'livePose', 'driverMonitoringState', 'liveCalibration'])
@pytest.mark.parametrize('fault', ['dead', 'stale', 'invalid', 'future'])
def test_invalid_state_denies_both_stages(setup, service, fault):
  for i in range(3):
    sm, now = frame(setup, i)
  if fault == 'dead':
    sm.alive[service] = False
  elif fault == 'invalid':
    sm.valid[service] = False
  else:
    sm.logMonoTime[service] = now + (10_000_000 if fault == 'future' else -1_500_000_000)
  assert not target(sm, now+1)['applied']
  setup[1].update(sm['modelV2'], sm, True, now+2, always_lateral=True)
  assert not sm['modelV2'].sidevisionTrack.active


def test_switch_off_and_session_stop_cancel_standalone(setup):
  for i in range(3):
    sm, now = frame(setup, i)
  assert target(sm, now)['applied']
  assert not target(sm, now+1, enabled=False)['applied']
  setup[1].update(sm['modelV2'], sm, True, now+2, always_lateral=False)
  assert not sm['modelV2'].sidevisionTrack.active
  for i in range(3, 6):
    sm, now = frame(setup, i)
  assert target(sm, now)['applied']
  assert not target(sm, now+100_000_000)['applied']
  (setup[1].runtime/'arm.json').unlink()
  setup[1].update(sm['modelV2'], sm, True, now+1, always_lateral=True)
  assert not sm['modelV2'].sidevisionTrack.active


def test_cruise_transition_drops_both_old_axes_and_reconfirms_visual_evidence(setup):
  for i in range(3):
    sm, now = frame(setup, i, cruise=True)
  old = sm['modelV2']
  assert old.sidevisionTrack.longitudinalActive and target(sm, now)['applied']
  sm['selfdriveState'] = log.SelfdriveState.new_message(state='disabled')
  assert not consume(planner(), sm, now+1, .2)['applied']  # stale longActive
  for i in range(3, 6):
    sm, now = frame(setup, i, main=True)
    assert target(sm, now)['applied'] == (i == 5)
    assert not sm['modelV2'].sidevisionTrack.longitudinalActive
    if i == 3:
      sm['modelV2'] = old
      assert not target(sm, now+1)['applied']
  old = sm['modelV2']
  for i in range(6, 9):
    sm, now = frame(setup, i, cruise=True)
    assert target(sm, now)['applied'] == (i == 8)
    if i == 6:
      sm['modelV2'] = old
      assert not target(sm, now+1)['applied']
      old.sidevisionTrack.longitudinalActive = True
      old.sidevisionTrack.accelerationLimit = -.5
      assert not consume(planner(), sm, now+1, .2)['applied']


def test_brake_never_continues_standalone_even_with_main_available(setup):
  assist = LateralAssist()
  for i in range(3):
    sm, now = frame(setup, i, main=True)
  sm['carState'].cruiseCancelState = False
  assert target(sm, now, assist=assist)['applied']
  sm['carState'].brakePressed = True
  sm['onroadEvents'] = [log.OnroadEvent.new_message(name='pedalPressed', userDisable=True, noEntry=True)]
  assert not target(sm, now+1, assist=assist)['applied']
  setup[1].update(sm['modelV2'], sm, True, now+2, always_lateral=True)
  assert not sm['modelV2'].sidevisionTrack.active and not target(sm, now+3, assist=assist)['applied']


@pytest.mark.parametrize('case', ['cancel', 'lat_off', 'cruise', 'conflicting_main', 'lane_change'])
def test_standalone_inhibits_at_control_rate_then_rebuilds_evidence(setup, case):
  for i in range(3):
    sm, now = frame(setup, i)
  assert target(sm, now)['applied']
  cs = sm['carState']
  if case == 'cancel':
    cs.buttonEvents = [{'type': 'cancel', 'pressed': True}]
  elif case == 'lat_off':
    sm['carControl'].latActive = False
  elif case == 'cruise':
    cs.cruiseState.enabled = True
  elif case == 'conflicting_main':
    cs.cruiseState.available = True  # wrongCarMode is now inconsistent
  elif case == 'lane_change':
    sm['modelV2'].meta.laneChangeState = 'laneChangeStarting'
  assert not target(sm, now+1)['applied']
  setup[1].update(sm['modelV2'], sm, True, now+2, always_lateral=True)
  assert not sm['modelV2'].sidevisionTrack.active
  for i in range(3, 6):
    sm, now = frame(setup, i)
    assert target(sm, now)['applied'] == (i == 5)


def test_stale_car_control_cannot_authorize_model_even_with_current_vehicle_state(setup):
  for i in range(3):
    sm, now = frame(setup, i)
  sm.logMonoTime['carControl'] = now-100_000_000
  setup[1].update(sm['modelV2'], sm, True, now, always_lateral=True)
  assert not sm['modelV2'].sidevisionTrack.active
  assert setup[1].policy.corridor_count == 0


def test_standalone_does_not_create_speed_requests_from_cutins(setup):
  ingress, hook, _ = setup
  # An inward track that normally earns a slow-down must not accumulate
  # longitudinal evidence while only the lateral controller is running.
  sm, _ = frame(setup, 0)
  for i, y in enumerate((3.1, 2.9, 2.7, 2.45, 2.2), 1):
    stamp = BASE+i*100_000_000
    now = stamp+100_000_000
    add_sources(ingress.cache, i, stamp)
    ingress.accept(raw_packet(i, stamp, object_x=12., object_y=y), CONFIG['token'], now)
    sm['modelV2'] = native_model(now-40_000_000)
    sm.logMonoTime = dict.fromkeys(sm, now-40_000_000)
    hook.update(sm['modelV2'], sm, True, now, always_lateral=True)
    track = sm['modelV2'].sidevisionTrack
    assert track.standaloneLateral and not track.active
    assert not hook.policy.tracks and hook.policy.cutin_limit is None
