"""Closed-loop desire state transitions on synthetic, mirrored navigation turns."""
from types import SimpleNamespace as NS

import pytest

from openpilot.cereal import car, log
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper

LEFT, RIGHT = log.Desire.turnLeft, log.Desire.turnRight
NONE = log.Desire.none


@pytest.fixture
def drive(monkeypatch):
  monkeypatch.setattr('openpilot.selfdrive.controls.lib.desire_helper.Params', lambda: NS())
  monkeypatch.setattr('openpilot.selfdrive.controls.lib.desire_helper.CommandReader', lambda *a, **kw: NS(read=lambda **kw: None))
  monkeypatch.setattr('openpilot.selfdrive.controls.lib.desire_helper.read_json', lambda *a: {})
  h = DesireHelper()
  h._update_params_periodic = lambda: None
  cs = car.CarState.new_message(canValid=True, gearShifter='drive', vEgo=5., latEnabled=True)
  md = log.ModelDataV2.new_message()
  md.laneLines = [{'x': list(range(33)), 'y': [y]*33} for y in (-3., -1.8, 1.8, 3.)]
  md.roadEdges = [{'x': list(range(33)), 'y': [y]*33} for y in (-3.5, 3.5)]
  md.laneLineProbs = [1.] * 4
  md.meta.desireState = [0.] * 8
  md.orientationRate.z = [0.] * 33
  radar = log.RadarState.new_message()
  nav = NS(atcType='', xTurnInfo=0, xDistToTurn=0, carrotCmdIndex=0, carrotCmd='', carrotArg='')
  state = NS(h=h, cs=cs, md=md, nav=nav, valid=True, lateral=True, now=10.)
  monkeypatch.setattr('openpilot.selfdrive.controls.lib.desire_helper.time.monotonic', lambda: state.now)

  def step(direction, frames=1, *, distance=10, angle=0., near=.25, far=.25, rate=0., instruction=None):
    sign = 1 if direction == 1 else -1
    nav.atcType = {1: 'turn left', 2: 'turn right', 0: 'none'}[direction]
    nav.xTurnInfo = direction if instruction is None else instruction
    nav.xDistToTurn = distance
    cs.steeringAngleDeg, cs.steeringRateDeg = sign*angle, sign*rate
    md.orientationRate.z[5], md.orientationRate.z[15] = -sign*near, -sign*far
    for _ in range(frames):
      state.now += .05
      h.update(cs, md, state.lateral, 0., nav, radar, atc_valid=state.valid)
    return h.desire

  state.step = step
  step(0, 25)
  return state


@pytest.mark.parametrize('direction,turn', [(1, LEFT), (2, RIGHT)])
def test_one_prediction_dip_does_not_end_an_entering_atc_turn(drive, direction, turn):
  assert drive.step(direction, 4) == turn
  assert drive.step(direction, angle=85., rate=20.) == turn
  assert drive.step(direction, angle=90., rate=20., far=.20) == turn
  assert drive.step(direction, angle=94., rate=20.) == turn
  assert drive.h.turn_disable_count == 0
  # A genuine unwind still withdraws the request immediately.
  assert drive.step(direction, angle=88., rate=-25., far=.08) == NONE
  assert drive.h.turn_disable_count == 200
  assert drive.step(direction, 20, angle=10.) == NONE


@pytest.mark.parametrize('direction,turn', [(1, LEFT), (2, RIGHT)])
def test_sustained_turn_exit_is_bounded_even_with_a_steady_wheel(drive, direction, turn):
  assert drive.step(direction, 4, angle=90.) == turn
  assert drive.step(direction, 3, angle=90., far=.18) == NONE
  assert drive.h.turn_disable_count == 200


@pytest.mark.parametrize('direction,turn', [(1, LEFT), (2, RIGHT)])
def test_next_confirmed_turn_after_straightening_does_not_inherit_hold(drive, direction, turn):
  assert drive.step(direction, 4, angle=100.) == turn
  assert drive.step(direction, angle=90., rate=-20., far=.1) == NONE
  assert drive.step(0, 12, angle=5.) == NONE
  assert drive.step(3-direction, 10, angle=6.) == (RIGHT if direction == 1 else LEFT)


@pytest.mark.parametrize('direction,turn', [(1, LEFT), (2, RIGHT)])
@pytest.mark.parametrize('fault', ['stale', 'steering', 'conflicting', 'wrong_sign', 'fast', 'far'])
def test_no_deferred_exit_without_matching_near_atc(drive, direction, turn, fault):
  assert drive.step(direction, 4, angle=86.) == turn
  drive.valid = fault != 'stale'
  drive.cs.steeringPressed = fault == 'steering'
  if fault == 'fast':
    drive.cs.vEgo = 12.
  assert drive.step(direction, angle=-90. if fault == 'wrong_sign' else 90., far=.1,
                    distance=35 if fault == 'far' else 10, instruction=3-direction if fault == 'conflicting' else direction) == NONE
  assert drive.h.turn_disable_count > 0


@pytest.mark.parametrize('direction,turn', [(1, LEFT), (2, RIGHT)])
@pytest.mark.parametrize('fault', ['same_turn', 'short', 'stale', 'not_centered', 'conflict', 'gap', 'cancel', 'driver'])
def test_hold_survives_a_repeated_or_unconfirmed_maneuver(drive, direction, turn, fault):
  assert drive.step(direction, 4, angle=100.) == turn
  assert drive.step(direction, angle=90., rate=-20., far=.1) == NONE
  drive.step(0, 12, angle=5.)
  other = 3-direction
  drive.valid = fault != 'stale'
  drive.cs.cruiseCancelState = fault == 'cancel'
  drive.cs.steeringPressed = fault == 'driver'
  if fault == 'gap':
    drive.step(other, 6, angle=4.)
    drive.now += .5
  assert drive.step(direction if fault == 'same_turn' else other, 6 if fault in ('short', 'gap') else 12,
                    angle=35. if fault == 'not_centered' else 5., instruction=direction if fault == 'conflict' else None) == NONE
  assert drive.h.turn_disable_count > 0


@pytest.mark.parametrize('direction,turn', [(1, LEFT), (2, RIGHT)])
def test_atc_cannot_skip_a_blocked_lane_or_choose_a_turn_when_lateral_is_off(drive, direction, turn):
  drive.md.laneLines[0].y, drive.md.laneLines[3].y = [-5.4]*33, [5.4]*33
  drive.md.roadEdges[0].y, drive.md.roadEdges[1].y = [-5.5]*33, [5.5]*33
  drive.step(0, 30)
  assert drive.step(direction, 8) == NONE
  drive.lateral = False
  drive.md.laneLines[0].y, drive.md.laneLines[3].y = [-3.]*33, [3.]*33
  drive.md.roadEdges[0].y, drive.md.roadEdges[1].y = [-3.5]*33, [3.5]*33
  assert drive.step(direction, 30) == NONE
  drive.lateral = True
  assert drive.step(direction, 6) == turn


@pytest.mark.parametrize('direction,turn', [(1, LEFT), (2, RIGHT)])
@pytest.mark.parametrize('lamp', ['confirmed', 'unconfirmed', 'driver', 'lever', 'hazards', 'conflict', 'sensor'])
def test_only_the_acknowledged_automatic_lamp_belongs_to_atc(drive, direction, turn, lamp):
  h, cs = drive.h, drive.cs
  h.tesla_auto_signals = True
  cs.turnSignalDriverValid = True
  assert drive.step(direction, 4, angle=85.) == turn
  assert h.auto_signal_request_id and h.auto_turn_journey.direction == direction
  cs.autoTurnSignalDirection = direction
  cs.autoTurnSignalReadyRequestId = 0 if lamp == 'unconfirmed' else h.auto_signal_request_id
  signal = 3-direction if lamp == 'conflict' else direction
  cs.leftBlinker = signal == 1 or lamp == 'hazards'
  cs.rightBlinker = signal == 2 or lamp == 'hazards'
  cs.turnSignalDriverDirection = direction if lamp == 'driver' else 0
  cs.vehicleSensorsInvalid = lamp == 'sensor'
  if lamp == 'lever':
    cs.leftBlinkerStalkCount = 1
  result = drive.step(direction, angle=90., rate=20., far=.20)
  if lamp == 'confirmed':
    assert result == turn and h.turn_disable_count == 0
  else:
    assert h.turn_disable_count > 0
