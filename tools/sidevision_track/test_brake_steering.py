"""Camera observations to modeld, steering after clipping and planner during a pedal transition."""
from types import SimpleNamespace

import pytest

from test_application import inputs, lateral_pipeline
from test_cutin import consume, planner
from test_track import BASE, setup as setup
from test_turn_guidance import sample

from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist, LongitudinalAssist


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('mode', ['atc', 'atc_noo', 'native'])
@pytest.mark.parametrize('long_active', [True, False])
def test_braking_maintains_only_the_same_live_steering_change(setup, sign, mode, long_active):
  code, env = lateral_pipeline()
  lat, lon = LateralAssist(), planner()
  prior = None
  for i in range(8):
    braking = i >= 4
    model, sm, now, _ = sample(setup, i, sign=sign, mode=mode, kind='both', speed=12.5, braking=braking,
                               long_active=long_active if braking else True)
    track = model.sidevisionTrack
    base = model.action.desiredCurvature
    current = SimpleNamespace(sidevision_track=lat, desired_curvature=base, sm=sm)
    env.update(self=current, model_v2=model, CS=sm['carState'], CC=sm['carControl'], lp=SimpleNamespace(roll=0.),
               new_desired_curvature=base, track_clock_ns=lambda now=now: now+1, lateral_enabled=True)
    exec(code, env)
    move = lat.application.value
    slow = consume(lon, sm, now+1, .2)
    if i < 2:
      assert not move['applied']
      continue
    assert track.lateralActive and move['applied'] and sign*move['deltaValue'] > 0.
    if braking:
      assert 0. < abs(move['deltaValue']) <= prior + 1e-12
      assert not track.longitudinalActive and not track.curveSpeedActive
      assert not slow['applied'] and lon.output_a_target == .2
    else:
      assert track.curveSpeedActive and slow['applied']
    prior = abs(move['deltaValue'])


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('fault', ['initial', 'expired', 'hand', 'gas', 'turn_conflict', 'inactive'])
def test_brake_never_launches_or_revives_a_request(setup, sign, fault):
  for i in range(4):
    model, sm, now, _ = sample(setup, i, sign=sign, kind='both', speed=12.5, braking=fault == 'initial')
  assert model.sidevisionTrack.lateralActive == (fault != 'initial')
  if fault == 'inactive':
    sm['carControl'].latActive = False
    setup[1].update(model, sm, True, now+1, atc_active=True, always_lateral=True)
  for i in range(4, 9):
    model, sm, now, _ = sample(setup, i, sign=sign, kind='both', speed=12.5, braking=True, gas=fault == 'gas' and i == 4,
                               fault=({'hand': 'driver', 'turn_conflict': 'blinker'}.get(fault, '') if i == 4 else ''),
                               interval_ms=100 if fault == 'expired' else 70)
    assert not model.sidevisionTrack.active


@pytest.mark.parametrize('signal', ['steeringPressed', 'brakePressed', 'gasPressed'])
def test_speed_assist_needs_a_new_observation_after_a_short_override(signal):
  model, cs = inputs()
  lon = LongitudinalAssist()

  def target(ms):
    return lon.apply(.2, model, cs, BASE + ms*1_000_000, active=True, healthy=True, dt=.01)

  assert target(60)[1]
  setattr(cs, signal, True)
  assert target(70) == (.2, False)
  setattr(cs, signal, False)
  assert target(80) == (.2, False)
  model.sidevisionTrack.sourceTimestampNs = BASE + 90_000_000
  model.timestampEof = BASE + 100_000_000
  model.sidevisionTrack.decisionMonoTime = BASE + 110_000_000
  assert target(120)[1]
