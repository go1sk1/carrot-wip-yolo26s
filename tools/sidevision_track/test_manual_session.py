import math

import pytest

from test_track import BASE, CONFIG, cycle, setup  # noqa: F401
from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist, LongitudinalAssist
from openpilot.selfdrive.modeld.sidevision_track.runtime import armed, atomic_json


@pytest.mark.parametrize('kph', (0., .1, 3.6, 30., 100., 160., 250.))
def test_speed_has_no_separate_floor_or_ceiling_and_lateral_limits_scale(setup, kph):  # noqa: F811
  for i in range(4):
    model, sm, now, _ = cycle(setup, i, curvature=.0035, speed=kph/3.6)
  assert model.sidevisionTrack.lateralActive
  native = model.action.desiredCurvature
  result = LateralAssist().apply(native, model, sm['carState'], now, active=True, healthy=True, dt=.01)
  delta = result-native
  speed = max(2.5, sm['carState'].vEgo)
  assert math.isfinite(result) and delta > 0
  assert delta <= .25*abs(native)
  assert delta*speed*speed <= .15+1e-9
  assert delta*speed*speed/.01 <= .3+1e-9


@pytest.mark.parametrize('kph', (0., .1, 30., 100., 160., 250.))
def test_cutin_cap_reaches_final_consumer_without_adding_acceleration(setup, kph):  # noqa: F811
  for i in range(4):
    model, sm, now, _ = cycle(setup, i, object_x=6., object_y=1.5-i*.2, speed=kph/3.6)
  assert model.sidevisionTrack.longitudinalActive
  assert model.sidevisionTrack.reason == 'confirmed_cutin'
  assist = LongitudinalAssist()
  result, used = assist.apply(1., model, sm['carState'], now, active=True, healthy=True, dt=.05)
  assert used and result == pytest.approx(-.025)
  assert assist.apply(-3., model, sm['carState'], now, active=True, healthy=True, dt=.05)[0] == -3.
  assert model.action.desiredAcceleration == 1.
  assert assist.apply(1., model, sm['carState'], now, active=False, healthy=True, dt=.05) == (1., False)


def test_manual_session_outlasts_hours_but_corrections_still_expire_in_200ms(setup):  # noqa: F811
  ingress, hook, arm = setup
  arm['expires_ns'] = None
  atomic_json(ingress.runtime/'arm.json', arm)
  # New exact frames three hours later are accepted after the normal observation warm-up.
  for i in range(216000, 216004):
    model, sm, now, _ = cycle(setup, i, curvature=.0035, speed=100/3.6)
  assert armed(CONFIG, arm, now, 'boot-a')
  assert model.sidevisionTrack.lateralActive
  assert now < model.sidevisionTrack.validUntilNs <= now+200_000_000
  hook.update(model, sm, True, now+201_000_000)
  assert not model.sidevisionTrack.active
  assert armed(CONFIG, arm, now+201_000_000, 'boot-a')
  assert not armed(CONFIG, arm, now, 'another-boot')
  for expiry in ('forever', False, -1):
    assert not armed(CONFIG, dict(arm, expires_ns=expiry), now, 'boot-a')
  del arm['expires_ns']
  assert not armed(CONFIG, arm, now, 'boot-a')


@pytest.mark.parametrize('speed', (-.01, float('nan'), float('inf')))
def test_invalid_speed_still_rejects_model_and_consumers(setup, speed):  # noqa: F811
  for i in range(4):
    model, sm, now, _ = cycle(setup, i, curvature=.0035, speed=speed)
  assert not model.sidevisionTrack.active
  assert LateralAssist().apply(.0035, model, sm['carState'], now, active=True, healthy=True, dt=.01) == .0035
  assert LongitudinalAssist().apply(1., model, sm['carState'], now, active=True, healthy=True, dt=.05) == (1., False)
