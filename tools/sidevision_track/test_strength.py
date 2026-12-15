"""Closed-track response levels from authenticated setup to real model and consumers."""
import asyncio
import importlib.util
from itertools import product
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist, LongitudinalAssist
from openpilot.selfdrive.modeld.sidevision_track.runtime import MAX_AGE_NS, atomic_json, read_json
from openpilot.selfdrive.modeld.sidevision_track.session import Sessions, strength_facts
from openpilot.selfdrive.modeld.sidevision_track.strength import DEFAULTS, levels, saved_levels
from test_application import inputs
from test_sessions import facts
from test_track import BASE, CONFIG, HASHES, cycle
from test_track import setup as track_runtime  # noqa: F401

TOKEN = CONFIG['token']
CHOICE = {'steering': 1, 'curve': -1, 'cutin': 0}
ON = {'is_offroad': False, 'is_onroad': True}
OFF = {'is_offroad': True, 'is_onroad': False}
ARGS = {'active': True, 'healthy': True}


def stopped():
  body = dict(facts(), device=ON)
  body['services']['carState']['values'].update(gearShifter='park', standstill=True)
  return body


@pytest.mark.parametrize('bad', [None, {}, [], dict(CHOICE, other=1), dict(CHOICE, cutin=True),
                                dict(CHOICE, steering='1'), dict(CHOICE, steering=1.), dict(CHOICE, curve=-2), dict(CHOICE, cutin=2)])
def test_levels_are_discrete_and_complete(bad):
  with pytest.raises(ValueError):
    levels(bad)


@pytest.mark.parametrize(('service', 'key', 'value'), [
  ('carState', 'gearShifter', 'drive'), ('carState', 'gearShifter', 'neutral'), ('carState', 'standstill', False),
  ('carState', 'vEgo', .01), ('carState', 'gasPressed', True), ('carState', 'canValid', False),
  ('selfdriveState', 'enabled', True), ('carControl', 'latActive', True), ('carControl', 'longActive', True),
])
def test_strength_needs_verified_park_and_disengagement(service, key, value):
  body = stopped()
  strength_facts(body)
  body['services'][service]['values'][key] = value
  with pytest.raises(ValueError):
    strength_facts(body)


def test_strength_freshness_and_offroad():
  strength_facts({'device': OFF})
  for device in ({}, {'is_offroad': True}, dict(ON, is_offroad=True)):
    with pytest.raises(ValueError):
      strength_facts(dict(stopped(), device=device))
  body = stopped()
  body['services']['carState']['event_age_ms'] = 250
  with pytest.raises(ValueError):
    strength_facts(body)


def test_bad_file_only_recovers_to_default_and_repairing_drops_old_choice(track_runtime):  # noqa: F811
  ingress, _, _ = track_runtime
  manager = Sessions(ingress)
  path = ingress.config_path
  assert saved_levels(path, CONFIG) == DEFAULTS
  manager.set_strength(TOKEN, DEFAULTS, CHOICE)
  assert saved_levels(path, manager.pair(HASHES)) == DEFAULTS
  token = read_json(path)['token']
  atomic_json(path.with_name('strength.json'), {'levels': CHOICE})
  with pytest.raises(ValueError):
    manager.arm(token, None, BASE)
  with pytest.raises(ValueError):
    manager.set_strength(token, None, CHOICE)
  assert manager.set_strength(token, None, DEFAULTS) == DEFAULTS
  assert manager.arm(token, None, BASE)['strength'] == DEFAULTS


def test_save_is_authenticated_and_never_rewrites_an_arm(track_runtime, monkeypatch):  # noqa: F811
  ingress, _, arm = track_runtime
  path = Path(__file__).resolve().parents[2]/'openpilot/selfdrive/carrot/server/features/sidevision_track.py'
  spec = importlib.util.spec_from_file_location('strength_api', path)
  api = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(api)
  monkeypatch.setattr(api, 'clock_ns', lambda: BASE)
  monkeypatch.setattr(api, 'is_usb_peer', lambda *args: True)
  body = stopped()

  async def verify(request, *, strength=False):
    assert strength
    strength_facts(body)

  monkeypatch.setattr(api, 'parked', verify)

  async def run():
    app = web.Application()
    app['sidevision_track_ingress'] = ingress
    app.router.add_post('/session', api.command)
    request = {'schema': 1, 'nonce': 'a'*32, 'action': 'strength', 'expected': DEFAULTS, 'levels': CHOICE}
    headers = {'Authorization': 'Bearer '+TOKEN}
    async with TestClient(TestServer(app)) as client:
      assert (await client.post('/session', json=request)).status == 403
      body['services']['carState']['values']['gearShifter'] = 'drive'
      assert (await client.post('/session', json=request, headers=headers)).status == 400
      assert saved_levels(ingress.config_path, CONFIG) == DEFAULTS
      body['services']['carState']['values']['gearShifter'] = 'park'
      response = await client.post('/session', json=request, headers=headers)
      assert response.status == 200 and (await response.json())['saved'] == CHOICE
      assert read_json(ingress.runtime/'arm.json') == arm
      status = await api.status_data(ingress, OFF, None)
      assert status['strength'] == {'version': 1, 'saved': CHOICE, 'session': DEFAULTS, 'editable': True}
      assert not (await api.status_data(ingress, ON, 'route'))['strength']['editable']
      assert (await client.post('/session', json=request, headers=headers)).status == 400
      assert (await client.post('/session', json=dict(request, gain=100), headers=headers)).status == 400
      Sessions(ingress).arm(TOKEN, None, BASE)
      assert (await api.status_data(ingress, OFF, None))['strength']['session'] == CHOICE

  asyncio.run(run())


@pytest.mark.parametrize(('steer', 'curve', 'cutin'), tuple(product((-1, 0, 1), repeat=3)))
def test_all_combinations_keep_axis_and_reason_independent(steer, curve, cutin):
  model, cs = inputs()
  track = model.sidevisionTrack
  track.steeringStrength, track.curveStrength, track.cutinStrength = steer, curve, cutin
  cs.vEgo = 15.
  now = BASE+100_000_000
  with log.ModelDataV2.from_bytes(model.to_bytes()) as wire:
    result = LateralAssist().apply(.01, wire, cs, now, **ARGS, dt=.01)
    assert result-.01 == pytest.approx(.003*(1+steer*.1)/225)
    result, used = LongitudinalAssist().apply(.1, wire, cs, now, **ARGS, dt=.05)
    assert used and result == pytest.approx(-.025*(1+cutin*.1))
  track.reason, track.curveSpeedActive = 'curve_speed', True
  result, used = LongitudinalAssist().apply(.1, model, cs, now, **ARGS, dt=.05)
  assert used and result == pytest.approx(-.025*(1+curve*.1))
  track.reason, track.curveSpeedActive, track.accelerationLimit = 'cutin_approach', False, 0.
  cs.aEgo = .1
  result, used = LongitudinalAssist().apply(.2, model, cs, now, **ARGS, dt=.05)
  assert used and result == pytest.approx(.075)


@pytest.mark.parametrize('level', [-1, 0, 1])
def test_saved_levels_reach_control_after_new_arm_only(track_runtime, level):  # noqa: F811
  ingress, _, _ = track_runtime
  manager = Sessions(ingress)
  manager.set_strength(TOKEN, DEFAULTS, dict.fromkeys(DEFAULTS, level))
  model, _, _, _ = cycle(track_runtime, 0, curvature=.01)
  assert model.sidevisionTrack.steeringStrength == 0
  manager.arm(TOKEN, None, BASE+101_000_000)
  for i in range(1, 6):
    model, sm, now, _ = cycle(track_runtime, i, curvature=.01, speed=15.)
  track = model.sidevisionTrack
  assert track.lateralActive and track.curveSpeedActive
  assert (track.steeringStrength, track.curveStrength, track.cutinStrength) == (level,)*3
  cs = sm['carState']
  lat, lon = LateralAssist(), LongitudinalAssist()
  assert lat.apply(.01, model, cs, now, **ARGS, dt=.01)-.01 == pytest.approx(.003*(1+level*.1)/225)
  assert lon.apply(.1, model, cs, now, **ARGS, dt=.05)[0] == pytest.approx(-.025*(1+level*.1))
  for i, y in enumerate((2.5, 2.3, 2.1, 1.9), 6):
    model, sm, now, _ = cycle(track_runtime, i, object_y=y)
  assert model.sidevisionTrack.reason == 'confirmed_cutin'
  assert LongitudinalAssist().apply(.1, model, sm['carState'], now, **ARGS, dt=.05)[0] == pytest.approx(-.025*(1+level*.1))


@pytest.mark.parametrize('level', [-1, 0, 1, 127])
def test_expiry_override_and_hard_caps_survive_strength(level):
  model, cs = inputs()
  track = model.sidevisionTrack
  track.steeringStrength = track.cutinStrength = level
  now = BASE+100_000_000
  lat, lon = LateralAssist(), LongitudinalAssist()
  for _ in range(100):
    assert 0 < lat.apply(.01, model, cs, now, **ARGS, dt=.01)-.01 <= .00101
    assert -.5 <= lon.apply(.2, model, cs, now, **ARGS, dt=.05)[0] <= 0.
  assert lon.apply(-1., model, cs, now, **ARGS, dt=.05) == (-1., False)
  for override in ('brakePressed', 'gasPressed', 'steeringPressed'):
    setattr(cs, override, True)
    value = lat.apply(.01, model, cs, now, **ARGS, dt=.01)
    if override == 'gasPressed':
      assert 0. < value-.01 <= .00101
    else:
      assert value == .01 and lat.delta == 0.
    assert lon.apply(.2, model, cs, now, **ARGS, dt=.05) == (.2, False)
    setattr(cs, override, False)
  assert lat.apply(.01, model, cs, BASE+MAX_AGE_NS, **ARGS, dt=.01) == .01
  assert lon.apply(.2, model, cs, BASE+MAX_AGE_NS, **ARGS, dt=.05) == (.2, False)


@pytest.mark.parametrize('invalid', [{'entry': 1}, {'sensitivity': True}, {'sensitivity': 2}, {'side_percent': 24},
                                    {'side_percent': 101}, {'side_percent': 25.}, {'side_percent': '25'}, {'extra': 0}])
def test_invalid_entry_options(invalid):
  from openpilot.selfdrive.modeld.sidevision_track.strength import NATIVE_DEFAULTS
  with pytest.raises(ValueError):
    levels(dict(NATIVE_DEFAULTS, **invalid))


def test_native_upgrade_preserves_levels_and_freezes_session(track_runtime):  # noqa: F811
  from openpilot.selfdrive.modeld.sidevision_track.runtime import config_id
  from openpilot.selfdrive.modeld.sidevision_track.strength import ENTRY_DEFAULTS, NATIVE_DEFAULTS
  ingress, _, _ = track_runtime
  manager = Sessions(ingress)
  cfg = manager.pair({k: v for k, v in HASHES.items() if k != 'road_engine'})
  path = ingress.config_path
  assert saved_levels(path, cfg) == NATIVE_DEFAULTS
  atomic_json(path.with_name('strength.json'), {'schema': 1, 'config_id': config_id(cfg), 'levels': CHOICE})
  old = dict(CHOICE, **ENTRY_DEFAULTS)
  assert saved_levels(path, cfg) == old
  token = cfg['token']
  manager.arm(token, None, BASE)
  new = dict(old, entry=False, sensitivity=1, side_percent=74)
  assert manager.set_strength(token, old, new) == new
  assert read_json(ingress.runtime/'arm.json')['strength'] == old
  with pytest.raises(ValueError):
    manager.set_strength(token, old, NATIVE_DEFAULTS)
  with pytest.raises(ValueError):
    manager.set_strength(token, new, DEFAULTS)
  assert manager.arm(token, None, BASE+1)['strength'] == new
