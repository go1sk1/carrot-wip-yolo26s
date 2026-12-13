"""A parked preference controls only the new physical-lever steering path."""
import asyncio
import importlib.util
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.hook import TrackHook
from openpilot.selfdrive.modeld.sidevision_track.runtime import driver_turn_enabled, read_json
from openpilot.selfdrive.modeld.sidevision_track.session import Sessions, strength_facts
from test_strength import OFF, ON, stopped
from test_track import BASE, CONFIG, HASHES
from test_track import setup as setup
from test_turn_guidance import final_target, sample

TOKEN = CONFIG['token']


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('kind,frames', [('both', 3), ('left', 4), ('right', 4), ('unmarked', 5)])
def test_confirmed_candidate_can_be_logged_without_a_request(setup, sign, kind, frames):
  ingress, hook, arm = setup
  manager = Sessions(ingress)
  assert driver_turn_enabled(ingress.config_path)
  for i in range(frames):
    m, sm, now, _ = sample(setup, i, mode='driver', sign=sign, kind=kind)
  t = m.sidevisionTrack
  assert t.driverTurnCandidateDelta == t.curvatureDelta != 0 and not t.driverTurnSuppressed
  assert t.driverTurnCandidateReason == t.lateralReason and final_target(m, sm, now)['applied']
  manager.set_driver_turn(TOKEN, True, False)
  hook.update(m, sm, True, now+1)
  assert not t.lateralActive and not t.driverTurnCandidateDelta
  assert not hook.previous_steering
  for i in range(frames, frames*2):
    m, sm, now, _ = sample(setup, i, mode='driver', sign=sign, kind=kind)
    assert not m.sidevisionTrack.lateralActive
  with log.ModelDataV2.from_bytes(m.to_bytes()) as wire:
    t = wire.sidevisionTrack
    assert t.driverTurnSuppressed and t.driverTurnCandidateDelta * sign > 0.
    assert t.driverTurnCandidateReason.startswith('driver_turn_')
    assert t.reason == t.lateralReason == 'driver_turn_disabled'
    assert not t.active and not t.longitudinalActive and t.curvatureDelta == 0. and not t.driverTurnDirection
    assert not final_target(wire, sm, now)['applied']
  manager.set_driver_turn(TOKEN, False, True)
  hook.update(m, sm, True, now+1)
  assert not m.sidevisionTrack.lateralActive and not hook.policy.corridor_count
  for i in range(frames*2, frames*3):
    m, sm, now, _ = sample(setup, i, mode='driver', sign=sign, kind=kind)
    assert m.sidevisionTrack.lateralActive == (i == frames*3-1)
  assert final_target(m, sm, now)['applied']
  assert read_json(ingress.runtime/'arm.json') == arm


@pytest.mark.parametrize('mode', ['atc', 'noo', 'atc_noo', 'native'])
@pytest.mark.parametrize('sign', [-1, 1])
def test_other_guidance_is_independent(setup, mode, sign):
  Sessions(setup[0]).set_driver_turn(TOKEN, True, False)
  for i in range(3):
    m, sm, now, _ = sample(setup, i, mode=mode, kind='both', sign=sign, speed=9.6)
  t = m.sidevisionTrack
  assert t.lateralActive and final_target(m, sm, now)['applied'] and t.curveSpeedActive
  assert not t.driverTurnSuppressed and not t.driverTurnCandidateDelta and not t.driverTurnCandidateReason


def test_off_does_not_disable_independent_cutin(setup):
  Sessions(setup[0]).set_driver_turn(TOKEN, True, False)
  for i in range(3):
    m, _, _, _ = sample(setup, i, mode='driver', kind='both', y=1.95-.22*i)
  t = m.sidevisionTrack
  assert not t.lateralActive and not t.driverTurnCandidateDelta and not t.driverTurnSuppressed
  assert t.longitudinalActive and t.reason == 'confirmed_cutin'


def test_preference_survives_restart_and_pairing_but_never_arms_a_session(setup):
  ingress, _, _ = setup
  manager = Sessions(ingress)
  manager.disarm()
  manager.set_driver_turn(TOKEN, True, False)
  manager.pair(HASHES)
  fresh = TrackHook(ingress.config_path, ingress.runtime, 'boot-a')
  assert not driver_turn_enabled(fresh.config_path)
  assert not (ingress.runtime/'arm.json').exists()
  with pytest.raises(PermissionError):
    manager.set_driver_turn(TOKEN, False, True)


@pytest.mark.parametrize('raw', ['{}', '{"enabled":true}', '{"enabled":1,"schema":1}', '{"enabled":true,"schema":true}', '{', 'x'*257])
def test_invalid_preference_fails_closed(setup, raw):
  path = setup[0].config_path
  path.with_name('driver-turn.json').write_text(raw)
  assert not driver_turn_enabled(path)
  for i in range(3):
    m, _, _, _ = sample(setup, i, mode='driver', kind='both')
  assert m.sidevisionTrack.driverTurnSuppressed and not m.sidevisionTrack.lateralActive


def test_authenticated_parked_save_with_compare_and_set(setup, monkeypatch):
  ingress, _, arm = setup
  path = Path(__file__).resolve().parents[2]/'openpilot/selfdrive/carrot/server/features/sidevision_track.py'
  spec = importlib.util.spec_from_file_location('driver_api', path)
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
    packet = {'schema': 1, 'nonce': 'a'*32, 'action': 'driver_turn', 'expected': True, 'enabled': False}
    headers = {'Authorization': 'Bearer '+TOKEN}
    async with TestClient(TestServer(app)) as client:
      assert (await api.status_data(ingress, OFF, None))['driver_turn'] == {'version': 1, 'enabled': True, 'editable': True}
      assert not (await api.status_data(ingress, ON, 'route'))['driver_turn']['editable']
      assert (await client.post('/session', json=packet)).status == 403
      body['services']['carState']['values']['gearShifter'] = 'drive'
      assert (await client.post('/session', json=packet, headers=headers)).status == 400
      body['services']['carState']['values']['gearShifter'] = 'park'
      for bad in (dict(packet, enabled=0), dict(packet, expected=1), dict(packet, enabled=True), dict(packet, extra=1)):
        assert (await client.post('/session', json=bad, headers=headers)).status == 400
      assert driver_turn_enabled(ingress.config_path)
      response = await client.post('/session', json=packet, headers=headers)
      assert response.status == 200 and (await response.json())['enabled'] is False
      assert not (await api.status_data(ingress, OFF, None))['driver_turn']['enabled']
      assert read_json(ingress.runtime/'arm.json') == arm
      response = await client.post('/session', json=packet, headers=headers)
      assert response.status == 400 and (await response.json())['error_code'] == 'driver_turn_changed'

  asyncio.run(run())
