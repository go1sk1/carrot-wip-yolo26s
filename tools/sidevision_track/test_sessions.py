import asyncio
import copy
import importlib.util
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from test_track import BASE, CONFIG, HASHES, setup as track_runtime  # noqa: F401
from openpilot.selfdrive.modeld.sidevision_track.runtime import armed, configuration, read_json
from openpilot.selfdrive.modeld.sidevision_track.session import Sessions, pairing_facts, stationary_facts


def facts():
  services = {}
  for name in ('carState', 'selfdriveState', 'carControl'):
    services[name] = {'subscribed': True, 'seen': True, 'valid': True, 'alive': True,
                      'receive_age_ms': 10., 'event_age_ms': 20., 'values': {}}
  services['carState']['values'] = {'vEgo': 0., 'gasPressed': False, 'canValid': True, 'canTimeout': False}
  services['selfdriveState']['values'] = {'enabled': False, 'active': False}
  services['carControl']['values'] = {'enabled': False, 'latActive': False, 'longActive': False}
  return {'services': services}


@pytest.mark.parametrize('kind', ('offroad_only', 'stale', 'unseen', 'moving', 'reverse', 'gas', 'can', 'enabled', 'lateral', 'unknown_speed'))
def test_unknown_moving_or_engaged_vehicle_cannot_arm(kind):
  value = facts()
  if kind == 'offroad_only':
    value = {'device': {'is_offroad': True}, 'services': {}}
  elif kind == 'stale':
    value['services']['carState']['event_age_ms'] = 250.
  elif kind == 'unseen':
    value['services']['selfdriveState']['seen'] = False
  elif kind in ('moving', 'reverse', 'gas', 'can', 'unknown_speed'):
    key, item = {'moving': ('vEgo', 1.), 'reverse': ('vEgo', -.2), 'gas': ('gasPressed', True),
                 'can': ('canValid', False), 'unknown_speed': ('vEgo', None)}[kind]
    value['services']['carState']['values'][key] = item
  elif kind == 'enabled':
    value['services']['selfdriveState']['values']['enabled'] = True
  else:
    value['services']['carControl']['values']['latActive'] = True
  with pytest.raises(ValueError):
    stationary_facts(value)


@pytest.mark.parametrize('device', ({'is_offroad': True}, {'is_offroad': True, 'is_onroad': True},
                                   {'is_offroad': False, 'is_onroad': False}, {}))
def test_pairing_cannot_infer_offroad_from_unknown_or_conflicting_device_flags(device):
  with pytest.raises(ValueError):
    pairing_facts({'device': device, 'services': {}})


def test_offroad_pairing_is_setup_and_cannot_authorize_control(track_runtime):  # noqa: F811
  ingress, _, _ = track_runtime
  value = {'device': {'is_offroad': True, 'is_onroad': False}, 'services': {}}
  pairing_facts(value)
  manager = Sessions(ingress)
  manager.pair(HASHES)
  assert not (ingress.runtime/'arm.json').exists()
  with pytest.raises(ValueError, match='vehicle_ignition_required'):
    stationary_facts(value)


def test_pairing_arming_and_disarming_preserve_separate_authority(track_runtime):  # noqa: F811
  ingress, _, _ = track_runtime
  manager = Sessions(ingress)
  stationary_facts(facts())
  config = manager.pair(HASHES)
  assert config['token'] != CONFIG['token']
  assert not (ingress.runtime/'arm.json').exists()
  with pytest.raises(PermissionError):
    manager.arm(CONFIG['token'], 600, BASE)
  arm = manager.arm(config['token'], 600, BASE)
  assert armed(config, arm, BASE+1, ingress.boot_id)
  manager.disarm()
  assert not (ingress.runtime/'arm.json').exists()
  assert configuration(ingress.config_path) == config


def test_private_http_pairing_and_authenticated_start_stop(track_runtime, monkeypatch):  # noqa: F811
  ingress, _, _ = track_runtime
  path = Path(__file__).resolve().parents[2]/'openpilot/selfdrive/carrot/server/features/sidevision_track.py'
  spec = importlib.util.spec_from_file_location('track_session_api', path)
  feature = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(feature)
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE)
  async def parked(request, *, pairing=False):
    (pairing_facts if pairing else stationary_facts)(facts())
  monkeypatch.setattr(feature, 'parked', parked)
  async def run():
    app = web.Application()
    app['sidevision_track_ingress'] = ingress
    app.router.add_post('/session', feature.command)
    packet = {'schema': 1, 'nonce': 'a'*32, 'action': 'pair', 'perception_sha256': HASHES}
    async with TestClient(TestServer(app)) as client:
      response = await client.post('/session', json=packet)
      assert response.status == 403
      monkeypatch.setattr(feature, 'is_usb_peer', lambda *args: True)
      response = await client.post('/session', json=packet)
      assert response.status == 200
      config = (await response.json())['configuration']
      assert not (ingress.runtime/'arm.json').exists()
      command = {'schema': 1, 'nonce': 'b'*32, 'action': 'arm', 'seconds': None}
      response = await client.post('/session', json=command)
      assert response.status == 403
      headers = {'Authorization': 'Bearer '+config['token']}
      response = await client.post('/session', json=command, headers=headers)
      assert response.status == 200
      assert read_json(ingress.runtime/'arm.json')['issued_ns'] == BASE
      assert read_json(ingress.runtime/'arm.json')['expires_ns'] is None
      assert (await response.json())['duration_s'] is None
      response = await client.post('/session', json={'schema': 1, 'nonce': 'c'*32, 'action': 'disarm'}, headers=headers)
      assert response.status == 200
      assert not (ingress.runtime/'arm.json').exists()
      bad = copy.deepcopy(packet)
      bad['perception_sha256']['engine'] = 'invalid'
      response = await client.post('/session', json=bad)
      assert response.status == 400
      async def offroad(request, *, pairing=False):
        value = {'device': {'is_offroad': True, 'is_onroad': False}, 'services': {}}
        (pairing_facts if pairing else stationary_facts)(value)
      monkeypatch.setattr(feature, 'parked', offroad)
      response = await client.post('/session', json=packet)
      assert response.status == 200
      config = (await response.json())['configuration']
      response = await client.post('/session', json=command, headers={'Authorization': 'Bearer '+config['token']})
      assert response.status == 400
      assert (await response.json())['error_code'] == 'vehicle_ignition_required'
      assert not (ingress.runtime/'arm.json').exists()
  asyncio.run(run())
