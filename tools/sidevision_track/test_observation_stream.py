"""Exercise USB observation receipts and the actual isolated worker without vehicle access."""
import asyncio
from contextlib import asynccontextmanager
import json
import socket
import sys
from threading import get_ident

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from openpilot.selfdrive.modeld.sidevision_track.session import Sessions
from test_source_history import api
from test_track import BASE, CONFIG, add_sources, raw_packet
from test_track import setup as setup

PATH = '/api/sidevision/track/observations'


def headers(arm):
  return {'Authorization': 'Bearer '+CONFIG['token'], 'X-Sidevision-Session': arm['epoch']}


def stream_fixture(monkeypatch, ingress):
  feature = api()
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE+100_000_000)
  app = web.Application()
  app['sidevision_track_ingress'] = ingress
  app.router.add_get(PATH, feature.observation_stream)
  return feature, TestServer(app)


def test_detect_only_uses_paired_fresh_camera_without_control_mailbox(setup, monkeypatch):
  from openpilot.selfdrive.modeld.sidevision_track.notice import CutinDisplay, HOLD_NS
  ingress, _, arm = setup
  feature, server = stream_fixture(monkeypatch, ingress)
  path = '/api/sidevision/track/cutin-display'
  server.app.router.add_post(path, feature.cutin_display)
  add_sources(ingress.cache, 1, BASE)
  marker = ingress.runtime/'display-cutin.json'
  (ingress.runtime/'arm.json').unlink()

  async def run():
    async with TestClient(server) as client:
      packet = {'frame': 1, 'stamp': BASE}
      monkeypatch.setattr(feature, 'is_usb_peer', lambda *_: False)
      assert (await client.post(path, headers=headers(arm), json=packet)).status == 403
      monkeypatch.setattr(feature, 'is_usb_peer', lambda *_: True)
      assert (await client.post(path, json=packet)).status == 403
      for invalid in ({'frame': 2}, {'stamp': BASE-1}, {'acceleration': -.5}):
        assert (await client.post(path, headers=headers(arm), json={**packet, **invalid})).status == 400
      approach = dict(packet, stage='approach')
      for invalid in (dict(packet, stage='brake'), dict(approach, command=1)):
        assert (await client.post(path, headers=headers(arm), json=invalid)).status == 400
      assert (await client.post(path, headers=headers(arm), json=approach)).status == 200
      assert not marker.exists() and CutinDisplay(marker).approaching(BASE+100_000_000)
      monkeypatch.setattr(feature, 'clock_ns', lambda: BASE+600_000_000)
      assert (await client.post(path, headers=headers(arm), json=approach)).status == 400
      assert (await client.post(path, headers=headers(arm), json=packet)).status == 200
      assert not (ingress.runtime/'observation.json').exists() and not (ingress.runtime/'arm.json').exists()
      reader = CutinDisplay(marker)
      assert reader.detected(BASE+100_000_000)
      assert not reader.detected(BASE+HOLD_NS)
      monkeypatch.setattr(feature, 'clock_ns', lambda: BASE+HOLD_NS)
      assert (await client.post(path, headers=headers(arm), json=packet)).status == 400

  asyncio.run(run())


def test_stream_authenticates_before_upgrade_and_cannot_revoke_another_arm(setup, monkeypatch):
  ingress, _, arm = setup
  feature, server = stream_fixture(monkeypatch, ingress)
  add_sources(ingress.cache, 1, BASE)
  ingress.accept(raw_packet(1, BASE), CONFIG['token'], BASE+40_000_000)
  before = (ingress.runtime/'observation.json').read_bytes()

  async def run():
    async with TestClient(server) as client:
      good = headers(arm)
      for changes in (None, {'Authorization': 'Bearer invalid'}, {'X-Sidevision-Session':'old'}, {}):
        monkeypatch.setattr(feature, 'is_usb_peer', lambda *_, usb=changes is not None: usb)
        fields = {**good, **(changes or {})}
        if changes == {}:
          fields.pop('X-Sidevision-Session')
        with pytest.raises(aiohttp.WSServerHandshakeError) as error:
          await client.ws_connect(PATH, headers=fields)
        assert error.value.status == 403
      assert (ingress.runtime/'observation.json').read_bytes() == before

  asyncio.run(run())


def test_idle_marker_needs_negotiation_and_live_arm_and_cannot_refresh_mailbox(setup, monkeypatch):
  ingress, _, arm = setup
  feature, server = stream_fixture(monkeypatch, ingress)
  monkeypatch.setattr(feature, 'is_usb_peer', lambda *_: True)
  add_sources(ingress.cache, 1, BASE)
  add_sources(ingress.cache, 2, BASE+1)

  async def run():
    async with TestClient(server) as client:
      async with client.ws_connect(PATH, headers=headers(arm)) as old:
        await old.send_bytes(b'IDLE')
        assert (await old.receive_json())['reason'] == 'invalid_observation_payload'
      async with client.ws_connect(PATH, headers=headers(arm), protocols=(feature.IDLE_PROTOCOL,)) as ws:
        assert ws.protocol == feature.IDLE_PROTOCOL
        await ws.send_bytes(json.dumps(raw_packet(1, BASE)).encode())
        assert (await ws.receive_json())['accepted']
        prior = ingress.last_delivery
        before = (ingress.runtime/'observation.json').read_bytes()
        for _ in range(4):
          await ws.send_bytes(b'IDLE')
          await asyncio.sleep(.8)
        assert ingress.last_delivery is prior and (ingress.runtime/'observation.json').read_bytes() == before
        await ws.send_bytes(json.dumps(raw_packet(2, BASE+1)).encode())
        reply = await ws.receive_json()
        assert reply['accepted'] and reply['source_frame_id'] == 2
        Sessions(ingress).arm(CONFIG['token'], None, BASE+50_000_000)
        await ws.send_bytes(b'IDLE')
        assert (await ws.receive()).type == aiohttp.WSMsgType.CLOSE

  asyncio.run(run())


def test_stream_requires_exact_fresh_frames_and_reports_recovery(setup, monkeypatch):
  ingress, _, arm = setup
  feature, server = stream_fixture(monkeypatch, ingress)
  monkeypatch.setattr(feature, 'is_usb_peer', lambda *_: True)
  for fid, stamp in ((1,BASE-100_000_001), (2,BASE), (3,BASE+1)):
    add_sources(ingress.cache, fid, stamp)

  async def run():
    async with TestClient(server) as client, client.ws_connect(PATH, headers=headers(arm)) as ws:
      for fid, stamp, reason in [(1, BASE-100_000_001, 'stale_or_future_source'), (2, BASE, 'receiving'),
                                 (2, BASE, 'duplicate_or_reordered_observation'), (3, BASE, 'source_timestamp_mismatch'),
                                 (999, BASE, 'source_frame_unavailable'), (3, BASE+1, 'receiving')]:
        await ws.send_bytes(json.dumps(raw_packet(fid, stamp)).encode())
        reply = await ws.receive_json()
        assert reply['source_frame_id'] == fid and reply['source_timestamp_ns'] == stamp
        assert reply['session_id'] == arm['epoch'] and reply['reason'] == reason
        assert reply['accepted'] == (reason == 'receiving') == (ingress.runtime/'observation.json').exists()
        assert 0 <= reply['source_wait_ms'] <= reply['handler_ms']
        assert reply['ingress_age_ms'] == reply['check_age_ms'] == (BASE+100_000_000-stamp)/1e6
        assert CONFIG['token'] not in str(reply)
      await ws.send_bytes(b'{')
      bad = await ws.receive_json()
      assert bad['reason'] == 'invalid_observation_payload'
      assert 'ingress_age_ms' not in bad and 'check_age_ms' not in bad
      assert not (ingress.runtime/'observation.json').exists()

  asyncio.run(run())


def test_age_at_arrival_and_actual_validation_are_independent_of_reject_cleanup(setup, monkeypatch):
  ingress, _, arm = setup
  feature = api()
  now = [BASE+186_000_000]
  monkeypatch.setattr(feature, 'clock_ns', lambda: now[0])
  add_sources(ingress.cache, 1, BASE)
  async def delayed(*args):
    now[0] += 16_000_000
  monkeypatch.setattr(feature, 'refresh_sources', delayed)
  original = feature.reject_observation
  async def cleanup(*args):
    now[0] += 7_000_000
    return await original(*args)
  monkeypatch.setattr(feature, 'reject_observation', cleanup)
  reply = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], json.dumps(raw_packet(1, BASE)), now[0]))
  assert reply['accepted'] is False and reply['reason'] == 'stale_or_future_source'
  assert (reply['ingress_age_ms'], reply['check_age_ms'], reply['source_age_ms']) == (186., 202., 209.)
  assert 'expired_age_ms' not in reply and 'expired_phase' not in reply
  assert not (ingress.runtime/'observation.json').exists()


@pytest.mark.parametrize('during_wait', [False, True])
def test_rearm_closes_old_stream_without_publishing_or_invalidating_new_frame(setup, monkeypatch, during_wait):
  ingress, _, arm = setup
  feature, server = stream_fixture(monkeypatch, ingress)
  monkeypatch.setattr(feature, 'is_usb_peer', lambda *_: True)
  add_sources(ingress.cache, 1, BASE)
  add_sources(ingress.cache, 2, BASE+1)
  replacement = []

  async def rearm(*_):
    new = Sessions(ingress).arm(CONFIG['token'], None, BASE+50_000_000)
    assert new['epoch'] != arm['epoch']
    ingress.accept(raw_packet(1, BASE), CONFIG['token'], BASE+100_000_000)
    replacement.append((ingress.runtime/'observation.json').read_bytes())

  async def run():
    async with TestClient(server) as client, client.ws_connect(PATH, headers=headers(arm)) as ws:
      if during_wait:
        monkeypatch.setattr(feature, 'refresh_sources', rearm)
      else:
        await rearm()
      await ws.send_bytes(json.dumps(raw_packet(2, BASE+1)).encode())
      assert (await ws.receive()).type == aiohttp.WSMsgType.CLOSE
      assert replacement == [(ingress.runtime/'observation.json').read_bytes()]

  asyncio.run(run())


@asynccontextmanager
async def isolated(feature, ingress, monkeypatch, port):
  thread_ids = []

  async def sources(owner):
    thread_ids.append(get_ident())
    add_sources(owner.cache, 1, BASE)
    add_sources(owner.cache, 2, BASE+1)
    await asyncio.Event().wait()

  monkeypatch.setattr(feature, 'USB_HOST', '127.0.0.1')
  monkeypatch.setattr(feature, 'USB_PORT', port)
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE+100_000_000)
  monkeypatch.setattr(feature, 'is_usb_peer', lambda *_: True)
  monkeypatch.setattr(feature, 'Ingress', lambda: ingress)
  monkeypatch.setattr(feature, 'collect', sources)
  app = web.Application()
  feature.register(app)
  async with TestClient(TestServer(app)) as client:
    for _ in range(100):
      if thread_ids:
        break
      await asyncio.sleep(.005)
    assert thread_ids and thread_ids[0] != get_ident()
    yield client
  assert not ingress.input_loop.is_running()
  assert not (ingress.runtime/'observation.json').exists()


def test_isolated_listener_and_http_share_one_ordered_mailbox(setup, monkeypatch):
  ingress, _, arm = setup
  feature = api()
  assert feature.USB_HOST == '192.168.60.1' and feature.USB_PORT == 7018

  async def run():
    with socket.socket() as sock:
      sock.bind(('127.0.0.1', 0))
      port = sock.getsockname()[1]
    async with isolated(feature, ingress, monkeypatch, port) as client, aiohttp.ClientSession() as session:
      for _ in range(100):
        status = await (await client.get('/api/sidevision/track/status')).json()
        if status.get('observation_stream') == feature.OBSERVATION_STREAM:
          break
        await asyncio.sleep(.01)
      assert status['observation_stream'] == feature.OBSERVATION_STREAM
      assert status['observation_max_fps'] == 20
      async with session.ws_connect(f'http://127.0.0.1:{port}'+PATH, headers=headers(arm)) as ws:
        await ws.send_bytes(json.dumps(raw_packet(1, BASE)).encode())
        assert (await ws.receive_json())['accepted']
      for fid, expected in ((1,400), (2,200)):
        response = await client.post('/api/sidevision/track/observation', headers=headers(arm), json=raw_packet(fid, BASE+fid-1))
        assert response.status == expected
      assert (await session.get(f'http://127.0.0.1:{port}/api/sidevision/track/status')).status == 404
      Sessions(ingress).disarm()
      for _ in range(120):
        if not ingress.usb_listening:
          break
        await asyncio.sleep(.01)
      assert not ingress.usb_listening

  asyncio.run(run())


def test_occupied_usb_port_keeps_legacy_http_and_does_not_advertise_stream(setup, monkeypatch):
  ingress, _, arm = setup
  feature = api()

  async def run():
    with socket.socket() as sock:
      sock.bind(('127.0.0.1', 0))
      sock.listen(1)
      async with isolated(feature, ingress, monkeypatch, sock.getsockname()[1]) as client:
        status = await (await client.get('/api/sidevision/track/status')).json()
        assert status['armed'] and 'observation_stream' not in status
        response = await client.post('/api/sidevision/track/observation', headers=headers(arm), json=raw_packet(1, BASE))
        assert (await response.json())['accepted']

  asyncio.run(run())


@pytest.mark.parametrize('publish_age,accepted', [(149, True), (190, True), (199, True), (200, False), (221, False)])
def test_mailbox_checks_age_after_writing_before_rename(setup, monkeypatch, publish_age, accepted):
  ingress, _, arm = setup
  feature = api()
  add_sources(ingress.cache, 1, BASE)
  path = ingress.runtime/'observation.json'
  pending = path.with_suffix('.pending')
  now = [BASE+133_000_000]
  def clock():
    if pending.exists() and pending.stat().st_size:
      now[0] = BASE+publish_age*1_000_000
    return now[0]
  monkeypatch.setattr(feature, 'clock_ns', clock)
  reply = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], json.dumps(raw_packet(1, BASE)), now[0]))
  assert reply['accepted'] is accepted and reply['check_age_ms'] == 133
  assert path.exists() is accepted and not pending.exists()
  assert (ingress.last is not None) is accepted
  if accepted:
    assert reply['published_age_ms'] == publish_age
    assert 'expired_phase' not in reply and 'expired_age_ms' not in reply
  else:
    assert reply['reason'] == 'stale_or_future_source' and 'published_age_ms' not in reply
    assert (reply['expired_phase'], reply['expired_age_ms']) == ('observation', publish_age)
  timing = asyncio.run(feature.status_data(ingress, {}, None))['application']['delivery_timing']
  assert timing['published'] == int(accepted)
  assert timing['expired_before_publish'] == int(not accepted)
  assert timing['less_than_50ms_left'] == int(accepted and publish_age > 150)
  assert timing['less_than_10ms_left'] == int(accepted and publish_age > 190)
  assert not ingress.delivery_timing('new-epoch')


def test_session_expiry_during_validation_cannot_publish(setup):
  ingress, _, arm = setup
  add_sources(ingress.cache, 1, BASE)
  from openpilot.selfdrive.modeld.sidevision_track.runtime import atomic_json
  arm['expires_ns'] = BASE+150_000_000
  atomic_json(ingress.runtime/'arm.json', arm)
  with pytest.raises(ValueError, match='session_not_armed'):
    ingress.accept(raw_packet(1, BASE), CONFIG['token'], BASE+100_000_000, clock=lambda:arm['expires_ns'])
  assert not (ingress.runtime/'observation.json').exists()
  assert not (ingress.runtime/'observation.pending').exists()


def test_expiry_during_atomic_rename_revokes_without_success_receipt(setup, monkeypatch):
  ingress, _, arm = setup
  feature = api()
  add_sources(ingress.cache, 1, BASE)
  path = ingress.runtime/'observation.json'
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE+(200_000_000 if path.exists() else 190_000_000))
  raw = json.dumps(raw_packet(1, BASE))
  reply = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], raw, BASE+190_000_000))
  assert reply['accepted'] is False and reply['reason'] == 'stale_or_future_source'
  assert not path.exists() and ingress.last is None
  assert ingress.delivery_timing(arm['epoch'])['expired_at_publish'] == 1
  assert (reply['expired_phase'], reply['expired_age_ms']) == ('commit', 200.)


def test_expiry_during_validation_is_distinct_from_rejection_and_next_request(setup, monkeypatch):
  ingress, _, arm = setup
  feature = api()
  add_sources(ingress.cache, 1, BASE)
  now = [BASE+199_020_000]
  monkeypatch.setattr(feature, 'clock_ns', lambda: now[0])
  original = ingress.cache.bind
  def delayed(*args):
    bound = original(*args)
    now[0] = BASE+200_100_000
    return bound
  monkeypatch.setattr(ingress.cache, 'bind', delayed)
  reject = feature.reject_observation
  async def cleanup(*args):
    now[0] = BASE+207_999_000
    return await reject(*args)
  monkeypatch.setattr(feature, 'reject_observation', cleanup)
  raw = json.dumps(raw_packet(1, BASE))
  reply = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], raw, now[0]))
  assert not reply['accepted'] and reply['expired_phase'] == 'validation'
  assert reply['validation_ms'] == 1.08 and 'stage_ms' not in reply
  assert (reply['check_age_ms'], reply['expired_age_ms'], reply['source_age_ms']) == (199.02, 200.1, 207.999)
  assert not any((ingress.runtime/name).exists() for name in ('observation.json', 'commit.json'))
  monkeypatch.setattr(ingress.cache, 'bind', original)
  add_sources(ingress.cache, 2, BASE+100_000_000)
  raw = json.dumps(raw_packet(2, BASE+100_000_000))
  reply = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], raw, now[0]))
  assert reply['accepted'] and 'expired_phase' not in reply and 'expired_age_ms' not in reply


@pytest.mark.parametrize('phase,validated,staged,final', [
  ('observation', 176_000, 221_841, None),
  ('commit', 196_300, 197_100, 210_052),
])
def test_expiry_separates_validation_from_staging_and_cleanup(setup, monkeypatch, phase, validated, staged, final):
  ingress, _, arm = setup
  feature = api()
  add_sources(ingress.cache, 1, BASE)
  # Synthetic intermediate checks. Only the initial, expiry and cleanup
  # ages were recorded for these two attempts.
  checked = 173_749 if final is None else 195_112
  expired = final or staged
  cleanup = 280_305 if final is None else 211_512
  times = iter([checked, checked, checked, validated, staged] + ([final] if final else []))
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE + 1000 * next(times, cleanup))
  raw = json.dumps(raw_packet(1, BASE))
  reply = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], raw, BASE + 1000*checked))
  assert not reply['accepted'] and reply['expired_phase'] == phase
  assert reply['expired_age_ms'] == expired / 1000 and reply['source_age_ms'] == cleanup / 1000
  assert reply['validation_ms'] == (validated-checked) / 1000
  assert reply['stage_ms'] == (expired-validated) / 1000
  assert 'published_age_ms' not in reply and 'commit_return_age_ms' not in reply
  assert not list(ingress.runtime.glob('*.pending'))
  assert not any((ingress.runtime/name).exists() for name in ('observation.json', 'commit.json'))


@pytest.mark.parametrize('initial', [.005, .0002])
@pytest.mark.parametrize('age', [199_999_999, 200_000_000])
def test_ingress_shortens_only_sync_work_and_restores_interval_on_exit(setup, monkeypatch, initial, age):
  ingress, _, arm = setup
  feature = api()
  add_sources(ingress.cache, 1, BASE)
  raw = json.dumps(raw_packet(1, BASE))
  original = sys.getswitchinterval()
  try:
    sys.setswitchinterval(initial)
    default = sys.getswitchinterval()
    short = min(default, .00025)
    monkeypatch.setattr(feature, 'clock_ns', lambda: BASE + age)
    before = ingress.accept
    async def refresh(*_args):
      assert sys.getswitchinterval() == default
      await asyncio.sleep(0)
      assert sys.getswitchinterval() == default
    def accept(*args, **kwargs):
      assert sys.getswitchinterval() == short
      return before(*args, **kwargs)
    monkeypatch.setattr(feature, 'refresh_sources', refresh)
    monkeypatch.setattr(ingress, 'accept', accept)
    reply = asyncio.run(feature.ingest(ingress, CONFIG['token'], arm['epoch'], raw, BASE + age))
    assert sys.getswitchinterval() == default
    assert reply['accepted'] is (age < 200_000_000)
    with pytest.raises(PermissionError):
      asyncio.run(feature.ingest(ingress, CONFIG['token'], 'other', raw, BASE + age))
    assert sys.getswitchinterval() == default
  finally:
    sys.setswitchinterval(original)


def test_observation_timeslice_respects_new_interval_set_inside(monkeypatch):
  feature = api()
  intervals = [.005]
  monkeypatch.setattr(feature.sys, 'getswitchinterval', lambda: intervals[-1])
  monkeypatch.setattr(feature.sys, 'setswitchinterval', intervals.append)
  with feature.observation_timeslice():
    with feature.observation_timeslice():
      assert intervals == [.005, .00025]
    intervals.append(.0003)
  assert intervals == [.005, .00025, .0003]


def test_disabled_native_settings_block_late_approach_and_detection(setup, monkeypatch):
  from openpilot.selfdrive.modeld.sidevision_track.strength import NATIVE_DEFAULTS
  ingress, _, _ = setup
  feature, server = stream_fixture(monkeypatch, ingress)
  path = '/api/sidevision/track/cutin-display'
  server.app.router.add_post(path, feature.cutin_display)
  add_sources(ingress.cache, 1, BASE)
  manager = Sessions(ingress)
  cfg = manager.pair({k: v for k, v in CONFIG['perception_sha256'].items() if k != 'road_engine'})
  manager.set_strength(cfg['token'], NATIVE_DEFAULTS, dict(NATIVE_DEFAULTS, entry=False))
  monkeypatch.setattr(feature, 'is_usb_peer', lambda *_: True)

  async def run():
    async with TestClient(server) as client:
      for stage in ({}, {'stage': 'approach'}):
        response = await client.post(path, headers={'Authorization': 'Bearer '+cfg['token']}, json={'frame': 1, 'stamp': BASE, **stage})
        assert response.status == 409
      assert not any(ingress.runtime.glob('display-*.json'))

  asyncio.run(run())
