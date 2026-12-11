"""Camera-time deadline regressions through real schema and native policy."""

import asyncio
import importlib.util
from pathlib import Path

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

from test_track import BASE, CONFIG, Subscriber, add_sources, native_model, raw_packet
from test_track import setup as setup


def test_missing_observation_is_not_missing_configuration(setup):
  ingress, hook, arm = setup
  model = native_model(BASE)
  hook.update(model, Subscriber(BASE), True, BASE + 100_000_000)
  assert model.sidevisionTrack.reason == 'observation_unavailable'
  assert model.sidevisionTrack.sessionId == arm['epoch']
  assert not model.sidevisionTrack.active
  (ingress.runtime / 'arm.json').unlink()
  hook.update(model, Subscriber(BASE), True, BASE + 100_000_000)
  assert model.sidevisionTrack.reason == 'session_not_armed'


def test_http_reports_the_actual_freshness_rejection(setup, monkeypatch):
  path = Path(__file__).resolve().parents[2] / 'openpilot/selfdrive/carrot/server/features/sidevision_track.py'
  spec = importlib.util.spec_from_file_location('latency_ingress_api', path)
  feature = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(feature)
  ingress, hook, _ = setup
  add_sources(ingress.cache, 10, BASE)
  now = BASE + 250_000_000
  monkeypatch.setattr(feature, 'clock_ns', lambda: now)
  monkeypatch.setattr(feature, 'is_usb_peer', lambda *_: True)

  async def run():
    app = web.Application()
    app['sidevision_track_ingress'] = ingress
    app.router.add_post('/observation', feature.observation)
    async with TestClient(TestServer(app)) as client:
      response = await client.post('/observation', json=raw_packet(10, BASE), headers={'Authorization': 'Bearer ' + CONFIG['token']})
      assert response.status == 400
      data = await response.json()
      assert data['reason'] == 'stale_or_future_source'
      assert data['source_age_ms'] == 250
      assert data['freshness_limit_ms'] == 200
      assert not data['accepted']
      assert CONFIG['token'] not in str(data)
      model = native_model(now)
      hook.update(model, Subscriber(now), True, now)
      assert model.sidevisionTrack.reason == 'observation_unavailable'
      assert not model.sidevisionTrack.active

  asyncio.run(run())


@pytest.mark.parametrize('period_ms,contributes', [(200, False), (100, True)])
def test_source_lease_requires_continuous_supply_without_relaxing_deadline(setup, period_ms, contributes):
  ingress, hook, _ = setup
  active = []
  last = None
  # 70 ms camera-to-ingress transport, 20 Hz model loop. A 5 Hz input leaves
  # gaps in the existing 200 ms lease; 10 Hz supplies fresh evidence throughout.
  for tick in range(100, 1201, 50):
    source_ms = ((tick - 70) // period_ms) * period_ms
    if source_ms != last:
      stamp, fid = BASE + source_ms * 1_000_000, source_ms // 50
      add_sources(ingress.cache, fid, stamp, curvature=0.01)
      ingress.accept(raw_packet(fid, stamp, curvature=0.01), CONFIG['token'], stamp + 70_000_000)
      last = source_ms
    now = BASE + tick * 1_000_000
    model = native_model(now, 0.01)
    hook.update(model, Subscriber(now), True, now)
    active.append(model.sidevisionTrack.active)
  assert any(active) is contributes
