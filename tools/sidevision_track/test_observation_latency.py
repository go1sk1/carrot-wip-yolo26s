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


@pytest.mark.parametrize('field,reason', [
  ('disabled', 'selfdrive_inactive'), ('brakePressed', 'driver_override'), ('steeringPressed', 'driver_override'), ('park', 'gear_not_forward'),
  ('unhealthy', 'model_or_source_invalid'), ('invalid_speed', 'invalid_vehicle_speed'),
])
def test_accepted_input_distinguishes_why_model_cannot_request(setup, field, reason):
  ingress, hook, _ = setup
  now = BASE + 120_000_000
  add_sources(ingress.cache, 1, BASE, curvature=.01)
  ingress.accept(raw_packet(1, BASE, curvature=.01), CONFIG['token'], now)
  model, sm = native_model(BASE + 50_000_000, .01), Subscriber(BASE)
  if field == 'disabled':
    sm['selfdriveState'].active = False
  elif field in ('brakePressed', 'steeringPressed'):
    setattr(sm['carState'], field, True)
  elif field == 'park':
    sm['carState'].gearShifter = 'park'
  elif field == 'unhealthy':
    sm.valid['liveCalibration'] = False
  else:
    sm['carState'].vEgo = float('nan')
  hook.update(model, sm, True, now)
  assert not model.sidevisionTrack.active and model.sidevisionTrack.reason == reason
  assert hook.policy.corridor_count == 0


def test_model_diagnostics_count_once_per_decision_and_reset_on_session_change(setup, monkeypatch):
  from test_source_history import api
  feature = api()
  ingress, _, arm = setup
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE + 199_000_000)

  def publish(i, reason, *, session=arm['epoch'], lateral=False, valid=True):
    track = {'sessionId': session, 'reason': reason, 'decisionMonoTime': BASE+i, 'lateralActive': lateral,
                 'lateralReason': 'confirming_visual_path' if reason == 'observing' else ''}
    ingress.cache.add('modelV2', BASE+i+1, valid, {'frameId': i, 'timestampEof': BASE, 'track': track})

  def report():
    return asyncio.run(feature.status_data(ingress, {}, None))['application'].get('model_decisions')

  publish(1, 'selfdrive_inactive')
  publish(1, 'selfdrive_inactive')
  publish(2, 'driver_override')
  publish(3, 'observing')
  publish(4, 'native_turn_lane_assist', lateral=True)
  publish(5, 'untrusted value', valid=False)
  assert report() == {'samples': 5, 'lateral_requests': 1, 'longitudinal_requests': 0,
                          'reasons': {'selfdrive_inactive': 1, 'driver_override': 1, 'confirming_visual_path': 1,
                                   'lateral_request': 1, 'model_invalid': 1}}
  publish(6, 'observing', session='b'*32)
  assert report() is None
  publish(7, 'not a code')
  assert report()['reasons'] == {'other': 1}
  for i in range(8, 100):
    publish(i, f'unknown_{i}')
  assert len(report()['reasons']) <= 17 and sum(report()['reasons'].values()) == 93
  assert len(feature.status_bytes(asyncio.run(feature.status_data(ingress, {}, None)))) <= 16384
