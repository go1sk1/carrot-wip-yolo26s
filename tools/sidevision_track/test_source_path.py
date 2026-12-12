"""JS-22 native-path regressions: real ingress and modeld consumer, no vehicle."""
import asyncio
import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from openpilot.selfdrive.modeld.sidevision_track.geometry import Geometry
from openpilot.selfdrive.modeld.sidevision_track.runtime import read_json
from test_track import BASE, CONFIG, Subscriber, add_sources, cycle, native_model, raw_packet, source_path
from test_track import setup as setup


def install_path(ingress, fid, stamp, path):
  add_sources(ingress.cache, fid, stamp, curvature=.01)
  ingress.cache.models[fid]['value']['position'] = deepcopy(path)


def jitter_path():
  path = source_path(.01)
  path['x'][:2] = [.005, .004]
  path['y'][:2] = [.01*x*x/2 for x in path['x'][:2]]
  return path


def test_near_origin_jitter_keeps_the_actual_forward_path(setup):
  ingress, _, _ = setup
  path = jitter_path()
  install_path(ingress, 1, BASE, path)
  result = ingress.accept(raw_packet(1, BASE, curvature=.01), CONFIG['token'], BASE+100_000_000)
  assert result['path_ready'] is True
  assert result['path'] == {k: v[1:] for k, v in path.items()}
  assert ingress.cache.models[1]['value']['position'] == path
  assert result['source_path']['discarded_initial_points'] == 1
  geometry = Geometry(result['calibration'], result['width'], result['height'])
  for x, y in ((5., .3), (12., -.5), (30., 1.)):
    assert geometry.ground(*geometry.project(x, y, 0.), result['path']) == pytest.approx((x, y))


@pytest.mark.parametrize('xs', [[0.]*33, [i*.001 for i in range(33)], [(-1)**i*.005 for i in range(33)]])
def test_stationary_short_path_is_received_without_enabling_control(setup, xs):
  ingress, hook, _ = setup
  path = {'x': xs, 'y': [0.]*33, 'z': [0.]*33}
  install_path(ingress, 1, BASE, path)
  result = ingress.accept(raw_packet(1, BASE), CONFIG['token'], BASE+100_000_000)
  assert result['path_ready'] is False
  assert result['path'] == {'x': [], 'y': [], 'z': []}  # Older consumers also fail closed.
  assert ingress.last_delivery['accepted'] is True
  assert ingress.last_delivery['reason'] == 'source_path_waiting'
  assert ingress.last_delivery['source_path']['input_points'] == 33
  assert read_json(ingress.runtime/'observation.json')['path_ready'] is False
  model = native_model(BASE+120_000_000, .01)
  hook.update(model, Subscriber(BASE+120_000_000), True, BASE+120_000_000)
  assert model.sidevisionTrack.reason == 'source_path_waiting'
  assert not model.sidevisionTrack.active
  assert model.sidevisionTrack.curvatureDelta == 0
  assert not model.sidevisionTrack.longitudinalActive


def test_real_forward_reversal_does_not_select_a_later_branch(setup):
  ingress, _, _ = setup
  path = source_path(.01)
  path['x'][8] = 9.
  install_path(ingress, 1, BASE, path)
  result = ingress.accept(raw_packet(1, BASE), CONFIG['token'], BASE+100_000_000)
  assert result['path'] == {k: v[:8] for k, v in path.items()}


def test_path_behind_camera_does_not_recover_to_an_unrelated_later_branch(setup):
  ingress, _, _ = setup
  path = jitter_path()
  path['x'][1] = -5.
  install_path(ingress, 1, BASE, path)
  result = ingress.accept(raw_packet(1, BASE), CONFIG['token'], BASE+100_000_000)
  assert result['path_ready'] is False


@pytest.mark.parametrize('broken', [None, {}, {'x': [0.]*32, 'y': [0.]*33, 'z': [0.]*33},
                                     {'x': [float('nan')]*33, 'y': [0.]*33, 'z': [0.]*33}])
def test_malformed_native_paths_still_reject(setup, broken):
  ingress, _, _ = setup
  install_path(ingress, 1, BASE, broken)
  with pytest.raises(ValueError, match='source_path_unavailable'):
    ingress.accept(raw_packet(1, BASE), CONFIG['token'], BASE+100_000_000)
  assert not (ingress.runtime/'observation.json').exists()


def test_waiting_path_still_validates_detection_boxes_and_time(setup):
  ingress, _, _ = setup
  install_path(ingress, 1, BASE, {'x': [0.]*33, 'y': [0.]*33, 'z': [0.]*33})
  packet = raw_packet(1, BASE)
  packet['detections'] = [{'track_id': 1, 'class_id': 2, 'confidence': .9, 'box': [0, 0, -1, 10]}]
  with pytest.raises(ValueError, match='invalid_detection_box'):
    ingress.accept(packet, CONFIG['token'], BASE+100_000_000)
  with pytest.raises(ValueError, match='stale_or_future_source'):
    ingress.accept(raw_packet(1, BASE), CONFIG['token'], BASE+200_000_001)
  assert not (ingress.runtime/'observation.json').exists()


def test_waiting_path_clears_old_assistance_and_recovery_needs_new_evidence(setup):
  ingress, hook, _ = setup
  for i in range(4):
    model, _, _, _ = cycle(setup, i, curvature=.01)
  assert model.sidevisionTrack.active
  stamp = BASE+4*50_000_000
  install_path(ingress, 4, stamp, {'x': [0.]*33, 'y': [0.]*33, 'z': [0.]*33})
  ingress.accept(raw_packet(4, stamp), CONFIG['token'], stamp+70_000_000)
  now = stamp+100_000_000
  hook.update(model, Subscriber(now), True, now)
  assert not model.sidevisionTrack.active
  assert hook.policy.corridor_count == 0 and not hook.policy.tracks
  for i in range(5, 8):
    model, _, _, _ = cycle(setup, i, curvature=.01)
    assert bool(model.sidevisionTrack.active) is (i == 7)


def test_http_waiting_path_is_a_received_observation_with_explicit_readiness(setup, monkeypatch):
  feature_path = Path(__file__).resolve().parents[2]/'openpilot/selfdrive/carrot/server/features/sidevision_track.py'
  spec = importlib.util.spec_from_file_location('track_source_path_http', feature_path)
  feature = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(feature)
  ingress, _, _ = setup
  install_path(ingress, 1, BASE, {'x': [0.]*33, 'y': [0.]*33, 'z': [0.]*33})
  monkeypatch.setattr(feature, 'is_usb_peer', lambda *_: True)
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE+100_000_000)
  async def run():
    app = web.Application()
    app['sidevision_track_ingress'] = ingress
    app.router.add_post('/observation', feature.observation)
    async with TestClient(TestServer(app)) as client:
      response = await client.post('/observation', json=raw_packet(1, BASE), headers={'Authorization': 'Bearer '+CONFIG['token']})
      value = await response.json()
      assert response.status == 200 and value['accepted'] is True
      assert value['reason'] == 'source_path_waiting' and value['source_path']['ready'] is False
      assert CONFIG['token'] not in str(value)
  asyncio.run(run())
