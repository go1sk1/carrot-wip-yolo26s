"""Real-schema ingress -> modeld -> final control-consumer regressions, no vehicle."""
import asyncio
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from openpilot.cereal import car, log
from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist, LongitudinalAssist
from openpilot.selfdrive.modeld.sidevision_track.geometry import CAMERAS, Geometry
from openpilot.selfdrive.modeld.sidevision_track.hook import TrackHook
from openpilot.selfdrive.modeld.sidevision_track.ingress import Ingress
from openpilot.selfdrive.modeld.sidevision_track.runtime import MAX_AGE_NS, SourceCache, armed, atomic_json, config_id, configuration, read_json

spec = importlib.util.spec_from_file_location('track_jetson', Path(__file__).with_name('jetson.py'))
jetson = importlib.util.module_from_spec(spec)
spec.loader.exec_module(jetson)
spec = importlib.util.spec_from_file_location('track_session', Path(__file__).with_name('session.py'))
session = importlib.util.module_from_spec(spec)
spec.loader.exec_module(session)

BASE = 10_000_000_000
HASHES = {'engine': 'a'*64, 'road_engine': 'b'*64, 'profile': 'c'*64}
CONFIG = {'schema': 1, 'enabled': True, 'token': 'd'*64, 'perception_sha256': HASHES}


def source_path(curvature=0.):
  xs = [i*1.5 for i in range(33)]
  return {'x': xs, 'y': [curvature*x*x/2 for x in xs], 'z': [0.]*33}


def image_masks(sensor='ox03c10', curvature=0., center=.25):
  sw, sh, focal = CAMERAS[sensor]
  w, h = (526, 330) if sensor != 'os04c10' else (472, 267)
  rows, columns = np.indices((h, w))
  forward = (focal*h/sh*1.2) / np.maximum(rows-h/2, 1)
  right = (columns-w/2)*forward/(focal*w/sw)
  offset = right-(curvature*forward**2/2+center)
  valid = (rows > h/2) & (forward >= 3) & (forward <= 45)
  return np.stack((valid & (abs(offset) < 5.), valid & (abs(abs(offset)-1.8) < .08)))


def raw_packet(fid, stamp, *, curvature=0., sensor='ox03c10', object_y=None, object_x=10., center=.25):
  masks = image_masks(sensor, curvature, center)
  height, width = masks.shape[1:]
  detections = []
  if object_y is not None:
    geometry = Geometry({'sensor': sensor, 'rpy': [0., 0., 0.], 'height': 1.2}, width, height)
    u, v = geometry.project(object_x, object_y, 0.)
    detections = [{'track_id': 1, 'class_id': 2, 'confidence': .9, 'box': [u-15, v-60, u+15, v]}]
  row = {'session': 'jetson-a', 'source_frame_id': fid, 'source_timestamp_eof_ns': stamp,
             'width': width, 'height': height, 'detections': detections}
  return jetson.pack_packet(row, masks, HASHES, False)


def add_sources(cache, fid, stamp, *, curvature=0., sensor='ox03c10'):
  cache.add('roadCameraState', stamp+1_000_000, True, {'frameId': fid, 'timestampEof': stamp, 'sensor': sensor})
  cache.add('modelV2', stamp+40_000_000, True, {'frameId': fid, 'timestampEof': stamp, 'position': source_path(curvature)})
  cache.add('liveCalibration', stamp-1_000_000, True, {'calStatus': 'calibrated', 'rpyCalib': [0., 0., 0.], 'height': [1.2]})


def vehicle(speed=5.):
  return car.CarState.new_message(vEgo=speed, aEgo=0., gearShifter='drive')


def native_model(stamp, curvature=0.):
  model = log.ModelDataV2.new_message(frameId=10, timestampEof=stamp)
  model.position = source_path(curvature)
  model.action = {'desiredCurvature': curvature, 'desiredAcceleration': 1., 'desiredVelocity': 5.}
  return model


class Subscriber(dict):
  def __init__(self, stamp, cs=None):
    super().__init__(carState=vehicle() if cs is None else cs,
      carControl=SimpleNamespace(latActive=True, longActive=True),
      selfdriveState=SimpleNamespace(active=True, enabled=True),
      liveCalibration=SimpleNamespace(calStatus='calibrated'))
    self.valid = dict.fromkeys(self, True)
    self.alive = dict.fromkeys(self, True)
    self.logMonoTime = dict.fromkeys(self, stamp)

  def all_checks(self, service_list):
    return all(self.valid.get(k, True) and self.alive.get(k, True) for k in service_list)


@pytest.fixture
def setup(tmp_path):
  config_path, runtime = tmp_path/'config.json', tmp_path/'runtime'
  atomic_json(config_path, CONFIG)
  arm = {'schema': 1, 'boot_id': 'boot-a', 'epoch': 'e'*32, 'config_id': config_id(CONFIG),
             'issued_ns': BASE-1_000_000_000, 'expires_ns': BASE+600_000_000_000}
  atomic_json(runtime/'arm.json', arm)
  return Ingress(config_path, runtime, 'boot-a'), TrackHook(config_path, runtime, 'boot-a'), arm


def cycle(setup, i, *, curvature=0., sensor='ox03c10', object_y=None, object_x=10., speed=5.):
  ingress, hook, _ = setup
  stamp = BASE+i*50_000_000
  add_sources(ingress.cache, i, stamp, curvature=curvature, sensor=sensor)
  packet = raw_packet(i, stamp, curvature=curvature, sensor=sensor, object_y=object_y, object_x=object_x)
  now = stamp+100_000_000
  bound = ingress.accept(packet, CONFIG['token'], now)
  model, sm = native_model(stamp+50_000_000, curvature), Subscriber(stamp+50_000_000, vehicle(speed))
  hook.update(model, sm, True, now)
  return model, sm, now, bound


@pytest.mark.parametrize('sensor', CAMERAS)
@pytest.mark.parametrize('sign', (-1, 1))
def test_full_turn_path_and_real_wire_roundtrip(setup, sensor, sign):
  for i in range(4):
    model, sm, now, _ = cycle(setup, i, curvature=sign*.01, sensor=sensor)
  assert model.sidevisionTrack.lateralActive
  assert 0 < model.sidevisionTrack.curvatureDelta <= .002
  before = model.action.to_dict()
  with log.ModelDataV2.from_bytes(model.to_bytes()) as decoded:
    control = LateralAssist()
    actual = control.apply(sign*.01, decoded, sm['carState'], now, active=True, healthy=True, dt=.01)
    assert actual > sign*.01
    assert actual*sign > 0
    assert abs(actual-sign*.01)*5**2 <= .15
    assert decoded.action.to_dict() == before
    assert list(decoded.position.y) == pytest.approx(source_path(sign*.01)['y'])


def test_full_cutin_reaches_final_acc_cap_without_changing_native_policy(setup):
  for i, offset in enumerate((2.5, 2.3, 2.1, 1.9)):
    model, sm, now, _ = cycle(setup, i, object_y=offset)
  assert model.sidevisionTrack.reason == 'confirmed_cutin'
  assert model.sidevisionTrack.longitudinalActive
  assert not model.sidevisionTrack.lateralActive
  assert model.action.desiredAcceleration == 1.
  assist = LongitudinalAssist()
  result, used = assist.apply(1., model, sm['carState'], now, active=True, healthy=True, dt=.05)
  assert used and result == pytest.approx(-.025)
  stronger, _ = assist.apply(-3., model, sm['carState'], now, active=True, healthy=True, dt=.05)
  assert stronger == -3.


def test_longitudinal_cap_is_jerk_limited_and_cannot_add_acceleration(setup):
  for i in range(4):
    model, sm, now, _ = cycle(setup, i, object_y=2.5-i*.2)
  assist = LongitudinalAssist()
  values = [assist.apply(1., model, sm['carState'], now, active=True, healthy=True, dt=.05)[0] for _ in range(40)]
  assert min(values) == pytest.approx(-.5)
  assert max(abs(a-b) for a, b in zip(values, values[1:], strict=False)) <= .0250001
  assert all(v <= 1. for v in values)


@pytest.mark.parametrize('kind', ('gasPressed', 'brakePressed', 'steeringPressed', 'park', 'reverse', 'speed', 'inactive', 'unhealthy', 'expired', 'future'))
def test_consumers_recheck_each_axis_immediately(setup, kind):
  for i in range(4):
    model, sm, now, _ = cycle(setup, i, curvature=.01)
  model.sidevisionTrack.longitudinalActive = True
  model.sidevisionTrack.accelerationLimit = -.5
  cs, active, healthy = sm['carState'], True, True
  if kind.endswith('Pressed'):
    setattr(cs, kind, True)
  elif kind in ('park', 'reverse'):
    cs.gearShifter = kind
  elif kind == 'speed':
    cs.vEgo = -.01
  elif kind == 'inactive':
    active = False
  elif kind == 'unhealthy':
    healthy = False
  elif kind == 'expired':
    now += MAX_AGE_NS
  else:
    model.sidevisionTrack.decisionMonoTime = now+1
  lateral = LateralAssist().apply(.01, model, cs, now, active=active, healthy=healthy, dt=.01)
  assert (lateral > .01 if kind == 'gasPressed' else lateral == .01)
  assert LongitudinalAssist().apply(1., model, cs, now, active=active, healthy=healthy, dt=.05) == (1., False)


@pytest.mark.parametrize('kind', (
  'disabled', 'wrong_boot', 'expired', 'future', 'changed_config', 'new_epoch', 'disarm', 'invalid_json', 'uncalibrated', 'invalid_message'))
def test_modeld_rejects_invalid_session_or_sources(setup, kind):
  ingress, hook, arm = setup
  for i in range(4):
    model, sm, now, _ = cycle(setup, i, curvature=.01)
  if kind == 'disabled':
    config = dict(CONFIG, enabled=False)
    atomic_json(hook.config_path, config)
    hook.next_refresh = 0
  elif kind == 'wrong_boot':
    arm['boot_id'] = 'boot-b'
  elif kind == 'expired':
    arm['expires_ns'] = now
  elif kind == 'future':
    arm['issued_ns'] = now+1
  elif kind == 'changed_config':
    arm['config_id'] = 'f'*64
  elif kind == 'new_epoch':
    arm['epoch'] = 'f'*32
  elif kind == 'disarm':
    (ingress.runtime/'arm.json').unlink()
  elif kind == 'invalid_json':
    (ingress.runtime/'observation.json').write_text('{')
  elif kind == 'uncalibrated':
    sm['liveCalibration'].calStatus = 'uncalibrated'
  else:
    sm.valid['carState'] = False
  if kind in ('wrong_boot', 'expired', 'future', 'changed_config', 'new_epoch'):
    atomic_json(ingress.runtime/'arm.json', arm)
  hook.update(model, sm, True, now)
  assert not model.sidevisionTrack.active


@pytest.mark.parametrize('mutation', (
  'frame', 'timestamp', 'stale', 'future', 'simulation', 'hash', 'camera', 'calibration', 'mask', 'box_nan', 'duplicate_track', 'malformed'))
def test_ingress_rejects_bad_frames_and_revokes_mailbox(setup, mutation):
  ingress, _, _ = setup
  cycle(setup, 0)
  stamp = BASE+50_000_000
  packet = raw_packet(1, stamp, object_y=2.)
  add_sources(ingress.cache, 1, stamp)
  now = stamp+100_000_000
  if mutation == 'frame':
    packet['source_frame_id'] = 50
  elif mutation == 'timestamp':
    packet['source_timestamp_eof_ns'] += 1
  elif mutation == 'stale':
    now = stamp+MAX_AGE_NS+1
  elif mutation == 'future':
    now = stamp-1
  elif mutation == 'simulation':
    packet['simulation'] = True
  elif mutation == 'hash':
    packet['perception_sha256'] = {}
  elif mutation == 'camera':
    ingress.cache.cameras[1]['value']['sensor'] = 'unknown'
  elif mutation == 'calibration':
    ingress.cache.calibration[-1]['valid'] = False
  elif mutation == 'mask':
    packet['masks']['road'] = '!'
  elif mutation == 'box_nan':
    packet['detections'][0]['box'][0] = float('nan')
  elif mutation == 'duplicate_track':
    packet['detections'] *= 2
  else:
    packet = []
  with pytest.raises(ValueError):
    ingress.accept(packet, CONFIG['token'], now)
  assert not (ingress.runtime/'observation.json').exists()


def test_wrong_token_cannot_revoke_a_valid_observation(setup):
  ingress, _, _ = setup
  _, _, now, _ = cycle(setup, 0)
  before = (ingress.runtime/'observation.json').read_bytes()
  with pytest.raises(PermissionError):
    ingress.accept({}, 'wrong', now)
  assert (ingress.runtime/'observation.json').read_bytes() == before


def test_repeated_model_ticks_do_not_confirm_a_single_perception_frame(setup):
  ingress, hook, _ = setup
  model, sm, now, _ = cycle(setup, 0, curvature=.01)
  for _ in range(20):
    hook.update(model, sm, True, now)
  assert hook.policy.corridor_count == 1
  assert not model.sidevisionTrack.active
  with pytest.raises(ValueError, match='duplicate'):
    ingress.accept(raw_packet(0, BASE, curvature=.01), CONFIG['token'], now)


def test_session_change_and_reconnect_require_new_confirmation(setup):
  ingress, hook, _ = setup
  for i in range(4):
    model, sm, now, bound = cycle(setup, i, curvature=.01)
  assert model.sidevisionTrack.active
  # A genuine reconnect publishes through ingress, including its commit.
  packet = raw_packet(3, bound['timestamp_ns'], curvature=.01)
  packet['session'] = 'jetson-b'
  ingress.accept(packet, CONFIG['token'], now)
  hook.update(model, sm, True, now)
  assert not model.sidevisionTrack.active
  assert hook.policy.corridor_count == 1


@pytest.mark.parametrize('sensor', CAMERAS)
@pytest.mark.parametrize('rpy', ([0., 0., 0.], [.05, -.03, .08], [-.03, .02, -.05]))
def test_projection_ground_roundtrip(sensor, rpy):
  w, h = (526, 330) if sensor != 'os04c10' else (472, 267)
  geometry = Geometry({'sensor': sensor, 'rpy': rpy, 'height': 1.2}, w, h)
  for x, y in ((5., 1.), (12., -2.), (30., .3)):
    assert geometry.ground(*geometry.project(x, y, 0.), source_path()) == pytest.approx((x, y), abs=1e-8)


def test_turn_horizon_can_return_in_x_without_repair_or_extrapolation():
  cache = SourceCache()
  add_sources(cache, 1, BASE)
  cache.models[1]['value']['position']['x'][25:] = [30.]*8
  bound = cache.bind(raw_packet(1, BASE), BASE+100_000_000)
  assert len(bound['path']['x']) == 25


def test_no_pairing_no_arm_and_standstill_rules(tmp_path):
  hook = TrackHook(tmp_path/'missing', tmp_path, 'boot-a')
  model, sm = native_model(BASE), Subscriber(BASE)
  hook.update(model, sm, True, BASE)
  assert not model.sidevisionTrack.active
  assert session.stationary(vehicle(0.), SimpleNamespace(enabled=False, active=False))
  assert not session.stationary(vehicle(1.), SimpleNamespace(enabled=False, active=False))
  assert not session.stationary(vehicle(0.), SimpleNamespace(enabled=True, active=False))
  for invalid in ([], {}, dict(CONFIG, token='bad'), dict(CONFIG, perception_sha256={})):
    atomic_json(tmp_path/'bad', invalid)
    with pytest.raises(ValueError):
      configuration(tmp_path/'bad')
  assert not armed(CONFIG, [], BASE, 'boot-a')


def test_sender_latest_only_queue_and_thin_lane_mask_retention():
  async def run():
    sender = jetson.Sender({'token': CONFIG['token'], 'perception_sha256': HASHES}, HASHES, False)
    for i in range(5):
      sender.offer({'index': i})
    assert sender.queue.qsize() == 1
    assert (await sender.queue.get())['index'] == 4
  asyncio.run(run())
  masks = np.zeros((2, 330, 526), dtype=np.bool_)
  masks[1, :, 3] = True
  record = {'width': 526, 'height': 330, 'source_frame_id': 1, 'source_timestamp_eof_ns': BASE, 'session': 'test', 'detections': []}
  packed = jetson.pack_packet(record, masks, HASHES, False)
  assert packed is not None
  import base64
  assert any(base64.b64decode(packed['masks']['lane']))


def test_native_default_schema_has_zero_authority():
  model = native_model(BASE)
  assert not model.sidevisionTrack.active
  assert LateralAssist().apply(.01, model, vehicle(), BASE, active=True, healthy=True, dt=.01) == .01
  assert LongitudinalAssist().apply(1., model, vehicle(), BASE, active=True, healthy=True, dt=.05) == (1., False)


@pytest.mark.parametrize('offsets', ((2., 2., 2., 2.), (1.9, 2.1, 2.3, 2.5), (-1.9, -2.1, -2.3, -2.5)))
def test_adjacent_and_departing_vehicles_do_not_request_braking(setup, offsets):
  for i, offset in enumerate(offsets):
    model, _, _, _ = cycle(setup, i, object_y=offset)
  assert not model.sidevisionTrack.active


def test_left_cutin_and_lost_object_release(setup):
  for i, offset in enumerate((-2.5, -2.3, -2.1, -1.9)):
    model, _, _, _ = cycle(setup, i, object_y=offset)
  assert model.sidevisionTrack.longitudinalActive
  model, _, _, _ = cycle(setup, 4)
  assert not model.sidevisionTrack.active


@pytest.mark.parametrize('kind', ('missing_road', 'missing_lane', 'lane_change', 'straight_native', 'changed_id'))
def test_unproven_lane_or_object_identity_cannot_gain_authority(setup, kind):
  ingress, hook, _ = setup
  for i in range(4):
    stamp = BASE+i*50_000_000
    curvature = 0. if kind == 'straight_native' else .01
    add_sources(ingress.cache, i, stamp, curvature=curvature)
    packet = raw_packet(i, stamp, curvature=curvature, object_y=2.5-i*.2 if kind == 'changed_id' else None)
    if kind.startswith('missing_'):
      import base64
      name = 'road' if kind == 'missing_road' else 'lane'
      data = base64.b64decode(packet['masks'][name])
      packet['masks'][name] = base64.b64encode(bytes(len(data))).decode()
    elif kind == 'changed_id':
      packet['detections'][0]['track_id'] = i
    now = stamp+100_000_000
    ingress.accept(packet, CONFIG['token'], now)
    model, sm = native_model(stamp+50_000_000, curvature), Subscriber(stamp+50_000_000)
    if kind == 'lane_change':
      model.meta.laneChangeState = 'laneChangeStarting'
    hook.update(model, sm, True, now)
  if kind == 'changed_id':
    assert not model.sidevisionTrack.longitudinalActive
  else:
    assert not model.sidevisionTrack.lateralActive


def test_atomic_mailbox_read_limits_and_clock_session_binding(tmp_path):
  path = tmp_path/'input'
  path.write_bytes(b'x'*32769)
  with pytest.raises(ValueError, match='oversized'):
    read_json(path)
  arm = {'schema': 1, 'boot_id': 'boot-a', 'epoch': 'e'*32, 'config_id': config_id(CONFIG),
             'issued_ns': BASE, 'expires_ns': BASE+3600_000_000_001}
  assert armed(CONFIG, arm, BASE, 'boot-a')
  assert not armed(CONFIG, arm, arm['expires_ns'], 'boot-a')


def test_installer_service_override_preserves_primary_service_and_validates_paths():
  value = jetson.unit_text(Path('/opt/research/jetson.py'), Path('/run/carrot-data/sidevision-learning'), Path('/opt/private/bridge.json'))
  assert 'ExecStart=\n' in value
  assert 'carrot-jetlink.service' not in value
  assert 'sidevision-inference' not in value
  assert 'run --root' in value
  with pytest.raises(ValueError):
    jetson.unit_text(Path('/tmp/%n.py'), Path('/opt/app'), Path('/tmp/config'))


@pytest.mark.parametrize('sensor', CAMERAS)
def test_projection_matches_existing_native_camera_transform(sensor):
  from openpilot.common.transformations.camera import DEVICE_CAMERAS, get_view_frame_from_calib_frame
  config = DEVICE_CAMERAS[('tizi', sensor)].fcam
  width, height = (526, 330) if sensor != 'os04c10' else (472, 267)
  rpy = [.04, -.03, .02]
  geometry = Geometry({'sensor': sensor, 'rpy': rpy, 'height': 1.2}, width, height)
  transform = get_view_frame_from_calib_frame(*rpy, 1.2)
  for point in ((5., 1., .1), (12., -1., -.1), (30., .3, 0.)):
    pixel = config.intrinsics @ transform @ np.array([*point, 1.])
    expected = pixel[:2] / pixel[2] * [width/config.width, height/config.height]
    assert geometry.project(*point) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize('remote,local,expected', (
  ('192.168.60.2', '192.168.60.1', True), ('192.168.60.2', '0.0.0.0', False),
  ('127.0.0.1', '192.168.60.1', False), ('192.168.1.2', '192.168.60.1', False),
  ('192.168.60.1', '192.168.60.1', False), ('192.168.60.255', '192.168.60.1', False),
  ('invalid', None, False)))
def test_private_usb_transport_boundary(remote, local, expected):
  feature_path = Path(__file__).resolve().parents[2]/'openpilot/selfdrive/carrot/server/features/sidevision_track.py'
  spec = importlib.util.spec_from_file_location('track_web_boundary', feature_path)
  feature = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(feature)
  assert feature.is_usb_peer(remote, local) == expected


def test_http_ingress_and_authentication_do_not_bypass_the_frame_contract(setup, monkeypatch):
  from aiohttp import web
  from aiohttp.test_utils import TestClient, TestServer
  ingress, _, _ = setup
  feature_path = Path(__file__).resolve().parents[2]/'openpilot/selfdrive/carrot/server/features/sidevision_track.py'
  spec = importlib.util.spec_from_file_location('track_web_ingress', feature_path)
  feature = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(feature)
  monkeypatch.setattr(feature, 'clock_ns', lambda: BASE+100_000_000)
  add_sources(ingress.cache, 0, BASE)

  async def run():
    app = web.Application()
    app['sidevision_track_ingress'] = ingress
    app.router.add_post('/observation', feature.observation)
    app.router.add_get('/status', feature.status)
    async with TestClient(TestServer(app)) as client:
      response = await client.post('/observation', json=raw_packet(0, BASE))
      assert response.status == 403
      monkeypatch.setattr(feature, 'is_usb_peer', lambda *args: True)
      response = await client.get('/status')
      status = await response.json()
      assert status['armed'] and status['source_age_ms'] is None
      response = await client.post('/observation', json=raw_packet(0, BASE), headers={'Authorization': 'Bearer '+CONFIG['token']})
      assert response.status == 200
      before = (ingress.runtime/'observation.json').read_bytes()
      for token in ('wrong', '\u00e9'*64):
        response = await client.post('/observation', json={}, headers={'Authorization': 'Bearer '+token})
        assert response.status == 403
        assert (ingress.runtime/'observation.json').read_bytes() == before
      response = await client.get('/status')
      assert (await response.json())['source_age_ms'] == 100.
      response = await client.post('/observation', data=b'x'*32769,
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer '+CONFIG['token']})
      assert response.status == 400
      assert not (ingress.runtime/'observation.json').exists()
  asyncio.run(run())


@pytest.mark.parametrize('kind', ('install', 'rollback', 'onroad_refusal', 'remove'))
def test_installer_mutation_and_rollback_are_limited_to_observer_override(tmp_path, monkeypatch, kind):
  import subprocess
  root, dropin = tmp_path/'app', tmp_path/'systemd/90-track-research.conf'
  root.mkdir()
  config_path = tmp_path/'private-bridge.json'
  config_path.write_text(json.dumps({'token': CONFIG['token'], 'perception_sha256': HASHES}))
  calls = []
  def offroad():
    if kind == 'onroad_refusal':
      raise RuntimeError('onroad')
  updater = SimpleNamespace(verified_folder=lambda *args: (root, {}), selected=lambda *args: 'verified', offroad=offroad)
  monkeypatch.setattr(jetson, 'installed_updater', lambda *args: updater)
  monkeypatch.setattr(jetson, 'identities', lambda *args: HASHES)
  monkeypatch.setattr(jetson.os, 'geteuid', lambda: 0, raising=False)
  monkeypatch.setattr(jetson.os, 'chown', lambda *args: None, raising=False)
  monkeypatch.setitem(sys.modules, 'pwd', SimpleNamespace(getpwnam=lambda *args: SimpleNamespace(pw_uid=1000, pw_gid=1000)))
  failed = False
  def run(command, **kwargs):
    nonlocal failed
    calls.append(command)
    if kind == 'rollback' and command[1] == 'start' and not failed:
      failed = True
      raise subprocess.CalledProcessError(1, command)
  monkeypatch.setattr(jetson.subprocess, 'run', run)
  if kind == 'remove':
    dropin.parent.mkdir()
    dropin.write_text('# Sidevision closed-track research wrapper\n[Service]\nExecStart=\n')
  if kind == 'onroad_refusal':
    with pytest.raises(RuntimeError, match='onroad'):
      jetson.service_install(root, config_path, dropin=dropin)
    assert not calls and not dropin.exists() and not (root/'track-control').exists()
    return
  if kind == 'rollback':
    with pytest.raises(subprocess.CalledProcessError):
      jetson.service_install(root, config_path, dropin=dropin)
    assert not dropin.exists()
    assert len([c for c in calls if c[1] == 'start']) == 2
  else:
    jetson.service_install(root, config_path, remove=kind == 'remove', dropin=dropin)
    assert dropin.exists() == (kind == 'install')
  assert all(c[-1] == 'sidevision-review-observer.service' for c in calls if c[1] in ('start', 'stop'))
