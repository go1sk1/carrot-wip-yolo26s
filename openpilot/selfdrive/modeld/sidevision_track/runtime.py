"""Small local files shared by the web ingress, modeld and the track-session CLI."""
from collections import OrderedDict
import hashlib
import json
import math
import os
from pathlib import Path
import time

CONFIG = Path('/data/sidevision-track/config.json')
RUNTIME = Path('/dev/shm/sidevision-track')
SCHEMA = 'sidevision-track-observation-v1'
MAX_BYTES = 32768
MAX_AGE_NS = 200_000_000
MAX_DECEL = .5
MAX_LAT_ACCEL = .15


def clock_ns():
  if hasattr(time, 'clock_gettime_ns'):
    return time.clock_gettime_ns(getattr(time, 'CLOCK_BOOTTIME', time.CLOCK_MONOTONIC))
  return time.monotonic_ns()


def read_json(path, limit=MAX_BYTES):
  path = Path(path)
  if path.is_symlink():
    raise ValueError('symlink_refused')
  with path.open('rb') as stream:
    data = stream.read(limit + 1)
  if len(data) > limit:
    raise ValueError('oversized_file')
  return json.loads(data)


def atomic_json(path, value):
  path = Path(path)
  path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
  temporary = path.with_suffix('.pending')
  data = json.dumps(value, allow_nan=False, separators=(',', ':'))
  with temporary.open('w', encoding='utf-8') as stream:
    os.chmod(temporary, 0o600)
    stream.write(data)
  temporary.replace(path)


def configuration(path=CONFIG):
  return validate_configuration(read_json(path, 4096))


def validate_configuration(value):
  if not isinstance(value, dict) or value.get('schema') != 1 or type(value.get('enabled')) is not bool:
    raise ValueError('invalid_configuration')
  token = value.get('token')
  hashes = value.get('perception_sha256')
  if not isinstance(token, str) or len(token) != 64 or any(c not in '0123456789abcdef' for c in token):
    raise ValueError('invalid_pairing_key')
  if not isinstance(hashes, dict) or set(hashes) != {'engine', 'road_engine', 'profile'}:
    raise ValueError('invalid_perception_identity')
  if any(not isinstance(v, str) or len(v) != 64 or any(c not in '0123456789abcdef' for c in v) for v in hashes.values()):
    raise ValueError('invalid_perception_identity')
  return value


def config_id(config):
  return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def armed(config, arm, now_ns, boot_id):
  valid = (isinstance(arm, dict) and config['enabled'] and arm.get('schema') == 1 and arm.get('boot_id') == boot_id
          and arm.get('config_id') == config_id(config) and isinstance(arm.get('epoch'), str) and len(arm['epoch']) == 32
          and type(arm.get('issued_ns')) is int and 0 <= arm['issued_ns'] <= now_ns and 'expires_ns' in arm)
  if not valid:
    return False
  expiry = arm['expires_ns']
  # Explicit null means a manually ended, boot-bound session. Missing or
  # malformed deadlines must never turn a damaged timed session into one.
  return expiry is None or (type(expiry) is int and now_ns < expiry and arm['issued_ns'] < expiry)


def finite(value):
  return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class SourceCache:
  """Authority for frame identity and calibration comes from local cereal, not Jetson."""
  def __init__(self):
    self.cameras, self.models = OrderedDict(), OrderedDict()
    self.calibration = []

  def add(self, service, mono_ns, valid, value):
    row = {'mono_ns': mono_ns, 'valid': valid, 'value': value}
    if service == 'liveCalibration':
      self.calibration.append(row)
      self.calibration = self.calibration[-8:]
      return
    target = self.cameras if service == 'roadCameraState' else self.models
    target[value['frameId']] = row
    target.move_to_end(value['frameId'])
    while len(target) > 64:
      target.popitem(last=False)

  def bind(self, packet, now_ns):
    fid = packet.get('source_frame_id')
    if type(fid) is not int or not 0 <= fid <= 0xffffffff:
      raise ValueError('invalid_frame_id')
    camera, model = self.cameras.get(fid), self.models.get(fid)
    if not camera or not model or not camera['valid'] or not model['valid']:
      raise ValueError('source_frame_unavailable')
    timestamp = camera['value']['timestampEof']
    if (type(packet.get('source_timestamp_eof_ns')) is not int or packet['source_timestamp_eof_ns'] != timestamp
        or model['value']['timestampEof'] != timestamp):
      raise ValueError('source_timestamp_mismatch')
    if not 0 <= now_ns - timestamp <= MAX_AGE_NS:
      raise ValueError('stale_or_future_source')
    calibration = next((c for c in reversed(self.calibration) if c['mono_ns'] <= timestamp), None)
    if (not calibration or not calibration['valid'] or timestamp - calibration['mono_ns'] > 1_000_000_000
        or calibration['value'].get('calStatus') != 'calibrated'):
      raise ValueError('calibration_unavailable')
    cal = calibration['value']
    rpy, heights = cal.get('rpyCalib'), cal.get('height')
    if (not isinstance(rpy, list) or len(rpy) != 3 or any(not finite(v) or abs(v) > .3 for v in rpy)
        or not isinstance(heights, list) or len(heights) != 1 or not finite(heights[0]) or not .5 <= heights[0] <= 2.5):
      raise ValueError('invalid_calibration')
    path = model['value']['position']
    if any(len(path[k]) != 33 or any(not finite(v) for v in path[k]) for k in ('x', 'y', 'z')):
      raise ValueError('source_path_unavailable')
    # A native 90-degree turn can turn back in x late in its ten-second horizon.
    # Keep its forward prefix rather than repairing/extrapolating the trajectory.
    end = next((i+1 for i, (a, b) in enumerate(zip(path['x'], path['x'][1:], strict=False)) if b <= a), 33)
    if end < 4:
      raise ValueError('source_path_unavailable')
    path = {k: path[k][:end] for k in ('x', 'y', 'z')}
    return {'timestamp_ns': timestamp, 'calibration': {'rpy': rpy, 'height': heights[0], 'sensor': camera['value']['sensor']}, 'path': path}
