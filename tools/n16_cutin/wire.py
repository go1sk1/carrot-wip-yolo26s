"""Authenticated measurement exchange. No network packet contains a brake command."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import struct
import time
from pathlib import Path

SCHEMA = 'n16-cutin-link-v1'
PAIR_SCHEMA = 'n16-cutin-pair-v1'
MAX_SKEW_NS = 8_000_000
N16 = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'
SPRINGBOCK = '833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432'
PARALLAX = '74830595ed4276e9b897b3a38bb214f93fa58e684e1d1ccd3ee47241813e8be9'
SCARAB = '586696c9557db8523c1bf47d21e6dcb6bfd7a6076eab39e550dbaa21cf80840c'
CD210 = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
LOCAL_MODELS = (SCARAB, CD210)
MODEL_NAMES = {CD210: 'CD210', N16: 'N16 Nav', SPRINGBOCK: 'Springbok', PARALLAX: 'Springbok + Parallax', SCARAB: 'Scarab'}
MAX_RESULT = 8192
MAX_SNAPSHOT = 256 * 1024
AGE_NS = 200_000_000
RADAR_SKEW_NS = 90_000_000
MODEL_SECONDS = 0.050

# Bounded diagnostic codes only. Never accept arbitrary remote text in a
# longitudinalPlan, and never interpret a diagnostic as a measurement.
HOLD_REASONS = frozenset({
  'n16_not_ready', 'n16_timing', 'n16_gap', 'n16_recovery', 'lane_unavailable',
  'unaligned', 'no_wide_preview', 'camera_stale', 'hud_expired', 'no_hud',
  'late_input', 'pose_unhealthy', 'driving_warning', 'host_memory', 'host_health',
  'result_expired', 'decode_late', 'detector_late', 'plan_late', 'awaiting_new_frame',
  'livePose_invalid', 'cameraOdometry_invalid', 'liveCalibration_invalid', 'liveCalibration_stale',
})
EMPTY_REASONS = frozenset({'no_boxes', 'no_track', 'no_crossing', 'ego_change', 'radar_moving_out', 'motion_unavailable', 'driver_override'})


def supported(sha):
  return isinstance(sha, str) and sha in MODEL_NAMES


def host_model(sha):
  # A dedicated internal model boot keeps N16 on the authenticated USB peer.
  return N16 if sha in LOCAL_MODELS else sha


def source_clock_ns():
  # Match cereal/camerad nanos_since_boot, including time spent suspended.
  if hasattr(time, 'CLOCK_BOOTTIME'):
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)
  return time.monotonic_ns()


def dumps(value):
  return json.dumps(value, allow_nan=False, separators=(',', ':')).encode()


# Versioned response only. The signed request opts in, and the existing MAC
# covers the complete header, JSON metadata, lengths and binary payload.
BINARY_V1 = b'N16B\x01'
_LENGTH = struct.Struct('!I')


def valid_center(crop, wide):
  """Only the optional native window of this specific full wide exposure."""
  return (isinstance(crop, dict) and isinstance(wide, dict)
          and (wide.get('width'), wide.get('height'), wide.get('source_width'), wide.get('source_height')) == (640, 400, 1928, 1208)
          and type(crop.get('frame')) is int and type(crop.get('capture_ns')) is int
          and 0 < crop['frame'] == wide.get('frame') and 0 < crop['capture_ns'] == wide.get('capture_ns')
          and isinstance(crop.get('jpeg'), str) and 0 < len(crop['jpeg']) <= 16384)


def _snapshot_fields(value, convert, native=None):
  """Copy only affected containers. Never mutate the relay's cached frames."""
  result = value.copy()
  packet = value.get('snapshot')
  # Only the driving observer can consume native JPEG and cereal bytes.
  # Parked previews, optional crops, bridge records and display-only images
  # keep their existing JSON representation.
  primary = (native if native and isinstance(packet, dict) and packet.get('n16_ready') is True
             and packet.get('preview_only') is False else convert)
  if packet is not None:
    result['snapshot'] = packet = packet.copy()
    if 'events' in packet:
      packet['events'] = {name: primary(field) for name, field in packet['events'].items()}
    if 'center_v1' in packet:
      crop = packet['center_v1']
      packet['center_v1'] = dict(crop, jpeg=convert(crop['jpeg']))
    if 'cameras' in packet:
      cameras = packet['cameras'] = packet['cameras'].copy()
      for name in ('wide', 'road', 'road_preview'):
        if name in cameras and 'jpeg' in cameras[name]:
          image = convert if name == 'road_preview' else primary
          cameras[name] = dict(cameras[name], jpeg=image(cameras[name]['jpeg']))
  if 'timing_v1' in value:
    record = value['timing_v1']
    result['timing_v1'] = dict(record, events={k: convert(v) for k, v in record['events'].items()})
  road = value.get('road_frame')
  if road is not None and 'jpeg' in road:
    result['road_frame'] = dict(road, jpeg=convert(road['jpeg']))
  return result


def encode_snapshot(value, binary=False, *, bounded=False):
  """Replace blobs with their byte counts in metadata traversal order."""
  if binary:
    parts = []
    adjustment = 0

    def append(field):
      nonlocal adjustment
      raw = field if isinstance(field, bytes) else base64.b64decode(field, validate=True)
      size = len(raw)
      if not 0 < size <= MAX_SNAPSHOT:
        raise ValueError('Invalid snapshot field')
      parts.append(raw)
      adjustment += 4 * ((size + 2) // 3) + 2 - len(str(size))
      return size

    try:
      metadata = _snapshot_fields(value, append)
    except ValueError:
      # Preserve the existing field validators, including for an unusable
      # screen-only JPEG alongside a healthy primary observation.
      return encode_snapshot(value)
    header = dumps(metadata)
    if not parts:
      return header
    # Preserve the previous maximum and the relay's wide-first omission rules,
    # even when binary packing would allow an oversized JSON packet to fit.
    if len(header) + adjustment <= MAX_SNAPSHOT:
      return b''.join([BINARY_V1, _LENGTH.pack(len(header)), header, *parts])
    if bounded:
      # The relay must trim this packet anyway. Don't expand every camera
      # and model into base64 under the publication lock just to discard it.
      return None

  def legacy(field):
    return base64.b64encode(field).decode('ascii') if isinstance(field, bytes) else field

  return dumps(_snapshot_fields(value, legacy))


class NativeBlob(bytes):
  """Validated binary field, distinct from a legacy base64 bytes object."""


def decode_snapshot(body, *, native=False):
  """Called only after authenticating the complete response and checking its size."""
  if len(body) > MAX_SNAPSHOT:
    raise ValueError('Camera packet exceeds budget')
  if not body.startswith(BINARY_V1):
    return json.loads(body)
  start = len(BINARY_V1) + _LENGTH.size
  if len(body) <= start:
    raise ValueError('Short snapshot header')
  end = start + _LENGTH.unpack_from(body, len(BINARY_V1))[0]
  if not start < end < len(body):
    raise ValueError('Invalid snapshot header')
  offset = end
  expanded = end - start

  def blob(size):
    nonlocal offset, expanded
    if type(size) is not int or size <= 0 or offset + size > len(body):
      raise ValueError('Invalid snapshot extent')
    expanded += 4 * ((size + 2) // 3) + 2 - len(str(size))
    if expanded > MAX_SNAPSHOT:
      raise ValueError('Expanded snapshot exceeds budget')
    offset += size
    return memoryview(body)[offset - size : offset]

  def native_field(size):
    return NativeBlob(blob(size))

  def restore(size):
    return base64.b64encode(blob(size)).decode('ascii')

  try:
    value = _snapshot_fields(json.loads(body[start:end]), restore, native_field if native else None)
  except (TypeError, AttributeError, KeyError) as exc:
    raise ValueError('Invalid snapshot metadata') from exc
  if offset != len(body):
    raise ValueError('Trailing snapshot data')
  return value


def read_key(path):
  key = Path(path).read_bytes()
  if len(key) != 32:
    raise ValueError('Invalid link key')
  return key


def mac(key, data):
  return hmac.new(key, data, hashlib.sha256).hexdigest()


def verify(key, data, signature):
  return isinstance(signature, str) and len(signature) == 64 and hmac.compare_digest(mac(key, data), signature)


def finite(v):
  return type(v) in (int, float) and math.isfinite(v)


def entries(value):
  if not isinstance(value, list) or len(value) > 16:
    raise ValueError('Invalid contact list')
  clean = []
  for item in value:
    if not isinstance(item, dict) or set(item) != {'trackId', 'distance', 'closingSpeed', 'clipped'}:
      raise ValueError('Invalid contact')
    if (
      type(item['trackId']) is not int
      or not 0 <= item['trackId'] <= 0xFFFFFFFF
      or type(item['clipped']) is not bool
      or not finite(item['distance'])
      or not 3 <= item['distance'] < 45
      or not finite(item['closingSpeed'])
      or not 0.4 <= item['closingSpeed'] <= 70
    ):
      raise ValueError('Invalid contact values')
    clean.append(dict(item))
  if len({e['trackId'] for e in clean}) != len(clean):
    raise ValueError('Duplicate track')
  return clean


def paired(wide, road):
  if not isinstance(wide, dict) or not isinstance(road, dict):
    return False
  for v in (wide, road):
    if (type(v.get('frame')) is not int or not 0 < v['frame'] <= 0xffffffff or
        type(v.get('capture_ns')) is not int or v['capture_ns'] <= 0):
      return False
  return wide['frame'] == road['frame'] and abs(wide['capture_ns'] - road['capture_ns']) <= MAX_SKEW_NS


def radar_context(packet, contacts):
  # The original camera grant is always the upper bound on eligible IDs.
  if 'radar_ns' not in packet and 'camera_entries' not in packet:
    return {}
  scan = packet.get('radar_ns')
  if type(scan) is not int or not 0 < scan <= packet['source_ns'] or not 0 <= packet['source_ns'] - scan < RADAR_SKEW_NS:
    raise ValueError('Invalid radar time')
  original = entries(packet.get('camera_entries'))
  by_id = {e['trackId']: e for e in original}
  if not original or original == contacts:
    raise ValueError('Missing camera contacts')
  for e in contacts:
    prev = by_id.get(e['trackId'])
    if (not prev or prev['clipped'] != e['clipped'] or (prev['clipped'] and prev != e)
        or abs(prev['distance']-e['distance']) > 1.000001 or abs(prev['closingSpeed']-e['closingSpeed']) > .500001):
      raise ValueError('Invalid radar correction')
  return {'radar_ns': scan, 'camera_entries': original}


def pair_times(packet, contacts):
  # Both captures expire with the older one. The planner must cover the newer one.
  wide, road = packet.get('wide_ns'), packet.get('road_ns')
  ids = packet.get('road_ids')
  if (packet.get('camera') != 'dual' or type(wide) is not int or type(road) is not int
      or min(wide, road) <= 0 or abs(wide - road) > MAX_SKEW_NS or packet.get('source_ns') != min(wide, road)
      or not isinstance(ids, list) or not ids or any(type(k) is not int for k in ids)
      or len(set(ids)) != len(ids) or not set(ids) <= {e['trackId'] for e in contacts}):
    raise ValueError('Invalid paired observation')
  return wide, road


def atomic(path, data):
  path = Path(path)
  if path.is_symlink() or path.with_suffix('.tmp').is_symlink():
    raise ValueError('Invalid runtime link')
  temp = path.with_suffix('.tmp')
  with temp.open('wb') as f:
    f.write(data)
  temp.chmod(0o600)
  temp.replace(path)


class Receipt:
  """Only issued, matching camera captures can supply a short-lived measurement."""

  def __init__(self, session, clock_ns, model=N16):
    if not supported(model):
      raise ValueError('Unsupported driving model')
    self.model = model
    self.session = session
    self.clock_ns = clock_ns
    self.issued = {}
    self.pairs = {}
    self.radar = {}
    self.previous = 0

  def issue(self, frame, stamp, camera='wide'):
    now = self.clock_ns()
    self.issued = {k: v for k, v in self.issued.items() if 0 <= now - k < AGE_NS}
    self.radar = {k: v for k, v in self.radar.items() if k in self.issued}
    self.pairs = {k: v for k, v in self.pairs.items() if k in self.issued and 0 <= now - v < AGE_NS}
    if type(stamp) is int and type(frame) is int and 0 < stamp <= now and now - stamp < AGE_NS and camera in ('road', 'wide'):
      self.issued[stamp] = (frame, camera)

  def issue_radar(self, wide, evidence):
    # Only grant a scan that was actually included within the signed size budget.
    if not isinstance(wide, dict) or not isinstance(evidence, dict) or evidence.get('state') != 'ok':
      return
    stamp, scan = wide.get('capture_ns'), evidence.get('scan_ns')
    if (type(stamp) is int and type(scan) is int and evidence.get('at') == stamp
        and self.issued.get(stamp) == (wide.get('frame'), 'wide') and 0 < scan <= stamp < scan+RADAR_SKEW_NS):
      self.radar[stamp] = scan

  def issue_pair(self, wide, road):
    if not paired(wide, road):
      return
    w, r = wide['capture_ns'], road['capture_ns']
    now = self.clock_ns()
    if (self.issued.get(w) == (wide['frame'], 'wide') and self.previous < min(w, r)
        and max(w, r) <= now and now - min(w, r) < AGE_NS):
      self.pairs[w] = r

  def accept(self, packet):
    now = self.clock_ns()
    if (
      not isinstance(packet, dict)
      or packet.get('schema') != SCHEMA
      or packet.get('session') != self.session
      or packet.get('model') != self.model
      or type(packet.get('available')) is not bool
    ):
      raise ValueError('Session or model mismatch')
    if not packet['available']:
      return None
    if packet.get('preview_only') is True:
      raise ValueError('Preview cannot grant control authority')
    stamp, frame = packet.get('source_ns'), packet.get('frame')
    if (
      type(stamp) is not int
      or type(frame) is not int
      or not self.previous < stamp <= now
      or now - stamp >= AGE_NS
    ):
      raise ValueError('Repeated or stale camera frame')
    accepted = entries(packet.get('entries'))
    extra = radar_context(packet, accepted)
    newest = stamp
    if packet.get('camera') == 'dual':
      w, r = pair_times(packet, extra.get('camera_entries', accepted))
      if self.issued.get(w) != (frame, 'wide') or self.pairs.get(w) != r or max(w, r) > now:
        raise ValueError('Unissued camera pair')
      newest = max(w, r)
      extra.update(wide_ns=w, road_ns=r, road_ids=packet['road_ids'])
    elif packet.get('camera') != 'wide' or self.issued.get(stamp) != (frame, 'wide'):
      raise ValueError('Unissued wide camera frame')
    if 'radar_ns' in extra and self.radar.get(extra.get('wide_ns', stamp)) != extra['radar_ns']:
      raise ValueError('Unissued radar scan')
    # Consume both together. A delayed second result cannot apply the same frame twice.
    reason = packet.get('empty_reason')
    if not accepted and isinstance(reason, str) and reason in EMPTY_REASONS:
      extra['empty_reason'] = reason
    self.previous = newest
    return {
      **extra,
      'schema': PAIR_SCHEMA if packet['camera'] == 'dual' else SCHEMA,
      'session': self.session,
      'model': self.model,
      'frame': frame,
      'source_ns': stamp,
      'camera': packet['camera'],
      'entries': accepted,
      'received_ns': now,
      'expires_ns': stamp + AGE_NS,
    }
