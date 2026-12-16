"""Authenticated measurement exchange. No network packet contains a brake command."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import time
from pathlib import Path

SCHEMA = 'n16-cutin-link-v1'
N16 = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'
MAX_RESULT = 8192
MAX_SNAPSHOT = 256 * 1024
AGE_NS = 200_000_000
MODEL_SECONDS = 0.050


def source_clock_ns():
  # Match cereal/camerad nanos_since_boot, including time spent suspended.
  if hasattr(time, 'CLOCK_BOOTTIME'):
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)
  return time.monotonic_ns()


def dumps(value):
  return json.dumps(value, allow_nan=False, separators=(',', ':')).encode()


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

  def __init__(self, session, clock_ns):
    self.session = session
    self.clock_ns = clock_ns
    self.issued = {}
    self.previous = 0

  def issue(self, frame, stamp, camera='wide'):
    now = self.clock_ns()
    self.issued = {k: v for k, v in self.issued.items() if 0 <= now - k < AGE_NS}
    if type(stamp) is int and type(frame) is int and 0 < stamp <= now and now - stamp < AGE_NS and camera in ('road', 'wide'):
      self.issued[stamp] = (frame, camera)

  def accept(self, packet):
    now = self.clock_ns()
    if (
      not isinstance(packet, dict)
      or packet.get('schema') != SCHEMA
      or packet.get('session') != self.session
      or packet.get('model') != N16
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
      or self.issued.get(stamp) != (frame, packet.get('camera'))
    ):
      raise ValueError('Unissued, repeated or stale camera frame')
    accepted = entries(packet.get('entries'))
    self.previous = stamp
    return {
      'schema': SCHEMA,
      'session': self.session,
      'model': N16,
      'frame': frame,
      'source_ns': stamp,
      'camera': packet['camera'],
      'entries': accepted,
      'received_ns': now,
      'expires_ns': stamp + AGE_NS,
    }
