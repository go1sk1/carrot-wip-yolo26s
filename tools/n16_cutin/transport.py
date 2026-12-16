"""A single latest-packet receiver. Camera I/O never runs in modeld or the detector."""

from __future__ import annotations

import argparse
import http.client
import json
import os
from pathlib import Path
import secrets
import struct
import time

from .wire import N16, SCHEMA, MAX_SNAPSHOT, atomic, dumps, mac, read_key, verify
from .feedback import Feedback

RUNTIME = Path('/run/n16-cutin')
DATA = Path('/run/carrot-data/n16-cutin')
HEADER = struct.Struct('<d')


class Receiver:
  def __init__(self, key, host='192.168.60.1', port=7018, root=RUNTIME, clock=time.monotonic, poll_ms=50):
    if poll_ms not in (5, 10, 20, 50):
      raise ValueError('Unsupported camera poll interval')
    self.key, self.host, self.port = key, host, port
    self.poll_interval = poll_ms * 0.001
    self.root, self.clock = Path(root), clock
    self.session = None
    self.snapshot_seq = None
    self.connection = None
    self.sent_result = None
    self.received = 0
    self.state = 'camera_waiting'
    self.feedback = Feedback()

  def exchange(self, want_snapshot=True):
    started = self.clock()
    if self.connection is None:
      self.connection = http.client.HTTPConnection(self.host, self.port, timeout=0.18)
    request_id = secrets.token_hex(16)
    result = None
    path = self.root / 'outbound.json'
    result_tag = None
    setting = None
    try:
      value = json.loads((self.root / 'settings.json').read_bytes())
      if value.get('id') != getattr(self, 'settings_done', None):
        setting = value
    except (OSError, ValueError, TypeError):
      pass
    try:
      result_tag = path.stat().st_mtime_ns
      if result_tag != self.sent_result:
        with path.open('rb') as f:
          raw = f.read(8193)
        if len(raw) <= 8192:
          value = json.loads(raw)
          if value.get('session') == self.session:
            result = value
    except (OSError, ValueError, TypeError):
      pass
    body = dumps(
      {'request_id': request_id, 'result': result, 'snapshot': want_snapshot, 'settings': setting, 'session': self.session, 'snapshot_since': self.snapshot_seq}
    )
    self.connection.request('POST', '/n16-cutin/exchange', body, {'Content-Type': 'application/json', 'X-N16-MAC': mac(self.key, body)})
    response = self.connection.getresponse()
    raw = response.read(MAX_SNAPSHOT + 1)
    arrival = self.clock()
    if response.status != 200 or len(raw) > MAX_SNAPSHOT or not verify(self.key, raw, response.getheader('X-N16-MAC')):
      raise ValueError('Unauthenticated camera response')
    value = json.loads(raw)
    if (
      value.get('schema') != SCHEMA
      or value.get('request_id') != request_id
      or value.get('model') != N16
      or not isinstance(value.get('session'), str)
      or len(value['session']) != 32
    ):
      raise ValueError('Invalid camera response')
    if self.session != value['session']:
      self.root.joinpath('outbound.json').unlink(missing_ok=True)
      self.sent_result = None
      self.feedback.reset(value['session'])
      self.snapshot_seq = None
    elif result is not None:
      self.sent_result = result_tag
      self.feedback.detection(result, arrival)
    if result_tag is not None and result is None:
      self.sent_result = result_tag
    self.session = value['session']
    self.feedback.observe(value.get('application', {}), arrival)
    packet = value.get('snapshot')
    if packet:
      packet['cutin_link'] = {'session': self.session, 'received': arrival, 'now_ns': value['now_ns']}
      atomic(self.root / 'input.packet', HEADER.pack(arrival) + dumps(packet))
      self.received += 1
      self.state = 'receiving'
      self.snapshot_seq = value.get('snapshot_seq')
    elif want_snapshot and value.get('camera_unchanged') is not True:
      self.root.joinpath('input.packet').unlink(missing_ok=True)
      self.state = 'camera_waiting'
      self.snapshot_seq = value.get('snapshot_seq')
    hardware = value.get('hardware', {})
    sampled = hardware.get('sampled_ns') if isinstance(hardware, dict) else None
    if type(sampled) is int and 0 <= value['now_ns'] - sampled < 7_000_000_000:
      hardware = dict(hardware, age_ms=(value['now_ns'] - sampled) * 1e-6 + (arrival - started) * 1000)
    else:
      hardware = {}
    public = {
      'connected': True,
      'updated': arrival,
      'state': self.state,
      'roundtrip_ms': (arrival - started) * 1000,
      'session': self.session,
      'received': self.received,
      'hardware': hardware,
      'application': value.get('application', {}),
      'control_enabled': value.get('control_enabled') is True,
      'parked': value.get('parked') is True,
      'settings_ack': value.get('settings_ack', {}),
      'strength': value.get('strength', 0),
      'feedback': self.feedback.status(),
      'receipt': value.get('receipt', {}),
    }
    self.settings_done = value.get('settings_ack', {}).get('id')
    atomic(self.root / 'link.json', dumps(public))
    return public

  def close(self):
    if self.connection:
      self.connection.close()
      self.connection = None

  def run(self):
    next_poll = 0.0
    next_attempt = 0.0
    while True:
      start = self.clock()
      if start < next_attempt:
        time.sleep(0.03)
        continue
      try:
        dirty = self.root.joinpath('outbound.json').stat().st_mtime_ns != self.sent_result if self.root.joinpath('outbound.json').exists() else False
        try:
          setting_dirty = json.loads((self.root / 'settings.json').read_bytes()).get('id') != getattr(self, 'settings_done', None)
        except (OSError, ValueError, TypeError):
          setting_dirty = False
        if dirty or setting_dirty or start >= next_poll:
          poll = start >= next_poll
          self.exchange(poll)
          if poll:
            next_poll = start + self.poll_interval
      except (OSError, ValueError, http.client.HTTPException):
        self.close()
        self.root.joinpath('input.packet').unlink(missing_ok=True)
        atomic(self.root / 'link.json', dumps({'connected': False, 'updated': self.clock(), 'state': 'connecting', 'session': None}))
        next_poll = self.clock() + 0.2
        next_attempt = next_poll
      time.sleep(0.002)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--key', type=Path, default=DATA / 'link.key')
  parser.add_argument('--poll-ms', type=int, choices=(5, 10, 20, 50), default=50)
  args = parser.parse_args()
  os.umask(0o077)
  Receiver(read_key(args.key), poll_ms=args.poll_ms).run()


if __name__ == '__main__':
  main()
