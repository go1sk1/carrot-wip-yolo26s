"""Jetson-only observer. Read existing data, write a single private RAM status file."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import json
import os
from pathlib import Path
import time

from .build_engine import N16, idle
from .pipeline import Pipeline
from .snapshot import Hold, Input, read_packet

JETLINK = Path('/opt/carrot-jetlink')
HEALTH = Path('/dev/shm/carrot-jetlink-health.json')
STATUS = Path('/run/n16-cutin/status.json')


def resources():
  try:
    model = json.loads((JETLINK / 'cache/last-loaded.json').read_bytes())
    h = json.loads(HEALTH.read_bytes())
  except (FileNotFoundError, json.JSONDecodeError):
    raise Hold('host_health') from None
  if model.get('sha256') != N16:
    raise Hold('wrong_model')
  if not (0 <= time.monotonic() - h['updated'] < 4.0 and h['severity'] == 'ok' and h['thermal_severity'] == 'ok' and 0 < h['temp_c'] < 78.0):
    raise Hold('host_health')
  available = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
  if available < 1500 * 1024:
    raise Hold('host_memory')


def ready(samples, received, data, start, clock=time.monotonic):
  s = samples.sample(received, data, clock())
  resources()
  if clock() - start >= 0.018:
    raise Hold('late_input')
  return s


def load_schema():
  import capnp

  release = (JETLINK / 'current').resolve(strict=True)
  cereal = release / 'openpilot/cereal'
  car = release / 'opendbc_repo/opendbc/car'
  return capnp.load(str(cereal / 'log.capnp'), imports=[str(f) for f in (cereal, cereal / 'include', car, car / 'include')])


def warm(path):
  # Costly initialization must never occur at engagement. No live runtime build.
  from .detector import Detector, Trt
  import numpy as np
  from PIL import Image

  Image.init()
  resources()
  parked = idle(None)
  if parked is None or time.monotonic() - parked >= 2:
    raise Hold('waiting_for_parked')
  engine = Trt(path)
  try:
    detector = Detector(engine, engine.size)
    for _ in range(3):
      parked = idle(parked)
      if parked is None:
        raise Hold('vehicle_state_changed')
      detector(np.zeros((240, 384, 3), dtype=np.uint8))
    return detector
  except Exception:
    engine.close()
    raise


class Status:
  def __init__(self, camera, engine):
    self.counts = Counter()
    self.history = deque(maxlen=24)
    self.info = {'camera': camera, 'engine': engine.name, 'control_output': False, 'pid': os.getpid()}
    self.last = None
    self.written = 0.0

  def update(self, state, result=None):
    self.counts[state] += 1
    now = time.monotonic()
    if result is not None:
      if result['cruise']:
        self.counts['cruise_frames'] += 1
      changed = [(t['side'], t['kind'], t['state']) for t in result['tracks'] if t['changed']]
      plan = result['plan']
      if plan['would_decelerate']:
        self.counts['would_decelerate'] += 1
      if changed or plan['would_decelerate']:
        self.history.append(
          {'frame': result['frame'], 'at': now, 'changes': changed, 'planned_a': plan['planned_a'], 'native_a': plan['native_a'], 'reason': plan['reason']}
        )
    elif state == self.last and now - self.written < 1.0:
      return
    body = dict(self.info, updated=now, state=state, counts=dict(self.counts), last_events=list(self.history), current=result)
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(body, allow_nan=False, separators=(',', ':')))
    tmp.replace(STATUS)
    self.last, self.written = state, now


def observe(path, camera):
  os.umask(0o077)
  status = Status(camera, path)
  status.update('initializing')
  samples = Input(load_schema(), camera)
  pipeline = Pipeline()
  while True:
    try:
      detector = warm(path)
      break
    except Hold as exc:
      status.update(str(exc))
      time.sleep(0.4)
  last_packet = None
  next_allowed = 0.0
  try:
    while True:
      try:
        start = time.monotonic()
        received, data = read_packet()
        if received == last_packet:
          time.sleep(0.016)
          continue
        last_packet = received
        sample = ready(samples, received, data, start)
        if time.monotonic() < next_allowed:
          raise Hold('cooldown')
        # The source is already rate limited. Skip bursts instead of queuing.
        next_allowed = time.monotonic() + 0.075
        result = pipeline.infer(sample, detector)
        status.update('observing', result)
      except Hold as exc:
        state = str(exc)
        if state != 'repeated_frame':
          pipeline.clear()
        if state in (
          'n16_timing',
          'pose_unhealthy',
          'driving_warning',
          'host_health',
          'detector_late',
          'cameraOdometry_invalid',
          'livePose_invalid',
          'host_memory',
        ):
          next_allowed = time.monotonic() + 1.0
        status.update(state)
        time.sleep(0.10 if state in ('no_hud', 'hud_expired') else 0.015)
      except Exception as exc:
        pipeline.clear()
        status.update('fault_' + type(exc).__name__)
        # A device/runtime fault must end this process, never retry CUDA in a loop.
        if isinstance(exc, (RuntimeError, MemoryError)):
          raise
        time.sleep(0.25)
  finally:
    detector.model.close()


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--engine', type=Path, required=True)
  parser.add_argument('--camera', choices=('wide', 'road'), default='wide')
  args = parser.parse_args()
  observe(args.engine, args.camera)


if __name__ == '__main__':
  main()
