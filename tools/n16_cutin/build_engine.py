"""Offline Jetson engine builder. Never started by the driving or observer process."""

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time

BOOT = Path('/dev/shm/carrot-jetlink-bootstrap.json')
HUD = Path('/dev/shm/carrot-jetlink-hud.packet')
RUNTIME = Path('/run/n16-cutin')
N16 = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'


def idle(last):
  now = time.monotonic()
  try:
    data = json.loads(BOOT.read_bytes())
    stamp = float(data['received'])
    if data['onroad'] is not False or not 0 <= now - stamp < 10:
      return None
    last = stamp
  except FileNotFoundError:
    pass
  if last is None or not 0 <= now - last < 10:
    return None
  try:
    with HUD.open('rb') as f:
      raw = f.read(8)
      if len(raw) != 8:
        return None
      elapsed = now - struct.unpack('<d', raw)[0]
      if not 0 <= elapsed:
        return None
      if elapsed < 1.0:
        # Navigation-only HUD heartbeats continue when ignition is off.
        # Require the authenticated offroad link *and* an empty camera bus.
        link = json.loads((RUNTIME / 'link.json').read_bytes())
        hud = json.loads(f.read(65536))
        if (link.get('connected') is not True or link.get('parked') is not True
            or not 0 <= time.monotonic() - link['updated'] < .3 or hud.get('cameras') != {}
            or not isinstance(hud.get('events'), dict) or not hud['events'].keys() <= {
              'navInstructionCarrot', 'carrotMan', 'deviceState', 'carrotNavi', 'navRoute'}
            or (RUNTIME / 'input.packet').exists()):
          return None
  except (ValueError, KeyError, TypeError, AttributeError):
    return None
  except FileNotFoundError:
    if HUD.exists():
      return None
  return last


def build(directory, size, expected):
  source = directory / 'staging' / f'cutin-{size}.onnx'
  dest = directory / 'models' / f'cutin-{size}.plan'
  tmp = dest.with_suffix('.building')
  if hashlib.sha256(source.read_bytes()).hexdigest() != expected or dest.exists() or tmp.exists():
    raise ValueError('Source checksum or output path is invalid')
  if json.loads(Path('/opt/carrot-jetlink/cache/last-loaded.json').read_bytes())['sha256'] != N16:
    raise RuntimeError('N16 unconfirmed')
  last = None
  for _ in range(45):
    last = idle(None)
    if last is not None and time.monotonic() - last < 2:
      break
    time.sleep(0.25)
  if last is None or time.monotonic() - last >= 2:
    raise RuntimeError('Fresh offroad signal required')
  log = directory / 'staging' / f'{size}.log'
  with log.open('xb') as out:
    child = subprocess.Popen(
      [
        'nice',
        '-n',
        '15',
        '/usr/src/tensorrt/bin/trtexec',
        '--onnx=' + str(source),
        '--fp16',
        '--skipInference',
        '--builderOptimizationLevel=1',
        '--memPoolSize=workspace:384',
        '--saveEngine=' + str(tmp),
      ],
      stdout=out,
      stderr=subprocess.STDOUT,
    )
    try:
      start = time.monotonic()
      while child.poll() is None:
        time.sleep(0.2)
        last = idle(last)
        resources = json.loads(Path('/dev/shm/carrot-jetlink-health.json').read_bytes())
        if last is None or time.monotonic() - start > 600 or resources['temp_c'] >= 80 or time.monotonic() - resources['updated'] > 6:
          raise RuntimeError('Engine build interrupted by vehicle status or temperature')
    finally:
      if child.poll() is None:
        child.terminate()
        try:
          child.wait(3)
        except subprocess.TimeoutExpired:
          child.kill()
          child.wait()
    if child.returncode:
      raise RuntimeError(f'Engine build failed, inspect {log}')
  sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
  tmp.rename(dest)
  info = {'size': size, 'source_sha256': expected, 'sha256': sha, 'engine': dest.name, 'model': 'yolo26s', 'precision': 'fp16'}
  with dest.with_suffix('.json').open('x') as f:
    json.dump(info, f)
  print(json.dumps(info), flush=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('size', choices=['320x192', '384x256', '512x320', '640x192', '640x256', '640x448'])
  parser.add_argument('sha256')
  args = parser.parse_args()
  build(Path.cwd(), args.size, args.sha256)
