#!/usr/bin/env python3
"""Run the installed Sidevision observer with a bounded private-USB track bridge.

Uses the installed, verified inference app and its existing primary-priority
scheduler/resident worker. It does not start a second detector or modify CD210.
"""
import argparse
import asyncio
import base64
from contextlib import suppress
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import uuid

SCHEMA = 'sidevision-track-observation-v1'


def identities(root):
  names = {'engine': 'yolo26s-fp16.plan', 'profile': 'profile.json'}
  result = {}
  for key, name in names.items():
    digest = hashlib.sha256()
    with (Path(root)/'models'/name).open('rb') as stream:
      while data := stream.read(1024*1024):
        digest.update(data)
    result[key] = digest.hexdigest()
  return result


def pack_packet(record, masks, hashes, simulation):
  if 'road_engine' not in hashes:
    from tools.sidevision.track_bridge import pack_packet as pack_native  # noqa: TID251 -- installed Jetson app
    return pack_native(record, masks, hashes, simulation)
  import numpy as np
  if (masks is None or masks.dtype != np.bool_ or masks.shape != (2, record['height'], record['width'])
      or type(record.get('source_frame_id')) is not int or type(record.get('source_timestamp_eof_ns')) is not int):
    return None
  # Max-pool thin lane paint; nearest-neighbor sampling can erase whole lines.
  height, width = masks.shape[1:]
  step = max(1, (width+159)//160, (height+99)//100)
  mh, mw = (height+step-1)//step, (width+step-1)//step
  padded = np.zeros((2, mh*step, mw*step), dtype=np.bool_)
  padded[:, :height, :width] = masks
  small = padded.reshape(2, mh, step, mw, step).any(axis=(2, 4))
  layers = {name: base64.b64encode(np.packbits(small[i].ravel(), bitorder='little')).decode('ascii')
            for i, name in enumerate(('road', 'lane'))}
  detections = [{key: d[key] for key in ('track_id', 'class_id', 'confidence', 'box')} for d in record['detections'][:100]]
  return {'schema': SCHEMA, 'simulation': simulation, 'perception_sha256': hashes, 'session': record['session'],
              'source_frame_id': record['source_frame_id'], 'source_timestamp_eof_ns': record['source_timestamp_eof_ns'],
              'width': record['width'], 'height': record['height'], 'masks': dict(width=mw, height=mh, **layers), 'detections': detections}


class Sender:
  def __init__(self, config, hashes, simulation):
    if config['perception_sha256'] != hashes or simulation:
      raise ValueError('Track bridge requires the paired real perception engines')
    token = config.get('token', '')
    if len(token) != 64 or any(c not in '0123456789abcdef' for c in token):
      raise ValueError('Invalid pairing key')
    self.config, self.hashes, self.queue = config, hashes, asyncio.Queue(maxsize=1)
    self.http, self.task, self.sent, self.rejected = None, None, 0, 0

  async def start(self):
    import aiohttp
    self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=.1), trust_env=False)
    self.task = asyncio.create_task(self.run())

  def offer(self, packet):
    if packet is not None:
      if self.queue.full():
        self.queue.get_nowait()
      self.queue.put_nowait(packet)

  async def run(self):
    import aiohttp
    while True:
      packet = await self.queue.get()
      try:
        # Fixed private USB destination; never send the pairing key to a redirect.
        async with self.http.post('http://192.168.60.1:7000/api/sidevision/track/observation',
            data=json.dumps(packet, allow_nan=False, separators=(',', ':')).encode(), allow_redirects=False,
            headers={'Authorization': 'Bearer '+self.config['token'], 'Content-Type': 'application/json'}) as response:
          await response.content.read(1024)
          if response.status == 200:
            self.sent += 1
          else:
            self.rejected += 1
      except (aiohttp.ClientError, TimeoutError, ValueError):
        self.rejected += 1

  async def close(self):
    if self.task:
      self.task.cancel()
      with suppress(asyncio.CancelledError):
        await self.task
    if self.http:
      await self.http.close()


def installed_updater(root):
  updater = root/'app-updater/app_updater.py'
  if not updater.is_file():
    raise ValueError('The installed signed Sidevision app updater is required')
  spec = importlib.util.spec_from_file_location('installed_sidevision_updater', updater)
  module = importlib.util.module_from_spec(spec)
  sys.modules[spec.name] = module
  spec.loader.exec_module(module)
  return module


def installed_source(root):
  module = installed_updater(root)
  target, _ = module.verified_folder(root, module.selected(root))
  return target


def unit_text(script, root, config):
  def quote(path):
    value = str(path)
    if any(c in value for c in ('\n', '\r', '%')):
      raise ValueError('Invalid service path')
    return '"'+value.replace('\\', '\\\\').replace('"', '\\"')+'"'
  return ('# Sidevision closed-track research wrapper\n[Service]\nExecStart=\nExecStart='
          + ' '.join((quote(root/'venv/bin/python'), '-B', quote(script), 'run', '--root', quote(root), '--config', quote(config)))+'\n')


def service_install(root, config_path, remove=False,
                    dropin=Path('/run/systemd/system/sidevision-review-observer.service.d/90-track-research.conf')):
  """Runtime-only override: a reboot returns to the ordinary observer service."""
  import pwd
  import shutil
  if os.geteuid() != 0:
    raise PermissionError('Run installation/removal with sudo')
  module = installed_updater(root)
  module.verified_folder(root, module.selected(root))
  module.offroad()
  if dropin.exists() and not dropin.read_text().startswith('# Sidevision closed-track research wrapper\n'):
    raise ValueError('Unrecognized service override retained')
  previous = dropin.read_bytes() if dropin.exists() else None
  destination = root/'track-control'
  if not remove:
    config = json.loads(config_path.read_text())
    Sender(config, identities(root), False)
    destination.mkdir(mode=0o755, exist_ok=True)
    if Path(__file__).resolve() != (destination/'jetson.py').resolve():
      shutil.copyfile(Path(__file__), destination/'jetson.py')
    os.chmod(destination/'jetson.py', 0o644)
    bridge = destination/'bridge.json'
    bridge.write_text(json.dumps(config, separators=(',', ':')))
    os.chmod(bridge, 0o600)
    account = pwd.getpwnam('jetlink')
    os.chown(bridge, account.pw_uid, account.pw_gid)
    content = unit_text(destination/'jetson.py', root, bridge)
  def systemctl(*args):
    subprocess.run(['systemctl', *args], check=True, timeout=30)
  systemctl('stop', 'sidevision-review-observer.service')
  try:
    if remove:
      dropin.unlink(missing_ok=True)
    else:
      dropin.parent.mkdir(parents=True, exist_ok=True)
      dropin.write_text(content)
    systemctl('daemon-reload')
    systemctl('start', 'sidevision-review-observer.service')
  except BaseException:
    if previous is None:
      dropin.unlink(missing_ok=True)
    else:
      dropin.write_bytes(previous)
    systemctl('daemon-reload')
    systemctl('start', 'sidevision-review-observer.service')
    raise


def launch(root, bridge_path):
  source = installed_source(root)
  sys.path.insert(0, str(source))
  from tools.sidevision import live, wifi_view  # noqa: TID251 -- installed Jetson app namespace
  from tools.sidevision.cooperative import load_config  # noqa: TID251 -- installed Jetson app namespace
  config = json.loads(bridge_path.read_text())
  hashes = identities(root)
  cooperative = load_config(root, verify_models=True)
  if not cooperative:
    raise ValueError('Verified CD210-priority cooperative scheduling is required')
  original_init, original_run = live.Observer.__init__, live.Observer.run

  def initialize(self, args):
    original_init(self, args)
    self.track_sender = Sender(config, hashes, args.simulation)
    previous_prepare = getattr(self, 'prepare_preview', None)

    async def prepare(record, masks):
      try:
        packet = await asyncio.get_running_loop().run_in_executor(self.executor, pack_packet, record, masks, hashes, args.simulation)
        self.track_sender.offer(packet)
      except (KeyError, ValueError, TypeError):
        logging.exception('Track packet rejected locally')
      return await previous_prepare(record, masks) if previous_prepare else record
    self.prepare_preview = prepare

  async def run(self):
    await self.track_sender.start()
    try:
      return await original_run(self)
    finally:
      await self.track_sender.close()

  live.Observer.__init__, live.Observer.run = initialize, run
  models = root/'models'
  output = root/'sessions'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-track-'+uuid.uuid4().hex[:8])  # noqa: UP017 -- Jetson Python 3.10
  sys.argv = ['sidevision-track', '--engine', str(models/'yolo26s-fp16.plan'), '--metadata', str(models/'model-meta.json'),
    '--profile', str(models/'profile.json'), '--native-road', '--installation-root', str(root),
    '--review-spool', str(root/'candidates'), '--output', str(output), '--duration', '86400', '--max-fps', '0', '--max-mb', '128',
    '--cooperative-schedule', '/run/carrot-jetlink', '--cooperative-id', cooperative['identity']]
  shadow = root/'shadow-decision/config.json'
  if shadow.is_file():
    sys.argv += ['--shadow-config', str(shadow)]
  if (root/'resident-inference.json').is_file():
    if json.loads((root/'resident-inference.json').read_text()) != {'schema': 1, 'enabled': True}:
      raise ValueError('Invalid resident inference configuration')
    sys.argv += ['--resident-socket', '/run/sidevision-inference/inference.sock']
  try:
    wifi_view.main()
  finally:
    live.Observer.__init__, live.Observer.run = original_init, original_run


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('action', choices=('identity', 'run', 'install', 'remove'))
  parser.add_argument('--root', type=Path, default=Path('/run/carrot-data/sidevision-learning'))
  parser.add_argument('--config', type=Path, default=Path('/run/carrot-data/sidevision-learning/track-bridge.json'))
  args = parser.parse_args()
  if args.action == 'identity':
    print(json.dumps({'perception_sha256': identities(args.root)}, indent=2))
  elif args.action in ('install', 'remove'):
    service_install(args.root, args.config, remove=args.action == 'remove')
    print('Track observer service override '+('removed.' if args.action == 'remove' else 'installed for this boot.'))
  else:
    launch(args.root, args.config)


if __name__ == '__main__':
  main()
