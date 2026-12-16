"""Parked update recovery and compatibility with the preserved viewer."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace as NS
import unittest  # noqa: TID251
from unittest.mock import AsyncMock, patch  # noqa: TID251

from . import update
from .viewer_bridge import Bridge
from .wire import N16, dumps


def release(sha='a' * 40):
  names = ['bootstrap', 'update', 'proxy', 'observe', 'wire', 'comma', 'consumer', 'viewer'] + [f'part{i}' for i in range(12)]
  data = {f'tools/n16_cutin/{name}.py': b'# verified source\n' for name in names}
  body = {'schema': 1, 'model': N16, 'engine_sha256': update.ENGINE, 'version': '2026.12.17.01', 'source_commit': sha,
              'files': {name: hashlib.sha256(value).hexdigest() for name, value in data.items()}}
  return body, data


class ManagementTest(unittest.TestCase):
  def test_fixed_release_members_and_model_identity(self):
    body, _ = release()
    self.assertEqual(update.validate(body), body)
    for field, value in [('model', 'cd210'), ('engine_sha256', '0' * 64), ('source_commit', '../outside')]:
      with self.assertRaises(ValueError):
        update.validate(dict(body, **{field: value}))
    for name in ['tools/n16_cutin/../../link.key', '/tmp/x.py', 'tools/n16_cutin/a/b.py', 'tools/n16_cutin/current.sh/']:
      bad = dict(body, files=dict(body['files'], **{name: '0' * 64}))
      with self.assertRaises(ValueError):
        update.validate(bad)

  def test_maintenance_requires_recent_parked_connection(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      for value in [{}, {'connected': True, 'parked': False, 'updated': 10.0},
                    {'connected': True, 'parked': True, 'updated': 9.0},
                    {'connected': True, 'parked': True, 'updated': None},
                    {'connected': True, 'parked': True, 'updated': 11.0}]:
        (root / 'link.json').write_bytes(dumps(value))
        with self.assertRaises(ValueError):
          update.parked(root, lambda: 10.0)
      (root / 'link.json').write_bytes(dumps({'connected': True, 'parked': True, 'updated': 9.9}))
      update.parked(root, lambda: 10.0)

  def test_original_strength_widget_binding_and_unsupported_edits(self):
    now = time.monotonic()
    link = {'updated': now, 'connected': True, 'parked': True, 'session': 'a' * 32, 'strength': 0}
    bridge = Bridge(NS(status=dict), lambda name: link, Path('.'))
    value = bridge.status()['strength']
    self.assertTrue(value['editable'])
    self.assertEqual(value['saved'], value['levels'])
    self.assertEqual(value['session'], value['levels'])
    self.assertEqual(value['editable_axes'], ['cutin'])
    with patch.object(bridge, 'send_setting', new_callable=AsyncMock) as send:
      asyncio.run(bridge.set_strength(value['binding'], value['levels'], dict(value['levels'], cutin=1)))
      send.assert_awaited_once_with({'strength': 1})
      with self.assertRaises(ValueError):
        asyncio.run(bridge.set_strength(value['binding'], value['levels'], dict(value['levels'], curve=1)))
      with self.assertRaises(ValueError):
        asyncio.run(bridge.set_strength('old-session', value['levels'], value['levels']))
    link['parked'] = False
    self.assertFalse(bridge.status()['strength']['editable'])

  @unittest.skipIf(os.name == 'nt', 'Deployment transaction uses Linux symlinks')
  def test_corrupted_download_keeps_old_release_and_cleans_owned_stage(self):
    self.transaction(corrupt=True)

  @unittest.skipIf(os.name == 'nt', 'Deployment transaction uses Linux symlinks')
  def test_restart_failure_restores_verified_previous_source(self):
    self.transaction(corrupt=False)

  def transaction(self, corrupt):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory).resolve()
      (root / 'releases').mkdir()
      old, contents = release()
      old_dir = root / 'releases' / old['source_commit'][:12]
      for name, data in contents.items():
        path = old_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
      old_manifest = dict(old, format=1, release=old_dir.name, component_version=old['version'])
      (old_dir / 'manifest.json').write_bytes(dumps(old_manifest))
      (root / 'current').symlink_to(old_dir)
      (root / 'install.json').symlink_to('current/manifest.json')
      new, new_data = release('b' * 40)

      def download(url, maximum):
        if url == update.CHANNEL:
          return dumps(new)
        return b'corrupt' if corrupt else new_data[url.split(new['source_commit'] + '/', 1)[1]]

      with patch.object(update, 'ROOT', root), patch.object(update, 'stable_parked'), patch.object(update, 'parked'), patch.object(
        update, 'restart_release', side_effect=[RuntimeError('injected restart failure'), None]
      ):
        with self.assertRaises((ValueError, RuntimeError)):
          update.apply(root, download)
      self.assertEqual((root / 'current').resolve(), old_dir)
      self.assertFalse(list((root / 'releases').glob('.download-*')))
      job = json.loads((root / 'update-job.json').read_bytes())
      self.assertEqual(job['state'], 'failed')
      if not corrupt:
        self.assertTrue(job['recovered'])
        self.assertFalse(update.automatic(root))


if __name__ == '__main__':
  unittest.main()
