from pathlib import Path
import json
import tempfile
import time
import unittest
from unittest.mock import patch

from . import update, viewer
from .test_management import release
from .wire import dumps


class ManualUpdateTest(unittest.TestCase):
  def test_auto_launch_is_separate_and_requires_stable_eligibility(self):
    ready = dict(available=True, updating=False, native_latest='2026.12.20.10', installed='2026.12.20.09')
    with patch.object(update, 'status', return_value=ready) as status, \
        patch.object(update, 'parking_state', return_value=True) as park, \
        patch.object(update, 'automatic', return_value=True) as enabled, \
        patch.object(update, 'job_state'), patch.object(update.subprocess, 'run') as run:
      for parked in (None, False):
        park.return_value = parked
        self.assertFalse(update.launch('auto'))
      park.return_value = True
      enabled.return_value = False
      self.assertFalse(update.launch('auto'))
      enabled.return_value = True
      for reason in ({'restore_reservation': 'scheduled'}, {'updating': True}, {'available': False},
                     {'native_latest': '2026.12.20.08'}, {'native_latest': ready['installed']}):
        status.return_value = dict(ready, **reason)
        self.assertFalse(update.launch('auto'))
      run.assert_not_called()
      status.return_value = ready
      self.assertTrue(update.launch('auto'))
      self.assertEqual(run.call_args.args[0][-1], 'auto')

  def test_auto_applies_verified_cache_only_offroad_without_reboot(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      (root/'releases').mkdir()
      old, source = release()
      new, changed = release('b'*40)
      new['version'] = '2026.12.17.02'
      def download(url, limit):
        if url == update.CHANNEL:
          return dumps(new)
        if old['source_commit'] in url:
          return source[url.split(old['source_commit']+'/', 1)[1]]
        return changed[url.split(new['source_commit']+'/', 1)[1]]
      previous = update.cache_release(root, old, download)
      (root/'current').symlink_to(previous)
      (root/'install.json').symlink_to('current/manifest.json')
      with patch.object(update, 'ROOT', root), patch.object(update, 'request_reboot') as reboot, \
          patch.object(update, 'stable_parked') as stable, patch.object(update, 'parked') as parked, \
          patch.object(update, 'restart_release') as restart:
        update.prefetch(root, download)
        stable.side_effect = ValueError('offroad signal lost')
        with self.assertRaisesRegex(ValueError, 'offroad signal lost'):
          update.apply(root, download, background=True)
        self.assertEqual((root/'current').resolve(), previous)
        restart.assert_not_called()
        config = root/'update-config.json'
        stable.side_effect = lambda: config.write_bytes(dumps({'enabled': False}))
        with self.assertRaises(ValueError):
          update.apply(root, download, background=True)
        self.assertEqual((root/'current').resolve(), previous)
        restart.assert_not_called()
        config.write_bytes(dumps({'enabled': True}))
        stable.side_effect = None
        update.apply(root, download, background=True)
        restart.assert_called_once_with(root/'releases'/('b'*12))
        self.assertGreaterEqual(parked.call_count, 3)
        self.assertTrue(update.automatic(root))
        self.assertEqual(update.installed(root)['source_commit'], new['source_commit'])
        self.assertEqual(update.read(root/'update-job.json')['state'], 'complete')
        reboot.assert_not_called()

  def test_launch_never_queries_gear_or_engagement(self):
    with patch.object(update, 'parked', side_effect=AssertionError), \
        patch.object(update, 'status', return_value={}), patch.object(update, 'job_state'), \
        patch.object(update.subprocess, 'run') as run:
      update.launch('apply')
      self.assertIn('systemd-run', run.call_args.args[0])

  def test_restore_booking_still_prevents_conflicting_update(self):
    with patch.object(update, 'status', return_value={'restore_reservation': 'scheduled'}), \
        patch.object(update.subprocess, 'run') as run:
      with self.assertRaises(ValueError):
        update.launch('apply')
      run.assert_not_called()

  def test_apply_downloads_and_reboots_without_link_or_live_restart(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      (root / 'releases').mkdir()
      old, contents = release()
      source = root / 'releases' / old['source_commit'][:12]
      for name, data in contents.items():
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
      manifest = dict(old, format=1, release=source.name, component_version=old['version'])
      (source / 'manifest.json').write_bytes(dumps(manifest))
      (root / 'current').symlink_to(source)
      (root / 'install.json').symlink_to('current/manifest.json')
      new, payload = release('b'*40)
      def download(url, limit):
        return dumps(new) if url == update.CHANNEL else payload[url.split(new['source_commit']+'/', 1)[1]]
      with patch.object(update, 'ROOT', root), patch.object(update, 'parked', side_effect=AssertionError), \
          patch.object(update, 'stable_parked', side_effect=AssertionError), \
          patch.object(update, 'restart_release', side_effect=AssertionError), patch.object(update, 'request_reboot') as reboot:
        update.apply(root, download)
      reboot.assert_called_once()
      self.assertEqual((root / 'current').resolve().name, 'b'*12)
      self.assertEqual(json.loads((root / 'update-job.json').read_bytes())['state'], 'rebooting')

  def test_finish_requires_a_new_boot_and_ready_detector(self):
    root = Path('/unused')
    job = {'state': 'rebooting', 'source': 'a'*40, 'boot_id': 'old'}
    def read(path, default=None):
      return job if path.name == 'update-job.json' else {'engine_ready': True, 'updated': time.monotonic()}
    with patch.object(update, 'read', side_effect=read), \
        patch.object(update, 'installed', return_value={'source_commit': 'a'*40}), \
        patch.object(update, 'job_state') as state, patch.object(update, 'boot_id', return_value='new'):
      self.assertTrue(update.finish_reboot(root))
      state.assert_called_once_with(root, 'complete', 'update', source='a'*40)
      state.reset_mock()
      with patch.object(update, 'boot_id', return_value='old'):
        self.assertFalse(update.finish_reboot(root))
      state.assert_not_called()

  def test_markup_confirmation_precedes_update_request(self):
    text = "async function updateAction(action){\nconst body={version:updateVersion};\n}"
    changed = viewer.update_markup(text)
    self.assertLess(changed.index('confirm('), changed.index('const body='))
    self.assertIn('젯슨이 재부팅됩니다', changed)
    self.assertIn('reboot_confirmed:true', changed)


if __name__ == '__main__':
  unittest.main()
