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
