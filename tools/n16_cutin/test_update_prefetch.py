from pathlib import Path
import hashlib
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.n16_cutin import update


class TestPrefetch(unittest.TestCase):
  def setUp(self):
    temporary = TemporaryDirectory()
    self.addCleanup(temporary.cleanup)
    self.root = Path(temporary.name)
    (self.root / 'releases').mkdir()
    self.original = self.root / 'releases' / 'original'
    self.original.mkdir()
    (self.root / 'current').symlink_to(self.original)
    required = ('bootstrap', 'observe', 'wire', 'comma', 'consumer', 'viewer', 'update', 'proxy', 'network')
    names = (*required, *(f'sample{i}' for i in range(11)))
    self.payload = b'# offline fixture\n'
    self.release = {
      'schema': 1, 'model': update.N16, 'engine_sha256': update.ENGINE, 'version': '2026.12.20.01',
      'source_commit': 'a'*40,
      'files': {f'tools/n16_cutin/{n}.py': hashlib.sha256(self.payload).hexdigest() for n in names},
    }

  def download(self, url, limit):
    if url == update.CHANNEL:
      return json.dumps(self.release).encode()
    self.assertTrue(url.startswith(update.RAW + 'a'*40 + '/'))
    return self.payload

  def test_prefetch_without_parking_does_not_switch_or_restart(self):
    with patch.object(update, 'ROOT', self.root), patch.object(update, 'parked', side_effect=ValueError), \
        patch.object(update, 'switch') as switch, patch.object(update, 'restart_release') as restart:
      update.prefetch(self.root, self.download)
      update.verify_release(self.root / 'releases' / ('a'*12), self.release)
      switch.assert_not_called()
      restart.assert_not_called()
      self.assertEqual((self.root / 'current').resolve(), self.original)
      self.assertFalse((self.root / 'update-job.json').exists())

  def test_bad_download_cannot_replace_active_or_leave_a_staged_release(self):
    with self.assertRaisesRegex(ValueError, 'verification failed'):
      update.cache_release(self.root, self.release, lambda *_: b'wrong hash')
    self.assertEqual(list((self.root / 'releases').iterdir()), [self.original])
    self.assertEqual((self.root / 'current').resolve(), self.original)

  def test_verified_cache_reuse_does_not_download(self):
    result = update.cache_release(self.root, self.release, self.download)
    def unexpected(*_):
      self.fail('Re-downloaded a verified cache')
    self.assertEqual(update.cache_release(self.root, self.release, unexpected), result)


if __name__ == '__main__':
  unittest.main()
