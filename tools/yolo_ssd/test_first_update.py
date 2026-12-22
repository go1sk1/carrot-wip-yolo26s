"""Linux tests with temporary public SSD fixtures. No network or device access."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import first_update as update


class PublicInstall(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        old = self.root / 'releases' / ('1' * 12)
        old.mkdir(parents=True)
        self.current = self.root / 'current'
        self.current.symlink_to('releases/' + old.name)
        self.install = self.root / 'install.json'
        self.done = self.root / update.DONE
        self.original = update.encode({'source_commit': '1' * 40, 'component_version': '2026.12.19.01'})
        self.install.write_bytes(self.original)
        (old / 'manifest.json').write_bytes(self.original)
        (self.root / 'models').mkdir()
        (self.root / 'models/cutin-384x256.plan').write_bytes(b'fixture')
        self.preferences = self.root / 'update-config.json'
        self.preferences.write_bytes(b'{"enabled":false}\n')
        for name, expected in [('ORIGINAL', self.original), ('ENGINE', b'fixture')]:
            handle = patch.object(update, name, sha256(expected).hexdigest())
            handle.start()
            self.addCleanup(handle.stop)
        self.payload = b'pass\n'
        modules = '__init__ bootstrap update observe viewer transport wire network proxy usb_session detector comma consumer'
        names = modules.split() + ['example%d' % i for i in range(8)]
        self.info = dict(schema=1, model=update.MODEL, engine_sha256=update.ENGINE, version=update.MIN_VERSION,
                         source_commit='2' * 40, files={'tools/n16_cutin/' + n + '.py': sha256(self.payload).hexdigest()
                                                      for n in names})
        self.files = []
        self.checks = 0

    def fetch(self, url, limit):
        if url.startswith(update.CHANNEL + '?'):
            self.checks += 1
            return update.encode(self.info)
        self.assertTrue(url.startswith(update.RAW + self.info['source_commit'] + '/tools/n16_cutin/'))
        self.files.append(url)
        return self.payload

    def unchanged(self):
        self.assertFalse(self.done.exists())
        self.assertFalse(self.install.is_symlink())
        self.assertEqual(self.install.read_bytes(), self.original)
        self.assertEqual(self.current.resolve().name, '1' * 12)

    def preload(self):
        dest, _ = update.prepare(self.root, self.info, self.fetch)
        update.atomic(self.current, link='releases/' + dest.name)
        update.atomic(self.install, link='current/manifest.json')
        self.files.clear()

    def test_same_release_uses_only_two_channel_requests(self):
        self.preload()
        self.assertTrue(update.provision(self.root, self.fetch))
        self.assertEqual((self.checks, self.files), (2, []))
        self.assertFalse(update.provision(self.root, None))
        self.assertEqual(self.preferences.read_bytes(), b'{"enabled":false}\n')

    def test_newer_than_preinstalled_is_activated(self):
        self.preload()
        self.info.update(source_commit='3' * 40, version='2026.12.23.01')
        self.assertTrue(update.provision(self.root, self.fetch))
        self.assertEqual(len(self.files), len(self.info['files']))
        self.assertEqual(self.current.resolve().name, '3' * 12)
        self.assertEqual(json.loads(self.done.read_bytes())['version'], self.info['version'])

    def test_corrupt_preinstalled_cannot_mark_completed(self):
        self.preload()
        (self.current / 'tools/n16_cutin/viewer.py').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            update.provision(self.root, self.fetch)
        self.assertFalse(self.done.exists())

    def test_no_comma_first_boot_and_second_boot_offline(self):
        self.assertTrue(update.provision(self.root, self.fetch))
        self.assertEqual(self.checks, 2)
        self.assertEqual(len(self.files), len(self.info['files']))
        self.assertEqual(self.install.readlink(), Path('current/manifest.json'))
        self.assertEqual(json.loads(self.done.read_bytes())['source_commit'], self.info['source_commit'])
        self.assertFalse(update.provision(self.root, None))
        self.assertEqual(self.preferences.read_bytes(), b'{"enabled":false}\n')

    def test_offline_rolls_forward_after_connecting(self):
        def offline(*args):
            raise OSError('offline')
        with self.assertRaises(OSError):
            update.provision(self.root, offline)
        self.unchanged()
        self.assertTrue(update.provision(self.root, self.fetch))

    def test_damaged_member_then_resume(self):
        def damaged(url, limit):
            return b'corrupt' if url.endswith('/viewer.py') else self.fetch(url, limit)
        with self.assertRaises(ValueError):
            update.provision(self.root, damaged)
        self.unchanged()
        self.files.clear()
        self.assertTrue(update.provision(self.root, self.fetch))
        self.assertLess(len(self.files), len(self.info['files']))

    def test_changed_channel_during_download(self):
        def changed(url, limit):
            if url.startswith(update.CHANNEL + '?') and self.checks:
                self.info.update(source_commit='3' * 40, version='2026.12.23.01')
            return self.fetch(url, limit)
        with self.assertRaises(ValueError):
            update.provision(self.root, changed)
        self.unchanged()
        self.assertTrue(update.provision(self.root, self.fetch))
        self.assertEqual(self.current.resolve().name, '3' * 12)

    def test_interrupted_atomic_switch_or_completion(self):
        real = update.atomic
        for stage in (self.current, self.done):
            def interrupted(path, *args, **kwargs):
                if path == stage:
                    raise OSError('power cut')
                return real(path, *args, **kwargs)
            with patch.object(update, 'atomic', interrupted), self.assertRaises(OSError):
                update.provision(self.root, self.fetch)
            self.assertFalse(self.done.exists())
            self.assertEqual(self.install.read_bytes(), (self.current / 'manifest.json').read_bytes())
        self.assertTrue(update.provision(self.root, self.fetch))
        self.assertEqual(len(self.files), len(self.info['files']))

    def test_reject_downgrade_wrong_model_bad_paths(self):
        for field, bad in [('version', '2026.12.19.01'), ('model', '0' * 64), ('engine_sha256', '0' * 64),
                           ('source_commit', '../bad'), ('files', dict(self.info['files'], **{'../x.py': '0' * 64}))]:
            with self.subTest(field=field), patch.dict(self.info, {field: bad}), self.assertRaises(ValueError):
                update.provision(self.root, self.fetch)
            self.unchanged()
        self.assertFalse(self.files)

    def test_reject_private_state(self):
        (self.root / 'checkpoint.json').write_bytes(b'{}')
        with self.assertRaises(ValueError):
            update.provision(self.root, self.fetch)
        self.unchanged()
        self.assertFalse(self.checks)

    def test_reject_bad_python_and_symlink(self):
        self.payload = b'def invalid('
        self.info['files'] = {name: sha256(self.payload).hexdigest() for name in self.info['files']}
        with self.assertRaises(SyntaxError):
            update.provision(self.root, self.fetch)
        self.unchanged()
        (self.root / 'releases' / ('2' * 12)).symlink_to(self.current)
        with self.assertRaises(ValueError):
            update.provision(self.root, self.fetch)
        self.unchanged()


if __name__ == '__main__':
    unittest.main()
