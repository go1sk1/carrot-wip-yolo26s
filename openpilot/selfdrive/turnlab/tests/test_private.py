"""No user data required. Configuration cannot participate in a live reader's session."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from openpilot.selfdrive.turnlab import configure, configure_assist, assist_contract, inference, runtime


@unittest.skipUnless(os.name == 'posix', 'device file semantics')
class PrivateProfile(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.base = Path(folder.name).resolve()
    self.root = self.base / 'private'
    self.root.mkdir(mode=0o700)
    self.weights = self.base / 'sample.npz'
    self.weights.write_bytes(b'not a trained network')
    self.weights.chmod(0o600)
    self.digest = hashlib.sha256(self.weights.read_bytes()).hexdigest()

  def test_lock_and_rollback(self):
    with runtime.exclusive(self.root):
      with self.assertRaises(BlockingIOError):
        configure.configure(self.root, weights=self.weights, digest=self.digest)
    with self.assertRaises(ValueError):
      configure.configure(self.root, weights=self.weights, digest='0' * 64)
    with self.assertRaises(ValueError):
      configure.configure(self.root, weights=self.weights, digest=self.digest, left=61)
    self.assertEqual({x.name for x in self.root.iterdir()}, {'observer.lock', 'pc-inbox.lock'})

  def test_limits_ownership_and_profile_type(self):
    path = self.root / 'observer.json'
    cfg = dict(schema=1, sha256=self.digest, role='observe', left_kph=60, right_kph=40)
    for values in (dict(left_kph=7), dict(right_kph=41), dict(left_kph=61), dict(left_kph=60.),
                   dict(role='live'), dict(schema=True), dict(other=True), dict(sha256='../elsewhere')):
      runtime.replace(path, dict(cfg, **values))
      with self.assertRaisesRegex(ValueError, 'settings'):
        inference.load(self.root)
    path.chmod(0o644)
    with self.assertRaisesRegex(ValueError, 'ownership'):
      inference.load(self.root)
    alias = self.base / 'alias'
    alias.symlink_to(self.root, target_is_directory=True)
    with self.assertRaises(ValueError):
      configure.configure(alias, weights=self.weights, digest=self.digest)
    self.root.chmod(0o755)
    with self.assertRaisesRegex(ValueError, 'directory'):
      inference.load(self.root)

  def test_activate_after_private_validation(self):
    def checked(root):
      cfg = json.loads(inference._private(root / 'observer.json', 4096))
      payload = inference._private(root / (cfg['sha256'] + '.npz'), 8 << 20)
      self.assertEqual(hashlib.sha256(payload).hexdigest(), self.digest)
      return cfg, {}
    with patch.object(inference, 'load', checked):
      first = configure.configure(self.root, weights=self.weights, digest=self.digest)
      self.assertEqual((first['left_kph'], first['right_kph'], first['role']), (60, 40, 'observe'))
      changed = configure.configure(self.root, left=35)
      self.assertEqual((changed['left_kph'], changed['right_kph'], changed['role']), (35, 40, 'observe'))
      self.assertEqual(inference.load(self.root)[0], changed)
      self.assertEqual(len(list(self.root.glob('*.npz'))), 1)
      self.assertFalse(list(self.root.glob('.profile-*')))

  def test_bounded_private_log(self):
    with patch.object(runtime, 'LIMIT_BYTES', 14):
      runtime.append(self.root, dict(a=1))
      runtime.append(self.root, dict(a=2))
      runtime.append(self.root, dict(a=3))
      for name, value in [('comparisons', 3), ('comparisons.previous', 2)]:
        p = self.root / (name + '.jsonl')
        self.assertEqual(json.loads(inference._private(p, 14)), dict(a=value))
    with self.assertRaises(ValueError):
      runtime.append(self.root, dict(payload='a' * 4097))

  def test_closed_course_is_separate_bound_to_exact_weight_and_locked(self):
    registered=dict(schema=1,role='observe',sha256=self.digest,left_kph=60,right_kph=40)
    runtime.replace(self.root/'observer.json',registered)
    with patch.object(inference,'load',return_value=(registered,{})):
      cfg=configure_assist.configure(self.root,enabled=True)
      self.assertEqual(assist_contract.profile(self.root),cfg)
      with runtime.exclusive(self.root):
        with self.assertRaises(BlockingIOError):
          configure_assist.configure(self.root,enabled=False)
      for left,right in ((61,40),(60,41),(7,40)):
        with self.assertRaises(ValueError):
          configure_assist.configure(self.root,enabled=True,left=left,right=right)
        self.assertEqual(assist_contract.profile(self.root),cfg)
      configure_assist.configure(self.root,enabled=False)
      self.assertFalse((self.root/'assist.json').exists())
      self.assertEqual(len(list(self.root.glob('assist.disabled-*.json'))),1)
      self.assertEqual(json.loads((self.root/'observer.json').read_text()),registered)
