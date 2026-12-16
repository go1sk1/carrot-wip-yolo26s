import inspect
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import hybrid_sync as h


class Integration(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = folder.name
        self.g('init', '--bare', '-q')
        self.g('config', 'user.name', 'Local test')
        self.g('config', 'user.email', 'test@example.invalid')
        self.src = self.commit({'a': 'source v1', 'b': 'b'})
        self.old = self.commit({'a': 'old hybrid', 'legacy': 'obsolete'}, self.src)
        self.anchor = self.commit({'a': 'source v1', 'b': 'b'}, self.old, self.src)

    def g(self, *args, data=None):
        return subprocess.check_output(['git', '-C', self.repo, *args], input=data).decode().strip()

    def commit(self, files, *parents):
        lines = []
        for path, data in files.items():
            blob = self.g('hash-object', '-w', '--stdin', data=data.encode())
            lines.append(f'100644 blob {blob}\t{path}\n')
        tree = self.g('mktree', data=''.join(lines).encode())
        return self.g('commit-tree', tree, *[a for rev in parents for a in ('-p', rev)], '-m', 'fixture')

    def check(self, source, target):
        return h.plan(self.repo, source, target, self.src, self.anchor)

    def test_exact_tree_after_update_and_delete(self):
        source = self.commit({'a': 'v2', 'extra': 'new'}, self.src)
        result = self.check(source, self.anchor)
        self.assertEqual(result['state'], 'candidate')
        self.assertEqual(result['tree'], h.tree(self.repo, source))

    def test_same_head_no_write(self):
        result = self.check(self.src, self.anchor)
        self.assertEqual(result['state'], 'unchanged')
        with self.assertRaises(ValueError):
            h.publish(self.repo, result, result)

    def test_future_changes_survive(self):
        target = self.commit({'a': 'source v1', 'b': 'local', 'z': 'local addition'}, self.anchor)
        source = self.commit({'a': 'upstream', 'b': 'b'}, self.src)
        result = self.check(source, target)
        self.assertEqual(self.g('show', result['tree'] + ':z'), 'local addition')
        self.assertEqual(self.g('show', result['tree'] + ':b'), 'local')
        self.assertEqual(self.g('show', result['tree'] + ':a'), 'upstream')

    def test_shared_file_held(self):
        target = self.commit({'a': 'local'}, self.anchor)
        source = self.commit({'a': 'different'}, self.src)
        with self.assertRaises(ValueError):
            self.check(source, target)

    def test_no_rollback_to_legacy(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.check(self.src, self.old)

    def test_invalid_anchor_rejected(self):
        with self.assertRaises(ValueError):
            h.plan(self.repo, self.src, self.old, self.src, self.old)

    def test_changed_plan_is_held(self):
        result = self.check(self.commit({'a': 'next'}, self.src), self.anchor)
        with self.assertRaises(ValueError):
            h.publish(self.repo, result, {**result, 'target': self.old})

    def test_competing_writer_is_not_overwritten(self):
        result = self.check(self.commit({'a': 'v2'}, self.src), self.anchor)
        with patch.object(h, 'tip', side_effect=[result['source'], result['source'], self.old]):
            with self.assertRaises(ValueError):
                h.publish(self.repo, result, result)

    def test_publish_and_readback_only_target(self):
        source = self.commit({'a': 'v3'}, self.src)
        for ref, sha in [(h.SOURCE, source), (h.TARGET, self.anchor), ('android-viewer-updates', self.old)]:
            self.g('update-ref', 'refs/heads/' + ref, sha)
        plan = self.check(source, self.anchor)
        with patch.object(h, 'ORIGIN', self.repo), patch.object(h, 'UPSTREAM', self.repo):
            result = h.publish(self.repo, plan, plan)
        self.assertEqual(h.tree(self.repo, result), h.tree(self.repo, source))
        self.assertEqual(self.g('rev-parse', h.TARGET), result)
        self.assertEqual(self.g('rev-parse', 'android-viewer-updates'), self.old)
        self.assertEqual(self.g('rev-parse', h.SOURCE), source)
        self.assertEqual(self.g('show', '-s', '--format=%P', result), self.anchor + ' ' + source)

    def test_target_limited(self):
        self.assertEqual(h.REPO, 'go1sk1/carrot-wip-yolo26s')
        self.assertEqual(h.TARGET, 'carrot-wip-hybrid')
        self.assertNotIn('--force', inspect.getsource(h.publish))
        with patch.dict(os.environ, {'GITHUB_REF': 'refs/heads/carrot-wip'}), patch('sys.argv', ['sync']):
            with self.assertRaises(SystemExit):
                h.main()


if __name__ == '__main__':
    unittest.main()
