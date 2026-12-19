import inspect
import json
import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import hybrid_sync as h


def feature_files():
    general, stock = h.ATC_MENU
    card = {'id': 'ATC', 'groups': [
        {'id': 'ATC_GENERAL', 'params': [general]},
        {'id': 'ATC_VNAVI', 'groups': [{'id': 'VNAVI_TBT', 'params': [stock]}]},
    ]}
    settings = {'menu': [card], 'params': [{'name': key, 'control': 'toggle', 'default': 0} for key in h.ATC_MENU]}
    hud = ('from source import CURVE_SLOT_LABELS\nclass HudRenderer:\n'
           '    def _draw_carrot_speed_panel(self):\n        return "vturn" not in CURVE_SLOT_LABELS\n')
    return {
        h.SETTINGS: json.dumps(settings),
        h.REGISTRY: ''.join(f'{{"{key}", {{PERSISTENT, BOOL, "0"}}}},\n' for key in h.ATC_MENU),
        h.DESIRE: ('class DesireHelper:\n'
                   '    def _atc_pre_lane_direction(self): return 1\n'
                   '    def update(self): return self._atc_pre_lane_direction()\n'),
        h.LABELS: 'CURVE_SLOT_LABELS = ("curve", "ramp")\n',
        h.HUD: hud,
        h.MICI: hud.replace('_draw_carrot_speed_panel', '_draw_set_speed'),
    }


class Integration(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = folder.name
        self.g('init', '--bare', '-q')
        self.g('config', 'user.name', 'Local test')
        self.g('config', 'user.email', 'test@example.invalid')
        self.features = feature_files()
        self.src = self.commit({'a': 'source v1', 'b': 'b'})
        self.old = self.commit({'a': 'old hybrid', 'legacy': 'obsolete'}, self.src)
        self.anchor = self.commit({'a': 'source v1', 'b': 'b'}, self.old, self.src)
        self.enterContext(patch.object(h, 'RESTORED', self.anchor))

    def g(self, *args, data=None):
        return subprocess.check_output(['git', '-C', self.repo, *args], input=data).decode().strip()

    def commit(self, files, *parents):
        lines = []
        for path, data in {**self.features, **files}.items():
            if data is None:
                continue
            blob = self.g('hash-object', '-w', '--stdin', data=data.encode())
            lines.append(f'100644 blob {blob}\t{path}\0')
        self.g('read-tree', '--empty')
        self.g('update-index', '-z', '--index-info', data=''.join(lines).encode())
        tree = self.g('write-tree')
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
        with self.assertRaisesRegex(h.ProtectionError, 'Hybrid protection.*"a"'):
            self.check(source, target)

    def test_overlap_report_includes_jetlink_and_protected_files(self):
        path = 'jetlink/daemon.py'
        unusual = 'file\n::warning::fake'
        source = self.commit({path: 'new', unusual: 'upstream', h.LABELS: 'changed'}, self.src)
        target = self.commit({path: 'custom', unusual: 'hybrid', h.LABELS: self.features[h.LABELS] + '# local\n'}, self.anchor)
        with self.assertRaisesRegex(h.ProtectionError, 'ATC/vturn protection') as error:
            self.check(source, target)
        message = str(error.exception)
        for part in (path, h.LABELS, json.dumps(unusual), source[:12], target[:12]):
            self.assertIn(part, message)
        self.assertNotIn('\n', message)

    def test_reviewed_hud_addition_preserves_both_sides_on_the_next_sync(self):
        original = self.features[h.LABELS]
        helper = 'def maneuver_presentation(source): return source\n'
        source = self.commit({h.LABELS: helper, 'jetlink': 'upstream'}, self.src)
        merged_files = {h.LABELS: original + helper, 'jetlink': 'merged', 'observer': 'usb'}
        reviewed = self.commit(merged_files, self.anchor, source)
        with self.assertRaises(h.ProtectionError):
            self.check(source, reviewed)
        with patch.object(h, 'RESTORED', reviewed):
            self.assertEqual(self.check(source, reviewed)['state'], 'unchanged')
            future = self.commit({h.LABELS: helper, 'jetlink': 'upstream', 'new': 'update'}, source)
            result = self.check(future, reviewed)
            self.assertEqual(result['state'], 'candidate')
            for path, contents in {**merged_files, 'new': 'update'}.items():
                self.assertEqual(self.g('show', result['tree'] + ':' + path), contents.strip())
            for broken in (helper, original, original + helper.replace('return source', 'return None')):
                with self.subTest(broken=broken), self.assertRaises(h.ProtectionError):
                    self.check(source, self.commit({h.LABELS: broken}, reviewed))

    def test_upstream_missing_features_does_not_remove_hybrid_restoration(self):
        # A reviewed restoration on top of the mirror. No new upstream commit contains the fix.
        missing = {path: None for path in self.features}
        base = self.commit({'a': 'base', **missing}, self.src)
        target = self.commit({'a': 'base'}, self.anchor, base)
        for i in range(2):
            source = self.commit({'a': str(i), **missing}, base)
            plan = self.check(source, target)
            self.assertEqual(h.protected_blobs(self.repo, plan['tree']), h.protected_blobs(self.repo, self.anchor))
            target = self.g('commit-tree', plan['tree'], '-p', target, '-p', source, '-m', 'synced')
            base = source

    def test_existing_regression_blocked_even_when_source_unchanged(self):
        for path in h.PROTECTED:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'ATC/vturn'):
                self.check(self.src, self.commit({path: None}, self.anchor))

    def test_upstream_cannot_remove_features_after_convergence(self):
        for path in h.PROTECTED:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'ATC/vturn'):
                self.check(self.commit({path: None}, self.src), self.anchor)

    def test_regressions_in_valid_files_are_held(self):
        changes = [
            (h.DESIRE, 'return self._atc_pre_lane_direction()', 'return 0  # self._atc_pre_lane_direction()'),
            (h.DESIRE, 'return 1', 'return 0'),
            (h.LABELS, '"ramp"', '"ramp", "vturn"'),
            (h.HUD, 'not in', 'in'),
            (h.MICI, 'not in', 'in'),
            (h.HUD, 'class HudRenderer', 'CURVE_SLOT_LABELS = ("vturn",)\nclass HudRenderer'),
            (h.MICI, 'from source', 'from wrong'),
            (h.SETTINGS, 'VNAVI_TBT', 'OTHER'),
            (h.SETTINGS, 'ATC_GENERAL', 'OTHER'),
            (h.SETTINGS, '"default": 0', '"default": 1'),
            (h.REGISTRY, 'PERSISTENT', 'CLEAR_ON_MANAGER_START'),
        ]
        for path, before, after in changes:
            with self.subTest(path=path, before=before), self.assertRaisesRegex(ValueError, path):
                changed = self.features[path].replace(before, after)
                self.check(self.commit({'z': 'local'}, self.src), self.commit({path: changed}, self.anchor))

    def test_unrelated_settings_and_hud_methods_survive(self):
        settings = json.loads(self.features[h.SETTINGS])
        settings['params'].append({'name': 'AnotherSetting'})
        source = self.commit({h.REGISTRY: self.features[h.REGISTRY] + '{"AnotherSetting", {PERSISTENT, INT, "1"}},\n',
                              h.SETTINGS: json.dumps(settings),
                              h.HUD: self.features[h.HUD] + '    def other(self): return 1\n'}, self.src)
        result = self.check(source, self.anchor)
        self.assertEqual(result['tree'], h.tree(self.repo, source))

    def test_no_unsafe_merge_of_overlapping_settings(self):
        target = self.commit({h.REGISTRY: self.features[h.REGISTRY] + '// local\n'}, self.anchor)
        source = self.commit({h.REGISTRY: self.features[h.REGISTRY] + '// upstream\n'}, self.src)
        with self.assertRaisesRegex(ValueError, 'ATC/vturn'):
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

    def test_publication_rejects_bad_tree_even_when_plans_agree(self):
        result = self.check(self.commit({'a': 'next'}, self.src), self.anchor)
        result['tree'] = h.tree(self.repo, self.commit({h.MICI: None}, self.anchor))
        with patch.object(h, 'tip') as tip, self.assertRaises(h.ProtectionError):
            h.publish(self.repo, result, result)
        tip.assert_not_called()

    def test_invalid_settings_do_not_bypass_the_guard(self):
        for text in ('{}', '{', 'null', '{"menu": [1]}'):
            with self.subTest(text=text), self.assertRaises(h.ProtectionError):
                self.check(self.src, self.commit({h.SETTINGS: text}, self.anchor))

    def test_symlink_is_not_a_usable_hud(self):
        self.g('read-tree', self.anchor)
        self.g('update-index', '--cacheinfo', '120000', self.g('rev-parse', self.anchor + ':' + h.HUD), h.HUD)
        with self.assertRaises(h.ProtectionError):
            h.protect(self.repo, self.g('write-tree'))

    def test_competing_writer_is_not_overwritten(self):
        result = self.check(self.commit({'a': 'v2'}, self.src), self.anchor)
        with patch.object(h, 'tip', side_effect=[result['source'], result['source'], self.old]), self.assertRaises(ValueError):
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
        with patch.dict(os.environ, {'GITHUB_REF': 'refs/heads/carrot-wip'}), patch('sys.argv', ['sync']), self.assertRaises(SystemExit):
            h.main()


if __name__ == '__main__':
    unittest.main()
