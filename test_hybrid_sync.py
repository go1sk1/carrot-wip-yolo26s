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

    def branches(self, path, original, local, upstream):
        base = self.commit({path: original}, self.src)
        target = self.commit({path: local}, self.anchor, base)
        source = self.commit({path: upstream}, base)
        return source, target

    def test_real_git_conflict_between_adjacent_methods_publishes_once(self):
        path = 'openpilot/selfdrive/modeld/jetlink/model.py'
        text = 'class Model:\n    def observer(self): return 1\n    def network(self): return 2\n'
        local, upstream = text.replace('return 1', 'return 3'), text.replace('return 2', 'return 4')
        source, target = self.branches(path, text, local, upstream)
        with self.assertRaises(subprocess.CalledProcessError) as conflict:
            self.g('merge-tree', '--write-tree', target, source)
        self.assertEqual(conflict.exception.returncode, 1)
        plan = self.check(source, target)
        self.assertEqual(plan['auto_merged'], [path])
        self.assertEqual(self.g('show', plan['tree'] + ':' + path), local.replace('return 2', 'return 4').strip())
        for branch, sha in ((h.SOURCE, source), (h.TARGET, target)):
            self.g('update-ref', 'refs/heads/' + branch, sha)
        with patch.object(h, 'ORIGIN', self.repo), patch.object(h, 'UPSTREAM', self.repo):
            commit = h.publish(self.repo, self.check(source, target), plan)
        self.assertEqual(self.g('rev-parse', h.TARGET), commit)
        self.assertEqual(self.g('rev-parse', h.SOURCE), source)
        self.assertEqual(self.check(source, commit)['state'], 'unchanged')

    def test_simultaneous_distinct_helpers_then_next_sync(self):
        path = 'tools/jetlink/test_wifi.py'
        base = 'def common(): return 1\n'
        local = 'def test_usb(): return 2\n'
        upstream = 'def test_wifi(): return 3\n'
        source, target = self.branches(path, base, base + local, base + upstream)
        plan = self.check(source, target)
        self.assertEqual(self.g('show', plan['tree'] + ':' + path), (base + local + upstream).strip())
        target = self.g('commit-tree', plan['tree'], '-p', target, '-p', source, '-m', 'first merge')
        source = self.commit({path: base + upstream.replace('3', '4')}, source)
        result = self.check(source, target)
        self.assertEqual(self.g('show', result['tree'] + ':' + path), (base + local + upstream.replace('3', '4')).strip())

    def test_reviewed_cutin_file_stays_protected_after_upstream_adoption(self):
        path = 'tools/n16_cutin/usb_session.py'
        code = 'def connect(): return True\n'
        original = self.commit({'base': 'v1'}, self.src)
        reviewed = self.commit({'base': 'v1', path: code}, self.anchor, original)
        adopted = self.commit({'base': 'v1', path: code}, original)
        with patch.object(h, 'RESTORED', reviewed):
            plan = self.check(adopted, reviewed)
            target = self.g('commit-tree', plan['tree'], '-p', reviewed, '-p', adopted, '-m', 'convergence')
            for change in [None, code.replace('True', 'False')]:
                source = self.commit({'base': 'v2', path: change}, adopted)
                with self.subTest(change=change), self.assertRaisesRegex(h.ProtectionError, path):
                    self.check(source, target)
            source = self.commit({'base': 'v2', path: code}, adopted)
            self.assertEqual(self.check(source, target)['state'], 'candidate')

    def test_source_encoding_cannot_reinterpret_local_definitions(self):
        path = 'openpilot/labels.py'
        original = 'def label(): return "default"\n'
        local = original.replace('default', '감속')
        upstream = '# coding: latin-1\n' + original
        with self.assertRaisesRegex(h.ProtectionError, 'labels.py'):
            self.check(*self.branches(path, original, local, upstream))

    def test_method_edits_cannot_change_the_enclosing_class_or_binding_type(self):
        path = 'openpilot/controller.py'
        code = 'class Controller:\n    def plan(self): return 1\n    def stop(self): return 2\n'
        local = code.replace('return 1', 'return 3')
        for change in [code.replace('Controller:', 'Controller(Other):'),
                       code.replace('def stop(self): return 2', 'stop = None')]:
            with self.subTest(change=change), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(path, code, local, change))
        with self.assertRaises(h.ProtectionError):
            self.check(*self.branches(path, code, code.replace('Controller:', 'Controller(Other):'), local))

    def test_same_function_disjoint_lines_still_require_review(self):
        code = 'def control(a):\n    speed = 3\n    gap = 4\n    return speed * gap\n'
        source, target = self.branches('openpilot/control.py', code, code.replace('3', '5'), code.replace('*', '+'))
        with self.assertRaisesRegex(h.ProtectionError, 'control.py.*Both sides changed the same definition'):
            self.check(source, target)

    def test_mixed_conflict_never_approves_a_partial_tree(self):
        ok, bad = 'openpilot/ok.py', 'tools/n16_cutin/usb_session.py'
        text = 'def a(): return 1\ndef b(): return 2\n'
        base = self.commit({ok: text, bad: text}, self.src)
        target = self.commit({ok: text.replace('1', '3'), bad: text.replace('1', '4')}, self.anchor, base)
        source = self.commit({ok: text.replace('2', '7'), bad: text.replace('1', '6')}, base)
        with self.assertRaisesRegex(h.ProtectionError, 'usb_session.py') as error:
            self.check(source, target)
        self.assertNotIn(ok, str(error.exception))
        self.assertIn('1 auto-merged', str(error.exception))

    def test_ambiguous_invalid_or_non_text_changes_do_not_pass(self):
        base = 'def keep(): return 1\n'
        local = base + 'def local(): return 2\n'
        for addition in ['def local(): return 3\n', 'from lib import local\n', 'del local\n',
                         'def invalid(: pass\n', 'x = 1\0\n', 'return 4\n', '<<<<<<< incoming\n',
                         'def big(): pass\n#' + 'a' * 1048576 + '\n']:
            with self.subTest(addition=addition[:24]), self.assertRaises(h.ProtectionError):
                self.check(*self.branches('openpilot/f.py', base, local, base + addition))
        for path in ['openpilot/cereal/log.capnp', 'deploy.sh', 'openpilot/model.npz', 'openpilot/odd\nname.py']:
            with self.subTest(path=path), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(path, base, local, base + 'def extra(): pass\n'))

    def test_hold_reasons_identify_the_path_without_printing_candidate_text(self):
        for path, change, detail in [
            ('openpilot/cereal/custom.capnp', 'extra', 'Unsupported file type'),
            ('openpilot/test.py', 'value = 3', 'Overlapping replacements'),
            ('openpilot/test.py', 'value = 1\ndef broken(: # UNTRUSTED', 'Invalid or ambiguous content'),
        ]:
            with self.subTest(path=path, detail=detail), self.assertRaises(h.ProtectionError) as error:
                self.check(*self.branches(path, 'value = 1\n', 'value = 2\n', change + '\n'))
            self.assertIn(json.dumps(path) + ' (' + detail + ')', str(error.exception))
            self.assertNotIn('UNTRUSTED', str(error.exception))

    def test_compatible_hud_edits_still_check_the_protected_method(self):
        original = self.features[h.HUD]
        local = original + '    def cutin(self): return 1\n'
        upstream = original + '    def details(self): return 2\n'
        source, target = self.branches(h.HUD, original, local, upstream)
        result = self.check(source, target)
        self.assertEqual(result['auto_merged'], [h.HUD])
        with self.assertRaisesRegex(h.ProtectionError, 'ATC/vturn'):
            self.check(*self.branches(h.HUD, original, local, upstream.replace('not in', 'in')))

    def test_overlapping_delete_or_file_mode_change_is_held(self):
        path = 'openpilot/model.py'
        source, target = self.branches(path, 'x = 1\n', 'x = 2\n', None)
        with self.assertRaises(h.ProtectionError):
            self.check(source, target)
        for mode in ('120000', '100755'):
            self.g('read-tree', source)
            self.g('update-index', '--add', '--cacheinfo', mode, self.g('rev-parse', target + ':' + path), path)
            updated = self.g('commit-tree', self.g('write-tree'), '-p', source, '-m', 'mode')
            with self.subTest(mode=mode), self.assertRaises(h.ProtectionError):
                self.check(updated, target)

    def test_registry_accepts_distinct_rows_but_not_duplicate_keys(self):
        original = self.features[h.REGISTRY]
        local = original + '{"CutIn", {PERSISTENT, BOOL, "0"}},\n'
        upstream = '{"Other", {PERSISTENT, INT, "4"}},\n' + original
        result = self.check(*self.branches(h.REGISTRY, original, local, upstream))
        self.assertEqual(self.g('show', result['tree'] + ':' + h.REGISTRY), (upstream + local[len(original):]).strip())
        for bad in (upstream.replace('Other', 'CutIn'), upstream + '#define HIDDEN 1\n'):
            with self.assertRaises(h.ProtectionError):
                self.check(*self.branches(h.REGISTRY, original, local, bad))

    def test_catalog_merges_distinct_settings_and_preserves_atc(self):
        def catalog(*names):
            data = json.loads(self.features[h.SETTINGS])
            data['params'].extend({'name': name, 'default': 0} for name in names)
            return json.dumps(data, indent=2) + '\n'
        original = catalog('Cruise', 'Observer')
        local = original.replace('Observer",\n      "default": 0', 'Observer",\n      "default": 1')
        upstream = original.replace('Cruise",\n      "default": 0', 'Cruise",\n      "default": 2')
        result = self.check(*self.branches(h.SETTINGS, original, local, upstream))
        self.assertEqual(result['auto_merged'], [h.SETTINGS])
        merged = json.loads(self.g('show', result['tree'] + ':' + h.SETTINGS))
        self.assertEqual([p['default'] for p in merged['params']], [0, 0, 2, 1])
        for bad in (upstream.replace('Cruise', 'Observer'), upstream.replace('"default": 0', '"default": 1', 1),
                    upstream.replace('"default": 2', '"default": 2, "default": 0')):
            with self.subTest(catalog=bad), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(h.SETTINGS, original, local, bad))

    def test_disjoint_document_changes_and_same_line_hold(self):
        path = 'docs/a.md'
        args = self.branches(path, 'old\nmid\nend\n', 'custom\nmid\nend\n', 'old\nmid\nnew\n')
        result = self.check(*args)
        self.assertEqual(self.g('show', result['tree'] + ':' + path), 'custom\nmid\nnew')
        with self.assertRaises(h.ProtectionError):
            self.check(*self.branches(path, 'old\n', 'custom\n', 'new\n'))

    def merged_text(self, path, base, local, upstream):
        plan = self.check(*self.branches(path, base, local, upstream))
        self.assertEqual(plan['auto_merged'], [path])
        return self.g('show', plan['tree'] + ':' + path)

    def test_launcher_preserves_recovery_without_running_candidate(self):
        marker = os.path.join(self.repo, 'must-not-exist')
        code = f'#!/bin/bash\ntouch {marker}\nfunction boot {{\n  :\n}}\nfunction launch {{\n  start\n}}\nlaunch\n'
        local = code.replace('  start', '  restore_signed\n  start')
        incoming = code.replace('  :', '  check_device')
        self.assertEqual(self.merged_text(h.LAUNCH, code, local, incoming), local.replace('  :', '  check_device').strip())
        self.assertFalse(os.path.exists(marker))

    def test_launcher_rejects_same_function_top_level_and_invalid_syntax(self):
        base = 'function boot {\n  load\n  start\n}\nfunction run {\n  :\n}\nrun\n'
        local = base.replace('  start', '  restore\n  start')
        for change in [base.replace('load', 'stop'), base + 'exit 1\n', base.replace('  :', '  if broken'),
                       base.replace('  :', '  cat <<EOF\n  EOF'), base.replace('function run', 'function boot')]:
            with self.subTest(change=change), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(h.LAUNCH, base, local, change))

    def test_schema_preserves_nested_hybrid_fields_and_reserved_event(self):
        base = ('struct Model {\n  id @0 :Int32;\n  struct Meta {\n    x @0 :Bool;\n  }\n}\n'
                'struct Event {\n  union {\n    existing @0 :Text;\n    customReserved19 @1 :Custom.CustomReserved19;\n  }\n}\n')
        local = base.replace('    x @0 :Bool;', '    x @0 :Bool;\n    noo @1 :Text;')

        def update(text):
            return text.replace('  struct Meta', '  head @1 :Text;\n  struct Meta').replace(
                'customReserved19 @1 :Custom.CustomReserved19', 'obdData @1 :Custom.ObdData')
        self.assertEqual(self.merged_text(h.SCHEMA, base, local, update(base)), update(local).strip())

    def test_schema_rejects_collisions_across_groups_renumbering_and_type_changes(self):
        base = 'struct Plan {\n  speed @0 :Float32;\n  old :group {\n    gap @1 :Int32;\n  }\n}\n'
        local = base.replace('  old :group', '  cutin @2 :Bool;\n  old :group')
        edits = [base.replace('    gap', '    other @2 :Bool;\n    gap'),
                 base.replace('  speed', '  cutin @2 :Int32;\n  speed'),
                 base.replace('Float32', 'Text'), base.replace('gap', 'brake'),
                 base.replace(' @1', ' @2'), base.replace('Int32', 'List(Int32'),
                 base.replace('gap @1', 'gap @0').replace('speed @0', 'speed @1')]
        for change in edits:
            with self.subTest(change=change), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(h.SCHEMA, base, local, change))

    def test_same_import_line_additions_preserve_both_bindings(self):
        path = 'openpilot/selfdrive/modeld/jetlink/model.py'
        base = 'from peer import Client, state\n\ndef ready(): return state()\n'
        local = base.replace('Client, state', 'Client, state, cached_model_name')
        incoming = base.replace('Client, state', 'Client, state, navigation')
        merged = self.merged_text(path, base, local, incoming)
        self.assertEqual(merged, local.replace('cached_model_name', 'cached_model_name, navigation').strip())

    def test_shared_import_refuses_aliases_removals_and_shadowing(self):
        path = 'openpilot/selfdrive/modeld/jetlink/model.py'
        base = 'from peer import Client, state\n\ndef ready(): return state()\n'
        local = base.replace('Client, state', 'Client, state, badge') + 'def hud(): return label()\n'
        for changed in ['from peer import Client, state, label', 'from peer import Client, state, ready',
                        'from other import Client, state, map_image', 'from peer import Client, state, name as badge',
                        'from peer import Client, name', 'from peer import state, Client, name',
                        'from peer import Client, state, other  # retain this']:
            with self.subTest(changed=changed), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(path, base, local, changed + '\n\n' + base.split('\n\n')[1]))

    def test_uniform_windows_python_lines_do_not_mask_disjoint_edits(self):
        path = 'openpilot/selfdrive/modeld/model_library.py'
        base = 'def status(): return 1\n\ndef protected_ids(): return 2\n'
        local = base.replace('1', '3').replace('\n', '\r\n')
        upstream = base.replace('2', '4')
        self.assertEqual(self.merged_text(path, base, local, upstream), upstream.replace('1', '3').strip())
        self.assertEqual(self.merged_text(path, base, base.replace('\n', '\r\n'), upstream), upstream.strip())
        for bad in (local.replace('\r\n', '\n', 1), local.replace('\r\n', '\r', 1), local.rstrip()):
            with self.subTest(bad=bad), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(path, base, bad, upstream))
        with self.assertRaises(h.ProtectionError):
            self.check(*self.branches(path, base, local, base.replace('1', '7')))

    def test_noo_and_standard_hosts_are_not_interchangeable(self):
        model = 'c' * 64
        hosts = ['a' * 40, 'b' * 40]
        tools = {'tools/n16_cutin/observe.py': f'PARALLAX_HOST = "{hosts[0]}"\nNOO_V8_HOST = "{hosts[1]}"\n',
                 'tools/n16_cutin/wire.py': f'PARALLAX = "{model}"\n'}
        target = self.commit(tools, self.anchor)
        for path, host in zip(h.PARALLAX_RELEASES, hosts, strict=True):
            def release(commit, graph):
                return self.commit({path: json.dumps({'source_commit': commit, 'model': {'sha256': graph}})}, self.src)
            self.assertEqual(self.check(release(host, model), target)['state'], 'candidate')
            for other in set(hosts + ['d' * 40]) - {host}:
                with self.assertRaisesRegex(h.ProtectionError, 'Jetlink release'):
                    self.check(release(other, model), target)
            with self.assertRaisesRegex(h.ProtectionError, 'Jetlink release'):
                self.check(release(host, 'e' * 64), target)

    def test_explicit_imports_for_independent_helpers(self):
        base = 'from lib import main\n\ndef dispatch(): return main()\n'
        local = 'from custom import observer\n' + base + '\ndef watch(): return observer()\n'
        incoming = 'from server import diagnostic as diag\n' + base + '\ndef check(): return diag()\n'
        merged = self.merged_text('openpilot/features.py', base, local, incoming)
        self.assertEqual(merged, ('from custom import observer\nfrom server import diagnostic as diag\n'
                                  + base + '\ndef watch(): return observer()\n\ndef check(): return diag()'))

    def test_explicit_imports_cannot_rebind_existing_or_local_names(self):
        base = 'from lib import main\ndef dispatch(): return main()\n'
        local = base + 'def watch(): return helper()\n'
        for incoming in [base.replace('from lib', 'from other'), 'from server import helper\n' + base,
                         'import service as watch\n' + base, 'from server import *\n' + base,
                         'from __future__ import annotations\n' + base]:
            with self.subTest(incoming=incoming), self.assertRaises(h.ProtectionError):
                self.check(*self.branches('openpilot/features.py', base, local, incoming))

    def test_independent_web_features_keep_registration_order(self):
        base = ('from aiohttp import web\nfrom . import (\n  core,\n)\n'
                'def register_all(app):\n  core.register(app)\n')

        def add(text, name):
            return text.replace('  core,', f'  {name},\n  core,') + f'  {name}.register(app)\n'
        local = add(base, 'sidevision')
        upstream = add(base, 'obd')
        self.assertEqual(self.merged_text(h.FEATURES, base, local, upstream), add(local, 'obd').strip())
        for bad in [upstream + '  core.register(app)\n', upstream.replace('  obd,\n', ''),
                    upstream.replace('  obd,', '  obd as core,'), upstream.replace('obd.register(app)', 'del app')]:
            with self.subTest(bad=bad), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(h.FEATURES, base, local, bad))

    def test_process_registry_checks_each_named_constructor(self):
        base = 'procs = [\n  PythonProcess("modem", "network", always),\n]\n'
        local = base.replace(']\n', '  CutinObserverProcess("n16cutind", "cutin", enabled),\n]\n')
        incoming = base.replace('always', 'enabled').replace(']\n', '  NativeProcess("obdd", "obd", enabled),\n]\n')
        result = self.merged_text(h.PROCESSES, base, local, incoming)
        self.assertIn('CutinObserverProcess("n16cutind", "cutin", enabled)', result)
        self.assertIn('PythonProcess("modem", "network", enabled)', result)
        self.assertIn('NativeProcess("obdd", "obd", enabled)', result)
        for bad in [incoming.replace('obdd', 'n16cutind'), incoming.replace('"obdd"', 'dynamic()'),
                    incoming.replace('modem', 'modem2')]:
            with self.subTest(bad=bad), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(h.PROCESSES, base, local, bad))

    def test_only_additive_constant_fixture_attributes_can_share_a_function(self):
        base = '@pytest.fixture\ndef screen():\n  view = Mock()\n  view.ready = True\n  return view\n'
        local = base.replace('screen()', 'screen(noo)').replace('  view.ready', '  view.badge = noo\n  view.ready')
        extra = '  view.side = False\n'
        incoming = base.replace('  return', extra + '  return')
        path = 'openpilot/ui/tests/test_screen.py'
        self.assertEqual(self.merged_text(path, base, local, incoming), local.replace('  return', extra + '  return').strip())
        for bad in [incoming.replace('side', 'badge'), incoming.replace('False', 'call()'),
                    incoming.replace('True', 'False'), incoming.replace('view.side', 'other.side')]:
            with self.subTest(bad=bad), self.assertRaises(h.ProtectionError):
                self.check(*self.branches(path, base, local, bad))
        with self.assertRaises(h.ProtectionError):
            self.check(*self.branches('openpilot/ui/screen.py', base, local, incoming))

    def test_host_manifest_cannot_silently_desynchronize_hybrid_tools(self):
        host, old, model = 'a' * 40, 'b' * 40, 'c' * 64
        tools = {'tools/n16_cutin/bootstrap.py': f'N16_HOSTS = ("{host}", "{old}")\n',
                 'tools/jetlink/prepare_springbok.py': f'HOST = "{host}"\nMODEL = "{model}"\n',
                 'tools/n16_cutin/viewer.py': f'SPRINGBOK_HOST = "{host}"\nSPRINGBOK_SHA = "{model}"\nSPRINGBOK_BUNDLE_SIZE = 42\n'}
        target = self.commit(tools, self.anchor)
        manifest = {'source_commit': host, 'model': {'sha256': model}, 'bundle': {'size': 42}}
        source = self.commit({p: json.dumps(manifest) for p in [h.SPRING_RELEASE, h.N16_RELEASE]}, self.src)
        self.assertEqual(self.check(source, target)['state'], 'candidate')
        for path, data in [(h.N16_RELEASE, {'source_commit': 'd' * 40}), (h.SPRING_RELEASE, {'source_commit': old}),
                           (h.SPRING_RELEASE, {'model': {'sha256': 'd' * 64}}), (h.SPRING_RELEASE, {'bundle': {'size': 43}})]:
            with self.subTest(path=path, data=data), self.assertRaisesRegex(h.ProtectionError, 'Jetlink release'):
                self.check(self.commit({path: json.dumps({**manifest, **data})}, self.src), target)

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


# Public signed fixture. Verification is offline and uses the pinned release key.
SIGNED_RELEASE = {'format': 1,
 'source_commit': 'd5ab51ed56c23fd32110091f1d5f816c29a6f1c4',
 'runtime': {'arch': 'aarch64', 'l4t': '36.4.7', 'tensorrt': '10.3.0'},
 'bundle': {'url': 'https://upload.shind0.synology.me/models/jetlink-host-d5ab51ed56c23fd32110091f1d5f816c29a6f1c4/precompiled-runtime.tar.gz',
            'sha256': 'a212f36c73e98f5cab4b3c5ff5bb3abe75169b70b49db966405a81d4b49a05b7',
            'size': 71608236},
 'model': {'url': 'https://upload.shind0.synology.me/models/carrot-parallax-v35-74830595ed4276e9/big_driving_supercombo.onnx',
           'sha256': '74830595ed4276e9b897b3a38bb214f93fa58e684e1d1ccd3ee47241813e8be9',
           'size': 766236295},
 'storage_format': 1,
 'signature': 'nRM0J74iPzzag7HzZcwnelkE1UKBrQ4fgiPL108BEEpvUTjBu1AsOPrm/ncNeJLP6xdpbIalX9iGyv1Wj9uIDw=='}


class PatchRelease(unittest.TestCase):
    def web(self):
        px = h.px
        def fixtures(label, title, summary, extra):
            bundle = b'const o={px_changes:"%s",px_summary:"%s"};let id="%s";' % (title, summary, label) + extra
            entry = dict(id='tools.runtime', path='js/generated/tools.js', hash=px.digest(bundle))
            data = {px.TOOLS: bundle, px.ASSETS: json.dumps(dict(assets=[entry])).encode(),
                    px.LIBRARY: b'  px_changes: "%s",\n  px_summary: "%s",\n"%s"\n' % (title, summary, label)}
            for lang in ('ko', 'zh'):
                data[px.WEB + 'js/translations/' + lang + '.js'] = (
                    b'  model_library_px_changes: "%s",\n  model_library_px_summary: "%s",\n' % (title, summary) + extra)
            return data
        before = (b'old-label', b'previous', b'previous summary')
        after = (b'new-label', b'next', b'next summary')
        local = b'keep_local_feature();'
        return (fixtures(*before, b''), fixtures(*before, local),
                fixtures(*after, b''), fixtures(*after, local))

    def test_web_patch_preserves_hybrid_and_regenerates_only_tools_hash(self):
        base, local, upstream, expected = self.web()
        result = h.px.update_web(base.get, local.get, upstream.get, b'old-label', b'new-label')
        self.assertEqual(set(result), set(expected) - {h.px.LIBRARY})
        for name in result:
            self.assertEqual(result[name], expected[name])
        self.assertNotEqual(result[h.px.ASSETS], upstream[h.px.ASSETS])

    def test_web_patch_rejects_unrelated_edits_collisions_and_stale_hash(self):
        px = h.px
        for name in self.web()[2]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                base, local, upstream, _ = self.web()
                upstream[name] += b'other();'
                px.update_web(base.get, local.get, upstream.get, b'old-label', b'new-label')
        for old, new in ((b'previous', b'private'), (b'previous', b'previous";run();"'), (b'', b'old-label')):
            with self.subTest(old=old), self.assertRaises(ValueError):
                base, local, upstream, _ = self.web()
                local[px.TOOLS] = local[px.TOOLS].replace(old, new, 1)
                px.update_web(base.get, local.get, upstream.get, b'old-label', b'new-label')

    def test_web_patch_rejects_source_and_bundle_drift(self):
        px = h.px
        base, local, upstream, _ = self.web()
        upstream[px.TOOLS] += b'other();'
        asset = px.parse(upstream[px.ASSETS])
        asset['assets'][0]['hash'] = px.digest(upstream[px.TOOLS])
        upstream[px.ASSETS] = json.dumps(asset).encode()
        with self.assertRaises(ValueError):
            px.update_web(base.get, local.get, upstream.get, b'old-label', b'new-label')

    def test_signed_manifest_rejects_changed_identity_digest_and_runtime(self):
        px = h.px
        release = SIGNED_RELEASE
        self.assertEqual(px.manifest(json.dumps(release).encode()), release)
        for key, wrong in [('source_commit', 'f' * 40), ('bundle', dict(release['bundle'], sha256='0' * 64)),
                           ('runtime', {}), ('signature', 'AAAA')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                px.manifest(json.dumps({**release, key: wrong}).encode())
        with self.assertRaises(ValueError):
            px.parse(b'{"a":1,"a":2}')

    def test_package_verifies_content_hash_and_role(self):
        import io
        from pathlib import Path
        import tarfile
        px = h.px
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d) / 'host.tar.gz'
            with tarfile.open(dest, 'w:gz') as tar:
                for name, data in [('SOURCE_COMMIT', b'a' * 40), (px.WIRE, b'verified wire')]:
                    info = tarfile.TarInfo(name)
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            bundle = {'sha256': px.digest(dest.read_bytes()), 'size': dest.stat().st_size}
            signed = {'source_commit': 'a' * 40, 'bundle': bundle}
            expected = {px.WIRE: px.digest(b'verified wire')}
            px.verify_archive(dest, signed, expected, False)
            for changes, files, noo in [({}, expected, True), ({'source_commit': 'b' * 40}, expected, False),
                                         ({}, {px.WIRE: 'd' * 64}, False),
                                         ({'bundle': dict(bundle, sha256='0' * 64)}, expected, False)]:
                with self.assertRaises(ValueError):
                    px.verify_archive(dest, dict(signed, **changes), files, noo)

    def test_rotating_verified_pair_twice_preserves_private_code_and_rejects_stale_catalog(self):
        px = h.px
        def pair(first, second):
            return ({'source_commit': first * 40, 'model': {'sha256': 'graph', 'size': 1}},
                    {'source_commit': second * 40, 'bundle': {'sha256': second * 64}})
        old, first, second = pair('a', 'b'), pair('c', 'd'), pair('e', 'f')
        data = {px.OBSERVER: ("PARALLAX_HOST = '%s'\nNOO_V8_HOST = '%s'\n"
                              "HOSTS = (*PARALLAX_412_HOSTS,)\n" % ('a' * 40, 'b' * 40)).encode(),
                px.CATALOG: ("# V4.2.2\nrelease.get('source_commit') == '%s'\nrelease['bundle'].get('sha256') == '%s'\n"
                             "# private code\n" % ('b' * 40, 'b' * 64)).encode(),
                px.PROFILE: b'{"model":{"sha256":"graph","size":1},"profile":"parallax-v422-bsd-parallel-fp16-01"}'}
        next_data = px.update_hosts(data.get, old, first, b'V4.2.2', b'V4.2.5')
        final = px.update_hosts(next_data.get, first, second, b'V4.2.5', b'V4.2.6')
        self.assertIn(b'f' * 64, final[px.CATALOG])
        self.assertIn(b'# private code', final[px.CATALOG])
        self.assertIn(b'v426-bsd', final[px.PROFILE])
        self.assertIn(b'c' * 40, final[px.OBSERVER])
        self.assertNotIn(b'a' * 40, final[px.OBSERVER])
        data[px.CATALOG] = data[px.CATALOG].replace(b'b' * 64, b'e' * 64)
        with self.assertRaises(ValueError):
            px.update_hosts(data.get, old, first, b'V4.2.2', b'V4.2.5')


if __name__ == '__main__':
    unittest.main()
