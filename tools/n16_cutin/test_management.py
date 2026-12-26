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
  names = ['bootstrap', 'update', 'proxy', 'network', 'observe', 'wire', 'comma', 'consumer', 'viewer'] + [f'part{i}' for i in range(12)]
  data = {f'tools/n16_cutin/{name}.py': b'# verified source\n' for name in names}
  body = {'schema': 1, 'model': N16, 'engine_sha256': update.ENGINE, 'version': '2026.12.17.01', 'source_commit': sha,
              'files': {name: hashlib.sha256(value).hexdigest() for name, value in data.items()}}
  return body, data


class PublicInstallTest(unittest.TestCase):
  def setUp(self):
    from . import bootstrap
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    root = self.root = Path(tmp.name).resolve()
    self.install = root / 'install.json'
    self.old = root / 'releases/77d42897c401'
    self.old.mkdir(parents=True)
    self.initial = dumps(dict(release=self.old.name, engine_sha256=update.ENGINE, files={}))
    (self.old/'manifest.json').write_bytes(self.initial)
    self.install.write_bytes(self.initial)
    body, data = release()
    data['tools/n16_cutin/transport.py'] = b'# transport'
    body['files']['tools/n16_cutin/transport.py'] = hashlib.sha256(b'# transport').hexdigest()
    self.new = root / 'releases' / body['source_commit'][:12]
    (self.new/'tools/n16_cutin').mkdir(parents=True)
    for name, value in data.items():
      (self.new / name).write_bytes(value)
    self.manifest = dict(body, format=1, release=self.new.name, component_version='2026.12.22.07')
    (self.new/'manifest.json').write_bytes(dumps(self.manifest))
    (root/'current').symlink_to(self.old)
    update.switch(root, self.new)
    for mock in (patch.object(bootstrap, 'DATA', root), patch.object(bootstrap.os, 'geteuid', return_value=0),
                 patch.object(bootstrap, '__file__', str(self.new/'tools/n16_cutin/bootstrap.py')),
                 patch.object(bootstrap, 'PUBLIC_INSTALL_SHA256', hashlib.sha256(self.initial).hexdigest())):
      mock.start()
      self.addCleanup(mock.stop)
    self.check = bootstrap.check_install

  def test_first_update_and_original_updater_rollback(self):
    self.assertEqual(self.check(), self.new)
    self.assertEqual(os.readlink(self.install), 'current/manifest.json')
    self.assertEqual(update.installed(self.root), self.manifest)
    inode = self.install.lstat().st_ino
    self.assertEqual(self.check(), self.new)
    update.switch(self.root, self.old)
    self.assertEqual(self.check(), self.old)
    self.assertEqual(self.install.read_bytes(), self.initial)
    self.assertEqual(inode, self.install.lstat().st_ino)
    self.assertFalse(list(self.root.glob('.install-*')))

  def test_unknown_copy_and_incomplete_release_stay_untouched(self):
    for path in (self.install, self.old/'manifest.json', self.new/'tools/n16_cutin/viewer.py'):
      original = path.read_bytes()
      path.write_bytes(original + b' ')
      with self.subTest(path=path), self.assertRaises(ValueError):
        self.check()
      self.assertFalse(self.install.is_symlink())
      self.assertEqual(path.read_bytes(), original + b' ')
      path.write_bytes(original)
    for bad in (dict(engine_sha256='0'*64), dict(source_commit='f'*40), dict(files={})):
      (self.new/'manifest.json').write_bytes(dumps(dict(self.manifest, **bad)))
      with self.assertRaises(ValueError):
        self.check()
      self.assertFalse(self.install.is_symlink())
      self.assertEqual(self.install.read_bytes(), self.initial)

  def test_failed_link_switch_keeps_old_manifest(self):
    with patch.object(os, 'replace', side_effect=OSError('read only')), self.assertRaises(OSError):
      self.check()
    self.assertEqual(self.install.read_bytes(), self.initial)
    self.assertFalse(self.install.is_symlink())
    self.assertFalse(list(self.root.glob('.install-*')))


class ManagementTest(unittest.TestCase):
  def test_boot_and_viewer_match_bundled_model_catalog(self):
    from . import bootstrap, observe, viewer, wire
    modeld = Path(__file__).resolve().parents[2] / 'openpilot/selfdrive/modeld'
    n16 = json.loads((modeld / 'jetlink/host_release.json').read_bytes())
    spring = json.loads((modeld / 'model_catalog/springbock-release.json').read_bytes())
    self.assertEqual(n16['model']['sha256'], N16)
    self.assertEqual(n16['source_commit'], bootstrap.N16_HOSTS[0])
    self.assertEqual(spring['model']['sha256'], viewer.SPRINGBOK_SHA)
    self.assertEqual(spring['source_commit'], viewer.SPRINGBOK_HOST)
    self.assertEqual(spring['bundle']['size'], viewer.SPRINGBOK_BUNDLE_SIZE)

    parallax = json.loads((modeld / 'model_catalog/parallax-release.json').read_bytes())
    self.assertEqual(spring['model']['sha256'], wire.SPRINGBOCK)
    self.assertEqual(parallax['model']['sha256'], wire.PARALLAX)
    self.assertEqual(parallax['source_commit'], observe.PARALLAX_HOST)
    noo = json.loads((modeld / 'model_catalog/noo-release.json').read_bytes())
    self.assertEqual(noo['model']['sha256'], wire.PARALLAX)
    self.assertEqual(noo['source_commit'], observe.NOO_V8_HOST)
    self.assertNotEqual(observe.PARALLAX_HOST, observe.NOO_V8_HOST)
    study = json.loads((modeld / 'model_catalog/noo-study-release.json').read_bytes())
    self.assertEqual(study['model'], noo['model'])
    self.assertEqual(study['source_commit'], observe.NOO_V8_STUDY_HOST)
    lab = json.loads((modeld / 'model_catalog/noo-lab-release.json').read_bytes())
    self.assertEqual(lab['model'], noo['model'])
    self.assertEqual(lab['source_commit'], observe.NOO_V8_LAB_HOST)
    active = {observe.PARALLAX_HOST, observe.NOO_V8_HOST, observe.NOO_V8_STUDY_HOST, observe.NOO_V8_LAB_HOST}
    self.assertEqual(len(active), 4)
    self.assertFalse(set(observe.PARALLAX_PREVIOUS_HOSTS) & active)
    for manifest in (parallax, noo, study, lab):
      self.assertIn(manifest['source_commit'], observe.HOSTS[wire.PARALLAX])
      self.assertNotIn(manifest['source_commit'], observe.HOSTS[wire.N16])
    self.assertIn(observe.PARALLAX_OPTIMIZED_HOST, observe.HOSTS[wire.PARALLAX])
    self.assertEqual(len(set(observe.PARALLAX_PREVIOUS_HOSTS)), 17)
    self.assertIn('32af7d9ef2c5c72ba8be66899c0980ef18c92c5f', observe.PARALLAX_PREVIOUS_HOSTS)
    self.assertIn('9eaffe2e8fe047cbedf8668b7ac9623109edcf5c', observe.PARALLAX_PREVIOUS_HOSTS)
    self.assertIn('cebfcc53bf73b3288e691549167d05c3b499fe89', observe.PARALLAX_PREVIOUS_HOSTS)
    self.assertIn('8214bed1ef9c159cf1bddee8de7bfef6444390d8', observe.PARALLAX_PREVIOUS_HOSTS)
    self.assertIn('8b9029c9e5afc45975b0340d5e7971c9dc63eb45', observe.PARALLAX_PREVIOUS_HOSTS)
    self.assertFalse(set(observe.PARALLAX_PREVIOUS_HOSTS) & {observe.PARALLAX_HOST, observe.NOO_V8_HOST})
    for previous in observe.PARALLAX_PREVIOUS_HOSTS:
      self.assertIn(previous, observe.HOSTS[wire.PARALLAX])
      self.assertNotIn(previous, observe.HOSTS[wire.N16])
    self.assertTrue(set(observe.PARALLAX_412_HOSTS) <= set(observe.HOSTS[wire.PARALLAX]))
    self.assertFalse(set(observe.PARALLAX_412_HOSTS) & {observe.PARALLAX_HOST, observe.NOO_V8_HOST})
    self.assertNotIn(observe.PARALLAX_OPTIMIZED_HOST, observe.PARALLAX_410_HOSTS)
    self.assertIn('daf7a4b2923159752460642ae5e5684546e6995c', observe.PARALLAX_410_HOSTS)
    self.assertTrue(set(observe.PARALLAX_410_HOSTS) <= set(observe.HOSTS[wire.PARALLAX]))
    self.assertFalse(set(observe.PARALLAX_410_HOSTS) & {observe.PARALLAX_HOST, observe.NOO_V8_HOST})
    self.assertTrue(set(observe.PARALLAX_404_HOSTS) <= set(observe.HOSTS[wire.PARALLAX]))

  def test_observer_host_matches_actual_model_boot_and_thermal_limits(self):
    from . import observe, wire
    with tempfile.TemporaryDirectory() as t:
      root = Path(t)
      (root / 'cache').mkdir()
      (root / 'current').mkdir()
      (root / 'boot-update-required').touch()
      ready, health = root / 'ready.json', root / 'health.json'
      with patch.object(observe, 'JETLINK', root), patch.object(observe, 'BOOT_READY', ready), patch.object(observe, 'HEALTH', health):
        for sha, commit in ((key, rev) for key in wire.MODEL_NAMES for rev in observe.HOSTS[wire.host_model(key)]):
          host = wire.host_model(sha)
          state = dict(updated=time.monotonic(), severity='ok', thermal_severity='ok', temp_c=54.)
          (root / 'cache/last-loaded.json').write_bytes(dumps(dict(sha256=host)))
          (root / 'current/SOURCE_COMMIT').write_text(commit)
          health.write_bytes(dumps(state))
          ready.write_bytes(dumps(dict(boot_id='old', source_commit=commit)))
          with self.assertRaisesRegex(observe.Hold, 'waiting_for_boot_model'):
            observe.resources(sha)
          ready.write_bytes(dumps(dict(boot_id=update.boot_id(), source_commit=commit)))
          self.assertEqual(observe.resources(sha), host)
          observe.RecoveryPacer(None).slot()
          with self.assertRaisesRegex(observe.Hold, 'wrong_model'):
            observe.resources(wire.SPRINGBOCK if host == N16 else N16)
          health.write_bytes(dumps(dict(state, temp_c=78.)))
          with self.assertRaisesRegex(observe.Hold, 'host_health'):
            observe.resources(sha)
          if host == wire.PARALLAX:
            for retired in ('e50801a2cbdbbc7b297ae927f7f3338ef23fbe8f', 'f93960d3a07f432606952f0b2d4c3498d07edbf5'):
              (root / 'current/SOURCE_COMMIT').write_text(retired)
              ready.write_bytes(dumps(dict(boot_id=update.boot_id(), source_commit=retired)))
              health.write_bytes(dumps(state))
              with self.assertRaisesRegex(observe.Hold, 'wrong_model'):
                observe.resources(sha)
          (root / 'current/SOURCE_COMMIT').write_text('a'*40)
          with self.assertRaisesRegex(observe.Hold, 'wrong_model'):
            observe.resources(sha)

  def test_noo_status_requires_current_boot_exact_graph_and_fresh_private_reply(self):
    from . import observe, viewer, wire
    with tempfile.TemporaryDirectory() as folder:
      root = Path(folder)
      ready = root / 'ready.json'
      (root / 'current').mkdir()
      (root / 'cache').mkdir()
      source = root / 'current/SOURCE_COMMIT'
      model = root / 'cache/last-loaded.json'
      source.write_text(observe.NOO_V8_HOST)
      model.write_bytes(dumps({'sha256': wire.PARALLAX}))
      gate = dict(boot_id=update.boot_id(), source_commit=observe.NOO_V8_HOST)
      ready.write_bytes(dumps(gate))
      key = viewer.NOO_V8
      link = dict(state='ready', active=False, fresh=True, severity='ok')
      value = dict(protocol='sidevision-driving-model-v1', ok=True, mode='jetson-driving-v1', effective=key, selected=key,
                   effective_noo=True, sha256=wire.PARALLAX, local_running=False, read_only=True, reboot_required=False,
                   reboot_requested=False, jetlink=link, boot_id='private', reboot_ticket='private')
      with patch.object(observe, 'JETLINK', root), patch.object(observe, 'BOOT_READY', ready):
        self.assertTrue(viewer.noo_ready(value))
        with patch.dict(link, active=True), patch.dict(value, selected='n16', reboot_required=True):
          self.assertTrue(viewer.noo_ready(value))
        self.assertEqual(observe.NOO_V8_PREVIOUS_HOSTS, ('cc2894a857bb91195caf42b95b82f3bb1fa466e9',
                                                         '3662d56dcfc3fb98909fa145ef1c7a37fb60c86b',
                                                         '729a89f5f415aa5153c870f4915c5eff86d236fd',
                                                         '9adb91e82842196d8073c7a3d07991e66b511e3c',
                                                         'cc8d3154df5f2c1ca054f19f7924b15052e494a4',
                                                         '9fe970106cebc7c000443aaa7657aafe88c6759d',
                                                         '723ee648db66446adb5bb86dbd9378e3c53f6bb6',
                                                         '61263f3e465f4a6cf06065744364f1596f0309a6',
                                                         'f144298a2e8ad34f73c627ff20b58c1784e969d9',
                                                         '7163939a3178100ec4d1f4a42a3c2ac70e212124'))
        for previous in (observe.NOO_V8_STUDY_HOST, observe.NOO_V8_LAB_HOST, *observe.NOO_V8_PREVIOUS_HOSTS):
          with self.subTest(previous=previous):
            self.assertIn(previous, observe.HOSTS[wire.PARALLAX])
            source.write_text(previous)
            self.assertFalse(viewer.noo_ready(value))
            ready.write_bytes(dumps(dict(gate, source_commit=previous)))
            self.assertTrue(viewer.noo_ready(value))
            with patch.dict(link, fresh=False):
              self.assertFalse(viewer.noo_ready(value))
        source.write_text(observe.NOO_V8_HOST)
        ready.write_bytes(dumps(gate))
        for name, bad in [('sha256', N16), ('effective_noo', False), ('jetlink', None)]:
          with self.subTest(field=name), patch.dict(value, {name: bad}):
            self.assertFalse(viewer.noo_ready(value))
        for field, bad in [('state', 'loading'), ('fresh', 1), ('severity', 'error'), ('active', None)]:
          with self.subTest(field=field), patch.dict(link, {field: bad}):
            self.assertFalse(viewer.noo_ready(value))
        ready.write_bytes(dumps(dict(gate, boot_id='old')))
        self.assertFalse(viewer.noo_ready(value))
        for other in (observe.PARALLAX_HOST, '8b9029c9e5afc45975b0340d5e7971c9dc63eb45',
                      'd5ab51ed56c23fd32110091f1d5f816c29a6f1c4',
                      '723d12a1cb66a0b30d7a9b4e2e349b67799ec967', 'f' * 40):
          source.write_text(other)
          ready.write_bytes(dumps(dict(gate, source_commit=other)))
          self.assertFalse(viewer.noo_ready(value))
        source.write_text(observe.NOO_V8_HOST)
        ready.write_bytes(dumps(gate))
        for bad_model in (dumps({'sha256': N16}), b'{}', b'[]', b'bad'):
          model.write_bytes(bad_model)
          self.assertFalse(viewer.noo_ready(value))

  @unittest.skipUnless(os.environ.get('N16_PRESERVED_SOURCE'), 'archived Jetson viewer required')
  def test_model_picker_uses_frozen_boot_and_carrot_library(self):
    import tools
    from openpilot.common import big_model_catalog as catalog, sidevision_split as split
    from openpilot.selfdrive.modeld import model_library
    from . import viewer
    tools.__path__.append(str(Path(os.environ['N16_PRESERVED_SOURCE']) / 'tools'))
    from tools.sidevision import model_switch as bridge, model_ui  # noqa: TID251  Real installed viewer.

    writes, nonces = [], set()
    state = dict(eligible=True, vehicle_mode='stationary_disengaged', reboot_requested=False)
    invalid = set()

    def exchange(url, data=None):
      if url.startswith(bridge.URL + '?nonce='):
        nonce = url.split('=')[1]
        self.assertNotIn(nonce, nonces)
        nonces.add(nonce)
        return {**split.library(), 'ok': True, 'protocol': bridge.PROTOCOL, 'nonce': nonce, 'boot_id': catalog.boot_id(),
                'reboot_protocol': bridge.REBOOT_PROTOCOL, 'reboot_ticket': 'private', **state}
      if data is not None:
        self.assertEqual(url, bridge.LIBRARY + '/library')
        change = json.loads(data)
        self.assertEqual(change['action'], 'select')
        writes.append(change['model'])
        split.select(change['model'])
      else:
        self.assertEqual(url, bridge.LIBRARY)
      library = model_library.status()
      for row in library['models']:
        if row['id'] in invalid:
          row.update(noo=False, sha256='wrong', jetson_sha256='wrong')
      return dict(ok=True, library=library)

    def read():
      result = viewer.adapt_selection(model_ui.selection(bridge.request()))
      self.assertFalse({'nonce', 'reboot_ticket', 'boot_id', 'jetlink', '_cutin_models'} & result.keys())
      return result

    with (tempfile.TemporaryDirectory() as root, patch.dict(os.environ, CARROT_BIG_MODEL_DIR=root),
          patch.dict(vars(bridge)), patch.dict(bridge.MODELS), patch.object(bridge, '_exchange', exchange),
          patch.object(viewer, 'noo_ready', return_value=True) as ready, patch.object(viewer, 'springbok_prepared', return_value=True)):
      viewer.configure_models(bridge)
      viewer.configure_models(bridge)
      key = viewer.NOO_V8
      catalog.select(key)
      self.assertEqual(catalog.freeze_boot(), key)
      current = read()
      self.assertFalse(current['read_only'])
      self.assertEqual({row['id'] for row in current['models']}, {row['id'] for row in model_library.status()['models']})
      self.assertEqual(current['effective_name'], 'Springbock NOO v8')
      rev = current['selection_revision']
      self.assertEqual(len(rev), 64)
      for other in ('n16', 'springbock', 'scarab', viewer.INTERNAL, 'light-speed-2', 'flip-flop', 'light-speed'):
        with self.subTest(other=other):
          bridge.save(other, rev)
          after = read()
          self.assertEqual((after['effective'], after['selected']), (key, other))
          self.assertTrue(after['reboot_required'])
          self.assertFalse(after['reboot_supported'])
          self.assertEqual(catalog.freeze_boot(), key)
          with self.assertRaises(ValueError):
            bridge.save(key, rev)
          bridge.save(key, after['selection_revision'])
          self.assertFalse(read()['reboot_required'])
      self.assertEqual(len(writes), 14)
      for changes in (dict(eligible=False), dict(reboot_requested=True), dict(vehicle_mode='driving'),
                      dict(boot_id=''), dict(jetlink=None, eligible=False)):
        with patch.dict(state, changes):
          self.assertTrue(read()['read_only'])
          with self.assertRaises(ValueError):
            bridge.save('n16', rev)
      for changes in (dict(nonce='wrong'), dict(protocol='old'), dict(read_only=False), dict(local_running=0),
                      dict(mode='local'), dict(sha256=N16), dict(selected='unknown'), dict(reboot_required=True)):
        with patch.dict(state, changes), self.assertRaises(ValueError):
          bridge.request()
      with patch.object(bridge, '_exchange', side_effect=ValueError('USB')), self.assertRaises(ValueError):
        bridge.request()
      ready.return_value = False
      with self.assertRaises(ValueError):
        bridge.save('n16', rev)
      ready.return_value = True
      invalid.update(('n16', viewer.INTERNAL))
      for other in invalid:
        self.assertNotIn(other, {row['id'] for row in read()['models']})
        with self.assertRaises(ValueError):
          bridge.save(other, rev)
      invalid.add(key)
      self.assertTrue(read()['read_only'])
      invalid.clear()
      self.assertEqual(len(writes), 14)
      # An intervening edit from Carrot Web invalidates the previous form.
      catalog.select('n16')
      with self.assertRaises(ValueError):
        bridge.save('scarab', rev)
      self.assertEqual(catalog.preferences()['selected'], 'n16')
      with patch.object(catalog, 'boot_id', return_value='second'):
        self.assertEqual(catalog.freeze_boot(), 'n16')
        ready.return_value = False  # A queued NOO model is not the running host.
        rev = read()['selection_revision']
        bridge.save(key, rev)
        after = read()
        self.assertEqual((after['effective'], after['selected']), ('n16', key))
        self.assertFalse(after['reboot_supported'])
        self.assertFalse(after['read_only'])
        bridge.save('n16', after['selection_revision'])
        self.assertFalse(read()['reboot_required'])

  def test_springbok_uses_catalog_identity_and_never_legacy_install(self):
    from . import viewer
    bridge = NS(MODELS={}, CHOICES=('n16', 'cd210-research', 'springbok'), SPRINGBOK='springbok', request=None, _check_library=None)
    bridge.choices = lambda _: ('comma-internal', *bridge.CHOICES)
    viewer.configure_models(bridge)
    viewer.configure_models(bridge)
    self.assertEqual(bridge.CHOICES, ('n16', 'springbock', viewer.NOO_V8))
    self.assertEqual(bridge.MODELS['springbock'][1:], (viewer.SPRINGBOK_SHA, viewer.SPRINGBOK_HOST))
    n16 = {'effective': 'n16', 'selected': 'n16', 'models': [{'id': key} for key in bridge.CHOICES], 'reboot_supported': True}
    with patch.object(viewer, 'springbok_prepared', return_value=False):
      self.assertEqual(viewer.adapt_selection(dict(n16))['models'], [{'id': 'n16'}, {'id': viewer.NOO_V8}])
      for key in ('effective', 'selected'):
        value = viewer.adapt_selection(dict(n16, **{key: 'springbock'}))
        self.assertFalse(value['reboot_supported'])
        self.assertEqual(len(value['models']), 3)
    with patch.object(viewer, 'springbok_prepared', return_value=True):
      self.assertEqual(viewer.adapt_selection(dict(n16)), n16)
    markup = viewer.model_markup('주행 모델 · YOLO 결합\nconst rule=installing?\nmodelApply.hidden=!pending||')
    self.assertIn('YOLO26s로 끼어들기를 감지합니다', markup)
    self.assertNotIn('YOLO 미사용', markup)
    self.assertNotIn('YOLO 미사용', Path(viewer.__file__).with_name('status.js').read_text())
    self.assertFalse(viewer.adapt_selection(dict(n16, selected='scarab'))['reboot_supported'])
    self.assertIn('!d.reboot_supported', markup)
    self.assertNotIn(viewer.INTERNAL, bridge.choices({}))
    current = dict(cd210_sha256=viewer.CD210, effective=viewer.INTERNAL)
    self.assertNotIn(viewer.INTERNAL, bridge.choices(dict(current, sha256='bad')))
    self.assertIn(viewer.INTERNAL, bridge.choices(dict(current, sha256=viewer.CD210)))
    result = viewer.adapt_selection(dict(current, selected=viewer.INTERNAL, models=[dict(id=viewer.INTERNAL)]))
    self.assertFalse(result['reboot_supported'])
    self.assertEqual(result['models'][0]['name'], viewer.CD210_NAME)
    self.assertEqual(result['selected_name'], result['effective_name'])
    self.assertIn(viewer.INTERNAL, markup)

  def test_yolop_header_uses_the_driving_model_without_a_yolo26s_suffix(self):
    from . import viewer
    for project, name in [('yolop', 'CD210 (콤마 내장)'), ('yolo26s', 'CD210 (콤마 내장) + Jetson YOLO26s')]:
      current = dict(effective=viewer.INTERNAL, selected=viewer.INTERNAL, models=[dict(id=viewer.INTERNAL)])
      result = viewer.adapt_selection(current, project=project)
      self.assertEqual(result['effective_name'], name)
      self.assertEqual(result['selected_name'], name)
      self.assertEqual(result['models'][0], dict(id=viewer.INTERNAL, name=name))
      self.assertEqual(result['effective'], viewer.INTERNAL)
      self.assertFalse(result['reboot_supported'])

  def test_springbok_defers_optional_gpu_until_current_boot_confirms_n16(self):
    from . import bootstrap, viewer
    with tempfile.TemporaryDirectory() as t:
      root = Path(t)
      for name in ('cache/engines', 'cache/models', 'current', 'updates'):
        (root / name).mkdir(parents=True)
      (root / 'boot-update-required').touch()
      ready = root / 'ready.json'
      self.assertTrue(bootstrap.prewarm_allowed(root, ready))
      base = root / 'cache/engines' / (viewer.SPRINGBOK_SHA[:16] + '.trt10.3.0.Orin-sm87')
      Path(str(base) + '.plan').write_bytes(b'engine')
      self.assertFalse(viewer.springbok_prepared(root))
      self.assertFalse(bootstrap.prewarm_allowed(root, ready))
      (root / 'cache/models' / (viewer.SPRINGBOK_SHA[:16] + '.onnx')).write_bytes(b'x')
      with (root / 'updates' / (viewer.SPRINGBOK_HOST + '.tar.gz')).open('wb') as f:
        f.truncate(viewer.SPRINGBOK_BUNDLE_SIZE)
      meta = {'spec': {'sha256': viewer.SPRINGBOK_SHA, 'nbytes': 1}, 'fp16': True, 'device': 'Orin-sm87', 'trt_version': '10.3.0'}
      Path(str(base) + '.json').write_bytes(dumps(meta))
      self.assertTrue(viewer.springbok_prepared(root))
      Path(str(base) + '.json').write_bytes(dumps(dict(meta, fp16=False)))
      self.assertFalse(viewer.springbok_prepared(root))
      for commit in (viewer.SPRINGBOK_HOST, 'a' * 40, *bootstrap.N16_HOSTS):
        (root / 'current/SOURCE_COMMIT').write_text(commit)
        ready.write_bytes(dumps({'source_commit': commit, 'boot_id': 'old'}))
        self.assertFalse(bootstrap.prewarm_allowed(root, ready))
        ready.write_bytes(dumps({'source_commit': commit, 'boot_id': update.boot_id()}))
        self.assertEqual(bootstrap.prewarm_allowed(root, ready), commit in bootstrap.N16_HOSTS)
      (root / 'current/SOURCE_COMMIT').write_text(bootstrap.N16_HOSTS[0])
      ready.write_bytes(dumps({'source_commit': bootstrap.N16_HOSTS[1], 'boot_id': update.boot_id()}))
      self.assertFalse(bootstrap.prewarm_allowed(root, ready))

  def test_springbok_idle_allowed_only_during_legacy_recovery(self):
    from . import viewer
    with tempfile.TemporaryDirectory() as t:
      host = Path(t)
      (host / 'cache').mkdir()
      (host / 'current').mkdir()
      (host / 'current/SOURCE_COMMIT').write_text(viewer.SPRINGBOK_HOST)
      for sha in (N16, viewer.SPRINGBOK_SHA):
        (host / 'cache/last-loaded.json').write_bytes(dumps({'sha256': sha}))
        self.assertEqual(viewer.springbok_loaded(host), sha == viewer.SPRINGBOK_SHA)
      (host / 'current/SOURCE_COMMIT').write_text('a' * 40)
      self.assertFalse(viewer.springbok_loaded(host))
    response = NS(read=lambda maximum: dumps({'state': 'wrong_model', 'engine_running': False}))
    with patch.object(update.subprocess, 'run'), patch.object(update, 'parking_state', return_value=True), patch.object(
      viewer, 'springbok_loaded', return_value=True
    ), patch.object(update, 'read', side_effect=lambda *_: {'state': 'wrong_model', 'updated': time.monotonic()}), patch.object(
      update.urllib.request, 'urlopen', return_value=response
    ):
      update.restart_release(Path('/verified-release'), recovering=True)
      with patch.object(update.time, 'monotonic', side_effect=[10., 10., 10.1, 23.]), patch.object(update.time, 'sleep'):
        with self.assertRaises(RuntimeError):
          update.restart_release(Path('/verified-release'))

  def test_restart_waits_for_a_new_receiver_connection_but_rejects_onroad(self):
    now = [10.0]

    def sleep(seconds):
      now[0] += seconds

    response = NS(read=lambda maximum: b'{"engine_running":true}')
    with patch.object(update.subprocess, 'run'), patch.object(update.time, 'monotonic', side_effect=lambda: now[0]), patch.object(
      update.time, 'sleep', side_effect=sleep
    ), patch.object(update, 'parking_state', side_effect=[None, True]), patch.object(
      update, 'read', return_value={'engine_ready': True, 'updated': 10.1}
    ), patch.object(update.urllib.request, 'urlopen', return_value=response):
      update.restart_release(Path('/verified-release'))
      self.assertGreater(now[0], 10.0)
    with patch.object(update.subprocess, 'run'), patch.object(update, 'parking_state', return_value=False):
      with self.assertRaises(ValueError):
        update.restart_release(Path('/verified-release'))

  def test_in_image_braking_notice_requires_recent_negative_controller_output(self):
    link = {'updated': time.monotonic(), 'connected': True, 'control_enabled': True, 'session': 'a' * 32,
            'application': {'supported': True, 'applied': True, 'long_active': True, 'beforeAcceleration': .1,
                            'afterAcceleration': -.2, 'age_ms': 2., 'commanded_acceleration': .1, 'sourceTimestampNs': 10}}
    bridge = Bridge(NS(status=dict), lambda name: link, Path('.'))
    self.assertNotIn('notice', bridge.status()['application'])
    link['application']['commanded_acceleration'] = -.15
    self.assertEqual(bridge.status()['application']['notice']['label'], '끼어들기 감속')
    link['application']['applied'] = False
    self.assertNotIn('notice', bridge.status()['application'])
    link['application']['applied'] = True
    link['application']['age_ms'] = 201.
    self.assertNotIn('notice', bridge.status()['application'])
    link['application'].update(age_ms=2., long_active=False)
    self.assertNotIn('notice', bridge.status()['application'])

  def test_running_web_version_matches_the_component_and_update_result(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      (root / 'install.json').write_bytes(dumps({'source_commit': 'a' * 40, 'component_version': '2026.12.17.02'}))
      with patch.object(update, 'boot_id', return_value='test-boot'):
        update.job_state(root, 'complete', 'update')
        value = update.status(root)
        self.assertEqual(value['installed'], '2026.12.17.02')
        self.assertEqual(value['version'], value['installed'])
        self.assertEqual(value['last_result']['version'], value['installed'])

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

  def test_live_switch_and_buttons_require_fresh_confirmed_peer(self):
    now = time.monotonic()
    link = dict(updated=now, connected=True, parked=False, session='a'*32, live_settings=True, control_sample_ns=123, control_enabled=False)
    bridge = Bridge(NS(status=dict), lambda name: link, Path('.'))

    def save(request):
      self.assertEqual(request, dict(session=link['session'], expected=link['control_enabled'], sample_ns=123, enabled=not link['control_enabled']))
      link['control_enabled'] = request['enabled']
      return bridge.status()

    with patch.object(bridge, 'send_setting', side_effect=save) as send:
      self.assertTrue(bridge.status()['automatic']['editable'])
      self.assertTrue(asyncio.run(bridge.set_automatic(True))['armed'])
      self.assertFalse(asyncio.run(bridge.command('disarm'))['armed'])
      self.assertTrue(asyncio.run(bridge.command('arm'))['armed'])
      link['parked'] = True
      self.assertFalse(asyncio.run(bridge.set_automatic(False))['armed'])
      self.assertFalse(asyncio.run(bridge.set_automatic(False))['armed'])
      for invalid in (dict(connected=False), dict(updated=now-1), dict(live_settings=False), dict(control_sample_ns=None)):
        with patch.dict(link, invalid), self.assertRaises(ValueError):
          asyncio.run(bridge.command('arm'))
      with self.assertRaises(ValueError):
        asyncio.run(bridge.set_automatic(1))
      self.assertEqual(send.await_count, 4)
    for reply in (bridge.status(), dict(bridge.status(), armed=True, session_id='x'*32), dict(bridge.status(), armed=True, connected=False)):
      with patch.object(bridge, 'send_setting', return_value=reply), self.assertRaises(ValueError):
        asyncio.run(bridge.set_automatic(True))

  def test_original_strength_widget_binding_and_unsupported_edits(self):
    now = time.monotonic()
    link = {'updated': now, 'connected': True, 'parked': False, 'session': 'a' * 32, 'strength': 0, 'live_settings': True}
    bridge = Bridge(NS(status=dict), lambda name: link, Path('.'))
    value = bridge.status()['strength']
    self.assertTrue(value['editable'])
    self.assertEqual(value['saved'], value['levels'])
    self.assertEqual(value['session'], value['levels'])
    self.assertEqual(value['editable_axes'], ['cutin'])
    with patch.object(bridge, 'send_setting', new_callable=AsyncMock) as send:
      asyncio.run(bridge.set_strength(value['binding'], value['levels'], dict(value['levels'], cutin=1)))
      send.assert_awaited_once_with({'strength': 1, 'session': link['session'], 'expected': 0})
      with self.assertRaises(ValueError):
        asyncio.run(bridge.set_strength(value['binding'], value['levels'], dict(value['levels'], curve=1)))
      with self.assertRaises(ValueError):
        asyncio.run(bridge.set_strength('old-session', value['levels'], value['levels']))
    link['parked'] = True
    self.assertTrue(bridge.status()['strength']['editable'])
    for invalid in ({'connected': False}, {'updated': now-1}, {'live_settings': False}, {'strength': 1}):
      with patch.dict(link, invalid), self.assertRaises(ValueError):
        asyncio.run(bridge.set_strength(value['binding'], value['levels'], dict(value['levels'], cutin=-1)))

  @unittest.skipIf(os.name == 'nt', 'Deployment transaction uses Linux symlinks')
  def test_corrupted_download_keeps_old_release_and_cleans_owned_stage(self):
    self.transaction(corrupt=True)

  @unittest.skipIf(os.name == 'nt', 'Deployment transaction uses Linux symlinks')
  def test_restart_failure_restores_verified_previous_source(self):
    self.transaction(corrupt=False)

  @unittest.skipIf(os.name == 'nt', 'Deployment transaction uses Linux symlinks')
  def test_failed_rollback_restores_the_running_source(self):
    self.transaction(corrupt=False, rollback=True)

  @unittest.skipIf(os.name == 'nt', 'Deployment transaction uses Linux symlinks')
  def test_background_restart_failure_restores_previous_release(self):
    self.transaction(corrupt=False, background=True)

  def transaction(self, corrupt, rollback=False, background=False):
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
      new['version'] = '2026.12.17.02'
      if rollback:
        target = root / 'releases' / new['source_commit'][:12]
        for name, data in new_data.items():
          path = target / name
          path.parent.mkdir(parents=True, exist_ok=True)
          path.write_bytes(data)
        (target / 'manifest.json').write_bytes(dumps(dict(new, format=1, release=target.name, component_version=new['version'])))
        (root / 'update-history.json').write_bytes(dumps({'previous': new['source_commit'], 'current': old['source_commit']}))

      def download(url, maximum):
        if url == update.CHANNEL:
          return dumps(new)
        return b'corrupt' if corrupt else new_data[url.split(new['source_commit'] + '/', 1)[1]]

      with patch.object(update, 'ROOT', root), patch.object(update, 'stable_parked'), patch.object(update, 'parked'), \
        patch.object(update, 'stable_auto'), patch.object(update, 'recording_idle', return_value=True), \
        patch.object(update, 'auto_position', return_value=('park','usb')), patch.object(
        update, 'restart_release', side_effect=[RuntimeError('injected restart failure'), None]
      ), patch.object(update, 'request_reboot', side_effect=RuntimeError('injected reboot failure')):
        if background:
          update.prefetch(root, download)
        with self.assertRaises((ValueError, RuntimeError)):
          update.rollback(root) if rollback else update.apply(root, download, background=background)
      self.assertEqual((root / 'current').resolve(), old_dir)
      self.assertFalse(list((root / 'releases').glob('.download-*')))
      job = json.loads((root / 'update-job.json').read_bytes())
      self.assertEqual(job['state'], 'failed')
      if not corrupt:
        self.assertTrue(job['recovered'])
        self.assertFalse(update.automatic(root))


if __name__ == '__main__':
  unittest.main()
