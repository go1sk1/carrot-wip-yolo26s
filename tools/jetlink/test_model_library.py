import json
import sys
from types import SimpleNamespace
import threading

import pytest

from openpilot.common import big_model_catalog as C
from openpilot.selfdrive.modeld import model_library as library
from tools.jetlink import model_library as wire  # noqa: TID251 -- standalone host protocol


@pytest.fixture
def store(monkeypatch, tmp_path):
  monkeypatch.setenv('CARROT_BIG_MODEL_DIR', str(tmp_path))
  monkeypatch.setattr(C, 'boot_id', lambda: 'boot-one')
  library._SIZES.clear()
  return tmp_path


def test_selection_waits_for_real_reboot_and_recovers_corrupt_settings(store, monkeypatch):
  assert C.freeze_boot() == 'n16'
  C.select('flip-flop')
  assert C.preferences()['selected'] == 'flip-flop'
  assert C.freeze_boot() == C.effective_id() == 'n16'
  monkeypatch.setattr(C, 'boot_id', lambda: 'boot-two')
  assert C.freeze_boot() == C.effective_id() == 'flip-flop'
  (store / 'selection.json').write_text('{invalid')
  assert C.preferences()['selected'] == 'n16'
  assert C.effective_id() == 'flip-flop'


def test_cd210_yolo_is_opt_in_and_preserves_fallback(store, monkeypatch):
  from openpilot.common import sidevision_split as split
  from openpilot.common.internal_identity import CD210
  import hashlib
  from pathlib import Path
  model = Path(library.__file__).parent / 'models/driving_supercombo.onnx'
  with model.open('rb') as stream:
    assert hashlib.file_digest(stream, 'sha256').hexdigest() == CD210
  C.select_internal('scarab')
  C.freeze_boot()
  assert C.local_yolo() is None
  split.select('comma-internal')
  assert C.local_yolo(pending=True) == 'cd210' and C.local_yolo() is None
  assert split.library()['reboot_required']
  monkeypatch.setattr(C, 'boot_id', lambda: 'boot-two')
  assert C.freeze_boot() == 'n16'
  result = library.status()
  assert result['selected'] == result['effective'] == 'comma-internal'
  assert result['cd210_sha256'] == result['sha256'] == CD210
  assert result['local_running'] and not result['effective_noo'] and not result['scarab_error']
  assert C.internal_id() == C.local_yolo() == 'cd210'
  assert C.internal_id(pending=True) == 'scarab'
  split.select('n16')
  assert C.local_yolo() == 'cd210' and C.local_yolo(pending=True) is None
  monkeypatch.setattr(C, 'boot_id', lambda: 'boot-three')
  assert C.freeze_boot() == 'n16' and C.local_yolo() is None and C.internal_id() == 'scarab'
  C.atomic_json(store / 'selection.json', {'selected': 'n16', 'scarab_yolo': True, 'cd210_yolo': True})
  assert C.local_yolo(pending=True) is None


def test_scarab_with_jetson_is_an_explicit_boot_choice_and_keeps_fallback_preference(store, monkeypatch):
  from openpilot.common import sidevision_split as split
  C.select_internal('cd210')
  assert C.freeze_boot() == 'n16'
  split.select('scarab')
  assert C.scarab_yolo(pending=True) and not C.scarab_yolo()
  assert library.status()['reboot_required']
  assert C.freeze_boot() == 'n16' and C.internal_id() == 'cd210'
  monkeypatch.setattr(C, 'boot_id', lambda: 'boot-two')
  assert C.freeze_boot() == 'n16'  # The idle USB host is still the signed N16 host.
  value = library.status()
  assert value['effective'] == value['selected'] == C.internal_id() == 'scarab'
  assert not value['reboot_required'] and not value['effective_noo']
  assert value['local_running'] and value['internal_selected'] == 'cd210'
  assert value['sha256'] == split.SCARAB_SHA256
  C.internal_failed()
  assert not library.status()['local_running'] and library.status()['scarab_error']
  assert C.internal_id() == 'cd210'
  split.select('springbock')
  assert C.scarab_yolo() and not C.scarab_yolo(pending=True)
  monkeypatch.setattr(C, 'boot_id', lambda: 'boot-three')
  assert C.freeze_boot() == 'springbock' and not C.scarab_yolo()
  assert C.internal_id() == 'cd210'
  assert library.status()['effective'] == 'springbock'


@pytest.mark.parametrize('key', ['../n16', '', 'unknown', 'https://example/model'])
def test_only_reviewed_models_selectable(store, key):
  with pytest.raises(ValueError):
    C.select(key)
  assert not (store / 'selection.json').exists()


def test_model_name_reuses_catalog_until_identity_changes(monkeypatch):
  monkeypatch.syspath_prepend(str(C.ROOT / 'third_party/jetlink'))
  from openpilot.selfdrive.modeld.jetlink.contracts import model_name, _catalog_model_name
  calls = []
  monkeypatch.setattr(C, 'available', lambda: {'model': {'name': 'Demo'}})
  monkeypatch.setattr(C, 'model_spec', lambda key: calls.append(key) or {'sha256': 'a' * 64})
  spec = SimpleNamespace(sha256='a' * 64, checkpoint='00112233-0000-0000-0000-000000000000')
  _catalog_model_name.cache_clear()
  try:
    for _ in range(10):
      assert model_name(SimpleNamespace(**vars(spec))) == 'Demo (00112233)'
    assert calls == ['model']
    spec.checkpoint = ''
    assert model_name(spec) == 'Demo'
    spec.sha256 = 'b' * 64
    assert model_name(spec) == 'App model bbbbbbbbbbbb'
    assert len(calls) == 3
  finally:
    _catalog_model_name.cache_clear()


def test_official_inputs_and_retired_legacy_alias():
  assert set(C.available()) == {'n16', 'flip-flop', 'light-speed', 'light-speed-2', 'springbock', 'springbock-noo-v8'}
  assert C.catalog()['md-v3']['retired']
  assert C.noo('n16')
  assert {key for key in C.catalog() if C.noo(key)} == {'n16', 'springbock-noo-v8'}
  assert C.model_spec('md-v3') == C.model_spec('flip-flop')
  assert C.catalog()['md-v3']['egpu']['sha256'] != C.catalog()['flip-flop']['egpu']['sha256']
  sys.path.insert(0, str(C.ROOT / 'third_party/jetlink'))
  from jetlink.spec import ModelSpec
  from openpilot.selfdrive.modeld.jetlink.contracts import validate_model_spec, model_name

  for key in C.catalog():
    spec = ModelSpec.from_dict(C.model_spec(key))
    assert validate_model_spec(spec) is spec
    names = {'springbock-noo-v8': 'Springbock + Parallax V4.4.8', 'n16': 'N16 Nav (96244b1f)', 'springbock': 'Springbock (96459b27)',
             'light-speed-2': 'Light speed 2 (ea2f516f)', 'light-speed': 'Light speed (f22b8b34)',
             'flip-flop': 'Flip Flop (1365126a)', 'md-v3': 'Flip Flop (1365126a)'}
    assert model_name(spec) == names[key]
  from openpilot.selfdrive.modeld.generic_model_runtime import model_metadata

  for key, fixture in [('md-v3', 'md_v3_metadata.json'), ('flip-flop', 'flip_flop_metadata.json'), ('light-speed', 'light_speed_metadata.json'), ('light-speed-2', 'light_speed_2_metadata.json'), ('springbock', 'springbock_metadata.json')]:
    raw = json.loads((C.ROOT / 'openpilot/selfdrive/modeld/tests/fixtures' / fixture).read_text())
    checkpoint, slices, states, count = model_metadata(raw)
    expected = C.model_spec(key)
    assert checkpoint == expected['checkpoint']
    assert {k: [v.start, v.stop] for k, v in slices.items()} == expected['output_slices']
    assert count == expected['output_shapes']['outputs'][1]
    assert 'nav_map' not in raw['input_specs']


def test_delete_protects_boot_pending_and_active_but_removes_unused(store):
  C.freeze_boot()
  C.select('flip-flop')
  for key in ('n16', 'flip-flop'):
    with pytest.raises(ValueError):
      library._remove_cache(key)
  files = library.paths('md-v3')
  for path in files[:2]:
    path.write_bytes(b'model')
  files[2].mkdir(parents=True)
  (files[2] / 'model.pkl').write_bytes(b'copy')
  other = store / 'keep'
  other.write_text('keep')
  library._remove_cache('md-v3')
  assert not any(path.exists() for path in files)
  assert other.read_text() == 'keep'
  assert 'hidden' not in C.preferences()
  assert C.read_json(store / 'jetson-delete.json')['models'] == ['md-v3']
  assert 'md-v3' not in C.available()
  C.atomic_json(store / 'state.json', {'active': C.catalog()['md-v3']['egpu']})
  with pytest.raises(ValueError):
    library._remove_cache('md-v3')


def test_cache_inventory_counts_hardlink_once(store):
  import os

  first = store / 'first'
  first.write_bytes(b'123456')
  try:
    os.link(first, store / 'second')
  except OSError:
    pytest.skip('hardlinks unsupported')
  assert library.unique_bytes([store]) == 6


def test_host_deletes_only_unused_identity_and_rejects_inflight(store):
  sys.path.insert(0, str(C.ROOT / 'third_party/jetlink'))
  from jetlink.server.cache import EngineCache

  cache = EngineCache(store, SimpleNamespace(tag=lambda: 'test', suffix='.plan'))
  n16, md = C.model_spec('n16')['sha256'], C.model_spec('md-v3')['sha256']
  for sha in (n16, md):
    for path in (cache.model_path(sha), cache.entry(sha).path, cache.entry(sha).meta_path):
      path.write_bytes(b'123')
  host = SimpleNamespace(lock=threading.Lock(), cache=cache, job=None, loaded=SimpleNamespace(sha256=n16))
  result = wire.host_request(host, {'delete': [n16, md]}, C.ROOT)
  assert result['deleted'] == [md] and result['models'][n16] == 9 and result['models'][md] == 0
  with pytest.raises(ValueError):
    wire.host_request(host, {'delete': ['../unknown']}, C.ROOT)
  host.job = SimpleNamespace(state='building')
  with pytest.raises(ValueError):
    wire.host_request(host, {'delete': []}, C.ROOT)
  host.job.state = 'ready'
  assert wire.host_request(host, {'delete': []}, C.ROOT)['models'][n16] == 9


def test_client_does_no_io_onroad_or_with_old_peer(store, monkeypatch):
  monkeypatch.setattr(wire.time, 'monotonic', lambda: 100)
  params = SimpleNamespace(get_bool=lambda key: key == 'IsOnroad')
  client = object()  # Any attempted I/O would fail.
  wire.Client({wire.CAPABILITY: True}).idle(client, params)
  wire.Client({}).idle(client, SimpleNamespace(get_bool=lambda key: key == 'IsOffroad'))
  assert not (store / 'jetson-library.json').exists()


def test_jetson_inventory_is_not_presented_as_live_after_reboot(store):
  C.atomic_json(store / 'jetson-library.json', {'boot': 'old', 'updated': 100, 'models': {}})
  result = library.status()
  assert not result['jetson_inventory_fresh']
  assert all(row['jetson_bytes'] is None for row in result['models'])


@pytest.mark.parametrize('value', [{'selected': [], 'hidden': [{}]}, {'selected': None}, {'selected': 'gone'}])
def test_bad_preferences_never_select_unreviewed_model(store, value):
  C.atomic_json(store / 'selection.json', value)
  C.atomic_json(store / 'boot-selection.json', dict(value, boot=C.boot_id()))
  assert C.preferences()['selected'] == 'n16'
  assert C.freeze_boot() == C.effective_id() == 'n16'


def test_alias_delete_keeps_shared_selected_jetson_model(store):
  C.freeze_boot()
  C.select('flip-flop')
  library._remove_cache('md-v3')
  sent = []
  client = SimpleNamespace(
    _next_seq=lambda: 1,
    t=SimpleNamespace(send_json=lambda *args: sent.append(args)),
    _expect=lambda *args: SimpleNamespace(payload=json.dumps({'models': {}, 'deleted': []}).encode()),
  )
  wire.Client({wire.CAPABILITY: True})._exchange(client)
  assert sent[0][2] == {'delete': []}
  assert C.read_json(store / 'jetson-delete.json')['models'] == []


def test_catalog_releases_are_signed_and_match_exact_onnx_contracts():
  from update_host import validate_manifest, verify_signature
  for key, entry in C.catalog().items():
    release = json.loads((C.DIRECTORY / entry['jetson_release']).read_text())
    validate_manifest(release)
    verify_signature(release)
    assert release['model']['sha256'] == C.model_spec(key)['sha256']
    assert release['model']['size'] == C.model_spec(key)['nbytes']


@pytest.mark.parametrize('model', ['flip-flop', 'light-speed', 'light-speed-2', 'springbock'])
def test_fresh_runtime_import_uses_same_model_for_both_backends(store, model):
  import os
  import subprocess
  code = '''
from pathlib import Path
from openpilot.common import big_model_catalog as C
C.select('flip-flop'); C.freeze_boot()
original = Path.is_file
Path.is_file = lambda path: path.as_posix() == '/TICI' or original(path)
from openpilot.common.jetson_model import read_spec, selected_release
from openpilot.selfdrive.modeld.big_model import DEFAULT_MANIFEST_URL, fetch_manifest
assert fetch_manifest(DEFAULT_MANIFEST_URL).sha256 == C.catalog()['flip-flop']['egpu']['sha256']
assert read_spec() == C.model_spec('flip-flop')
assert selected_release(C.DIRECTORY / '../jetlink/host_release.json', required=True)['model']['sha256'] == read_spec()['sha256']
C.select('n16')
assert read_spec() == C.model_spec('flip-flop')
assert C.effective_id() == 'flip-flop'
'''
  subprocess.run([sys.executable, '-P', '-c', code.replace('flip-flop', model)], env=dict(os.environ, PYTHONPATH=str(C.ROOT)), check=True)


def retire(monkeypatch, *keys):
  models = C.catalog()
  for key in keys:
    models[key]['retired'] = True
  monkeypatch.setattr(C, 'catalog', lambda: models)


def test_retirement_preserves_running_boot_and_falls_back_next_boot(store, monkeypatch):
  C.atomic_json(store / 'selection.json', {'selected': 'md-v3'})
  C.atomic_json(store / 'boot-selection.json', {'selected': 'md-v3', 'boot': C.boot_id()})
  retire(monkeypatch, 'md-v3')
  assert C.effective_id() == C.freeze_boot() == 'md-v3'
  assert C.preferences()['selected'] == 'n16'
  assert 'md-v3' not in C.available()
  with pytest.raises(ValueError):
    C.select('md-v3')
  offroad = SimpleNamespace(get_bool=lambda key: key == 'IsOffroad')
  assert library.reconcile_retired(offroad) == []
  monkeypatch.setattr(C, 'boot_id', lambda: 'next-boot')
  assert C.freeze_boot() == 'n16'
  assert library.reconcile_retired(offroad) == ['md-v3']


def test_curated_retirement_only_deletes_offroad_after_active_transition(store, monkeypatch):
  C.freeze_boot()
  retire(monkeypatch, 'md-v3')
  target = library.paths('md-v3')[0]
  target.write_bytes(b'old')
  keep = store / 'keep.txt'
  keep.write_text('keep')
  onroad = SimpleNamespace(get_bool=lambda key: key == 'IsOnroad')
  offroad = SimpleNamespace(get_bool=lambda key: key == 'IsOffroad')
  assert library.reconcile_retired(onroad) == [] and target.exists()
  C.atomic_json(store / 'state.json', {'active': C.catalog()['md-v3']['egpu']})
  assert library.reconcile_retired(offroad) == [] and target.exists()
  C.atomic_json(store / 'state.json', {'active': C.catalog()['n16']['egpu']})
  assert library.reconcile_retired(offroad) == ['md-v3']
  assert not target.exists() and keep.read_text() == 'keep'
  assert C.read_json(store / 'jetson-delete.json')['models'] == ['md-v3']
  assert 'md-v3' not in {m['id'] for m in library.status()['models']}


def test_hidden_preferences_migrate_to_full_curated_list(store):
  C.atomic_json(store / 'selection.json', {'selected': 'n16', 'hidden': ['md-v3', 'flip-flop']})
  choices = library.status()['models']
  assert {m['id'] for m in choices if m.get('jetson_only')} == set(C.available())
  assert [m['id'] for m in choices if m.get('internal')] == ['comma-internal', 'scarab']


def test_retired_alias_never_deletes_available_flip_onnx(store, monkeypatch):
  C.freeze_boot()
  C.select('flip-flop')
  retire(monkeypatch, 'md-v3')
  library._remove_cache('md-v3')
  sent = []
  reply = {'models': {}, 'deleted': []}
  client = SimpleNamespace(_next_seq=lambda: 1, t=SimpleNamespace(send_json=lambda *args: sent.append(args)),
                           _expect=lambda *args: SimpleNamespace(payload=json.dumps(reply).encode()))
  wire.Client({wire.CAPABILITY: True})._exchange(client)
  assert sent[-1][2] == {'delete': []}
  assert C.read_json(store / 'jetson-delete.json')['models'] == []
  C.select('n16')
  reply['deleted'] = []
  wire.Client({wire.CAPABILITY: True})._exchange(client)
  assert sent[-1][2] == {'delete': []}
  assert C.read_json(store / 'jetson-delete.json')['models'] == []


@pytest.mark.parametrize('mode', [0, 1, 2, 3, 4])
@pytest.mark.parametrize('legacy_v4', [0, 1])
def test_parallax_signed_boot_selection(store, monkeypatch, mode, legacy_v4):
  from openpilot.common import jetson_model as jet
  from update_host import validate_manifest, verify_signature
  from pathlib import Path
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda path: path.as_posix() == '/TICI' or original(path))
  setting = [mode, legacy_v4]
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', SimpleNamespace(
    Params=lambda: SimpleNamespace(get_int=lambda key: {'CarrotCruiseMode': setting[0], 'CarrotParallaxV4': setting[1]}.get(key, 0))))
  assert C.freeze_boot() == 'n16'
  assert C.parallax_profile() is None
  C.select('springbock')
  monkeypatch.setattr(C, 'boot_id', lambda: 'spring')
  C.freeze_boot()
  setting[0] = 0 if mode in (1, 2, 3) else 2
  setting[1] = 1 - legacy_v4
  C.freeze_boot()
  pin = jet.selected_release(store / 'host_release.json', required=True)
  validate_manifest(pin)
  verify_signature(pin)
  assert pin['model']['sha256'] == jet.read_spec()['sha256']
  assert pin['model']['size'] == jet.read_spec()['nbytes']
  assert (C.parallax_profile() is not None) == (mode in (1, 2, 3))
  expected = {1: 'parallax-release.json', 2: 'noo-release.json', 3: 'parallax-release.json'}.get(mode, 'springbock-release.json')
  assert C.effective_id() == 'springbock' and not C.noo(C.effective_id())
  assert pin == C.read_json(C.DIRECTORY / expected)
  if mode in (1, 2, 3):
    from openpilot.selfdrive.modeld.jetlink.contracts import model_name
    assert model_name(SimpleNamespace(sha256=pin['model']['sha256'])).endswith('V4.4.8')
  monkeypatch.setattr(C, 'boot_id', lambda: 'next')
  C.freeze_boot()
  assert C.parallax_profile() == (C.standard_overlap_release() if setting[0] == 2 else None)


@pytest.mark.parametrize('fault', ['model', 'sha', 'commit', 'unsigned', 'missing'])
def test_mode2_unreviewed_parallel_build_keeps_signed_standard(store, monkeypatch, fault):
  C.select('springbock')
  monkeypatch.setattr(C, 'parallax_mode', lambda: 2)
  candidate = C.signed_parallax(noo=True)
  if fault == 'model':
    candidate['model']['size'] += 1
  elif fault == 'sha':
    candidate['bundle']['sha256'] = '0' * 64
  elif fault == 'commit':
    candidate['source_commit'] = '0' * 40
  elif fault == 'unsigned':
    candidate.pop('signature')
  else:
    candidate = {}
  original = C.read_json
  monkeypatch.setattr(C, 'read_json', lambda path: candidate if path.name == 'noo-release.json' else original(path))
  assert C.freeze_boot() == 'springbock'
  assert C.standard_overlap_release() is None
  assert C.parallax_profile() == C.signed_parallax() is not None


def test_standard_overlap_is_a_frozen_host_choice_only(store, monkeypatch):
  from jetlink import parallax_wire as px
  from pathlib import Path
  original = Path.is_file
  monkeypatch.setattr(Path, 'is_file', lambda path: path.as_posix() == '/TICI' or original(path))
  C.select('springbock')
  calls = []
  monkeypatch.setattr(C, 'parallax_mode', lambda: calls.append(2) or 2)
  assert C.freeze_boot() == 'springbock'
  pin = C.standard_overlap_release()
  assert pin and pin['model'] == C.signed_parallax()['model']
  assert C.parallax_profile() == pin
  assert not px._v8_selected() and not C.noo(C.effective_id())
  C.select('springbock-noo-v8')
  assert C.freeze_boot() == 'springbock' and calls == [2]
  assert not px._v8_selected() and C.parallax_profile() == pin
  path = store / 'boot-selection.json'
  boot = C.read_json(path)
  assert boot.pop('parallax_overlap') is True
  C.atomic_json(path, boot)
  assert C.parallax_profile() is None
  monkeypatch.setattr(C, 'boot_id', lambda: 'explicit-v8')
  assert C.freeze_boot() == 'springbock-noo-v8'
  assert px._v8_selected() and C.noo(C.effective_id())
  assert 'parallax_overlap' not in C.read_json(path)


def test_old_parallax_pin_is_ignored_until_reboot(store, monkeypatch):
  C.select('springbock')
  monkeypatch.setattr(C, 'parallax_mode', lambda: 1)
  previous = dict(C.signed_parallax(), source_commit='5e07b2ef9b425cc998a0e767c5f6b3a29dc6a617')
  C.atomic_json(store / 'boot-selection.json', {
    'boot': C.boot_id(), 'selected': 'springbock', 'parallax': previous, 'parallax_v4': True,
  })
  C.freeze_boot()
  assert C.parallax_profile() is None
  monkeypatch.setattr(C, 'boot_id', lambda: 'next')
  C.freeze_boot()
  assert C.parallax_profile() == C.signed_parallax()
  assert 'parallax_v4' not in C.read_json(store / 'boot-selection.json')


@pytest.mark.parametrize('mode', [1, 2, 3])
def test_paired_optimization_preserves_normal_selection_and_signed_fallback(store, monkeypatch, mode):
  pin = C.read_json(C.DIRECTORY / 'parallax-optimized.json')
  assert pin['model'] == {k: C.signed_parallax()['model'][k] for k in ('sha256', 'size')}
  C.atomic_json(store / 'parallax-optimized.json', pin)
  monkeypatch.setattr(C, 'parallax_mode', lambda: mode)
  assert C.freeze_boot() == 'n16'
  assert C.parallax_profile() is None
  C.select('springbock')
  monkeypatch.setattr(C, 'boot_id', lambda: 'paired')
  C.freeze_boot()
  assert C.parallax_profile() == pin
  C.atomic_json(store / 'parallax-optimized.json', {**pin, 'profile': 'unknown'})
  assert C.parallax_profile() == pin
  monkeypatch.setattr(C, 'boot_id', lambda: 'unknown')
  C.freeze_boot()
  assert C.parallax_profile() == (C.standard_overlap_release() if mode == 2 else C.signed_parallax())
  C.atomic_json(store / 'parallax-optimized.json', pin)
  monkeypatch.setattr(C, 'parallax_mode', lambda: 0)
  monkeypatch.setattr(C, 'boot_id', lambda: 'disabled')
  C.freeze_boot()
  assert C.parallax_profile() is None


def test_v8_explicit_boot_and_rollback(store, monkeypatch):
  monkeypatch.setattr(C, 'parallax_mode', lambda: 1)
  C.select('springbock')
  C.freeze_boot()
  C.select('springbock-noo-v8')
  assert C.parallax_profile() == C.signed_parallax()
  monkeypatch.setattr(C, 'boot_id', lambda: 'second')
  assert C.freeze_boot() == 'springbock-noo-v8'
  assert C.parallax_profile() == C.signed_parallax(noo=True) != C.signed_parallax()
  assert C.noo(C.effective_id())
  C.select('springbock')
  assert C.freeze_boot() == 'springbock-noo-v8'
  monkeypatch.setattr(C, 'boot_id', lambda: 'third')
  assert C.freeze_boot() == 'springbock'
  assert C.parallax_profile() == C.signed_parallax()


def test_v8_wire_and_clear():
  import time
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.noo_v8 import Navigation, px
  nav = Navigation()
  wire = np.zeros(px.PIXELS.stop, np.float32)
  nav.views['nav_map'][:] = np.arange(256)
  nav.views['navigation'][10] = 1.
  nav.pack(wire, (77, 1, time.monotonic_ns() + 10**9), (1, 10**9, 5., .03))
  assert nav.route == (77, 10)
  assert np.array_equal(wire[px.PIXELS].astype('<u2').view(np.uint8).reshape(256, 256), nav.views['nav_map'])
  row = np.zeros(px.REPLY, np.float32)
  assert nav.predict(row)[0] is not None
  nav.pack(wire, None, None)
  assert not wire.any() and nav.route is None and nav.predict(row) is None


def test_v8_map_exact_usb_roundtrip():
  import numpy as np
  from openpilot.selfdrive.modeld.jetlink.noo_v8 import px
  from jetlink.spec import ModelSpec
  spec = ModelSpec.from_dict(C.model_spec('springbock-noo-v8'))
  buf = np.zeros(spec.packed_nelem + px.PIXELS.stop, np.float32)
  original = memoryview(buf).cast('B')
  empty = b''.join(px.compact_noo(original, spec))
  assert bytes(px.expand_noo(empty, spec)) == original
  buf[spec.packed_nelem + px.ROUTE.start] = 43.
  buf[-32768:] = np.arange(32768) * 2 + 1
  packed = b''.join(px.compact_noo(original, spec))
  assert len(packed) == len(empty) + 65536
  assert bytes(px.expand_noo(packed, spec)) == original
  for bad in (empty + b'x', packed[:-65536], packed[:-1], packed + b'0'):
    with pytest.raises(ValueError):
      px.expand_noo(bad, spec)


@pytest.mark.parametrize('old_profile', ['parallax-v404-parallel-fp16-01', 'parallax-v410-bsd-parallel-fp16-01',
                                         'parallax-v412-bsd-parallel-fp16-01', 'parallax-v413-horn-parallel-fp16-01',
                                         'parallax-v426-bsd-parallel-fp16-01', 'parallax-v4225-bsd-parallel-fp16-01',
                                         'parallax-v444-bsd-parallel-fp16-01',
                                         'parallax-v446-ready1-parallel-fp16-01'])
def test_previous_profile_cannot_shadow_new_signed_hosts(store, monkeypatch, old_profile):
  monkeypatch.setattr(C, 'parallax_mode', lambda: 1)
  pin = C.read_json(C.DIRECTORY / 'parallax-optimized.json')
  C.atomic_json(store / 'parallax-optimized.json', dict(pin, profile=old_profile))
  C.select('springbock')
  C.freeze_boot()
  assert C.parallax_profile() == C.signed_parallax()
  C.atomic_json(store / 'parallax-optimized.json', pin)
  C.select('springbock-noo-v8')
  monkeypatch.setattr(C, 'boot_id', lambda: 'next')
  C.freeze_boot()
  assert C.parallax_profile() == C.signed_parallax(noo=True)
  assert {'springbock', 'springbock-noo-v8'} <= library.protected_ids()


def test_k_navigation_cannot_impersonate_a_paired_observer(store):
  C.select_internal('k-model')
  with pytest.raises(ValueError):
    C.select_local_yolo('k-model')
  C.atomic_json(store / 'selection.json', {'selected': 'n16', 'k-model_yolo': True})
  C.freeze_boot()
  assert C.internal_id() == 'k-model'
  assert C.local_yolo() is None and C.local_yolo(pending=True) is None


def test_standard_overlap_ignores_retired_study_tokens(store, monkeypatch):
  monkeypatch.setattr(C, 'parallax_mode', lambda: 2)
  (store / 'shadow-lab-v1').write_bytes(b'windows+local-features-v1')
  C.select('springbock')
  assert C.freeze_boot() == 'springbock'
  assert C.parallax_profile() == C.signed_parallax(noo=True) == C.standard_overlap_release()
  assert not C.noo(C.effective_id())
  assert not (C.DIRECTORY / 'noo-study-release.json').exists()
  assert not (C.DIRECTORY / 'noo-lab-release.json').exists()


def test_signed_profiles_match_policy_and_cannot_exchange_roles(store):
  import hashlib
  from jetlink import parallax_wire
  from tools.n16_cutin import observe, wire

  weights = (C.DIRECTORY.parent / 'parallax/rev425/heads/parallax_v4.npz').read_bytes()
  wire.check_policy(parallax_wire, hashlib.sha256(weights).hexdigest())
  with pytest.raises(ValueError):
    wire.check_policy(parallax_wire, '0' * 64)
  for noo in (False, True):
    release = C.signed_parallax(noo=noo)
    observe.check_release(release, noo=noo)
    with pytest.raises(ValueError, match='Wrong signed Jetlink host'):
      observe.check_release(release, noo=not noo)
    with pytest.raises(ValueError):
      observe.check_release(dict(release, signature='AAAA'), noo=noo)


def test_offline_host_contracts_reject_swapped_and_unsigned_releases():
  from tools.n16_cutin import bootstrap, viewer

  n16 = C.read_json(C.DIRECTORY.parent / 'jetlink/host_release.json')
  springbok = C.read_json(C.DIRECTORY / 'springbock-release.json')
  for check, release, other in ((bootstrap.check_release, n16, springbok), (viewer.check_release, springbok, n16)):
    check(release)
    with pytest.raises(ValueError, match='Wrong signed'):
      check(other)
    with pytest.raises(ValueError):
      check(dict(release, signature='AAAA'))
