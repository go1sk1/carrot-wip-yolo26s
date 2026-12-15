import hashlib
from types import SimpleNamespace

import pytest

from openpilot.common import big_model_catalog as catalog, sidevision_split as split
from openpilot.selfdrive.modeld import scarab
from openpilot.selfdrive.modeld.cheddar_runtime import CHECKPOINT, SCARAB_CHECKPOINT


@pytest.fixture
def boot(tmp_path, monkeypatch):
  monkeypatch.setenv('CARROT_BIG_MODEL_DIR', str(tmp_path))
  current = SimpleNamespace(id='one')
  monkeypatch.setattr(catalog, 'boot_id', lambda: current.id)
  return current


def test_bundled_model_and_separate_local_choice(boot):
  assert scarab.digest(scarab.MODEL) == split.SCARAB_SHA256
  assert SCARAB_CHECKPOINT != CHECKPOINT
  assert split.SCARAB not in catalog.available()
  assert split.freeze_boot() == split.LOCAL_ID
  split.select(split.SCARAB)
  assert split.freeze_boot() == split.LOCAL_ID
  assert split.library()['reboot_required']
  boot.id = 'two'
  assert split.freeze_boot() == split.SCARAB
  lib = split.library(editable=True)
  assert lib['mode'] == split.MODE and lib['effective'] == split.SCARAB
  assert not lib['effective_noo'] and not lib['reboot_required']
  assert lib['sha256'] == lib['scarab_sha256'] == split.SCARAB_SHA256
  entry, = [m for m in lib['models'] if m['id'] == split.SCARAB]
  assert entry['internal'] and entry['sha256'] == lib['sha256'] and 'jetson_only' not in entry
  assert catalog.hybrid_external() is None
  split.select('n16')
  assert split.freeze_boot() == split.SCARAB
  boot.id = 'three'
  assert split.freeze_boot() == 'n16'
  assert split.local_id() == split.LOCAL_ID
  assert catalog.hybrid_external() == 'n16'
  assert split.library()['effective_noo']


def test_optional_build_failure_preserves_preference_and_cannot_override_jetson(boot, monkeypatch):
  attempts = []

  def build():
    attempts.append(1)
    raise OSError('test failure')

  monkeypatch.setattr(scarab, 'prepare', build)
  split.select(split.SCARAB)
  split.freeze_boot()
  scarab.prepare_selected()
  assert split.freeze_boot() == split.LOCAL_ID
  current = split.library()
  assert current['scarab_error'] == 'build'
  assert current['selected'] == split.SCARAB and current['sha256'] == split.MODEL_SHA256
  assert current['reboot_required']
  scarab.prepare_selected()
  split.select('n16')
  boot.id = 'two'
  assert split.freeze_boot() == 'n16'
  split.reject_scarab('load')
  scarab.prepare_selected()
  assert split.library()['scarab_error'] is None and catalog.hybrid_external() == 'n16'
  assert len(attempts) == 1


def test_changed_onnx_or_abi_never_loads_cached_policy(tmp_path, monkeypatch):
  path = tmp_path / 'scarab.pkl'
  path.write_bytes(b'not a JIT')
  monkeypatch.setattr(scarab, 'ARTIFACT', path)
  monkeypatch.setattr(scarab, 'MODEL', path)
  digest = hashlib.sha256(path.read_bytes()).hexdigest()
  path.with_suffix('.sha256').write_text(f'{scarab.fingerprint()} {digest}')
  with pytest.raises(ValueError, match='ONNX checksum'):
    scarab.prepare()
  assert scarab.verified()
  monkeypatch.setattr(scarab, 'device', lambda: 'changed')
  assert not scarab.verified()
  path.with_suffix('.sha256').write_text(f'{scarab.fingerprint()} {digest}')
  path.write_bytes(b'bad')
  with pytest.raises(ValueError, match='Scarab build'):
    scarab.load(1344, 760)


def test_rejected_frame_is_not_published_or_retried_on_this_boot(boot, monkeypatch):
  split.select(split.SCARAB)
  split.freeze_boot()
  worker = object.__new__(scarab.ScarabModelState)
  closed = []
  worker.close = lambda: closed.append(True)

  def reject(*args):
    raise ValueError('invalid output')

  monkeypatch.setattr(scarab.CheddarModelState, 'run', reject)
  with pytest.raises(ValueError, match='invalid output'):
    worker.run({}, {}, {}, False)
  assert closed == [True]
  assert split.local_id() == split.LOCAL_ID
  assert split.library()['scarab_error'] == 'inference'
  assert split.selected() == split.SCARAB
