"""Boot cache integrity, invalidation, GPU attestation and isolated retry checks."""
import hashlib
import json
import os
import struct
import sys
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.selfdrive.modeld.jetlink import prepare, warp_cache as cache

PROOF = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(27)]
IDENTITY = {'camera': [1344, 760], 'model': 'cd210', 'runtime': 'one'}


class Factory:
  def __init__(self):
    self.calls = []
    self.bad_restore = False

  def __call__(self, width, height, prepared=None):
    self.calls.append(prepared)
    if prepared is not None and self.bad_restore:
      raise ValueError('unpickle or GPU restoration failed')
    assert (width, height) == (1344, 760)
    def save(target, w, h):
      assert (w, h) == (width, height)
      target.write_bytes(b'validated-executable')
    return NS(save_prepared=save, proof=list(PROOF), restored=prepared is not None)


def build(tmp_path, factory, **kwargs):
  return cache.prepare_cached(1344, 760, tmp_path / 'result.pkl', cache=tmp_path / 'persistent',
                              identity=kwargs.pop('identity', IDENTITY), factory=factory,
                              validate=kwargs.pop('validate', lambda adapter: adapter.proof), **kwargs)


def test_cold_boot_then_new_process_reuses_verified_executable(tmp_path):
  first = Factory()
  assert build(tmp_path, first) == 'prepared'
  assert first.calls == [None, b'validated-executable']
  (tmp_path / 'result.pkl').unlink()
  second = Factory()
  assert build(tmp_path, second) == 'reused'
  assert second.calls == [b'validated-executable']  # No compiler construction.
  assert (tmp_path / 'result.pkl').read_bytes() == b'validated-executable'
  assert len(list((tmp_path / 'persistent').iterdir())) == 1


@pytest.mark.parametrize('changed', [{'camera': [1928, 1208]}, {'model': 'changed'}, {'runtime': 'two'}])
def test_changed_contract_recompiles_and_replaces_single_entry(tmp_path, changed):
  build(tmp_path, Factory())
  current = Factory()
  assert build(tmp_path, current, identity={**IDENTITY, **changed}) == 'prepared'
  assert current.calls[0] is None
  assert len(list((tmp_path / 'persistent').iterdir())) == 1


@pytest.mark.parametrize('damage', ['magic', 'truncated', 'length', 'json', 'payload', 'proof', 'identity'])
def test_corrupt_cache_is_rejected_before_deserialization(tmp_path, damage):
  path = tmp_path / 'entry'
  cache.write_entry(path, IDENTITY, b'validated-executable', PROOF)
  data = bytearray(path.read_bytes())
  offset = len(cache.MAGIC)
  if damage == 'magic':
    data[0] ^= 1
  elif damage == 'truncated':
    del data[offset + 2:]
  elif damage == 'length':
    data[offset:offset + 4] = struct.pack('!I', cache.MAX_HEADER + 1)
  elif damage == 'json':
    data[offset + 4] = 0xff
  elif damage == 'payload':
    data[-1] ^= 1
  else:
    length, = struct.unpack('!I', data[offset:offset + 4])
    header = json.loads(data[offset + 4:offset + 4 + length])
    header[damage] = [] if damage == 'proof' else 'another-device'
    raw = json.dumps(header).encode()
    data = cache.MAGIC + struct.pack('!I', len(raw)) + raw + data[offset + 4 + length:]
  path.write_bytes(data)
  assert cache.read_entry(path, IDENTITY) is None


def test_output_mismatch_requires_fresh_process_not_same_gpu_context(tmp_path):
  build(tmp_path, Factory())
  changed = Factory()
  with pytest.raises(cache.CachedWarpRejected):
    build(tmp_path, changed, validate=lambda _: ['0' * 64] * 27)
  assert changed.calls == [b'validated-executable']
  fresh = Factory()
  assert build(tmp_path, fresh, rebuild=True) == 'prepared'
  assert fresh.calls[0] is None


def test_bad_pickle_or_gpu_restoration_uses_same_isolated_retry(tmp_path):
  build(tmp_path, Factory())
  bad = Factory()
  bad.bad_restore = True
  with pytest.raises(cache.CachedWarpRejected):
    build(tmp_path, bad)
  assert bad.calls == [b'validated-executable']


def test_cold_serialization_mismatch_is_never_cached_or_delivered_as_success(tmp_path):
  with pytest.raises(ValueError, match='serialization changed pixels'):
    build(tmp_path, Factory(), validate=lambda a: ['0' * 64] * 27 if a.restored else PROOF)
  assert not (tmp_path / 'persistent').exists()


def test_unwritable_storage_keeps_prepared_output(tmp_path, monkeypatch):
  def full(*_):
    raise OSError('No space left')
  monkeypatch.setattr(cache, 'write_entry', full)
  assert build(tmp_path, Factory()) == 'prepared-without-cache'
  assert (tmp_path / 'result.pkl').read_bytes() == b'validated-executable'


def test_failed_atomic_replacement_preserves_previous_cache_and_removes_temp(tmp_path, monkeypatch):
  path = tmp_path / 'entry'
  cache.write_entry(path, IDENTITY, b'old', PROOF)
  def fail(*_):
    raise OSError('interrupted replacement')
  monkeypatch.setattr(cache.os, 'replace', fail)
  with pytest.raises(OSError):
    cache.write_entry(path, IDENTITY, b'new', PROOF)
  assert cache.read_entry(path, IDENTITY) == (b'old', PROOF)
  assert sorted(p.name for p in tmp_path.iterdir()) == ['entry']


def test_large_entry_and_shared_writable_file_are_not_used(tmp_path, monkeypatch):
  path = tmp_path / 'entry'
  cache.write_entry(path, IDENTITY, b'four', PROOF)
  monkeypatch.setattr(cache, 'MAX_PAYLOAD', 3)
  assert cache.read_entry(path, IDENTITY) is None
  monkeypatch.setattr(cache, 'MAX_PAYLOAD', 1024)
  if hasattr(os, 'getuid'):
    path.chmod(0o666)
    assert cache.read_entry(path, IDENTITY) is None


def test_source_fingerprint_covers_contents_added_files_and_names_not_timestamps(tmp_path):
  root = tmp_path / 'source'
  root.mkdir()
  a = root / 'warp.py'
  a.write_text('old')
  first = cache.source_digest([('runtime', root)])
  os.utime(a, (1, 1))
  assert cache.source_digest([('runtime', root)]) == first
  a.write_text('new')
  second = cache.source_digest([('runtime', root)])
  assert first != second
  b = root / 'backend.py'
  b.write_text('driver')
  third = cache.source_digest([('runtime', root)])
  assert third != second
  b.rename(root / 'device.py')
  assert cache.source_digest([('runtime', root)]) != third


def test_runtime_identity_covers_real_camera_layout_spec_device_and_backend(tmp_path, monkeypatch):
  root = tmp_path / 'backend'
  root.mkdir()
  module = root / '__init__.py'
  module.write_text('backend_version = 1')
  monkeypatch.setitem(sys.modules, 'tinygrad', NS(__file__=str(module)))
  spec = {'sha256': 'model-one', 'frame_skip': 4, 'warped_shape': [2, 6, 128, 256]}
  monkeypatch.setitem(sys.modules, 'openpilot.selfdrive.modeld.jetlink.link', NS(SPEC=NS(to_dict=lambda: spec.copy())))
  hardware = NS(get_device_type=lambda: 'mici')
  monkeypatch.setitem(sys.modules, 'openpilot.system.hardware', NS(HARDWARE=hardware))
  monkeypatch.setenv('DEV', 'QCOM')
  first = cache.runtime_identity(1344, 760)
  assert first['camera'][:2] == [1344, 760] and len(first['camera']) == 6
  assert first['spec'] == spec and first['device'] == 'mici'
  assert cache.identity_digest(cache.runtime_identity(1344, 760)) == cache.identity_digest(first)
  module.write_text('backend_version = 2')
  assert cache.runtime_identity(1344, 760)['sources'] != first['sources']
  hardware.get_device_type = lambda: 'tici'
  assert cache.runtime_identity(1344, 760)['device'] != first['device']
  spec['sha256'] = 'model-two'
  assert cache.runtime_identity(1344, 760)['spec'] != first['spec']


def test_missing_identity_sources_keeps_original_uncached_path(tmp_path, monkeypatch):
  def unavailable(*_):
    raise OSError('Source not readable')
  monkeypatch.setattr(cache, 'runtime_identity', unavailable)
  factory = Factory()
  assert build(tmp_path, factory, identity=None) == 'prepared-without-cache'
  assert factory.calls == [None]
  assert not (tmp_path / 'persistent').exists()


@pytest.mark.parametrize('failure', [None, 'shape', 'dtype', 'pixels'])
def test_gpu_proof_uses_all_geometry_probes_and_resets_transforms(monkeypatch, failure):
  from openpilot.selfdrive.modeld.jetlink.warp import validation_matrices
  shape = (2, 6, 2, 3)
  monkeypatch.setitem(sys.modules, 'openpilot.selfdrive.modeld.jetlink.link', NS(SPEC=NS(warped_shape=shape)))
  frames = []
  class Tensor:
    def __init__(self, value, device):
      assert device == 'QCOM'
      self.value = value
      frames.append(value.copy())
    def realize(self):
      return self
  monkeypatch.setitem(sys.modules, 'tinygrad', NS(Tensor=Tensor))
  transforms = {k: np.eye(3, dtype=np.float32) for k in ('tfm', 'big_tfm')}
  calls = []
  def run(**kwargs):
    calls.append(transforms['tfm'].copy())
    value = np.full(shape, int(kwargs['frame'].value[0]), np.uint8)
    if failure == 'shape':
      value = value.reshape(-1)
    if failure == 'dtype':
      value = value.astype(np.float32)
    if failure == 'pixels':
      value.flat[0] ^= 1
    return NS(numpy=lambda: value)
  adapter = NS(size=128, transforms=transforms, inputs={}, run_warp=run)
  if failure in ('shape', 'dtype'):
    with pytest.raises(ValueError):
      cache.validation_fingerprints(adapter)
  else:
    proof = cache.validation_fingerprints(adapter)
    assert len(proof) == len(calls) == 27
    assert all(np.array_equal(a, np.asarray(b, dtype=np.float32)) for a, b in zip(calls, validation_matrices(), strict=True))
    expected = np.full(shape, int(frames[0][0]), np.uint8)
    assert (proof[0] == hashlib.sha256(expected.tobytes()).hexdigest()) == (failure is None)
  assert len(frames) == 2 and not np.array_equal(*frames)
  assert all(np.array_equal(value, np.eye(3)) for value in transforms.values())


def test_rejected_cache_retries_once_in_new_real_process(tmp_path):
  script = tmp_path / 'worker.py'
  script.write_text('''import os, sys
from pathlib import Path
p = Path("pids")
with p.open("a") as f:
  f.write(str(os.getpid()) + "\\n")
raise SystemExit(0 if "--rebuild" in sys.argv else 75)
''')
  with (tmp_path / 'log').open('w+b') as output:
    prepare.run_preparation([sys.executable, str(script)], tmp_path, os.environ.copy(), output, threading.Event(), time.monotonic())
  pids = (tmp_path / 'pids').read_text().splitlines()
  assert len(pids) == len(set(pids)) == 2


@pytest.mark.parametrize('outcome', ['failure', 'cancel', 'timeout'])
def test_supervisor_failure_and_cancellation_do_not_launch_compiler_retry(tmp_path, monkeypatch, outcome):
  processes = []
  cancel = threading.Event()
  class Process:
    returncode = None
    def __init__(self, *args, **kwargs):
      self.killed = self.reaped = False
      processes.append(self)
      if outcome == 'failure':
        self.returncode = 1
      elif outcome == 'cancel':
        cancel.set()
    def poll(self):
      return self.returncode
    def kill(self):
      self.killed = True
      self.returncode = -9
    def wait(self):
      self.reaped = True
  monkeypatch.setattr(prepare.subprocess, 'Popen', Process)
  if outcome == 'timeout':
    ticks = iter((0., 61.))
    monkeypatch.setattr(prepare.time, 'monotonic', lambda: next(ticks))
  error = {'failure': RuntimeError, 'cancel': InterruptedError, 'timeout': TimeoutError}[outcome]
  started = 0. if outcome == 'timeout' else time.monotonic()
  with (tmp_path / 'log').open('w+b') as output, pytest.raises(error):
    prepare.run_preparation(['worker'], tmp_path, {}, output, cancel, started)
  assert len(processes) == 1
  if outcome != 'failure':
    assert processes[0].killed and processes[0].reaped


def test_retry_does_not_reset_original_startup_deadline(tmp_path, monkeypatch):
  processes = []
  class Process:
    returncode = cache.CACHE_REJECTED
    def __init__(self, *args, **kwargs):
      processes.append(self)
    def poll(self):
      return self.returncode
  ticks = iter((0., 61.))
  monkeypatch.setattr(prepare.time, 'monotonic', lambda: next(ticks))
  monkeypatch.setattr(prepare.subprocess, 'Popen', Process)
  with (tmp_path / 'log').open('w+b') as output, pytest.raises(TimeoutError):
    prepare.run_preparation(['worker'], tmp_path, {}, output, threading.Event(), 0.)
  assert len(processes) == 1
