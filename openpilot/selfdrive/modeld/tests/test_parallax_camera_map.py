"""QCOM location cache, native bounds and real-frame ownership without a device."""
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.selfdrive.modeld.jetlink.warp_cache import reference_pixels
from openpilot.selfdrive.modeld.parallax.vision import camera_map as cm
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info


@pytest.fixture(scope='module')
def native(tmp_path_factory):
  if not shutil.which('cc'):
    pytest.skip('native compiler unavailable')
  path = tmp_path_factory.mktemp('camera-map') / 'strips.so'
  subprocess.run(['cc', '-std=c11', '-O2', '-fPIC', '-shared', '-fno-fast-math', '-ffp-contract=off',
                  str(Path(cm.__file__).with_name('strips.c')), '-o', str(path)], check=True)
  fn = cm._load(path)
  assert fn is not None
  return fn


class Tensor:
  def __init__(self, size):
    self.data = np.empty(size, np.uint8)

  @staticmethod
  def empty(size, **kw):
    assert kw == {'device': 'QCOM', 'dtype': 'uint8'}
    return Tensor(size)

  def realize(self):
    return self

  def _buffer(self):
    return self

  def copyin(self, value):
    self.data[:] = np.frombuffer(value, np.uint8)


class Warp:
  """Independent NV12 oracle. A synthetic call has no access to camera buffers."""

  def __init__(self, width, height):
    self.layout = width, height, *get_nv12_info(width, height)
    self.size = self.layout[-1]
    self.transforms = {}
    self.inputs = {}
    self.real = self.probes = 0

  def project(self, main, wide):
    return np.stack([reference_pixels(data, self.transforms[key], self.layout)
                     for key, data in [('tfm', main), ('big_tfm', wide)]])

  def run_warp(self, frame, big_frame):
    self.probes += 1
    return self.project(frame.data, big_frame.data)

  @staticmethod
  def read_result(result, pixels):
    np.copyto(pixels, result)

  def __call__(self, bufs, transforms, *, prepare=None, output_buffer):
    self.real += 1
    self.transforms = {'tfm': transforms['img'].copy(), 'big_tfm': transforms['big_img'].copy()}
    if prepare is not None:
      prepare()
    output_buffer[:] = self.project(bufs['img'].data, bufs['big_img'].data)
    return output_buffer


@pytest.fixture
def replay(monkeypatch, native, request):
  monkeypatch.setattr(cm, '_gather', native)
  monkeypatch.setitem(sys.modules, 'tinygrad', NS(Tensor=Tensor))
  monkeypatch.setattr(cm, 'time', NS(monotonic=lambda: 1.))
  monkeypatch.setattr(cm, '_worker_init', lambda: None)
  width, height = getattr(request, 'param', (1344, 760))
  warp = Warp(width, height)
  key = cm.CameraMap()
  rng = np.random.default_rng(52)
  stride, y_height, _, size = get_nv12_info(width, height)
  bufs = {n: NS(data=rng.integers(256, size=size, dtype=np.uint8), width=width, height=height,
                stride=stride, uv_offset=y_height * stride) for n in cm.CAMERAS}
  transforms = {'img': np.array([[2., 0., -96.], [0., 2., 8.], [0., 0., 1.]], np.float32),
                'big_img': np.array([[2.3, .05, 41.], [-.1, 2.3, 221.], [.00002, -.0002, 1.]], np.float32)}
  slot = np.empty(cm.SHAPE, np.uint8)
  calls = []

  def run(next_poll=1.075):
    # A different, exact live image is required on each call, even after the
    # addresses have been reused. Do not let a probe overwrite the IPC slot.
    for i, buf in enumerate(bufs.values()):
      buf.data += 1 + i
    expected = np.stack([reference_pixels(bufs[n].data, transforms[n], warp.layout) for n in cm.CAMERAS])
    before = len(calls)
    image, callback = key.run(warp, bufs, transforms, lambda: calls.append(1), slot, lambda: next_poll)
    assert image is slot and len(calls) == before + 1
    for _ in range(2):
      assert callback() == next_poll
      np.testing.assert_array_equal(image, expected)

  state = NS(key=key, warp=warp, bufs=bufs, transforms=transforms, slot=slot, calls=calls, run=run)
  yield state
  key.close()


def prime(replay):
  for _ in range(10):
    replay.run()
  assert replay.key.verified and replay.warp.probes == 3 and replay.warp.real == 10


@pytest.mark.parametrize('replay', [(1344, 760), (1928, 1208)], indirect=True)
def test_every_pixel_follows_both_calibrations_and_current_frame(replay):
  prime(replay)
  for _ in range(4):
    replay.run()
  assert replay.warp.real == 10
  replay.transforms['big_img'][0, 2] += 41
  replay.run()
  assert not replay.key.verified and replay.warp.real == 11
  for _ in range(10):
    replay.run()
  assert replay.key.verified and replay.warp.real == 20
  replay.transforms['img'][1, 2] -= 17
  replay.run()
  assert not replay.key.verified and replay.warp.real == 21


def test_reserved_or_late_frames_never_spend_time_on_probes(replay):
  for deadline in (None, 1.04, 1.025, 1.) * 3:
    replay.run(deadline)
  assert replay.warp.probes == 0 and replay.key.table is None and replay.key.probes is None


@pytest.mark.parametrize('fault', ['pixel', 'bounds', 'upload', 'stride', 'offset', 'absent'])
def test_rejects_bad_table_or_input_and_uses_exact_gpu_frame_once(replay, monkeypatch, fault):
  k, w = replay.key, replay.warp
  if fault == 'absent':
    monkeypatch.setattr(cm, '_gather', None)
    k.__init__()
  elif fault == 'upload':
    monkeypatch.setattr(Tensor, 'copyin', lambda *a: (_ for _ in ()).throw(RuntimeError('copy failed')))
  elif fault in ('stride', 'offset'):
    prime(replay)
    if fault == 'stride':
      replay.bufs['img'].stride += 128
    else:
      replay.bufs['big_img'].uv_offset += 8
  else:
    for _ in range(9):
      replay.run()
    assert k.plane == 3 and not k.verified
    k.table = k.table.copy()
    k.table[1].fill(w.size if fault == 'bounds' else 0)
    k.table.flags.writeable = False
  before = w.real
  for _ in range(5):
    replay.run()
  assert k.disabled and not k.verified and w.real == before + 5


def test_context_failure_does_not_retry_or_return_an_image(replay):
  prime(replay)
  calls = []

  def fail():
    calls.append(1)
    raise RuntimeError('input error')
  with pytest.raises(RuntimeError, match='input error'):
    replay.key.run(replay.warp, replay.bufs, replay.transforms, fail, replay.slot, lambda: None)
  assert calls == [1]


@pytest.mark.parametrize('fault', ['submit', 'gather', 'interrupted_calibration'])
def test_resume_gpu_on_current_pair_without_replaying_sensors(replay, monkeypatch, fault):
  k = replay.key
  if fault == 'interrupted_calibration':
    for _ in range(6):
      replay.run()
    assert k.plane == 1 and k.uploaded
    replay.transforms['img'][0, 2] -= 23
    replay.run()
    assert k.plane == 0 and not k.uploaded and not k.verified
    for _ in range(9):
      replay.run()
    assert k.verified and not k.disabled
    return
  prime(replay)
  before = replay.warp.real
  if fault == 'submit':
    monkeypatch.setattr(k.pool, 'submit', lambda *a: (_ for _ in ()).throw(RuntimeError('pool unavailable')))
  else:
    monkeypatch.setattr(cm, '_gather', lambda *a: -1)
  replay.run()
  assert k.disabled and replay.warp.real == before + 1


def test_native_sampling_and_context_overlap_and_drain_on_error(replay, monkeypatch):
  from threading import Event
  prime(replay)
  entered, release, finished = Event(), Event(), Event()
  real = replay.key._gather_pair

  def gather(*args):
    entered.set()
    assert release.wait(2)
    result = real(*args)
    finished.set()
    return result

  def prepare():
    assert entered.wait(2)
    release.set()
    raise RuntimeError('bad context')

  monkeypatch.setattr(replay.key, '_gather_pair', gather)
  with pytest.raises(RuntimeError, match='bad context'):
    replay.key.run(replay.warp, replay.bufs, replay.transforms, prepare, replay.slot, lambda: None)
  assert finished.is_set()


def test_native_rejects_bad_sizes_and_end_of_map_before_read(native):
  count = 256
  data = np.arange(count, dtype=np.uint8)
  indices = np.arange(count, dtype=np.uint32)
  destination = np.full(count, 33, np.uint8)
  for size, n, last in [(0, count, 255), (count, count - 1, 254), (count, count, count), (count, count, 2**32 - 1)]:
    indices[-1] = last
    assert native(data.ctypes.data, size, indices.ctypes.data, destination.ctypes.data, n) == -1
    assert (destination == 33).all()
