"""Reuse QCOM's exact nearest-neighbor sample locations for a fixed calibration."""
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import os
from pathlib import Path
import sys
import time

import numpy as np

from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

SHAPE = (2, 6, 128, 256)
CAMERAS = ('img', 'big_img')


def _load(path):
  try:
    fn = ct.CDLL(str(path)).gather_warp
  except (OSError, AttributeError):
    return None
  fn.argtypes = (ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_size_t)
  fn.restype = ct.c_int
  return fn


_gather = _load(Path(__file__).with_name('libstrips.so'))


def _marker(size, plane):
  # Byte k of each input address. All supported Venus layouts fit in 24 bits.
  data = np.empty(size, np.uint8)
  if plane == 0:
    data.reshape(-1, 256)[:] = np.arange(256, dtype=np.uint8)
  else:
    width = 1 << (8 * plane)
    rows = size // width
    data[:rows * width].reshape(rows, width)[:] = np.arange(rows, dtype=np.uint8)[:, None]
    data[rows * width:] = rows % 256
  return data


def _worker_init():
  if hasattr(os, 'sched_setscheduler'):
    os.sched_setscheduler(0, os.SCHED_OTHER, os.sched_param(0))
    os.sched_setaffinity(0, {0, 1, 2})


class CameraMap:
  """Owned by one Jetlink connection. Never retain or enqueue a camera frame."""

  def __init__(self):
    self.pool = None
    self.disabled = _gather is None or sys.byteorder != 'little'
    self.key = None
    self.probes = self.table = None
    self.verified = False

  def _observe(self, warp, bufs, transforms, output):
    if (output.shape != SHAPE or output.dtype != np.uint8 or not output.flags.c_contiguous
        or not output.flags.writeable or not 0 < warp.size <= 1 << 24 or warp.size % 256):
      return False
    first = bufs['img']
    layout = first.width, first.height
    if layout not in ((1928, 1208), (1344, 760)):
      return False
    stride, y_height, _, size = get_nv12_info(*layout)
    if size != warp.size:
      return False
    for name in CAMERAS:
      buf, mat = bufs[name], transforms[name]
      if ((buf.width, buf.height) != layout or buf.stride != stride or buf.uv_offset != stride * y_height
          or mat.shape != (3, 3) or mat.dtype != np.float32 or not np.isfinite(mat).all()):
        return False
    key = (layout, transforms['img'].tobytes(), transforms['big_img'].tobytes())
    if self.key != key:
      self.key = key
      self.stable = self.plane = 0
      self.table = None
      self.uploaded = self.verified = False
    self.stable = min(4, self.stable + 1)
    return True

  def _step(self, warp):
    # The live image has already been copied into its own IPC slot. Use two
    # private tensors and a separate destination. No probe goes on the wire.
    if self.key[1:] != (warp.transforms['tfm'].tobytes(), warp.transforms['big_tfm'].tobytes()):
      raise ValueError('camera transforms changed before map measurement')
    if self.probes is None:
      from tinygrad import Tensor
      self.probes = {k: Tensor.empty(warp.size, dtype='uint8', device='QCOM').realize() for k in ('frame', 'big_frame')}
    if not self.uploaded:
      pattern = _marker(warp.size, self.plane)
      for tensor in self.probes.values():
        tensor._buffer().copyin(memoryview(pattern))
      self.uploaded = True
      return
    if self.table is None:
      self.table = np.zeros(SHAPE, np.uint32)
    pixels = np.empty(SHAPE, np.uint8)
    result = warp.run_warp(**warp.inputs, **self.probes)
    warp.read_result(result, pixels)
    self.table.view(np.uint8).reshape(*SHAPE, 4)[..., self.plane] = pixels
    self.plane += 1
    self.uploaded = False
    if self.plane == 3:
      if self.table.max() >= warp.size:
        raise ValueError('camera sample outside buffer')
      self.table.flags.writeable = False

  def _gather_pair(self, warp, bufs, target):
    started = time.monotonic()
    for i, name in enumerate(CAMERAS):
      data = np.frombuffer(bufs[name].data, np.uint8)
      if data.size != warp.size or np.shares_memory(data, target):
        raise ValueError('invalid camera buffer')
      indices = self.table[i]
      if _gather(data.ctypes.data, data.size, indices.ctypes.data, target[i].ctypes.data, indices.size):
        raise ValueError('invalid sample address')
    return time.monotonic() - started

  def close(self):
    if self.pool is not None:
      self.pool.shutdown(wait=False)
      self.pool = None
    self.disabled = True
    self.probes = self.table = None
    self.verified = False

  def _during_reply(self, warp, poll):
    # One bounded step per request, only while the next nominal exposure
    # is still over 25 ms away. A second poll must not repeat the step.
    pending = True

    def after_send():
      nonlocal pending
      retry_at = poll()
      if pending and retry_at is not None and retry_at - time.monotonic() > .050:
        try:
          self._step(warp)
        except Exception:
          self.close()
      pending = False
      return retry_at
    return after_send

  def run(self, warp, bufs, transforms, prepare, output, poll):
    started = time.monotonic()
    if not self.disabled:
      try:
        if not self._observe(warp, bufs, transforms, output):
          self.close()
        elif self.verified:
          job = self.pool.submit(self._gather_pair, warp, bufs, output)
      except Exception:
        self.close()
    if self.verified:
      # Neither camera buffers nor the IPC slot may outlive this frame.
      # Drain even when sensor processing fails. A failed gather reruns
      # only the input warp, never the side/audio preparation or inference.
      try:
        prepare()
      finally:
        ready = time.monotonic()
        error = job.exception()
      if error is not None:
        self.close()
        return warp(bufs, transforms, output_buffer=output), poll
      finished = time.monotonic()
      warp.timings = (0., ready - started, finished - ready)
      warp.stage_timings = {'warp_native_ms': job.result() * 1000, 'input_prepare_ms': (ready - started) * 1000,
                            'warp_wait_ms': (finished - ready) * 1000}
      return output, poll

    # The authoritative GPU path also handles a missing library, changed
    # layout, invalid map or failed validation. Prepare context exactly once.
    images = warp(bufs, transforms, prepare=prepare, output_buffer=output)
    if not self.disabled and self.stable >= 4:
      if self.plane < 3:
        poll = self._during_reply(warp, poll)
      else:
        try:
          check = np.empty_like(images)
          self._gather_pair(warp, bufs, check)
          if np.array_equal(check, images):
            if self.pool is None:
              self.pool = ThreadPoolExecutor(max_workers=1, initializer=_worker_init, thread_name_prefix='px-pixels')
            self.verified = True
          else:
            self.close()
        except Exception:
          self.close()
    return images, poll
