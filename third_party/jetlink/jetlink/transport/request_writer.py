"""Bounded Linux AIO writes with an opt-in completion-deferred sender."""
import ctypes
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple
import shutil
import subprocess
import sys
import tempfile
import zlib

from jetlink import request_chunks


def _checksum(lib):
  if hasattr(lib, 'jetlink_has_crc32') and lib.jetlink_has_crc32():
    crc = lib.jetlink_crc32
    crc.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
    crc.restype = ctypes.c_uint32
    probes = (bytes(range(251)), bytes(range(255)))
    if all(crc(probe, len(probe)) == zlib.crc32(probe) for probe in probes):
      return lambda data: crc(data, len(data))
  return zlib.crc32


@lru_cache(maxsize=32)
def _lengths(quantum, sizes):
  if not sizes or len(sizes) > 34 or any(not 0 < size <= 32768 for size in sizes):
    raise ValueError('bounded USB packet sizes')
  lengths = [min(quantum, size-at) for size in sizes for at in range(0, size, quantum)]
  return (ctypes.c_uint32 * len(lengths))(*lengths)


class _Batch(NamedTuple):
  data: bytes
  sizes: tuple[int, ...]


def checksum(raw: bytes) -> int:
  # FfsTransport loads the writer once at negotiation, before any deadline.
  lib = library() if library.cache_info().currsize else None
  return getattr(lib, 'checked_checksum', zlib.crc32)(raw)


@lru_cache(maxsize=1)
def library():
  if sys.platform != 'linux' or not shutil.which('cc'):
    return None
  try:
    with tempfile.TemporaryDirectory(prefix='jetlink-writer-') as folder:
      path = Path(folder) / 'writer.so'
      command = ['cc', '-O2', '-Wall', '-Wextra', '-Werror', '-shared', '-fPIC',
                 str(Path(__file__).with_suffix('.c')), '-o', str(path)]
      if shutil.which('chrt'):
        command = ['chrt', '-o', '0', *command]
      subprocess.run(command, check=True, capture_output=True, timeout=15)
      lib = ctypes.CDLL(str(path), use_errno=True)
    lib.jetlink_writer_create.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int)
    lib.jetlink_writer_create.restype = ctypes.c_void_p
    lib.jetlink_writer_send.argtypes = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
                                      ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint, ctypes.c_double)
    lib.jetlink_writer_send.restype = ctypes.c_int
    lib.jetlink_writer_poll.argtypes = (ctypes.c_void_p,)
    lib.jetlink_writer_poll.restype = ctypes.c_int
    lib.jetlink_writer_close.argtypes = (ctypes.c_void_p,)
    lib.jetlink_writer_close.restype = ctypes.c_int
    lib.checked_checksum = _checksum(lib)
    return lib
  except (OSError, subprocess.SubprocessError):
    return None

class Writer:
  def __init__(self, fd, lib, *, regular=False, deferred=False, quantum=32768):
    if quantum not in (8192, 32768) or (not deferred and quantum != 32768):
      raise ValueError('unsupported USB write quantum')
    self.lib = lib
    self.deferred = deferred
    self.quantum = quantum
    self.checksum = getattr(lib, 'checked_checksum', None) or _checksum(lib)
    self.context = lib.jetlink_writer_create(fd, regular, deferred, quantum)
    if not self.context:
      raise OSError(ctypes.get_errno(), 'bounded USB writer unavailable')

  def prepare(self, kind, seq, parts, flags):
    # Join once, without first copying each envelope into a temporary bytes
    # object. Keep every boundary: partial writes must never cross envelopes.
    pieces, sizes = [], []
    for packet in request_chunks.packet_parts(kind, seq, parts, flags, self.checksum):
      pieces.extend(packet)
      sizes.append(sum(map(len, packet)))
    return _Batch(b''.join(pieces), tuple(sizes))

  def send(self, packets, budget):
    if self.context is None:
      raise RuntimeError('bounded USB writer closed')
    batch = isinstance(packets, _Batch)
    sizes = packets.sizes if batch else tuple(map(len, packets))
    lengths = _lengths(self.quantum, sizes)
    data = packets.data if batch else b''.join(packets)
    self._submit(data, lengths, budget)

  def send_batch(self, data, budget):
    if self.context is None:
      raise RuntimeError('bounded USB writer closed')
    if not isinstance(data, bytes) or not 0 < len(data) <= 34 * request_chunks.WIRE_BYTES:
      raise ValueError('bounded USB batch size')
    # All but the last envelope have WIRE_BYTES. Reuse the same checked
    # layout as prepare()/send() for both supported native write quanta.
    count, tail = divmod(len(data), request_chunks.WIRE_BYTES)
    sizes = (request_chunks.WIRE_BYTES,) * count + ((tail,) if tail else ())
    self._submit(data, _lengths(self.quantum, sizes), budget)

  def _submit(self, data, lengths, budget):
    result = self.lib.jetlink_writer_send(self.context, data, len(data), lengths, len(lengths), budget)
    if result < 0:
      raise OSError(-result, 'bounded USB write failed')

  def poll(self):
    if self.context is None:
      raise RuntimeError('bounded USB writer closed')
    result = self.lib.jetlink_writer_poll(self.context)
    if result < 0:
      raise OSError(-result, 'bounded USB completion failed')

  def close(self):
    if self.context is not None:
      result = self.lib.jetlink_writer_close(self.context)
      if result < 0:
        raise OSError(-result, 'bounded USB writer cleanup failed; buffers retained')
      self.context = None
