"""Bounded session reads and tmpfs publication for the USB listener."""
import ctypes
import json
import os
from pathlib import Path
import stat
import sys

from .runtime import MAX_BYTES, configuration, read_json, validate_configuration

try:
  from . import _session_io_pyx
except ImportError:
  _session_io_pyx = None


class MailboxFiles:
  """Do not hand the interpreter to another web thread on every tiny syscall.

  Only verified tmpfs operations may keep the GIL. A session read involving
  the on-disk config releases it. Never reuse a snapshot across requests or
  retry a failed operation through another backend.
  """
  def __init__(self, directory):
    self.arm = directory/'arm.json'
    self.session_io = _session_io_pyx
    self.destinations = {directory/(name+'.pending'):directory/(name+'.json') for name in ('observation', 'commit')}
    libc = ctypes.PyDLL(None, use_errno=True)
    path, integer, size = ctypes.c_char_p, ctypes.c_int, ctypes.c_size_t

    def bind(name, result, *args):
      func = getattr(libc, name)
      func.restype, func.argtypes = result, args
      return func

    self._open = bind('open', integer, path, integer, ctypes.c_uint)
    self._read = bind('read', ctypes.c_ssize_t, integer, ctypes.c_void_p, size)
    self._write = bind('write', ctypes.c_ssize_t, integer, path, size)
    self._close = bind('close', integer, integer)
    self._rename = bind('rename', integer, path, path)

  def session(self, config_path):
    if self.session_io is None:
      return configuration(config_path), read_json(self.arm, 4096, io=self)
    config, arm = self.session_io.session_bytes(os.fsencode(config_path), os.fsencode(self.arm))
    return validate_configuration(json.loads(config)), json.loads(arm)

  def current_arm(self):
    if self.session_io is None:
      return read_json(self.arm, 4096, io=self)
    return json.loads(self.session_io.tmpfs_arm_bytes(os.fsencode(self.arm)))

  @staticmethod
  def checked(result):
    if result < 0:
      error = ctypes.get_errno()
      raise OSError(error, os.strerror(error))
    return result

  def open(self, path, flags, mode=0):
    if path == self.arm:
      flags = os.O_RDONLY
    elif path in self.destinations:
      flags, mode = os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600
    else:
      raise ValueError('invalid_mailbox_path')
    return self.checked(self._open(os.fsencode(path), flags | os.O_CLOEXEC | os.O_NONBLOCK | os.O_NOFOLLOW, mode))

  def read(self, fd, count):
    if not 0 <= count <= 4097:
      raise ValueError('oversized_file')
    data = ctypes.create_string_buffer(count)
    length = self.checked(self._read(fd, data, count))
    return data.raw[:length]

  def write(self, fd, data):
    if type(data) is not bytes or len(data) > MAX_BYTES:
      raise ValueError('oversized_file')
    return self.checked(self._write(fd, data, len(data)))

  def close(self, fd):
    self.checked(self._close(fd))

  def replace(self, source, destination):
    if source not in self.destinations or self.destinations[source] != destination:
      raise ValueError('invalid_mailbox_path')
    self.checked(self._rename(os.fsencode(source), os.fsencode(destination)))


def mailbox_files(directory):
  # Use the normal file implementation for custom storage, unverified mounts
  # and unsupported platforms. Keep the device configuration on ordinary I/O.
  parent = Path('/dev/shm')
  if sys.platform != 'linux' or directory.parent != parent or directory.name in ('.', '..'):
    return os
  try:
    mounts = Path('/proc/self/mountinfo').read_text().splitlines()
    devices = {line.split()[2] for line in mounts if line.split()[4] == str(parent) and ' - tmpfs ' in line}
    if not devices:
      return os
    info = directory.lstat()
    dev = f'{os.major(info.st_dev)}:{os.minor(info.st_dev)}'
    if not stat.S_ISDIR(info.st_mode) or dev not in devices or info.st_dev != parent.stat().st_dev:
      return os
    return MailboxFiles(directory)
  except (OSError, AttributeError, IndexError, ValueError):
    return os
