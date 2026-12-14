# distutils: language = c++
# cython: language_level = 3
"""Bounded snapshots for the USB listener. No parsing, caching or authorization here."""
import os
from libc.errno cimport errno, ELOOP
from posix.fcntl cimport open, O_CLOEXEC, O_NONBLOCK, O_RDONLY
from posix.stat cimport fstat, struct_stat, S_ISREG
from posix.unistd cimport close, read

cdef extern from "<fcntl.h>":
  int O_NOFOLLOW

cdef enum:
  LIMIT = 4096
  NOT_REGULAR = -1
  OVERSIZED = -2
  INCOMPLETE = -3


cdef int snapshot(const char *path, char *out, int *length) noexcept nogil:
  # Positive results are errno values. Match runtime._snapshot: one descriptor,
  # one bounded read including space for a growth byte, reject partial data.
  cdef struct_stat info
  cdef int fd = open(path, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)
  cdef int error = 0
  cdef ssize_t count
  if fd < 0:
    return errno
  if fstat(fd, &info) < 0:
    error = errno
  elif not S_ISREG(info.st_mode):
    error = NOT_REGULAR
  elif info.st_size < 0 or info.st_size > LIMIT:
    error = OVERSIZED
  else:
    count = read(fd, out, info.st_size + 1)
    if count < 0:
      error = errno
    elif count != info.st_size:
      error = INCOMPLETE
    else:
      length[0] = <int>count
  if close(fd) < 0 and error == 0:
    error = errno
  return error


cdef void checked(int error) except *:
  if error == ELOOP:
    raise ValueError('symlink_refused')
  if error == NOT_REGULAR:
    raise ValueError('not_regular_file')
  if error == OVERSIZED:
    raise ValueError('oversized_file')
  if error == INCOMPLETE:
    raise ValueError('incomplete_snapshot')
  if error:
    raise OSError(error, os.strerror(error))


def session_bytes(bytes config not None, bytes arm not None):
  """Release the GIL once for the entire disk and session read."""
  cdef const char *config_path = config
  cdef const char *arm_path = arm
  cdef char a[LIMIT+1]
  cdef char b[LIMIT+1]
  cdef int size_a = 0, size_b = 0, error
  if b'\x00' in config or b'\x00' in arm:
    raise ValueError('embedded null byte')
  with nogil:
    error = snapshot(config_path, a, &size_a)
    if not error:
      error = snapshot(arm_path, b, &size_b)
  checked(error)
  return a[:size_a], b[:size_b]


def tmpfs_arm_bytes(bytes arm not None):
  """Final recheck, only for the verified tmpfs mailbox, never a disk path."""
  cdef char data[LIMIT+1]
  cdef int size = 0
  if b'\x00' in arm:
    raise ValueError('embedded null byte')
  checked(snapshot(arm, data, &size))
  return data[:size]
