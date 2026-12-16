"""Optional system LZ4 blocks; exact bytes, bounded allocation and raw fallback."""
import ctypes
import ctypes.util
from functools import lru_cache
from .packed_codec import MAP_PIXELS

CAPABILITY = 'carrot_lz4_v1'
FLAG = 1 << 4
MAX_BYTES = 2 * 1024 * 1024
_ZERO_MAP = bytes(MAP_PIXELS)


@lru_cache(maxsize=1)
def library():
  try:
    name = ctypes.util.find_library('lz4')
    if name is None:
      return None
    lib = ctypes.CDLL(name)
    lib.LZ4_compressBound.argtypes = [ctypes.c_int]
    lib.LZ4_compressBound.restype = ctypes.c_int
    lib.LZ4_compress_default.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.LZ4_compress_default.restype = ctypes.c_int
    lib.LZ4_decompress_safe.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.LZ4_decompress_safe.restype = ctypes.c_int
    return lib
  except (OSError, AttributeError):
    return None


def _extension(length):
  # A saturated 4-bit length is extended with 255s and a final byte,
  # including a zero terminator for an exact multiple.
  count, tail = divmod(length - 15, 255)
  return b'\xff' * count + bytes([tail])


@lru_cache(maxsize=1)
def _zero_map_sequences(literals, pixels, tail):
  # Standard LZ4 block. Leave the camera, scalar prefix and first zero
  # literal. Copy the remaining zeros from offset 1 (minimum match 4).
  # End with a literal-only sequence containing this frame's navigation.
  return (b'\xff' + _extension(literals),
          b'\x01\x00' + _extension(pixels - 1 - 4) + b'\xf0' + _extension(tail))


def zero_map_parts(warped, packed, offset):
  """Only encode a verified all-zero inline u8 map. Never scan the image."""
  end = offset + MAP_PIXELS
  size = memoryview(warped).nbytes
  if (not isinstance(packed, bytes) or offset < 0 or size < 15 or len(packed) - end < 15 or
      size + len(packed) > MAX_BYTES or not packed.startswith(_ZERO_MAP, offset)):
    return None
  first, last = _zero_map_sequences(size + offset + 1, MAP_PIXELS, len(packed) - end)
  return first, warped, packed[:offset + 1], last, packed[end:]


def encode(parts):
  size = sum(memoryview(p).nbytes for p in parts)
  lib = library()
  if lib is None or not 0 < size <= MAX_BYTES:
    return None
  raw = b''.join(parts)
  capacity = lib.LZ4_compressBound(size)
  dest = ctypes.create_string_buffer(capacity)
  written = lib.LZ4_compress_default(raw, dest, size, capacity)
  # Avoid adding wire framing/decoding work when bytes barely shrink.
  return dest.raw[:written] if 0 < written < size - 1024 else None


def decode(payload, expected):
  lib = library()
  if lib is None or not 0 < expected <= MAX_BYTES:
    raise ValueError('Unsupported LZ4 frame')
  if not 0 < len(payload) <= lib.LZ4_compressBound(expected):
    raise ValueError('Invalid LZ4 frame size')
  dest = ctypes.create_string_buffer(expected)
  written = lib.LZ4_decompress_safe(bytes(payload), dest, len(payload), expected)
  if written != expected:
    raise ValueError('Invalid LZ4 frame contents')
  return dest.raw
