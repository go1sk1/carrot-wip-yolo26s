"""Negotiated lossless transport of integer navigation-map pixels in v2."""
import numpy as np

CAPABILITY = 'carrot_nav_u8_v1'
FLAG = 1 << 3
MAP_PIXELS = 256 * 256
_ZERO_MAP = bytes(MAP_PIXELS)
_MAX_PIXEL_BITS = np.float32(255).view(np.uint32)


def _layout(spec):
  if not spec.stateful or spec.packed_shapes.get('nav_map') != (1, 1, 256, 256):
    raise ValueError('Unsupported compact navigation contract')
  offset = 0
  for name, size in zip(spec.packed_shapes, spec.packed_sizes, strict=True):
    if name == 'nav_map':
      return offset * 4
    offset += size
  raise ValueError('Missing navigation map')


def encode(packed, spec):
  raw = memoryview(packed).cast('B')
  offset = _layout(spec)
  if raw.nbytes != spec.packed_nbytes:
    raise ValueError('Invalid navigation context size')
  pixels = np.frombuffer(raw, np.float32, MAP_PIXELS, offset)
  # Nonnegative binary32 values are ordered by their unsigned bits. A single
  # maximum rejects NaNs, infinity, negatives (including -0) and values >255.
  # Exactly zero also proves every bit of every pixel in this frame is zero.
  upper = pixels.view(np.uint32).max()
  if upper > _MAX_PIXEL_BITS:
    return raw, False
  if upper == 0:
    return b''.join((raw[:offset], _ZERO_MAP, raw[offset + MAP_PIXELS * 4:])), True
  compact = pixels.astype(np.uint8)
  # Preserve every bit, including negative zero; fractional/non-canonical
  # inputs use the original float32 packet. No quantization or model change.
  if not np.array_equal(compact.astype(np.float32).view(np.uint32), pixels.view(np.uint32)):
    return raw, False
  return bytes(raw[:offset]) + compact.tobytes() + bytes(raw[offset + MAP_PIXELS * 4:]), True


def decode(payload, spec):
  offset = _layout(spec)
  if len(payload) != spec.packed_nbytes - MAP_PIXELS * 3:
    raise ValueError('Invalid compact navigation context size')
  pixels = np.frombuffer(payload, np.uint8, MAP_PIXELS, offset).astype(np.float32)
  return bytes(payload[:offset]) + pixels.tobytes() + bytes(payload[offset + MAP_PIXELS:])
