import base64
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hud_protocol as p
from hud_camera import jpeg_preview, preview_nv12, WIDTH, HEIGHT, WIDE_SIZE


def test_wide_preview_preserves_floor_mapping_and_paired_chroma():
  from io import BytesIO
  from PIL import Image

  w, h = WIDE_SIZE
  for stride, offset in ((1928, 1208), (1984, 1216), (2048, 1248)):
    pixels = np.random.default_rng(stride).integers(64, 112, (offset + 604, stride), dtype=np.uint8)
    frame = SimpleNamespace(width=1928, height=1208, stride=stride, uv_offset=offset * stride, data=pixels)
    y = pixels[np.ix_(np.arange(h) * 1208 // h, np.arange(w) * 1928 // w)]
    uv = pixels[offset:].reshape(604, stride // 2, 2)[np.ix_(
      np.arange(h // 2) * 1208 // h, np.arange(w // 2) * 1928 // w)]
    packed = preview_nv12(frame, WIDE_SIZE)
    assert packed == y.tobytes() + uv.tobytes()
    jpeg = jpeg_preview(packed, WIDE_SIZE)
    assert len(jpeg) <= 20 * 1024
    with Image.open(BytesIO(jpeg)) as image:
      assert image.size == (640, 400)


def test_tizi_preview_matches_floor_sampling_and_jpeg_with_padding():
  from io import BytesIO
  from PIL import Image

  width, height = 1928, 1208
  for stride, uv_row in ((1928, 1208), (1984, 1216), (2048, 1248)):
    data = np.random.default_rng(stride).integers(0, 112, (uv_row + height // 2, stride), dtype=np.uint8)
    frame = SimpleNamespace(width=width, height=height, stride=stride, uv_offset=uv_row * stride, data=data)
    y = data[np.ix_(np.arange(HEIGHT) * height // HEIGHT, np.arange(WIDTH) * width // WIDTH)]
    uv = data[uv_row:].reshape(height // 2, stride // 2, 2)[np.ix_(
      np.arange(HEIGHT // 2) * height // HEIGHT, np.arange(WIDTH // 2) * width // WIDTH)]
    packed = preview_nv12(frame)
    assert packed == y.tobytes() + uv.tobytes()
    pixels = np.dstack((y, uv.repeat(2, axis=0).repeat(2, axis=1)))
    image = Image.fromarray(pixels, 'YCbCr')
    for quality in (50, 35, 20):
      output = BytesIO()
      image.save(output, format='JPEG', quality=quality)
      if len(output.getvalue()) <= 20 * 1024:
        break
    assert jpeg_preview(packed) == output.getvalue()


def test_preview_preserves_full_camera_field_and_uv_order():
  width, height, stride = WIDTH * 2, HEIGHT * 2, WIDTH * 2 + 16
  y = np.arange(height * stride, dtype=np.uint8).reshape(height, stride)
  uv = np.zeros((height // 2, stride), np.uint8)
  uv[:, 0::2] = 71
  uv[:, 1::2] = 183
  frame = SimpleNamespace(width=width, height=height, stride=stride, uv_offset=height * stride,
                          data=y.tobytes() + uv.tobytes() + b'padding beyond NV12 planes')
  out = np.frombuffer(preview_nv12(frame), np.uint8)
  np.testing.assert_array_equal(out[:WIDTH * HEIGHT].reshape(HEIGHT, WIDTH), y[::2, :width:2])
  assert np.all(out[WIDTH * HEIGHT::2] == 71)
  assert np.all(out[WIDTH * HEIGHT + 1::2] == 183)


def test_stale_and_oversized_display_data_are_not_shown(tmp_path, monkeypatch):
  path = tmp_path / 'hud'
  monkeypatch.setattr(p, 'HUD_PACKET', path)
  monkeypatch.setattr(p.time, 'monotonic', lambda: 10.)
  for data in (p.HEADER.pack(9.) + b'{"version":1}', b'x' * (p.MAX_HUD_BYTES + 20), b'bad'):
    path.write_bytes(data)
    monkeypatch.setattr(p, '_next_snapshot_read', 0.)
    assert p.read_snapshot() is None
  path.write_bytes(p.HEADER.pack(9.9) + json.dumps({'version':1, 'params':{}}).encode())
  monkeypatch.setattr(p, '_next_snapshot_read', 0.)
  assert p.read_snapshot()[1]['version'] == 1


def test_publisher_does_not_replay_stale_or_duplicate_snapshots(tmp_path, monkeypatch):
  publisher = object.__new__(p.Publisher)
  publisher.path = tmp_path / 'publisher'
  publisher.last_sent = 0.
  monkeypatch.setattr(p.time, 'monotonic', lambda: 10.)
  assert publisher.packet() is None
  publisher.path.write_bytes(p.HEADER.pack(9.9) + b'latest')
  assert publisher.packet() == b'latest'
  assert publisher.packet() is None
  publisher.path.write_bytes(p.HEADER.pack(8.) + b'stale')
  assert publisher.packet() is None
  publisher.path.write_bytes(p.HEADER.pack(9.99) + b'x' * (96 * 1024 + 1))
  assert publisher.packet() is None
