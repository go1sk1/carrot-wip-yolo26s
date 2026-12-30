import base64
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import hud_protocol as p
from hud_camera import jpeg_preview, preview_nv12, WIDTH, HEIGHT, WIDE_SIZE


def test_native_window_respects_stride_chroma_and_exposure(tmp_path):
  import hud_camera as hud
  stride, offset = 2048, 1216
  pixels = np.random.default_rng(31).integers(112, 120, ((offset + 604), stride), dtype=np.uint8)
  frame = SimpleNamespace(width=1928, height=1208, stride=stride, uv_offset=offset * stride, data=pixels)
  data = hud.center_pixels(frame)
  image = np.frombuffer(data, np.uint8).reshape(360, 352)
  np.testing.assert_array_equal(image[:240], pixels[452:692, 788:1140])
  np.testing.assert_array_equal(image[240:], pixels[offset + 226:offset + 346, 788:1140])
  frame.width = 1920
  assert hud.center_pixels(frame) is None
  path = tmp_path / 'frames.json'
  wide = {'frame': 9, 'capture_ns': 450_000_000}
  hud.publish_center(path, wide, (8, wide['capture_ns'], data))
  hud.publish_center(path, wide, (9, wide['capture_ns'] - 1, data))
  assert not path.with_suffix('.center').exists()
  hud.publish_center(path, wide, (9, wide['capture_ns'], data))
  record = json.loads(path.with_suffix('.center').read_bytes())
  assert record['frame'] == 9 and record['capture_ns'] == wide['capture_ns']
  assert 0 < len(base64.b64decode(record['jpeg'], validate=True)) <= 12 * 1024
  assert not path.with_suffix('.center-tmp').exists()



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


def test_focused_wide_averages_only_luma_in_the_centre_with_padding():
  from io import BytesIO
  from PIL import Image

  w, h = WIDE_SIZE
  for stride, offset in ((1928, 1208), (1984, 1216), (2048, 1248)):
    pixels = np.random.default_rng(stride).integers(64, 112, (offset + 604, stride), dtype=np.uint8)
    pixels[453:455, 482:484] = 255  # include a sum larger than an 8-bit accumulator
    before = pixels.copy()
    frame = SimpleNamespace(width=1928, height=1208, stride=stride, uv_offset=offset * stride, data=pixels)
    baseline = preview_nv12(frame, WIDE_SIZE)
    expected = np.frombuffer(baseline[:w * h], np.uint8).reshape(h, w).copy()
    rows = np.arange(150, 250) * 1208 // h
    cols = np.arange(160, 480) * 1928 // w
    sums = sum(pixels[np.ix_(rows + dy, cols + dx)].astype(np.uint16) for dx in (0, 1) for dy in (0, 1))
    expected[150:250, 160:480] = (sums + 2) // 4
    packed = preview_nv12(frame, WIDE_SIZE, focus=True)
    assert packed == expected.tobytes() + baseline[w * h:]
    assert preview_nv12(frame, focus=True) == preview_nv12(frame)
    np.testing.assert_array_equal(before, pixels)
    jpeg = jpeg_preview(packed, WIDE_SIZE)
    assert len(jpeg) <= 20 * 1024
    with Image.open(BytesIO(jpeg)) as image:
      assert image.size == (w, h)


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


def test_native_preview_uses_original_budget_and_falls_back(monkeypatch):
  import hud_camera as hud
  import pytest
  calls = []
  def retry(data, length, w, h, quality, dest, capacity):
    assert (length, capacity) == (w*h*3//2, 20481)
    calls.append(quality)
    return -1
  buf = bytes(640*400*3//2)
  monkeypatch.setattr(hud, '_native_encoder', lambda: retry)
  with pytest.raises(ValueError, match='USB budget'):
    hud.jpeg_preview(buf, hud.WIDE_SIZE)
  assert calls == [69, 50, 35, 20]
  monkeypatch.setattr(hud, '_native_encoder', lambda: lambda *args: 0)
  assert hud.jpeg_preview(buf, hud.WIDE_SIZE) == hud._pillow_preview(buf, hud.WIDE_SIZE, (69,))


def test_native_preview_matches_pillow_when_built():
  import hud_camera as hud
  import pytest
  encode = hud._native_encoder()
  if encode is None:
    pytest.skip("Native preview runs on the comma build")
  for size in ((384, 240), (640, 400), hud.CENTER_SIZE):
    w, h = size
    dest = hud.ctypes.create_string_buffer((12 if size == hud.CENTER_SIZE else 20)*1024 + 1)
    for n in (0, 32, 64, 128, 255):
      buf = np.random.default_rng(n).integers(0, n + 1, w*h*3//2, dtype=np.uint8).tobytes()
      assert encode(buf, len(buf) - 1, w, h, 50, dest, len(dest)) == 0
      assert encode(buf, len(buf), h, w, 50, dest, len(dest)) == 0
      assert encode(buf, len(buf), w, h, 50, dest, len(dest) - 1) == 0
      qualities = (69, 50, 35, 20) if size == hud.WIDE_SIZE else (50, 35, 20)
      if size == hud.CENTER_SIZE:
        qualities = (85, 78, 65)
      try:
        expected = hud._pillow_preview(buf, size, qualities)
      except ValueError:
        with pytest.raises(ValueError):
          hud.jpeg_preview(buf, size)
      else:
        assert hud.jpeg_preview(buf, size) == expected


def test_remote_gps_forwards_only_fix_and_clears_on_loss(monkeypatch):
  from openpilot.cereal import log
  import hud
  key = 'gpsLocationExternal'
  event = log.Event.new_message(gpsLocationExternal={'hasFix': True, 'latitude': 37., 'longitude': 127., 'speed': 12.})

  class Source:
    updated = dict.fromkeys(p.SERVICES, False)
    logMonoTime = {key: 123}
    valid = {key: True}

    def __getitem__(self, name):
      return getattr(event, name)

  builder = object.__new__(p.SnapshotBuilder)
  builder.sm, builder.cached = Source(), {}
  builder.sm.updated[key] = True
  builder._update_events(log)
  record = dict(events=builder.cached, sent=10., valid={key: True}, alive={key: True}, mono={key: 123}, received={key: 10.})
  monkeypatch.setattr(hud, 'read_snapshot', lambda: (11., record))
  remote = hud.RemoteSubMaster([key])
  remote.update()
  assert remote.alive[key] and remote.valid[key] and remote[key].hasFix
  assert remote[key].latitude == remote[key].longitude == remote[key].speed == 0
  monkeypatch.setattr(hud, 'read_snapshot', lambda: None)
  remote.update()
  assert not remote.alive[key] and not remote.valid[key]


def test_optional_gps_never_displaces_dm_or_video():
  key = 'gpsLocationExternal'
  data = dict(events={key: 'x' * 250}, received={key: 10.}, mono={key: 123}, alive={key: True}, valid={key: True},
              cameras={'road': 'x' * (96 * 1024 - 230)}, dm_eyes=[.1, 'DM FACE', 0, 0, 1, 1])
  sent = json.loads(p.encode_snapshot(data))
  assert sent['cameras'] == data['cameras'] and sent['dm_eyes'] == data['dm_eyes']
  for field in ('events', 'received', 'mono', 'alive', 'valid'):
    assert key in data[field] and key not in sent[field]


def test_jetson_speed_camera_age_is_relative_to_the_source_clock(monkeypatch):
  from openpilot.cereal import log
  import hud
  key = 'carrotNavi'
  event = log.Event.new_message(carrotNavi=dict(connected=True, speed=dict(
    meta=dict(present=True, receivedMonoTimeNanos=98_000_000_000), sdiPresent=True,
    sdiType=1, sdiSpeedLimitKph=90, sdiDistanceM=350)))
  data = dict(events={key: base64.b64encode(event.to_bytes())}, sent=100., mono={key: 1},
              alive={key: True}, valid={key: True}, received={key: 100.})
  remote = hud.RemoteSubMaster([key])
  for received in (40., 240.):
    monkeypatch.setattr(hud, 'read_snapshot', lambda: (received, data))
    data['mono'][key] += 1
    remote.update()
    speed = remote[key].speed
    assert speed.meta.present and speed.meta.receivedMonoTimeNanos == (received - 2.) * 1e9
    assert speed.sdiSpeedLimitKph == 90 and speed.sdiDistanceM == 350
