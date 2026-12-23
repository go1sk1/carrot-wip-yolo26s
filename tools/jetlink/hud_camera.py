"""Small display previews only; model camera buffers and transforms are untouched."""
import base64
import ctypes
import json
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time

import numpy as np

WIDTH, HEIGHT = 384, 240
WIDE_SIZE = (640, 400)
# center_v1. This native 352 by 240 window is independent of the full preview.
CENTER_SIZE = (352, 240)
CENTER_ORIGIN = (788, 452)


@lru_cache(maxsize=1)
def _native_encoder():
  # Optional on older or PC checkouts. The library reads only the copied,
  # tightly packed preview, never a shared camera buffer.
  path = Path(__file__).resolve().parents[2] / 'openpilot/system/loggerd/libcutin_jpeg.so'
  try:
    if not path.is_file():
      return None
    encode = ctypes.CDLL(str(path)).cutin_jpeg
    encode.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                       ctypes.c_void_p, ctypes.c_size_t]
    encode.restype = ctypes.c_int
    return encode
  except (OSError, AttributeError):
    return None


def jpeg_preview(nv12, size=(WIDTH, HEIGHT)):
  # The negotiated wide preview contains small vehicles only a few JPEG
  # blocks across. Preserve their edges within the original 20 KiB cap.
  if size == CENTER_SIZE:
    qualities = (85, 78, 65)
  else:
    qualities = (69, 50, 35, 20) if size == WIDE_SIZE else (50, 35, 20)
  budget = (12 if size == CENTER_SIZE else 20) * 1024
  encode = _native_encoder()
  if (encode is not None and isinstance(nv12, bytes) and size in ((WIDTH, HEIGHT), WIDE_SIZE, CENTER_SIZE)
      and len(nv12) == size[0] * size[1] * 3 // 2):
    dest = ctypes.create_string_buffer(budget + 1)
    for quality in qualities:
      count = encode(nv12, len(nv12), *size, quality, dest, len(dest))
      if isinstance(count, int) and 0 < count <= budget:
        return dest[:count]
      if count != -1:
        break  # Keep Pillow available if the native encoder failed.
    else:
      raise ValueError('display preview exceeds its USB budget')
  return _pillow_preview(nv12, size, qualities)


def _pillow_preview(nv12, size, qualities):
  from PIL import Image
  width, height = size
  raw = np.frombuffer(nv12, np.uint8)
  y = raw[:width * height].reshape(height, width)
  uv = raw[width * height:].reshape(height // 2, width)
  yuv = np.empty((height, width, 3), np.uint8)
  yuv[:, :, 0] = y
  # Fill each phase of the 2x2 chroma block without two full-size repeats.
  for row in (0, 1):
    for col in (0, 1):
      yuv[row::2, col::2, 1] = uv[:, 0::2]
      yuv[row::2, col::2, 2] = uv[:, 1::2]
  image = Image.fromarray(yuv, 'YCbCr')
  for quality in qualities:
    output = BytesIO()
    image.save(output, format='JPEG', quality=quality)
    data = output.getvalue()
    if len(data) <= (12 if size == CENTER_SIZE else 20) * 1024:
      return data
  raise ValueError('display preview exceeds its USB budget')


def preview_nv12(frame, size=(WIDTH, HEIGHT), *, focus=False):
  width, height = size
  if size not in ((WIDTH, HEIGHT), WIDE_SIZE):
    raise ValueError('unknown preview geometry')
  raw = np.frombuffer(frame.data, np.uint8)
  y = raw[:frame.uv_offset].reshape(-1, frame.stride)
  uv = raw[frame.uv_offset:frame.uv_offset + (frame.height // 2) * frame.stride].reshape(-1, frame.stride)
  if (frame.width, frame.height) == (1928, 1208) and frame.stride % 2 == 0:
    # Every 241x151 source block contributes 80x50 or 48x30 samples.
    # This is exactly the full-FOV floor mapping below, also for UV pairs.
    step, bw, bh = (3, 80, 50) if size == WIDE_SIZE else (5, 48, 30)
    small = np.empty((height + height // 2, width), np.uint8)
    for plane, dest in ((y, small[:height]), (uv.view(np.uint16), small[height:].view(np.uint16))):
      rows, cols = dest.shape[0] // bh, dest.shape[1] // bw
      blocks = plane[:rows * 151, :cols * 241].reshape(rows, 151, cols, 241)
      dest.reshape(rows, bh, cols, bw)[:] = blocks[:, :150:step, :, :240:step]
    if focus and size == WIDE_SIZE:
      # At 3:1 subsampling a one-pixel shift can erase the back of a
      # stopped car. Average the neighbouring 2x2 luma samples around
      # the centre of the road, retaining the full FOV and chroma grid.
      pixels = y[:1208, :1928].reshape(8, 151, 8, 241)[3:5, :, 2:6, :]
      total = pixels[:, :150:3, :, :240:3].astype(np.uint16)
      total += pixels[:, 1:151:3, :, :240:3]
      total += pixels[:, :150:3, :, 1:241:3]
      total += pixels[:, 1:151:3, :, 1:241:3]
      total += 2
      total >>= 2
      small[:height].reshape(8, 50, 8, 80)[3:5, :, 2:6, :] = total
    return small.tobytes()
  # Preserve the entire camera field of view, independent of the model warp.
  yi = np.arange(height) * frame.height // height
  xi = np.arange(width) * frame.width // width
  uyi = np.arange(height // 2) * (frame.height // 2) // (height // 2)
  uxi = np.arange(width // 2) * (frame.width // 2) // (width // 2)
  small_y = y[np.ix_(yi, xi)]
  small_uv = np.empty((height // 2, width), np.uint8)
  small_uv[:, 0::2] = uv[np.ix_(uyi, uxi * 2)]
  small_uv[:, 1::2] = uv[np.ix_(uyi, uxi * 2 + 1)]
  return small_y.tobytes() + small_uv.tobytes()


def center_pixels(frame):
  """Take native luma and chroma before the 3:1 wide preview discards small vehicles."""
  if (frame.width, frame.height) != (1928, 1208):
    return None
  width, height = CENTER_SIZE
  left, top = CENTER_ORIGIN
  plane = np.frombuffer(frame.data, np.uint8)
  region = np.empty((height + height // 2, width), np.uint8)
  y = plane[:frame.uv_offset].reshape(-1, frame.stride)
  uv = plane[frame.uv_offset:frame.uv_offset + 604 * frame.stride].reshape(-1, frame.stride)
  region[:height] = y[top:top + height, left:left + width]
  region[height:] = uv[top // 2:(top + height) // 2, left:left + width]
  return region.tobytes()


def publish_center(path, wide, sample):
  # Both regular mailboxes are published first. A late crop simply goes unused.
  if not wide or not sample or sample[:2] != (wide['frame'], wide['capture_ns']) or not sample[2]:
    return
  blob = jpeg_preview(sample[2], CENTER_SIZE)
  data = {'frame': wide['frame'], 'capture_ns': wide['capture_ns'], 'jpeg': base64.b64encode(blob).decode('ascii')}
  part = path.with_suffix('.center-tmp')
  part.write_text(json.dumps(data, separators=(',', ':')))
  os.replace(part, path.with_suffix('.center'))


def detail_pixels(frame, name):
  """Copy a small native-resolution region before releasing the VisionIPC buffer."""
  if (frame.width, frame.height) != (1928, 1208) or name not in ('wide', 'road'):
    return None
  plane = np.frombuffer(frame.data, np.uint8)
  left, top = 772, 364 if name == 'road' else 428
  y = plane[:frame.uv_offset].reshape(-1, frame.stride)
  uv = plane[frame.uv_offset:frame.uv_offset + 604 * frame.stride].reshape(-1, frame.stride)
  region = np.empty((360, 384), np.uint8)
  region[:240] = y[top:top+240, left:left+384]
  region[240:] = uv[top//2:top//2+120, left:left+384]
  return region.tobytes(), float(y[:1208:36, :1928:40].mean())


def publish_detail(path, pair, samples):
  """Optional display mailbox. Both full-view JPEGs have already been published."""
  if not all(name in samples and name in pair and samples[name][0] == pair[name]['capture_ns']
             for name in ('road', 'wide')):
    return
  name = 'road' if samples['road'][1][1] < 48 else 'wide'
  frame = pair[name]
  blob = jpeg_preview(samples[name][1][0])
  if len(blob) > 12288:
    return
  detail = {'camera': name, 'frame': frame['frame'], 'capture_ns': frame['capture_ns'],
            'jpeg': base64.b64encode(blob).decode('ascii')}
  part = path.with_suffix('.detail-tmp')
  part.write_text(json.dumps(detail, separators=(',', ':')))
  os.replace(part, path.with_suffix('.detail'))


def nearby_road(wide, road):
  # Screen-only. A late JPEG keeps its own timestamp and sensor frame id.
  return (abs(road['frame'] - wide['frame']) <= 2 and
          abs(road['capture_ns'] - wide['capture_ns']) <= 100_000_000)


class PreviewPair:
  """Publish a matching pair or release wide alone after a short, bounded wait."""
  def __init__(self, *, independent=False):
    self.pending = {}
    self.independent = independent
    self.last_preview = 0

  def push(self, frames, now):
    self.pending.update(frames)
    wide, road = (self.pending.get(k) for k in ('wide', 'road'))
    if not wide:
      return {}
    if road and road['frame'] == wide['frame'] and abs(road['capture_ns'] - wide['capture_ns']) <= 8_000_000:
      self.pending.clear()
      self.last_preview = road['capture_ns']
      return {'wide': wide, 'road': road}
    if now - wide['time'] < .012:
      return {}
    self.pending.pop('wide')
    # A road JPEG arriving after the previous 12 ms window used to be
    # overwritten on the next poll. Do not consume a potential future pair.
    if self.independent and road and road['capture_ns'] > self.last_preview and nearby_road(wide, road):
      self.last_preview = road['capture_ns']
      return {'wide': wide, 'road_preview': road}
    return {'wide': wide}


# Private switchable camera worker only. The HUD, native crops and network
# exchange retain their original formats. The file is replaced in one rename.
_CAMERA_MAGIC = b'CJP1'
_CAMERA_HEADER = struct.Struct('!4sI')
_MAX_CAMERA_HEADER = 4096
_MAX_JPEG = 20 * 1024
_CAMERA_NAMES = ('wide', 'road', 'road_preview')
_MAX_CAMERA = _CAMERA_HEADER.size + _MAX_CAMERA_HEADER + 2 * _MAX_JPEG


def camera_bytes(frames, updated):
  metadata, payload = {}, []
  for name, frame in frames.items():
    jpeg = frame['jpeg']
    if name not in _CAMERA_NAMES or not isinstance(jpeg, bytes) or not 0 < len(jpeg) <= _MAX_JPEG:
      raise ValueError('Invalid preview')
    metadata[name] = dict(frame, jpeg=len(jpeg))
    payload.append(jpeg)
  header = json.dumps({'updated': updated, 'cameras': metadata}, separators=(',', ':'), allow_nan=False).encode()
  if not 1 <= len(payload) <= 2 or len(header) > _MAX_CAMERA_HEADER:
    raise ValueError('Invalid camera metadata')
  return b''.join([_CAMERA_HEADER.pack(_CAMERA_MAGIC, len(header)), header, *payload])


def read_camera(path, *, road=False):
  with path.open('rb') as stream:
    data = stream.read(65537)
  if not data.startswith(_CAMERA_MAGIC):
    if len(data) > 65536:
      raise ValueError('Oversized legacy preview')
    return json.loads(data)
  if not _CAMERA_HEADER.size < len(data) <= _MAX_CAMERA:
    raise ValueError('Invalid camera size')
  _, n = _CAMERA_HEADER.unpack_from(data)
  offset = _CAMERA_HEADER.size + n
  if not 0 < n <= _MAX_CAMERA_HEADER or offset >= len(data):
    raise ValueError('Invalid camera header')
  doc = json.loads(data[_CAMERA_HEADER.size:offset])
  frames = doc['cameras']
  if not isinstance(frames, dict) or not 1 <= len(frames) <= 2 or (road and set(frames) != {'road'}):
    raise ValueError('Invalid camera set')
  for name, frame in frames.items():
    size = frame['jpeg']
    if name not in _CAMERA_NAMES or type(size) is not int or not 0 < size <= _MAX_JPEG or offset + size > len(data):
      raise ValueError('Invalid JPEG extent')
    frame['jpeg'] = data[offset:offset+size]
    offset += size
  if offset != len(data):
    raise ValueError('Trailing camera bytes')
  return frames['road'] if road else doc


class CameraPublisher:
  def __init__(self, only_wide=False, *, dual=False, switchable=False):
    self.path = Path(f'/dev/shm/carrot-jetlink-cameras-{os.getpid()}.json')
    self.road_tag = self.road_cache = None
    self.process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--publish', str(self.path),
                                    *(['--switchable'] if switchable else []),
                                    *(['--raw-frames'] if switchable and os.getenv('N16_LEGACY_CAMERA_JSON') != '1' else []),
                                    *(['--dual'] if dual else ['--wide'] if only_wide else [])],
                                    stdin=subprocess.PIPE if switchable else subprocess.DEVNULL, stdout=subprocess.DEVNULL)

  def set_dual(self, enabled, *, wide_640=False):
    # Only the auxiliary preview worker reads this private one-byte command.
    self.process.stdin.write(bytes([ord('0') + int(enabled) + 2 * int(wide_640)]))
    self.process.stdin.flush()

  def set_display(self, *, wide_640=False, smooth=False):
    # Wide stays primary. In this mode a missing road image never holds it.
    self.process.stdin.write(bytes([ord('4') + int(wide_640) + 2 * int(smooth)]))
    self.process.stdin.flush()

  def set_stream(self, *, dual, viewing, wide_640, detail=False, center=False):
    # Separate latest-image mailbox. In dual mode the very same JPEG is
    # also offered to the unmodified strict camera pairing window.
    if center and dual and wide_640:
      command = b'H' if detail else b'G'
    else:
      code = ord('E' if dual and detail else 'C' if dual else 'A' if viewing else '8')
      command = bytes([code + int(wide_640)])
    self.process.stdin.write(command)
    self.process.stdin.flush()

  def latest_center(self, wide):
    try:
      with self.path.with_suffix('.center').open('rb') as f:
        crop = json.loads(f.read(16640))
      if (crop['frame'] == wide['frame'] and crop['capture_ns'] == wide['capture_ns']
          and isinstance(crop['jpeg'], str) and 0 < len(crop['jpeg']) <= 16384):
        return crop
    except (OSError, ValueError, TypeError, KeyError):
      pass
    return None

  def latest_detail(self, index):
    if index % 4:
      return None
    try:
      with self.path.with_suffix('.detail').open('rb') as f:
        value = json.loads(f.read(17000))
      if isinstance(value, dict) and value.get('frame') == index:
        return value
    except (OSError, ValueError):
      pass
    return None

  @property
  def latest_road(self):
    path = self.path.with_suffix('.road')
    try:
      info = path.stat()
      tag = (info.st_ino, info.st_mtime_ns)
      if tag != self.road_tag:
        self.road_cache = read_camera(path, road=True)
        self.road_tag = tag
      return self.road_cache
    except (OSError, ValueError):
      return None

  @property
  def latest(self):
    try:
      data = read_camera(self.path)
      if 0 <= time.monotonic() - data['updated'] < .3:
        return data['cameras']
    except (OSError, ValueError, KeyError):
      pass
    return {}

  @staticmethod
  def run(path, only_wide=False, *, dual=False, switchable=False, raw_frames=False):
    from msgq.visionipc import VisionIpcClient, VisionStreamType
    from openpilot.common.display_scheduling import DisplayScheduler
    from openpilot.common.params import Params
    # JPEG and VisionIPC run outside the inference owner's GIL. A low-priority
    # Python thread can otherwise hold that GIL while it is descheduled.
    ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0)
    if os.getppid() == 1:
      return
    raw_frames = switchable and raw_frames
    detector = only_wide or dual or switchable
    wide_640 = False
    if switchable:
      os.set_blocking(0, False)
    pair = PreviewPair(independent=switchable) if dual else None
    display = smooth = stream = detail = center = False
    native = None
    samples = {}
    scheduler = DisplayScheduler(3 if detector else 7, enabled=True, include_little=detector)
    params = Params()
    clients = {name: VisionIpcClient('camerad', stream, conflate=True) for name, stream in (
      ('road', VisionStreamType.VISION_STREAM_ROAD), ('wide', VisionStreamType.VISION_STREAM_WIDE_ROAD))}
    if only_wide and not dual and not switchable:
      clients.pop('road')
    while True:
      start = time.monotonic()
      if switchable:
        # Keep wide connected and discard the old pairing window on a mode
        # change. Never wait for an instruction in the camera loop.
        command = sys.stdin.buffer.read1(4096)
        if command:
          mode = command[-1:]
          center = mode in (b'G', b'H')
          native = None
          detail = mode in (b'E', b'F', b'H')
          samples.clear()
          stream = center or detail or mode in (b'8', b'9', b'A', b'B', b'C', b'D')
          dual = center or detail or mode in (b'1', b'3', b'C', b'D')
          wide_640 = center or mode in (b'2', b'3', b'5', b'7', b'9', b'B', b'D', b'F')
          smooth = mode in (b'6', b'7', b'A', b'B')
          display = not stream and mode in (b'4', b'5', b'6', b'7')
          pair = PreviewPair(independent=not stream) if dual else None
      scheduler.update(params.get_bool('IsOnroad'))
      result = {}
      # Road often becomes readable while encoding wide. Poll it once at
      # that point, before the pair's 12 ms window can expire on this pass.
      # Both reads stay nonblocking, including when wide is absent.
      streams = ('wide', 'road') if display or stream else clients.keys()
      for name in streams:
        client = clients[name]
        if switchable and name == 'road' and not dual and not display and not stream:
          continue
        if display and name == 'road' and ('wide' not in result or (not smooth and result['wide']['frame'] % 4)):
          continue
        try:
          if not client.is_connected() and not client.connect(False):
            continue
          frame = client.recv(timeout_ms=0)
          if frame is not None:
            if stream and name == 'road' and not dual and not smooth and client.frame_id % 4:
              continue  # Skip the copy, colour conversion and JPEG at the source.
            key = name
            if display and name == 'road' and (client.frame_id != result['wide']['frame'] or
                abs(client.timestamp_eof - result['wide']['capture_ns']) > 8_000_000):
              if not smooth or not nearby_road(result['wide'], {'frame': client.frame_id, 'capture_ns': client.timestamp_eof}):
                continue
              key = 'road_preview'
            size = WIDE_SIZE if name == 'wide' and wide_640 else (WIDTH, HEIGHT)
            sampled = time.monotonic()
            preview = preview_nv12(frame, size, focus=True) if size == WIDE_SIZE else preview_nv12(frame, size)
            jpeg = jpeg_preview(preview, size)
            result[key] = {'width': size[0], 'height': size[1], 'frame': client.frame_id,
                           'time': sampled,
                           'source_width': int(frame.width), 'source_height': int(frame.height),
                           'capture_time': client.timestamp_eof / 1e9, 'jpeg': jpeg if raw_frames else base64.b64encode(jpeg).decode()}
            if detector:
              result[key]['capture_ns'] = int(client.timestamp_eof)
            if center and key == 'wide':
              native = (client.frame_id, int(client.timestamp_eof), center_pixels(frame))
            if detail and client.frame_id % 4 == 0:
              pixels = detail_pixels(frame, name)
              if pixels is not None:
                samples[name] = (int(client.timestamp_eof), pixels)
        except Exception:
          continue  # Missing previews never affect inference or vehicle state.
      road = result.get('road') if stream else None
      if road and not dual:
        result.pop('road')
      if pair:
        result = pair.push(result, time.monotonic())
      if result or not detector:
        temporary = path.with_suffix('.tmp')
        if raw_frames:
          temporary.write_bytes(camera_bytes(result, time.monotonic()))
        else:
          temporary.write_text(json.dumps({'updated': time.monotonic(), 'cameras': result}))
        os.replace(temporary, path)
      if road:
        # No wide frame, matching ID or pending-pair timeout is required.
        # A display write must never prevent publication of a driving pair.
        try:
          temporary = path.with_suffix('.road-tmp')
          if raw_frames:
            temporary.write_bytes(camera_bytes({'road': road}, time.monotonic()))
          else:
            temporary.write_text(json.dumps(road, separators=(',', ':')))
          os.replace(temporary, path.with_suffix('.road'))
        except OSError:
          pass
      if center and result and native:
        try:
          publish_center(path, result.get('wide'), native)
        except (OSError, ValueError, TypeError, KeyError):
          pass
        native = None
      if detail and samples and result and 'road' in result:
        try:
          publish_detail(path, result, samples)
        except (OSError, ValueError, TypeError, KeyError):
          pass
        samples.clear()
      # Poll cheaply between wide frames. An empty poll cannot erase the last
      # capture; its original timestamp and the 300 ms reader bound stay intact.
      time.sleep(max(0, start + (.004 if dual else .01 if detector else .1) - time.monotonic()))

  def close(self):
    self.process.terminate()
    try:
      self.process.wait(timeout=1)
    except subprocess.TimeoutExpired:
      self.process.kill()
      self.process.wait(timeout=1)
    if self.process.stdin:
      self.process.stdin.close()
    self.path.unlink(missing_ok=True)
    self.path.with_suffix('.tmp').unlink(missing_ok=True)
    self.path.with_suffix('.road').unlink(missing_ok=True)
    self.path.with_suffix('.road-tmp').unlink(missing_ok=True)
    self.path.with_suffix('.detail').unlink(missing_ok=True)
    self.path.with_suffix('.detail-tmp').unlink(missing_ok=True)
    self.path.with_suffix('.center').unlink(missing_ok=True)
    self.path.with_suffix('.center-tmp').unlink(missing_ok=True)


class RemoteRoadCamera:
  def __init__(self):
    self.is_wide = False
    self.texture = None
    self.last_frame = None
    self._display_frame = None
    self._capture_key = self._capture_stamp = None

  @property
  def display_frame(self):
    return self._display_frame

  def select_stream(self, prefer_wide):
    if self.is_wide != prefer_wide:
      self._display_frame = None
    self.is_wide = prefer_wide
    return self.is_wide

  def draw(self, destination):
    from hud_protocol import read_snapshot
    import pyray as rl
    from PIL import Image
    self._display_frame = None
    snapshot = read_snapshot()
    if snapshot is None:
      return False
    received, packet = snapshot
    name = 'wide' if self.is_wide else 'road'
    frame = packet.get('cameras', {}).get(name)
    if frame is None or not 0 <= packet['sent'] - frame['time'] < .3:
      return False
    key = (name, frame['frame'], frame.get('capture_time', frame['time']))
    if key != self.last_frame:
      if (frame['width'], frame['height']) != (WIDTH, HEIGHT):
        return False
      data = base64.b64decode(frame['jpeg'])
      if len(data) > 20 * 1024:
        return False
      with Image.open(BytesIO(data)) as image:
        if image.size != (WIDTH, HEIGHT):
          return False
        rgb = image.convert('RGB').tobytes()
      pointer = rl.ffi.cast('void *', rl.ffi.from_buffer(rgb))
      if self.texture is None:
        self.texture = rl.load_texture_from_image(rl.Image(pointer, WIDTH, HEIGHT, 1, rl.PixelFormat.PIXELFORMAT_UNCOMPRESSED_R8G8B8))
        rl.set_texture_filter(self.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
      else:
        rl.update_texture(self.texture, pointer)
      self.last_frame = key
    self._set_display_frame(frame, packet['sent'], received)
    rl.draw_texture_pro(self.texture, rl.Rectangle(0, 0, WIDTH, HEIGHT), destination, rl.Vector2(0, 0), 0, rl.WHITE)
    return True

  def _set_display_frame(self, frame, sent, received):
    import math
    self._display_frame = None
    try:
      fid, captured = frame['frame'], frame['capture_time']
      width, height = frame['source_width'], frame['source_height']
      now = time.monotonic()
      if (type(fid) is not int or not 0 <= fid < 2**32 or
          type(width) is not int or type(height) is not int or
          not 0 < width <= 4096 or not 0 < height <= 4096 or
          not math.isfinite(captured) or not 0 <= sent - captured <= .35 or
          not 0 <= now - received < .5):
        return
      key = (self.is_wide, fid, captured)
      stamp = received - (sent - captured)
      if key == self._capture_key:
        stamp = min(stamp, self._capture_stamp)
      self._capture_key, self._capture_stamp = key, stamp
      if 0 <= now - stamp <= .35:
        self._display_frame = (fid, stamp, width, height, self.is_wide)
    except (KeyError, ValueError, TypeError, OverflowError):
      pass  # Legacy hosts/previews have no verified capture metadata.

  def close(self):
    self._display_frame = None
    self.last_frame = None
    import pyray as rl
    if self.texture is not None:
      rl.unload_texture(self.texture)
      self.texture = None


if __name__ == '__main__' and len(sys.argv) >= 3 and sys.argv[1] == '--publish':
  CameraPublisher.run(Path(sys.argv[2]), only_wide='--wide' in sys.argv[3:], dual='--dual' in sys.argv[3:],
                      switchable='--switchable' in sys.argv[3:], raw_frames='--raw-frames' in sys.argv[3:])
