"""Read one saved Comma road segment on a PC. Index by camera EOF, never by nominal FPS."""

from __future__ import annotations

import contextlib
import hashlib
import math
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from .snapshot import Hold, _points, driving_health
from .tracking import Lane, project


def digest(path):
  h = hashlib.sha256()
  with path.open('rb') as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
      h.update(chunk)
  return h.hexdigest()


@lru_cache(maxsize=1)
def load_schema(root):
  import capnp

  cereal = root / 'openpilot/cereal'
  car = root / 'opendbc_repo/opendbc/car'
  return capnp.load(str(cereal / 'log.capnp'), imports=[str(p) for p in (cereal, cereal / 'include', car, car / 'include')])


@dataclass(frozen=True)
class Index:
  segment: int
  index: int
  frame: int
  eof: int
  size: int


def validate_index(entries):
  rows = sorted(entries, key=lambda row: row.index)
  if not rows:
    raise ValueError('The selected video has no matching encode index in rlog')
  for i, row in enumerate(rows):
    if row.segment != rows[0].segment or row.index != i or row.eof <= 0 or row.size <= 0:
      raise ValueError('Incomplete, repeated or mixed segment index')
    if i and (row.frame <= rows[i - 1].frame or row.eof <= rows[i - 1].eof):
      raise ValueError('Non-monotonic road frame ID or timestamp')
  return rows


@dataclass(frozen=True)
class Scene:
  lane: Lane | None
  hold: str | None
  speed: float | None = None
  yaw_rate: float | None = None
  model_age_ms: float | None = None


def _model(v):
  if len(v.laneLines) != 4 or len(v.laneLineProbs) != 4:
    return None
  return {
    'timestampEof': v.timestampEof,
    'frameAge': v.frameAge,
    'frameDropPerc': v.frameDropPerc,
    'modelExecutionTime': v.modelExecutionTime,
    'laneChangeState': str(v.meta.laneChangeState),
    'laneLines': [{}, _points(v.laneLines[1]), _points(v.laneLines[2]), {}],
    'laneLineProbs': list(v.laneLineProbs),
    'position': _points(v.position),
  }


# Reference times are local Comma monotonic nanoseconds. Never impute a missing frame.
class Recording:
  def __init__(self, events, low_res):
    self.series = defaultdict(list)
    self.frames = defaultdict(dict)
    index = []
    self.low_res = low_res
    selected = 'qRoadEncodeIdx' if low_res else 'roadEncodeIdx'
    for event in events:
      name = event.which()
      if name not in (selected, 'roadCameraState', 'cameraOdometry', 'modelV2', 'carState', 'selfdriveState', 'livePose', 'liveCalibration'):
        continue
      v = getattr(event, name)
      stamp = event.logMonoTime
      if name == selected:
        if not event.valid or str(v.type) != ('qcameraH264' if low_res else 'fullHEVC'):
          raise ValueError('Wrong or invalid encode index')
        index.append(Index(v.segmentNum, v.segmentId, v.frameId, v.timestampEof, v.len))
      elif name in ('roadCameraState', 'cameraOdometry', 'modelV2'):
        values = self.frames[name]
        payload = None
        if event.valid and v.frameId not in values:
          if name == 'roadCameraState':
            payload = (str(v.sensor), v.timestampEof)
          elif name == 'cameraOdometry':
            payload = {}
          else:
            with contextlib.suppress(Hold):
              payload = _model(v)
        values[v.frameId] = stamp, payload
      else:
        payload = None
        if event.valid:
          if name == 'liveCalibration':
            payload = {'calStatus': str(v.calStatus), 'rpyCalib': list(v.rpyCalib)}
          elif name == 'carState':
            payload = {
              'speed': v.vEgo,
              'yaw': v.yawRate,
              'steer': v.steeringAngleDeg,
              'valid': v.canValid and not v.canTimeout,
              'blinker': v.leftBlinker or v.rightBlinker,
            }
          elif name == 'selfdriveState':
            payload = {'alertStatus': str(v.alertStatus), 'alertType': str(v.alertType)}
          else:
            payload = {'inputsOK': v.inputsOK, 'posenetOK': v.posenetOK, 'sensorsOK': v.sensorsOK}
        self.series[name].append((stamp, payload))
    self.index = validate_index(index)
    for rows in self.series.values():
      rows.sort(key=lambda pair: pair[0])
    sensors = {data[0] for _, data in self.frames['roadCameraState'].values() if data is not None}
    if len(sensors) != 1:
      raise ValueError('Missing or ambiguous road sensor')
    self.sensor = sensors.pop()
    self.shape = {'ar0231': (1928, 1208), 'ox03c10': (1928, 1208), 'os04c10': (1344, 760)}.get(self.sensor)
    if self.shape is None:
      raise ValueError('Unknown road sensor')

  def _latest(self, name, stamp, age_ns=150_000_000):
    rows = self.series[name]
    i = bisect_right(rows, stamp, key=lambda pair: pair[0]) - 1
    if i < 0 or stamp - rows[i][0] > age_ns or rows[i][1] is None:
      raise Hold(name + '_missing_or_stale')
    return rows[i][1]

  def _at(self, name, frame):
    value = self.frames[name].get(frame)
    if value is None or value[1] is None:
      raise Hold(name + '_missing_or_invalid')
    return value

  def scene(self, row):
    speed = yaw = age = None
    try:
      _, (sensor, eof) = self._at('roadCameraState', row.frame)
      stamp, model = self._at('modelV2', row.frame)
      if eof != row.eof or model['timestampEof'] != row.eof:
        raise Hold('frame_mismatch')
      age = (stamp - eof) / 1e6
      if not 0 <= age < 165:
        raise Hold('stale_model')
      state = self._latest('carState', eof)
      if not state['valid'] or not all(math.isfinite(state[k]) for k in ('speed', 'yaw', 'steer')):
        raise Hold('invalid_ego_motion')
      speed, yaw = state['speed'], state['yaw']

      def get(key):
        if key == 'modelV2':
          return model
        if key == 'cameraOdometry':
          return self._at(key, row.frame)[1]
        return self._latest(key, stamp)

      driving_health(get)
      if state['blinker'] or model['laneChangeState'] != 'off':
        raise Hold('ego_lane_change')
      if abs(yaw) >= 0.14 or abs(state['steer']) >= 20:
        raise Hold('ego_turn')
      calibration = self._latest('liveCalibration', eof, 720_000_000)
      if len(calibration['rpyCalib']) != 3 or calibration['calStatus'] != 'calibrated':
        raise Hold('uncalibrated')
      lane = project(model, calibration, sensor, self.shape)
      if lane is None:
        raise Hold('lane_unavailable')
      return Scene(lane, None, speed, yaw, age)
    except Hold as exc:
      return Scene(None, str(exc), speed, yaw, age)

  @classmethod
  def read(cls, path, low_res, root):
    import zstandard

    schema = load_schema(root)
    with path.open('rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as reader:
      raw = reader.read(384 * 1024**2 + 1)
    if len(raw) > 384 * 1024**2:
      raise ValueError('Expected a single rlog segment')
    return cls(schema.Event.read_multiple_bytes(raw), low_res)


def check_picture(row, frame, recording):
  if frame.is_corrupt:
    raise ValueError(f'Corrupt picture at index {row.index}')
  w, h = recording.shape
  if recording.low_res:
    if frame.pts is None or not frame.time_base:
      raise ValueError('Missing qcamera timestamp')
    # MPEG-TS wraps every 2**33 ticks. Comma writes the source EOF to PTS.
    delta = round(frame.pts * float(frame.time_base) * 90000) - round(row.eof * 9 / 100000)
    if abs((delta + 2**32) % 2**33 - 2**32) > 2:
      raise ValueError(f'Video/rlog timestamps disagree at index {row.index}')
    if abs(frame.width / frame.height - w / h) > 0.012:
      raise ValueError('Unverified qcamera aspect ratio')
  elif (frame.width, frame.height) != recording.shape:
    raise ValueError('Full road resolution differs from sensor')


def pictures(video, recording):
  """Decode every picture, including frames skipped by an inference stride."""
  import av

  rows = recording.index
  with av.open(str(video)) as container:
    (stream,) = container.streams.video
    n = packets = 0
    for packet in container.demux(stream):
      if packet.size:
        if packet.is_corrupt or packets >= len(rows):
          raise ValueError('Invalid packet or wrong segment length')
        # Raw Comma HEVC has no container timestamp. Check actual encoded sizes.
        # IDR access units can also contain VPS, SPS and PPS before the payload.
        if not recording.low_res:
          diff = packet.size - rows[packets].size
          if diff and not (packet.is_keyframe and 0 < diff <= 4096):
            raise ValueError(f'HEVC packet length mismatch at index {packets}')
        packets += 1
      for frame in packet.decode():
        if n >= len(rows):
          raise ValueError('Video has more pictures than rlog')
        check_picture(rows[n], frame, recording)
        yield rows[n], frame
        n += 1
    if n != len(rows) or packets != n:
      raise ValueError(f'Incomplete segment: {n} frames, {packets} packets, {len(rows)} log entries')
