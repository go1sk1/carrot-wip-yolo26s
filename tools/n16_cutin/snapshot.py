"""Read the existing, atomically replaced Jetlink HUD packet. Never start a camera, USB worker or publisher."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import math
from pathlib import Path
import struct
import time

from .longitudinal import Motion, changing_course
from .tracking import EgoPath, VirtualPath, project
from .wire import BINARY_V1, MODEL_SECONDS, NativeBlob, decode_snapshot, supported

HUD = Path('/dev/shm/carrot-jetlink-hud.packet')
HEADER = struct.Struct('<d')
MAX_BYTES = 512 * 1024
MAX_RESULT = 0.200
MAX_INPUT = 0.150
SD_SIZE = (384, 240)
WIDE_SIZE = (640, 400)
# Half-open interval in the full wide JPEG. Keep both pipelines on the same rows.
WIDE_TOP_PERCENT, WIDE_END_PERCENT = 12, 60
OPTIONAL_LIMIT_MS = 45.0


def screen_timing(values, session):
  """Page-local draw counters. No cross-clock subtraction or control inputs."""
  def valid(x):
    return type(x) is int and 0 <= x < 2**32

  if not isinstance(values, list) or len(values) != 7 or not all(map(valid, values[:3])):
    return None
  suffix, group, sampled, *rows = values
  if not isinstance(session, str) or len(session) != 32 or session[-8:] != f'{suffix:08x}':
    return None
  info = {'group': group, 'sample_ms': sampled}
  for i, name in enumerate(('wide', 'wide_exact', 'road', 'road_exact')):
    row = rows[i]
    if row is None:
      continue
    if not isinstance(row, list) or len(row) != 5 or not all(map(valid, row)):
      return None
    frame, at, count, gaps, peak = row
    if not frame or at > sampled or peak > at or gaps >= count:
      return None
    if i % 2 and (not rows[i - 1] or frame > rows[i - 1][0] or count > rows[i - 1][2]):
      return None
    info[name] = row
  if not any(row and sampled - row[1] < 2000 for row in rows[::2]):
    return None
  return info


def wide_band(height):
  return (height * WIDE_TOP_PERCENT + 50) // 100, (height * WIDE_END_PERCENT + 50) // 100


def camera_size(frame, camera):
  size = (frame.get('width'), frame.get('height'))
  return size if size == SD_SIZE or (camera == 'wide' and size == WIDE_SIZE) else None


class Hold(ValueError):
  """Input is missing, invalid, expensive or too old."""


def read_packet(path=HUD):
  try:
    with path.open('rb') as f:
      data = f.read(HEADER.size + MAX_BYTES + 1)
  except FileNotFoundError:
    raise Hold('no_hud') from None
  if not HEADER.size < len(data) <= MAX_BYTES + HEADER.size:
    raise Hold('packet_size')
  (received,) = HEADER.unpack_from(data)
  if not 0 <= time.monotonic() - received < MAX_RESULT:
    raise Hold('hud_expired')
  body = data[HEADER.size :]
  if body.startswith(BINARY_V1):
    raw = decode_snapshot(body, native=True)['snapshot']
  else:
    raw = json.loads(body)
  if raw['version'] != 1:
    raise Hold('hud_version')
  return received, raw


def input_bytes(field):
  # Legacy callers can supply base64 as str or bytes. Only fields tagged
  # by the bounded binary decoder have already been unpacked.
  return field if isinstance(field, NativeBlob) else base64.b64decode(field, validate=True)


class Events:
  # Avoid expanding unneeded arrays, including full model predictions, into
  # Python objects on the same CPU as Jetlink.
  FIELDS = {
    'livePose': ('inputsOK', 'posenetOK', 'sensorsOK'),
    'cameraOdometry': (),
    'carState': (
      'vEgo',
      'aEgo',
      'brakePressed',
      'gasPressed',
      'steeringPressed',
      'gearShifter',
      'canValid',
      'canTimeout',
      'leftBlinker',
      'rightBlinker',
      'yawRate',
      'steeringAngleDeg',
    ),
    'selfdriveState': ('active', 'enabled', 'alertStatus', 'alertType'),
    'controlsState': ('longControlState', 'forceDecel'),
    'carControl': ('longActive',),
    'longitudinalPlan': ('aTarget', 'tFollow', 'shouldStop', 'vTargetNow', 'jTargetNow'),
    'roadCameraState': ('frameId', 'sensor', 'timestampEof'),
    'wideRoadCameraState': ('frameId', 'sensor', 'timestampEof'),
    'liveCalibration': ('calStatus',),
    'modelV2': ('frameId', 'timestampEof', 'modelExecutionTime', 'frameDropPerc', 'frameAge'),
  }
  ENUMS = frozenset(('gearShifter', 'alertStatus', 'longControlState', 'sensor', 'calStatus'))

  def __init__(self, schema, raw):
    self.schema = schema
    self.raw = raw
    self.sent = float(raw['sent'])
    self.cache = {}

  def get(self, name, limit=0.16):
    if not (self.raw['alive'].get(name) is True and self.raw['valid'].get(name) is True):
      raise Hold(name + '_invalid')
    mono = self.raw['mono'][name]
    if type(mono) is not int or mono <= 0 or not -0.025 <= self.sent - mono * 1e-9 < limit:
      raise Hold(name + '_stale')
    if name in self.cache:
      return self.cache[name]
    payload = input_bytes(self.raw['events'][name])
    if not 0 < len(payload) <= 131072:
      raise Hold('event_size')
    with self.schema.Event.from_bytes(payload, traversal_limit_in_words=65536, nesting_limit=32) as msg:
      if msg.which() != name or not msg.valid or msg.logMonoTime != mono:
        raise Hold(name + '_mismatch')
      v = getattr(msg, name)
      result = {k: str(getattr(v, k)) if k in self.ENUMS else getattr(v, k) for k in self.FIELDS[name]}
      if name == 'carState':
        result['cruiseState'] = {'enabled': v.cruiseState.enabled}
        # Blind spot bits add context, never a range or a brake request.
        result.update(leftBlindspot=getattr(v, 'leftBlindspot', None), rightBlindspot=getattr(v, 'rightBlindspot', None))
      elif name == 'livePose':
        angular = v.angularVelocityDevice
        if angular.valid and 0 < angular.zStd <= .04:
          result['yaw'] = angular.z
      elif name == 'liveCalibration':
        result.update(rpyCalib=list(v.rpyCalib), wideFromDeviceEuler=list(v.wideFromDeviceEuler),
                      height=list(v.height) if len(v.height) == 1 else [])
      elif name == 'modelV2':
        # Some signed Jetson hosts predate the custom cereal field. The
        # relay includes the actual model owner in its authenticated packet.
        # An explicitly empty or conflicting native field still vetoes use.
        owner = getattr(v.meta, 'cutinModelSha256', self.raw.get('driving_model'))
        result['meta'] = {'laneChangeState': str(v.meta.laneChangeState), 'cutinModelSha256': owner}
        # Only the current lead. The other heads predict future lead
        # identity and cannot corroborate an actual path intrusion.
        if len(v.leadsV3) == 3:
          lead = v.leadsV3[0]
          fields = (lead.x, lead.y, lead.v, lead.xStd, lead.yStd, lead.vStd)
          if (lead.probTime == 0 and .70 <= lead.prob <= 1 and len(lead.t) == 6
              and lead.t[0] == 0 and all(len(a) == 6 for a in fields)):
            result['current_lead'] = tuple(a[0] for a in fields)
        counts = len(v.laneLines), len(v.laneLineProbs)
        if counts not in ((4, 4), (0, 0)):
          # Keep timing and the turn veto for the independent viewer. Never
          # cache an incomplete model as a valid driving event.
          self.timing_only = result
          raise Hold('lane_unavailable')
        position = _points(v.position)
        for key in ('t', 'yStd'):
          values = getattr(v.position, key)
          position[key] = list(values) if len(values) <= 33 else []
        if counts == (0, 0) and not all(position.values()):
          self.timing_only = result
          raise Hold('lane_unavailable')
        result.update(
          laneLineProbs=list(v.laneLineProbs),
          laneLines=[{}, _points(v.laneLines[1]), _points(v.laneLines[2]), {}] if counts == (4, 4) else [],
          position=position,
        )
      self.cache[name] = result
      return result


def _points(line):
  if max(len(line.x), len(line.y), len(line.z)) > 33:
    raise Hold('invalid_polyline')
  return {'x': list(line.x), 'y': list(line.y), 'z': list(line.z)}


@dataclass
class Sample:
  frame: int
  source_ns: int
  model_ns: int
  arrival: float
  sent: float
  transport_excess: float
  jpeg: bytes
  lane: object
  ego_change: bool
  cruise: bool
  motion: Motion
  model_ms: float
  camera: str = 'road'
  shape: tuple = ()
  wide_rotation: tuple = ()
  strength: int = 0
  preview_size: tuple = SD_SIZE
  ego_path: EgoPath | None = None
  motion_path: EgoPath | None = None

  def age(self, now):
    # Both differences use a single clock. transport_excess includes the
    # relay queue and the estimated return path, never a new capture time.
    return self.sent - self.source_ns * 1e-9 + now - self.arrival + self.transport_excess


def driving_health(get):
  pose = get('livePose')
  if any(pose.get(k) is not True for k in ('inputsOK', 'posenetOK', 'sensorsOK')):
    raise Hold('pose_unhealthy')
  get('cameraOdometry')
  sd = get('selfdriveState')
  if sd.get('alertStatus') in ('critical', 'userPrompt') or str(sd.get('alertType', '')).endswith(('/softDisable', '/immediateDisable', '/warningImmediate')):
    raise Hold('driving_warning')
  model = get('modelV2')
  # Preserve the stock 20 Hz budget; monitor execution time and dropped
  # camera frames even when a pose error has not yet been reported.
  if not (0 < model['modelExecutionTime'] < MODEL_SECONDS and 0 <= model['frameDropPerc'] < 1.0 and model['frameAge'] == 0):
    raise Hold('n16_timing')
  return sd, model


def motion(get, cs, sd):
  # Missing planning data does not prevent visual observation. It disallows
  # the longitudinal calculation. No defaults can grant control authority.
  try:
    plan = get('longitudinalPlan')
    control = get('carControl')
    state = get('controlsState')
  except (Hold, KeyError):
    plan, control, state = {}, {}, {}
  active = (
    sd.get('enabled') is True
    and sd.get('active') is True
    and control.get('longActive') is True
    and state.get('longControlState') in ('pid', 'stopping', 'starting')
  )
  override = any(cs.get(key) is not False for key in ('brakePressed', 'gasPressed', 'steeringPressed'))
  return Motion(
    cs['vEgo'],
    cs['aEgo'],
    plan.get('aTarget'),
    plan.get('tFollow'),
    active,
    override,
    cs.get('gearShifter'),
    cs.get('canValid') is True and not cs.get('canTimeout', True) and state.get('forceDecel') is False and plan.get('shouldStop') is False,
    native_speed=plan.get('vTargetNow'),
    native_jerk=plan.get('jTargetNow'),
  )


def ego_changing(cs, model):
  return changing_course(cs.get('leftBlinker'), cs.get('rightBlinker'), model.get('meta', {}).get('laneChangeState'),
                         cs['yawRate'], cs['steeringAngleDeg'])


def check_alignment(sent, capture, frame, model, camera):
  if (
    not 0 <= sent - model['timestampEof'] * 1e-9 <= 0.165
    or abs(model['timestampEof'] * 1e-9 - capture) > 0.106
    or abs(model['frameId'] - frame) > 2
    or abs(camera['timestampEof'] * 1e-9 - capture) > 0.106
    or abs(camera['frameId'] - frame) > 2
  ):
    raise Hold('unaligned')


def camera_payload(cam, capture):
  jpeg = input_bytes(cam['jpeg'])
  if not 0 < len(jpeg) <= 20480:
    raise Hold('jpeg_size')
  capture_ns = cam.get('capture_ns', round(capture * 1e9))
  if type(capture_ns) is not int or abs(capture_ns - capture * 1e9) > 2:
    raise Hold('camera_timestamp')
  return jpeg, capture_ns


def wide_result(observer, session, now):
  """Only the current authenticated stream may use a lane-free display result."""
  wide = observer.get('wide_display')
  if (session and observer.get('state') == 'lane_unavailable' and isinstance(wide, dict)
      and wide.get('display_only') is True and wide.get('session') == session
      and type(wide.get('received')) in (float, int) and type(observer.get('updated')) in (float, int)
      and 0 <= now - wide.get('received', -1.) < MAX_RESULT
      and 0 <= now - observer.get('updated', -1.) < MAX_RESULT):
    return wide
  return None


def transport_bounds(link, sent, received):
  """Bound send-to-arrival time using this authenticated exchange only."""
  # The relay samples its boot clock after the request, under the same
  # lock as snapshot selection. A response cannot take longer to return
  # than the entire request/response on the receiver's own clock.
  if (not isinstance(link, dict) or link.get('received') != received
      or not isinstance(link.get('session'), str) or len(link['session']) != 32
      or type(link.get('now_ns')) is not int or link['now_ns'] <= 0
      or type(link.get('roundtrip_ms')) not in (int, float) or not 0 <= link['roundtrip_ms'] < 70):
    return None
  queued = link['now_ns'] * 1e-9 - sent
  if not 0 <= queued < MAX_RESULT:
    return None
  return queued, queued + link['roundtrip_ms'] * .001


class Input:
  def __init__(self, schema, camera='road'):
    if camera not in ('road', 'wide'):
      raise ValueError('unknown camera')
    self.camera = camera
    self.schema = schema
    self.last_offset = None
    self.last_sent = 0.0
    self.last_arrival = 0.0
    self.timing = None
    self.previous = None
    self.virtual = VirtualPath()

  def sample(self, received, data, now, *, events=None):
    self.timing = None
    events = events or Events(self.schema, data)
    sent = events.sent
    if not math.isfinite(sent) or not 0 <= now - received < MAX_INPUT:
      raise Hold('hud_expired')
    offset = received - sent
    if self.last_offset is None or sent < self.last_sent or received - self.last_arrival > 0.5:
      self.last_offset = offset
      self.previous = None
      self.virtual = VirtualPath()
    self.last_sent, self.last_arrival = sent, received
    self.last_offset = min(self.last_offset, offset)
    extra = offset - self.last_offset
    cam = data.get('cameras', {}).get(self.camera)
    if not cam:
      raise Hold('no_' + self.camera + '_preview')
    capture = float(cam['capture_time'])
    # Neither a long-running offset minimum (clock drift) nor a fresh
    # reconnect (no history) can move a packet outside its measured bounds.
    # Legacy HUD snapshots have no such proof. Keep their original estimate.
    bounds = transport_bounds(data.get('cutin_link'), sent, received)
    if bounds is not None and math.isfinite(capture):
      queued, upper = bounds
      history = extra
      extra = max(queued, min(history, upper))
      self.timing = {
        'source_ms': round((sent - capture) * 1000, 2),
        'queue_ms': round(queued * 1000, 2),
        'roundtrip_ms': round((upper - queued) * 1000, 2),
        'local_ms': round((now - received) * 1000, 2),
        'offset_over_ms': round(max(0., history - upper) * 1000, 2),
        'input_ms': round((sent - capture + now - received + extra) * 1000, 2),
      }
    if not 0 <= sent - capture or not 0 <= sent - capture + now - received + extra < MAX_INPUT:
      raise Hold('camera_stale')
    frame = cam['frame']
    size = camera_size(cam, self.camera)
    if type(frame) is not int or not 0 < frame < 2**32 or size is None:
      raise Hold('camera_shape')
    sd, model = driving_health(events.get)
    cs = events.get('carState')
    wide = self.camera == 'wide'
    camera = events.get('wideRoadCameraState' if wide else 'roadCameraState')
    check_alignment(sent, capture, frame, model, camera)
    if self.previous is not None:
      last_frame, last_ts = self.previous
      if frame <= last_frame or capture <= last_ts:
        raise Hold('repeated_frame')
    self.previous = frame, capture
    calibration = events.get('liveCalibration', 0.72)
    shape = cam['source_width'], cam['source_height']
    lane = project(model, calibration, camera['sensor'], shape, wide)
    ego = ego_changing(cs, model)
    # Both cameras must use the same model history and width, even if the
    # optional road worker only runs on a subset of the selected frames.
    if not hasattr(events, 'path_history'):
      link = data.get('cutin_link', {})
      stream = link.get('session'), link.get('model'), camera['sensor'], shape
      self.virtual.update(model, calibration, stream, ego, needed=False)
      events.path_history = self.virtual
    virtual = None
    if lane is None:
      if not hasattr(events, 'corridor'):
        events.corridor = events.path_history.corridor()
      if events.corridor:
        virtual = events.corridor.project(calibration, camera['sensor'], shape, wide)
    # The primary motion track runs on the same measured boxes even when
    # paint is visible. Confidence changes do not reset this independent
    # history. A turn/override changes its stream and grants observation only.
    path = car = None
    link = data.get('cutin_link', {})
    session, identity = link.get('session'), link.get('model')
    if (wide and size == WIDE_SIZE and sd.get('alertStatus') == 'normal' and data.get('n16_ready') is True
        and data.get('preview_only') is False and isinstance(session, str) and len(session) == 32
        and supported(identity) and data.get('driving_model') == identity == model.get('meta', {}).get('cutinModelSha256')
        and abs(frame - model['frameId']) <= 1 and abs(model['timestampEof'] * 1e-9 - capture) < .060
        and 0 <= link.get('roundtrip_ms', -1) < 18 and 0 <= link.get('now_ns', 0) * 1e-9 - capture < MAX_INPUT
        and abs(cs['steeringAngleDeg']) < 20.):
      car = motion(events.get, cs, sd)
      if car.healthy and car.gear in ('drive', 'low', 'sport', 'eco'):
        stream = (session, identity, camera['sensor'], shape, car.active, data.get('dual_camera'), ego, car.override)
        path = EgoPath.create(stream, calibration, cs, events.get('livePose'), model, events.path_history.width)
      if path is not None:
        # Include the complete request budget in every motion exposure.
        upper = max(extra, link['now_ns'] * 1e-9 - sent + link['roundtrip_ms'] * .001)
        if sent - capture + now - received + upper >= MAX_INPUT:
          if lane is None and virtual is None:
            raise Hold('camera_stale')
          path = None
        else:
          extra = upper
    if lane is None and virtual is None and path is None:
      raise Hold('lane_unavailable')
    jpeg, capture_ns = camera_payload(cam, capture)
    return Sample(
      frame,
      capture_ns,
      model['timestampEof'],
      received,
      sent,
      extra,
      jpeg,
      lane or virtual,
      ego,
      bool(cs['cruiseState']['enabled'] or sd['enabled']),
      car or motion(events.get, cs, sd),
      model['modelExecutionTime'] * 1e3,
      self.camera,
      (cam['source_width'], cam['source_height']),
      tuple(calibration.get('wideFromDeviceEuler', ())) if wide else (),
      strength=data.get('cutin_link', {}).get('strength', 0),
      preview_size=size,
      ego_path=path if lane is None and virtual is None else None,
      motion_path=path,
    )
