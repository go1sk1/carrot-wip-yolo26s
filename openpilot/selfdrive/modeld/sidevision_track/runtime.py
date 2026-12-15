"""Small local files shared by the web ingress, modeld and the track-session CLI."""
from collections import OrderedDict
from dataclasses import dataclass
import errno
import hashlib
import json
import math
import os
import re
from pathlib import Path
import stat
import struct
import time

CONFIG = Path('/data/sidevision-track/config.json')
RUNTIME = Path('/dev/shm/sidevision-track')
SCHEMA = 'sidevision-track-observation-v1'
HEX_256 = re.compile(r'[0-9a-f]{64}')
MAX_BYTES = 32768
MAX_AGE_NS = 200_000_000
MAX_DECEL = .5
MAX_LAT_ACCEL = .15
# Compare against the same Float32 representation as carState.vEgo, including exactly 35 km/h.
UNGUIDED_LINE_MAX_SPEED = struct.unpack('<f', struct.pack('<f', 35 / 3.6))[0]
MIN_GROUND_DISTANCE_M = 3.


def clock_ns():
  if hasattr(time, 'clock_gettime_ns'):
    return time.clock_gettime_ns(getattr(time, 'CLOCK_BOOTTIME', time.CLOCK_MONOTONIC))
  return time.monotonic_ns()


def _snapshot(path, limit, io=os):
  # modeld reads the current arm and observation on every tick. Read each
  # immutable, atomically replaced file from one descriptor, with no path
  # pre-check or buffered stream setup. Never cache across revocation.
  if hasattr(os, 'O_NOFOLLOW'):
    try:
      fd = io.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as exc:
      if exc.errno == errno.ELOOP:
        raise ValueError('symlink_refused') from exc
      raise
    try:
      info = os.fstat(fd)
      if not stat.S_ISREG(info.st_mode):
        raise ValueError('not_regular_file')
      if info.st_size > limit:
        raise ValueError('oversized_file')
      data = io.read(fd, info.st_size + 1)
      if len(data) != info.st_size:
        raise ValueError('incomplete_snapshot')
    finally:
      io.close(fd)
  else:
    path = Path(path)
    if path.is_symlink():
      raise ValueError('symlink_refused')
    with path.open('rb') as stream:
      data = stream.read(limit + 1)
    if len(data) > limit:
      raise ValueError('oversized_file')
  return data


def read_json(path, limit=MAX_BYTES, *, io=os):
  return json.loads(_snapshot(path, limit, io))


def read_observation(runtime, arm, previous=None):
  # A valid commit authorizes exactly one immutable candidate, including a
  # fresh nonce. A partial rollout, interrupted write or mixed pair fails shut.
  commit = read_json(runtime/'commit.json', 512)
  if not isinstance(commit, dict) or commit.get('epoch') != arm['epoch'] or not isinstance(commit.get('sha256'), str):
    raise ValueError('observation_uncommitted')
  data = _snapshot(runtime/'observation.json', MAX_BYTES)
  if hashlib.sha256(data).hexdigest() != commit['sha256']:
    raise ValueError('observation_uncommitted')
  # Only reuse parsing of an identical authenticated snapshot. The arm,
  # bytes, digest, eligibility and deadline are checked on every tick.
  if previous is not None and previous[1] == commit and previous[0]['config_id'] == arm['config_id']:
    return previous
  packet = json.loads(data)
  if (not isinstance(packet, dict) or 'epoch' in packet or packet.get('config_id') != arm['config_id']
      or not isinstance(packet.get('generation'), str) or len(packet['generation']) != 32):
    raise ValueError('session_identity_mismatch')
  packet['epoch'] = arm['epoch']
  return packet, commit


def atomic_json(path, value, *, before_replace=None, seal=False, io=os):
  path = Path(path)
  temporary = path.with_suffix('.pending')
  data = json.dumps(value, allow_nan=False, separators=(',', ':')).encode()
  if seal and len(data) > MAX_BYTES:
    raise ValueError('oversized_file')
  digest = None
  if seal:
    # Keep this bounded digest in the writer's timeslice. Larger updates can
    # drop the GIL, even though the whole candidate is at most 32 KiB.
    sha = hashlib.sha256()
    for start in range(0, len(data), 2047):
      sha.update(data[start:start+2047])
    digest = sha.hexdigest()
  try:
    if before_replace is not None and hasattr(os, 'O_NOFOLLOW'):
      # Only the locked live mailbox supplies a publication deadline. Its
      # parent already holds arm.json. Exclusive creation sets permissions at
      # open, avoids a second lookup and fails closed on a stale staging file.
      fd = io.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
      try:
        if io.write(fd, data) != len(data):
          raise OSError('short_observation_write')
      finally:
        io.close(fd)
    else:
      path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
      with temporary.open('wb') as stream:
        os.chmod(temporary, 0o600)
        stream.write(data)
    if before_replace is not None:
      before_replace()
    if io is os:
      temporary.replace(path)
    else:
      io.replace(temporary, path)
    return digest
  except Exception:
    temporary.unlink(missing_ok=True)
    raise


def configuration(path=CONFIG):
  return validate_configuration(read_json(path, 4096))


def validate_configuration(value):
  if not isinstance(value, dict) or value.get('schema') != 1 or type(value.get('enabled')) is not bool:
    raise ValueError('invalid_configuration')
  token = value.get('token')
  hashes = value.get('perception_sha256')
  if not isinstance(token, str) or not HEX_256.fullmatch(token):
    raise ValueError('invalid_pairing_key')
  if not isinstance(hashes, dict) or set(hashes) not in ({'engine', 'road_engine', 'profile'}, {'engine', 'profile'}):
    raise ValueError('invalid_perception_identity')
  if any(not isinstance(v, str) or not HEX_256.fullmatch(v) for v in hashes.values()):
    raise ValueError('invalid_perception_identity')
  return value


def config_id(config):
  return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def armed(config, arm, now_ns, boot_id):
  valid = (isinstance(arm, dict) and config['enabled'] and arm.get('schema') == 1 and arm.get('boot_id') == boot_id
          and arm.get('config_id') == config_id(config) and isinstance(arm.get('epoch'), str) and len(arm['epoch']) == 32
          and type(arm.get('issued_ns')) is int and 0 <= arm['issued_ns'] <= now_ns and 'expires_ns' in arm)
  if not valid:
    return False
  expiry = arm['expires_ns']
  # Explicit null means a manually ended, boot-bound session. Missing or
  # malformed deadlines must never turn a damaged timed session into one.
  return expiry is None or (type(expiry) is int and now_ns < expiry and arm['issued_ns'] < expiry)


def finite(value):
  return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class SteeringSample:
  session: str
  mono_ns: int
  expiry_ns: int
  curvature: float
  delta: float

  def current(self, session, now_ns, curvature):
    return (self.session == session and self.mono_ns <= now_ns < self.expiry_ns
            and self.curvature * curvature > 0.)


# carState and selfdriveState run at 100 Hz, calibration at 4 Hz. Events
# publish on change plus a 1 Hz heartbeat. Never infer an empty event list.
_STANDALONE_INPUTS = (('carState', 100_000_000), ('selfdriveState', 100_000_000), ('liveCalibration', 300_000_000),
                      ('livePose', MAX_AGE_NS), ('driverMonitoringState', MAX_AGE_NS), ('onroadEvents', 1_500_000_000))


def standalone_lateral_allowed(sm, cs, cc, now_ns):
  """Check the existing lateral controller independently at decision and consumption."""
  sd = sm['selfdriveState']
  if (not cc.latActive or cc.enabled or cc.longActive or sd.active or sd.enabled or str(sd.state) != 'disabled'
      or str(sd.alertStatus) != 'normal' or not cs.latEnabled or cs.cruiseState.enabled or str(cs.gearShifter) != 'drive' or cs.standstill
      or not finite(cs.vEgo) or cs.vEgo <= 0. or not cs.canValid or cs.canTimeout or cs.vehicleSensorsInvalid
      or cs.steerFaultTemporary or cs.steerFaultPermanent or cs.invalidLkasSetting or cs.lowSpeedAlert
      or cs.accFaulted or cs.stockSccFault or cs.stockAeb or cs.espActive or cs.espDisabled
      or cs.brakePressed or cs.regenBraking or cs.brakeHoldActive or cs.parkingBrake or cs.steeringPressed
      or cs.doorOpen or cs.seatbeltUnlatched):
    return False
  for service, limit in _STANDALONE_INPUTS:
    stamp = sm.logMonoTime[service]
    if not (sm.valid[service] and sm.alive[service] and stamp > 0 and 0 <= now_ns-stamp < limit):
      return False
  pose, dm = sm['livePose'], sm['driverMonitoringState']
  if (str(sm['liveCalibration'].calStatus) != 'calibrated' or not (pose.inputsOK and pose.sensorsOK and pose.posenetOK)
      or dm.lockout or dm.alwaysOnLockout or dm.noResponseForceDecel or str(dm.alertLevel) != 'none'):
    return False
  # cruiseCancelState stays latched after ACC cancellation even when the
  # independent lateral controller stays on. Honor the actual cancel event.
  if any(str(button.type) == 'cancel' for button in cs.buttonEvents):
    return False
  for event in sm['onroadEvents']:
    if event.immediateDisable or event.softDisable or event.overrideLateral or event.preEnable:
      return False
    # With cruise MAIN off, wrongCarMode inhibits cruise. It cannot grant
    # lateral authority or excuse any other simultaneous inhibit.
    if str(event.name) == 'wrongCarMode' and not cs.cruiseState.available:
      continue
    if event.userDisable or event.noEntry or str(event.name) in ('buttonCancel', 'pandaCanFault', 'stockSccFault'):
      return False
  return True


def brake_steering_available(cs):
  """Vehicle eligibility only. Both consumers also need independent lateral authority and continuity."""
  return (cs.brakePressed and not cs.gasPressed and not cs.steeringPressed and cs.latEnabled
          and cs.canValid and not cs.canTimeout and not cs.vehicleSensorsInvalid
          and not cs.standstill and finite(cs.vEgo) and cs.vEgo > 0. and str(cs.gearShifter) == 'drive'
          and not (cs.parkingBrake or cs.brakeHoldActive or cs.cruiseCancelState or cs.stockAeb or cs.espActive
                   or cs.steerFaultTemporary or cs.steerFaultPermanent or cs.invalidLkasSetting or cs.lowSpeedAlert))


def driver_override(cs, *, steering, brake_lateral=False):
  return (cs.steeringPressed or (cs.gasPressed and not steering)
          or (cs.brakePressed and not (steering and brake_lateral and brake_steering_available(cs))))


def turn_steering_speed_ok(speed):
  """Speed cap for unguided single lines and driver-selected turns."""
  return 0. < speed <= UNGUIDED_LINE_MAX_SPEED


def driver_turn_enabled(config_path):
  """Device preference, independent of pairing, session and the three strength levels."""
  try:
    value = read_json(config_path.with_name('driver-turn.json'), 256)
  except FileNotFoundError:
    return True  # No user choice yet. Preserve the original driver-turn policy.
  except (OSError, ValueError, RecursionError):
    return False
  return (isinstance(value, dict) and value.keys() == {'schema', 'enabled'}
          and type(value['schema']) is int and value['schema'] == 1 and value['enabled'] is True)


def driver_turn_press(cs, direction):
  """A lamp or a one-touch pulse cannot substitute for a held physical lever."""
  if (direction not in (-1, 1) or not cs.turnSignalDriverValid or cs.blinkerLever != 2 or cs.autoTurnSignalDirection
      or cs.turnSignalDriverDirection != (1 if direction < 0 else 2)
      or cs.leftBlinker != (direction < 0) or cs.rightBlinker != (direction > 0)
      or not cs.canValid or cs.canTimeout or cs.vehicleSensorsInvalid or cs.standstill or str(cs.gearShifter) != 'drive'
      or cs.steerFaultTemporary or cs.steerFaultPermanent or cs.stockAeb or cs.espActive or cs.parkingBrake or cs.brakeHoldActive
      or cs.brakePressed or cs.regenBraking or cs.gasPressed or cs.steeringPressed or not turn_steering_speed_ok(cs.vEgo)):
    return None
  return cs.leftBlinkerStalkCount if direction < 0 else cs.rightBlinkerStalkCount


def driver_turn_angle(cs, direction):
  # Steering wheel angle is positive left. A lane drift / nearly straight
  # approach must not qualify solely because the model predicts a corner.
  return finite(cs.steeringAngleDeg) and -cs.steeringAngleDeg * direction > 15.


def curvature_delta_limit(speed, curvature):
  """Bound added curvature by the same lateral acceleration at any speed."""
  speed = max(2.5, speed)
  return min(.002, MAX_LAT_ACCEL/speed/speed, .25*abs(curvature))


def curve_acceleration_limit(speed, curvature):
  # Existing 1 m/s² lateral acceleration reference for an established bend.
  if not finite(curvature) or abs(curvature) < 1e-6:
    return None
  target = math.sqrt(1. / abs(curvature))
  return max(-MAX_DECEL, target-speed) if speed > target else None


def turn_block_reason(model, cs, now_ns, curvature, *, steering):
  """Recheck the turn when consuming steering or its associated curve speed request."""
  track = model.sidevisionTrack
  if steering and ((track.steeringSpeedLimited and not turn_steering_speed_ok(cs.vEgo)) or
                   (track.guidanceExpiryNs and cs.vEgo <= 0.)):
    return 'turn_steering_speed'
  if track.guidanceExpiryNs and now_ns >= track.guidanceExpiryNs:
    return 'guidance_expired'
  if steering and getattr(track, 'driverTurnSuppressed', False):
    return 'driver_turn_disabled'
  direction = getattr(track, 'driverTurnDirection', 0)
  if direction and (not steering or not track.guidanceExpiryNs or curvature * direction <= 0.
                    or not driver_turn_angle(cs, direction) or driver_turn_press(cs, direction) != track.driverTurnPress):
    return 'driver_turn_released'
  if (str(model.meta.laneChangeState) != 'off' or (cs.leftBlinker and curvature >= 0)
      or (cs.rightBlinker and curvature <= 0)):
    return 'maneuver_conflict'
  return ''


def forward_source_path(position):
  """Keep measured coordinates on the first usable forward branch; never invent a path."""
  if (not isinstance(position, dict) or any(not isinstance(position.get(k), list) or len(position[k]) != 33
      or any(not finite(v) for v in position[k]) for k in ('x', 'y', 'z'))):
    raise ValueError('source_path_unavailable')
  xs, start = position['x'], 0

  def forward_end(first):
    return next((i+1 for i in range(first, len(xs)-1) if xs[i+1] <= xs[i]), len(xs))

  end = forward_end(start)
  # Standstill predictions can jitter around zero before their usable horizon.
  # Projection only uses distances >= 3 m. Keep the actual pair bracketing that
  # boundary and its increasing suffix, but never cross an earlier real turn.
  if end < len(xs) and max(xs[:end]) < MIN_GROUND_DISTANCE_M:
    entry = next((i for i, x in enumerate(xs) if x >= MIN_GROUND_DISTANCE_M), None)
    if entry is not None and all(abs(x) < MIN_GROUND_DISTANCE_M for x in xs[:entry]):
      start = max(0, entry-1)
      end = forward_end(start)
  count = end-start
  ready = count >= 4 and xs[end-1] >= MIN_GROUND_DISTANCE_M
  summary = {'ready': ready, 'input_points': len(xs), 'forward_points': count,
             'discarded_initial_points': start, 'first_x_m': xs[start], 'last_x_m': xs[end-1]}
  # An empty path also prevents older modeld consumers from using a waiting
  # observation during a staggered service restart.
  path = {k: position[k][start:end] if ready else [] for k in ('x', 'y', 'z')}
  return path, summary


class SourceCache:
  """Authority for frame identity and calibration comes from local cereal, not Jetson."""
  def __init__(self):
    self.cameras, self.models = OrderedDict(), OrderedDict()
    self.calibration = []
    self.decision_session = None
    self.last_decision_ns = 0
    self.decisions = {}
    self.supply = {}
    self.miss_started = 0

  def _observe_decision(self, track, valid):
    # Count the local model stream, not HTTP polls or accepted packets.
    # Status only. The camera binding below never consumes this summary.
    session = track.get('sessionId')
    stamp = track.get('decisionMonoTime')
    if not session or type(stamp) is not int or stamp <= self.last_decision_ns:
      return
    if session != self.decision_session:
      self.decision_session = session
      self.decisions = {'samples': 0, 'lateral_requests': 0, 'longitudinal_requests': 0, 'reasons': {}}
      self.supply = {'checks': 0, 'expired': 0, 'unavailable': 0, 'consecutive': 0, 'longest': 0, 'longest_span_ms': 0.}
      self.miss_started = 0
    self.last_decision_ns = stamp
    counts = self.decisions
    counts['samples'] += 1
    lat, lon = valid and track.get('lateralActive') is True, valid and track.get('longitudinalActive') is True
    counts['lateral_requests'] += int(lat)
    counts['longitudinal_requests'] += int(lon)
    reason = track.get('reason')
    if not valid:
      reason = 'model_invalid'
    elif lat and lon:
      reason = 'both_requested'
    elif lat:
      reason = 'lateral_request'
    elif lon:
      reason = 'longitudinal_request'
    elif reason == 'observing':
      reason = track.get('lateralReason') or reason
    # One check per distinct model decision. This is not an engagement
    # counter: inactive, overridden and invalid ticks break the streak.
    if valid:
      self.supply['checks'] += 1
    if reason in ('stale_or_future_observation', 'observation_unavailable', 'observation_uncommitted', 'observation_changed'):
      s = self.supply
      deadline = track.get('validUntilNs')
      expired = reason == 'stale_or_future_observation' and type(deadline) is int and 0 < deadline <= stamp
      s['expired' if expired else 'unavailable'] += 1
      s['consecutive'] += 1
      self.miss_started = self.miss_started or stamp
      s['longest'] = max(s['longest'], s['consecutive'])
      s['longest_span_ms'] = max(s['longest_span_ms'], round((stamp-self.miss_started)/1e6, 2))
    else:
      self.supply['consecutive'] = self.miss_started = 0
    reasons = counts['reasons']
    if (not isinstance(reason, str) or not re.fullmatch('[a-z0-9_]{1,48}', reason)
        or (reason not in reasons and len(reasons) >= 16)):
      reason = 'other'
    reasons[reason] = reasons.get(reason, 0) + 1

  def decision_summary(self, session):
    if session and session == self.decision_session:
      return dict(self.decisions, reasons=dict(self.decisions['reasons']))
    return None

  def add(self, service, mono_ns, valid, value):
    row = {'mono_ns': mono_ns, 'valid': valid, 'value': value}
    if service == 'liveCalibration':
      self.calibration.append(row)
      self.calibration = self.calibration[-8:]
      return
    if service == 'modelV2' and isinstance(value.get('track'), dict):
      self._observe_decision(value['track'], valid)
    target = self.cameras if service == 'roadCameraState' else self.models
    target[value['frameId']] = row
    target.move_to_end(value['frameId'])
    while len(target) > 64:
      target.popitem(last=False)

  def bind(self, packet, now_ns):
    fid = packet.get('source_frame_id')
    if type(fid) is not int or not 0 <= fid <= 0xffffffff:
      raise ValueError('invalid_frame_id')
    camera, model = self.cameras.get(fid), self.models.get(fid)
    if not camera or not model or not camera['valid'] or not model['valid']:
      raise ValueError('source_frame_unavailable')
    timestamp = camera['value']['timestampEof']
    if (type(packet.get('source_timestamp_eof_ns')) is not int or packet['source_timestamp_eof_ns'] != timestamp
        or model['value']['timestampEof'] != timestamp):
      raise ValueError('source_timestamp_mismatch')
    if not 0 <= now_ns - timestamp < MAX_AGE_NS:
      raise ValueError('stale_or_future_source')
    calibration = next((c for c in reversed(self.calibration) if c['mono_ns'] <= timestamp), None)
    if (not calibration or not calibration['valid'] or timestamp - calibration['mono_ns'] > 1_000_000_000
        or calibration['value'].get('calStatus') != 'calibrated'):
      raise ValueError('calibration_unavailable')
    cal = calibration['value']
    rpy, heights = cal.get('rpyCalib'), cal.get('height')
    if (not isinstance(rpy, list) or len(rpy) != 3 or any(not finite(v) or abs(v) > .3 for v in rpy)
        or not isinstance(heights, list) or len(heights) != 1 or not finite(heights[0]) or not .5 <= heights[0] <= 2.5):
      raise ValueError('invalid_calibration')
    path, summary = forward_source_path(model['value'].get('position'))
    return {'timestamp_ns': timestamp, 'calibration': {'rpy': rpy, 'height': heights[0], 'sensor': camera['value']['sensor']},
            'path': path, 'path_ready': summary['ready'], 'source_path': summary}

  def availability(self, fid):
    result = {}
    for name, rows in (('camera', self.cameras), ('model', self.models)):
      row = rows.get(fid) if type(fid) is int else None
      result[name+'_present'] = row is not None
      result[name+'_valid'] = row is not None and row['valid'] is True
      result['latest_'+name+'_frame_id'] = next(reversed(rows), None)
    return result
