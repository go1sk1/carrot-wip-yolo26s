"""Bounded YOLO assistance requests. This module cannot engage a vehicle."""
from dataclasses import dataclass
import math

from .geometry import Geometry, Masks, interpolate, lane_center
from .runtime import MAX_AGE_NS, MAX_DECEL, MAX_LAT_ACCEL, SCHEMA, finite


@dataclass
class Decision:
  reason: str = 'inactive'
  acceleration_limit: float | None = None
  curvature_delta: float = 0.
  source_frame_id: int = 0
  source_timestamp_ns: int = 0


@dataclass(frozen=True, slots=True)
class VehiclePoint:
  stamp: int
  kind: int
  confidence: float
  x: float
  y: float
  offset: float
  width: float


@dataclass(frozen=True, slots=True)
class VehicleTrack:
  last: VehiclePoint
  previous: VehiclePoint | None = None
  crossing_until: int = 0


def update_vehicle(old: VehicleTrack | None, point: VehiclePoint) -> tuple[VehicleTrack, bool]:
  """Use three consecutive measurements. A moving model path alone is not a moving object."""
  if old is None:
    return VehicleTrack(point), False
  b, c = old.last, point
  if (b.kind != c.kind or not 0 < c.stamp-b.stamp < MAX_AGE_NS or abs(c.x-b.x) >= 4.
      or abs(c.offset-b.offset) >= 1. or not .65 <= c.width/b.width <= 1.55):
    return VehicleTrack(c), False

  # Stop a hold immediately on withdrawal. A new target cannot inherit this hold.
  until = old.crossing_until
  if abs(c.offset) > abs(b.offset)+.05 or c.x-b.x > 1. or b.offset*c.offset < 0:
    return VehicleTrack(c), False
  a = old.previous
  approach = False
  if a is not None and c.x-a.x > .5:
    return VehicleTrack(c), False
  if a is not None and a.offset*b.offset > 0 and b.offset*c.offset >= 0 and abs(a.offset) > 1.:
    dt1, dt2 = (b.stamp-a.stamp)*1e-9, (c.stamp-b.stamp)*1e-9
    d1, d2 = abs(a.offset)-abs(b.offset), abs(b.offset)-abs(c.offset)
    # Require sustained inward movement in both path-relative and calibrated
    # camera coordinates. Reject a single box jump, jitter and receding traffic.
    side = math.copysign(1., a.offset)
    if (dt1+dt2 >= .08 and min(d1/dt1, d2/dt2) > .3 and d1+d2 >= .12
        and side*(a.y-b.y) > 0 and side*(b.y-c.y) > 0 and side*(a.y-c.y) >= .5*(d1+d2)):
      if abs(c.offset) < 2.5:
        until = c.stamp+600_000_000
      elif (abs(c.offset) < 2.8 and min(a.confidence, b.confidence, c.confidence) >= .8
            and abs(c.offset)-.35*min(d1/dt1, d2/dt2) < 2.5):
        # A short projection can only trim positive acceleration. It may not
        # request braking or arm the 600 ms confirmed-entry window.
        approach = True
  return VehicleTrack(c, b, until), approach


def validate_detections(detections, geometry):
  """Validate the image observation independently of native path readiness."""
  if not isinstance(detections, list) or len(detections) > 100:
    raise ValueError('invalid_detections')
  seen = set()
  for detection in detections:
    tid, box = detection['track_id'], detection['box']
    if type(tid) is not int or tid < 0 or tid in seen:
      raise ValueError('ambiguous_track_identity')
    seen.add(tid)
    if (type(detection['class_id']) is not int or not finite(detection['confidence'])
        or not 0 <= detection['confidence'] <= 1 or len(box) != 4 or any(not finite(v) for v in box)):
      raise ValueError('invalid_detection')
    x1, y1, x2, y2 = box
    if not 0 <= x1 < x2 <= geometry.width or not 0 <= y1 < y2 <= geometry.height:
      raise ValueError('invalid_detection_box')
  return detections


class TrackPolicy:
  def __init__(self):
    self.reset()

  def reset(self):
    self.identity, self.last_key, self.last_received = None, None, None
    self.tracks, self.corridor_count = {}, 0
    self.cutin_limit, self.corridor = None, None

  def update(self, packet, context, now_ns):
    def reject(reason):
      return Decision(reason=reason)
    try:
      if (not context['valid'] or not context['engaged'] or context['override']
          or context['gear'] not in ('drive', 'low', 'sport', 'eco') or not finite(context['speed'])
          or context['speed'] < 0.):
        self.reset()
        return reject('driver_or_vehicle_gate')
      if packet['schema'] != SCHEMA or packet['simulation'] is not False:
        raise ValueError('invalid_observation_schema')
      stamp, fid, received = packet['timestamp_ns'], packet['source_frame_id'], packet['received_ns']
      identity, key = (packet['epoch'], packet['session']), (fid, stamp)
      if (type(stamp) is not int or type(fid) is not int or type(received) is not int
          or not stamp <= context['model_timestamp_ns'] <= now_ns or not stamp <= received <= now_ns):
        raise ValueError('stale_or_future_observation')
      if packet.get('path_ready', True) is not True:
        self.reset()
        return Decision(reason='source_path_waiting', source_frame_id=fid, source_timestamp_ns=stamp)
      base = context['curvature']
      if not finite(base):
        raise ValueError('invalid_native_curvature')
      watch_vehicles = context['longitudinal_active'] and not context['lane_change'] and abs(base*context['speed']) < .12
      if not watch_vehicles:
        self.tracks, self.cutin_limit = {}, None
      if now_ns-stamp >= MAX_AGE_NS:
        # modeld polls faster than the detector. Reading the same expired
        # mailbox must revoke the output, but is not a new failed detection.
        # Only the measured positions can bridge a poll gap. Neither the
        # braking hold nor steering confirmation can survive a lost lease.
        if (identity == self.identity and key == self.last_key and received == self.last_received
            and now_ns-stamp < 2*MAX_AGE_NS):
          if self.cutin_limit is not None or any(t.crossing_until for t in self.tracks.values()):
            self.tracks = {tid: VehicleTrack(t.last, t.previous) for tid, t in self.tracks.items()}
          self.cutin_limit = None
          if now_ns-stamp > MAX_AGE_NS:
            self.corridor_count, self.corridor = 0, None
          return reject('stale_or_future_observation')
        raise ValueError('stale_or_future_observation')
      if identity != self.identity:
        self.reset()
        self.identity = identity
      if key != self.last_key:
        if self.last_key and (fid <= self.last_key[0] or stamp <= self.last_key[1]):
          raise ValueError('reordered_observation')
        if self.last_key and stamp-self.last_key[1] >= MAX_AGE_NS:
          self.reset()
          self.identity = identity
        geometry = Geometry(packet['calibration'], packet['width'], packet['height'])
        masks, path = Masks(packet['masks']), packet['path']
        lookahead = max(6., min(16., 4. + context['speed'] * 1.2))
        # A short native path can cover a nearby vehicle but not the lane
        # lookahead. Never extend the path or synthesize lane boundaries.
        corridor = lane_center(geometry, masks, path, lookahead) if path['x'][0] <= lookahead <= path['x'][-1] else None
        stable = (corridor is not None and self.corridor is not None and abs(corridor-self.corridor) < .2)
        self.corridor_count = self.corridor_count+1 if stable else 1 if corridor is not None else 0
        self.corridor = corridor
        detections = validate_detections(packet['detections'], geometry)
        if watch_vehicles:
          self.cutin_limit = self.observe_objects(packet, geometry, masks, detections, context['speed'])
        self.last_key, self.last_received = key, received
      decision = Decision(reason='observing', source_frame_id=fid, source_timestamp_ns=stamp)
      # Only refine an existing native-model turn, without initiating a turn,
      # selecting a route, changing lanes or reversing the native turn direction.
      if (context['lateral_active'] and not context['lane_change'] and .003 <= abs(base) <= .12
          and self.corridor_count >= 3 and self.corridor is not None):
        lookahead = max(6., min(16., 4. + context['speed'] * 1.2))
        speed = max(2.5, context['speed'])
        limit = min(.002, MAX_LAT_ACCEL / speed / speed, .25 * abs(base))
        delta = .25 * 2 * max(-.35, min(.35, self.corridor)) / lookahead**2
        decision.curvature_delta = max(-limit, min(limit, delta))
        decision.reason = 'native_turn_lane_assist'
        target_speed = math.sqrt(1. / max(abs(base+decision.curvature_delta), 1e-6))
        if target_speed < context['speed']:
          decision.acceleration_limit = max(-MAX_DECEL, min(0., target_speed-context['speed']))
      if self.cutin_limit is not None and (decision.acceleration_limit is None or self.cutin_limit < 0):
        decision.acceleration_limit = self.cutin_limit
        decision.reason = 'confirmed_cutin' if self.cutin_limit < 0 else 'cutin_approach'
      if not context['longitudinal_active']:
        decision.acceleration_limit = None
      return decision
    except (KeyError, ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError) as exc:
      self.reset()
      return reject(str(exc)[:100] or 'malformed_observation')

  def observe_objects(self, packet, geometry, masks, detections, speed):
    stamp, path = packet['timestamp_ns'], packet['path']
    tracks, limit = {}, None
    for detection in detections:
      tid, box = detection['track_id'], detection['box']
      x1, y1, x2, y2 = box
      if detection['class_id'] not in (2, 3, 5, 7) or detection['confidence'] < .6:
        continue
      if x1 < 2 or x2 > geometry.width-2 or y2 > geometry.height-2 or x2-x1 < 8 or y2-y1 < 8:
        continue
      u = (x1+x2)/2
      if not masks.at('road', u, y2, geometry):
        continue
      try:
        x, y = geometry.ground(u, y2, path)
        offset = y-interpolate(path, x)[0]
      except ValueError:
        continue
      point = VehiclePoint(stamp, detection['class_id'], detection['confidence'], x, y, offset, x2-x1)
      track, approach = update_vehicle(self.tracks.get(tid), point)
      tracks[tid] = track
      if x < max(8., speed*2.5):
        if track.crossing_until and track.crossing_until >= stamp and abs(offset) < 2.5:
          limit = -MAX_DECEL
        elif approach and limit is None:
          limit = 0.
    self.tracks = tracks
    return limit
