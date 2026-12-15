"""Bounded YOLO assistance requests. This module cannot engage a vehicle."""
from dataclasses import dataclass
import math

from .camera_entry import Contact, append_contact, visual_entry
from .geometry import Geometry, Masks, interpolate
from .native_road import SOURCE, ModelRoad
from .runtime import MAX_AGE_NS, MAX_DECEL, SCHEMA, curve_acceleration_limit, finite
from .steering import SteeringEvidence

# Full vehicle detection score for cut-in braking, independent of the alert sensitivity.
FULL_BOX_CUTIN_CONFIDENCE = .50


@dataclass
class Decision:
  reason: str = 'inactive'
  acceleration_limit: float | None = None
  curvature_delta: float = 0.
  source_frame_id: int = 0
  source_timestamp_ns: int = 0
  lateral_reason: str = ''
  steering_speed_limited: bool = False
  curve_speed_active: bool = False
  visual_entries: tuple = ()


@dataclass(frozen=True, slots=True)
class VehiclePoint:
  stamp: int
  kind: int
  confidence: float
  x: float
  y: float
  offset: float
  width: float
  clearance: float | None = None
  # Normalized image position of the visible inner bottom corner, only for clipped boxes.
  flank: float | None = None


@dataclass(frozen=True, slots=True)
class VehicleTrack:
  last: VehiclePoint
  previous: VehiclePoint | None = None
  crossing_until: int = 0
  earlier: tuple[VehiclePoint, ...] = ()


def update_vehicle(old: VehicleTrack | None, point: VehiclePoint) -> tuple[VehicleTrack, bool]:
  """Keep adjacent-frame rejection and use camera time for sustained motion."""
  if old is None:
    return VehicleTrack(point), False
  b, c = old.last, point
  if (b.kind != c.kind or not 0 < c.stamp-b.stamp < MAX_AGE_NS or abs(c.x-b.x) >= 4.
      or abs(c.offset-b.offset) >= 1. or not .65 <= c.width/b.width <= 1.55):
    return VehicleTrack(c), False

  # A clipped corner and a full-box centre are not interchangeable measurements.
  if ((b.flank is None) != (c.flank is None) or
      (c.flank is not None and (abs(c.x-b.x) >= 1.5 or math.copysign(1., c.offset)*(c.flank-b.flank) > .002))):
    return VehicleTrack(c), False
  if ((b.clearance is None) != (c.clearance is None)
      or (c.clearance is not None and c.clearance > b.clearance+.08)):
    return VehicleTrack(c), False

  # Stop a hold immediately on withdrawal. A new target cannot inherit this hold.
  until = old.crossing_until
  if abs(c.offset) > abs(b.offset)+.05 or c.x-b.x > 1. or b.offset*c.offset < 0:
    return VehicleTrack(c), False
  a = old.previous
  if a is not None and c.x-a.x > .5:
    return VehicleTrack(c), False

  # The ordinary three-point check still catches fast entries. At 20 Hz a
  # slower car can move less than 12 cm in two frames. Also test the original
  # ~200 ms of camera motion, with a real measurement near its midpoint.
  history = old.earlier + ((a,) if a is not None else ()) + (b,)
  history = tuple(p for p in history[-4:] if c.stamp-p.stamp <= 220_000_000)
  approach = False
  if a is not None:
    until, approach = _crossing(a, b, c, until)
    if len(history) >= 3 and c.stamp-history[0].stamp >= 160_000_000 and until == old.crossing_until:
      start = history[0]
      mid = min(history[1:], key=lambda p: abs(2*p.stamp-start.stamp-c.stamp))
      side = math.copysign(1., start.offset)
      # Never bridge a reversal, change of side, or a receding target.
      if (min(mid.stamp-start.stamp, c.stamp-mid.stamp) >= 70_000_000 and c.x-start.x <= .5
          and all(abs(u.offset) >= abs(v.offset) and side*(u.y-v.y) >= 0.
                  for u, v in zip(history, (*history[1:], c), strict=True))):
        until, earlier_approach = _crossing(start, mid, c, until)
        approach |= earlier_approach
  return VehicleTrack(c, b, until, history[:-1]), approach


def _crossing(a: VehiclePoint, b: VehiclePoint, c: VehiclePoint, until: int) -> tuple[int, bool]:
  approach = False
  if a.offset*b.offset > 0 and b.offset*c.offset >= 0 and abs(a.offset) > 1.:
    dt1, dt2 = (b.stamp-a.stamp)*1e-9, (c.stamp-b.stamp)*1e-9
    d1, d2 = abs(a.offset)-abs(b.offset), abs(b.offset)-abs(c.offset)
    # Require sustained inward movement in both path-relative and calibrated
    # camera coordinates. Reject a single box jump, jitter and receding traffic.
    side = math.copysign(1., a.offset)
    if (dt1+dt2 >= .08 and min(d1/dt1, d2/dt2) > .3 and d1+d2 >= .12
        and side*(a.y-b.y) > 0 and side*(b.y-c.y) > 0 and side*(a.y-c.y) >= .5*(d1+d2)):
      if c.clearance is not None:
        if (a.clearance is None or b.clearance is None or a.clearance-c.clearance < .10
            or a.clearance < b.clearance or b.clearance < c.clearance or a.clearance < -.45):
          return until, False
        if c.flank is not None:
          # Require a measured intrusion and sustained inward image motion as well
          # as motion on the road. No projection-only throttle trim for clipped boxes.
          if (a.flank is None or b.flank is None or c.clearance > -.08 or a.clearance < -.10
              or min(side*(a.flank-b.flank), side*(b.flank-c.flank)) <= 0. or side*(a.flank-c.flank) < .008):
            return until, False
        if c.clearance > 0.:
          # Trim only on projected approach. Braking still requires measured intrusion.
          return until, bool(c.clearance <= .35 and abs(c.offset) < 2.8
                             and min(a.confidence, b.confidence, c.confidence) >= .8
                             and c.clearance < .35*min(d1/dt1, d2/dt2))
      if abs(c.offset) < 2.5:
        until = c.stamp+600_000_000
      elif (abs(c.offset) < 2.8 and min(a.confidence, b.confidence, c.confidence) >= .8
            and abs(c.offset)-.35*min(d1/dt1, d2/dt2) < 2.5):
        # A short projection can only trim positive acceleration. It may not
        # request braking or arm the 600 ms confirmed-entry window.
        approach = True
  return until, approach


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
    self.steering = SteeringEvidence()
    self.reset()

  @property
  def corridor_count(self):
    return self.steering.count

  def reset(self):
    self.identity, self.last_key, self.last_received = None, None, None
    self.steering.reset()
    self.contacts, self.visual_entries = {}, ()
    self.tracks, self.side_origins, self.cutin_limit = {}, {}, None

  def update(self, packet, context, now_ns):
    def reject(reason):
      return Decision(reason=reason)
    try:
      gate = ''
      if not context['valid']:
        gate = 'model_or_source_invalid'
      elif not context['engaged']:
        gate = 'selfdrive_inactive'
      elif context['override']:
        gate = 'driver_override'
      elif context['gear'] not in ('drive', 'low', 'sport', 'eco'):
        gate = 'gear_not_forward'
      elif not finite(context['speed']) or context['speed'] < 0.:
        gate = 'invalid_vehicle_speed'
      if gate:
        self.reset()
        return reject(gate)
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
      watch_vehicles = (context['longitudinal_active'] and context.get('cutin_enabled', True) is True
                        and not context['lane_change'] and abs(base*context['speed']) < .12)
      if not watch_vehicles:
        self.contacts, self.visual_entries = {}, ()
        self.tracks, self.side_origins, self.cutin_limit = {}, {}, None
      native = packet.get('road_source') == SOURCE
      if native:
        identity += (SOURCE, tuple(sorted(packet['boundaries'])))
      if now_ns-stamp >= MAX_AGE_NS:
        # modeld polls faster than the detector. Reading the same expired
        # mailbox must revoke the output, but is not a new failed detection.
        # Keep measured geometry only. Neither a braking hold nor a steering
        # request is valid across the gap. Both require a new timely frame.
        if (identity == self.identity and key == self.last_key and received == self.last_received
            and now_ns-stamp < 2*MAX_AGE_NS):
          if self.cutin_limit is not None or any(t.crossing_until for t in self.tracks.values()):
            self.tracks = {tid: VehicleTrack(t.last, t.previous) for tid, t in self.tracks.items()}
          self.cutin_limit = None
          self.contacts, self.visual_entries = {}, ()
          self.steering.expire(context)
          return reject('stale_or_future_observation')
        raise ValueError('stale_or_future_observation')
      if identity != self.identity:
        self.reset()
        self.identity = identity
      observation = None
      if key != self.last_key:
        if self.last_key and (fid <= self.last_key[0] or stamp <= self.last_key[1]):
          raise ValueError('reordered_observation')
        if self.last_key and stamp-self.last_key[1] >= MAX_AGE_NS:
          self.reset()
          self.identity = identity
        if self.last_received is not None and not 0 < received-self.last_received < MAX_AGE_NS:
          self.steering.reset()
        geometry = Geometry(packet['calibration'], packet['width'], packet['height'])
        masks = ModelRoad(packet['boundaries']) if native else Masks(packet['masks'])
        observation = geometry, masks, packet
        detections = validate_detections(packet['detections'], geometry)
        if watch_vehicles:
          self.cutin_limit = self.observe_objects(packet, geometry, masks, detections, context['speed'], context.get('side_percent'))
        self.last_key, self.last_received = key, received
      decision = Decision(reason='observing', source_frame_id=fid, source_timestamp_ns=stamp, visual_entries=self.visual_entries)
      try:
        decision.curvature_delta, decision.lateral_reason = self.steering.update(context, observation=observation)
      except (AttributeError, KeyError, ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError):
        self.steering.reset('invalid_visual_path')
        decision.lateral_reason = 'invalid_visual_path'
      if decision.curvature_delta:
        decision.reason = decision.lateral_reason
      decision.steering_speed_limited = self.steering.speed_limited
      # Guided turns need confirmed geometry, not a nonzero steering correction.
      # When steering is active, use the same speed-bounded curvature request.
      # A driver-selected turn has lateral authority only. Cut-in tracking stays independent.
      guidance = context.get('guidance')
      if (context['longitudinal_active'] and (guidance is None or guidance.mode != 'driver')
          and abs(base) >= .003 and (decision.curvature_delta or self.steering.guided_turn_confirmed)):
        decision.acceleration_limit = curve_acceleration_limit(context['speed'], base+decision.curvature_delta)
        decision.curve_speed_active = decision.acceleration_limit is not None
        if decision.curve_speed_active:
          decision.reason = 'curve_speed'
      if self.cutin_limit is not None and (decision.acceleration_limit is None or self.cutin_limit <= decision.acceleration_limit):
        decision.acceleration_limit = self.cutin_limit
        decision.curve_speed_active = False
        decision.reason = 'confirmed_cutin' if self.cutin_limit < 0 else 'cutin_approach'
      if not context['longitudinal_active']:
        decision.acceleration_limit = None
      return decision
    except (KeyError, ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError) as exc:
      self.reset()
      return reject(str(exc)[:100] or 'malformed_observation')

  def observe_objects(self, packet, geometry, masks, detections, speed, side_percent=None):
    stamp, path = packet['timestamp_ns'], packet['path']
    tracks, sides, limit = {}, {}, None
    contacts, entries = {}, []
    # The threshold comes only from the local arm. A clipped box cannot
    # establish full width or centre. Use the observed inside corner alone.
    native_side = isinstance(masks, ModelRoad) and type(side_percent) is int and 25 <= side_percent <= 100
    for detection in detections:
      tid, box = detection['track_id'], detection['box']
      x1, y1, x2, y2 = box
      kind = detection['class_id']
      if kind not in (2, 3, 5, 7) or x2-x1 < 8 or y2-y1 < 8:
        continue
      left, right = x1 < 2, x2 > geometry.width-2
      clipped = left or right
      origin = self.side_origins.get(tid) if native_side else None
      if clipped:
        if not native_side or left == right:
          continue
        origin = (kind, -1 if left else 1)
      # Preserve provenance across a weak score, but never carry a motion
      # sample or an old limit through that gap. Discard lost or reclassified IDs.
      side = origin[1] if origin and origin[0] == kind else 0
      if side:
        sides[tid] = origin
        if 'lane' not in masks.lines or detection['confidence'] < side_percent / 100.:
          continue
      elif detection['confidence'] < FULL_BOX_CUTIN_CONFIDENCE:
        continue
      if y2 > geometry.height-2:
        continue
      u = (x2 if left else x1) if clipped else (x1+x2)/2
      if not isinstance(masks, ModelRoad) and not masks.at('road', u, y2, geometry):
        continue
      try:
        x, y = geometry.ground(u, y2, path)
        offset = y-interpolate(path, x)[0]
        if side and side * offset <= 0.:
          continue
        clearance = None
        if clipped:
          # Check the *visible* span only. Never fill in the missing part or
          # take a diagonal through the full vehicle to estimate its centre.
          far_x, far_y = geometry.ground(x1 if left else x2, y2, path)
          if not .12 <= side*(far_y-y) <= 3.2 or abs(far_x-x) > 1. or not .5 <= side*offset <= 3.2:
            continue
          l, r, road_l, road_r = masks.bounds(path, x)
          if 'edge' in masks.lines and not road_l <= offset <= road_r:
            continue
          clearance = l-offset if left else offset-r
        elif isinstance(masks, ModelRoad):
          edges = [geometry.ground(col, y2, path) for col in (x1, x2)]
          half = min(abs(yy-y) for _, yy in edges)
          clearance = masks.contact(path, x, offset, half)
      except ValueError:
        continue
      point = VehiclePoint(stamp, kind, detection['confidence'], x, y, offset, x2-x1, clearance, u/geometry.width if clipped else None)
      track, approach = update_vehicle(self.tracks.get(tid), point)
      tracks[tid] = track
      if native_side and 'lane' in masks.lines and clearance is not None and abs(offset) >= .5 and y1 >= 2:
        # Geometry and the detection score gates above also cover partial boxes.
        direction = 1 if offset > 0 else -1
        inner = x1 if direction > 0 else x2
        center = inner if clipped else (x1+x2)/2
        sample = Contact(stamp, kind, clipped, direction, x, direction*y, abs(offset), clearance,
                         -direction*inner/geometry.width, -direction*center/geometry.width, (y2-y1)/geometry.height)
        contacts[tid] = append_contact(self.contacts.get(tid, ()), sample)
        if clearance < 0. and x < max(8., speed*2.5):
          lane_l, lane_r, _, _ = masks.bounds(path, x)
          entry = visual_entry(tid, contacts[tid], lane_r-lane_l)
          if entry is not None:
            entries.append(entry)
      if x < max(8., speed*2.5):
        if track.crossing_until >= stamp and abs(offset) < 2.5 and (clearance is None or clearance <= 0.):
          # Do not overwrite a stronger full-box request for another vehicle.
          limit = min(limit or 0., -MAX_DECEL/2 if clipped else -MAX_DECEL)
        elif approach and limit is None:
          limit = 0.
    self.contacts, self.visual_entries = contacts, tuple(entries)
    self.tracks, self.side_origins = tracks, sides
    return limit
