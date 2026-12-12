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
    self.identity, self.last_key, self.last_timestamp = None, None, None
    self.tracks, self.corridor_count = {}, 0
    self.cutin, self.corridor = False, None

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
      stamp, fid = packet['timestamp_ns'], packet['source_frame_id']
      if (type(stamp) is not int or type(fid) is not int or not 0 <= now_ns-stamp <= MAX_AGE_NS
          or not stamp <= context['model_timestamp_ns'] <= now_ns
          or not 0 <= now_ns-packet['received_ns'] <= MAX_AGE_NS):
        raise ValueError('stale_or_future_observation')
      if packet.get('path_ready', True) is not True:
        self.reset()
        return Decision(reason='source_path_waiting', source_frame_id=fid, source_timestamp_ns=stamp)
      identity = (packet['epoch'], packet['session'])
      if identity != self.identity:
        self.reset()
        self.identity = identity
      key = (fid, stamp)
      if key != self.last_key:
        if self.last_key and (fid <= self.last_key[0] or stamp <= self.last_timestamp):
          raise ValueError('reordered_observation')
        if self.last_timestamp and stamp-self.last_timestamp > MAX_AGE_NS:
          self.reset()
          self.identity = identity
        geometry = Geometry(packet['calibration'], packet['width'], packet['height'])
        masks, path = Masks(packet['masks']), packet['path']
        lookahead = max(6., min(16., 4. + context['speed'] * 1.2))
        corridor = lane_center(geometry, masks, path, lookahead)
        stable = (corridor is not None and self.corridor is not None and abs(corridor-self.corridor) < .2)
        self.corridor_count = self.corridor_count+1 if stable else 1 if corridor is not None else 0
        self.corridor = corridor
        self.cutin = self.observe_objects(packet, geometry, masks, context)
        self.last_key, self.last_timestamp = key, stamp
      decision = Decision(reason='observing', source_frame_id=fid, source_timestamp_ns=stamp)
      base = context['curvature']
      if not finite(base):
        raise ValueError('invalid_native_curvature')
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
      if context['longitudinal_active'] and self.cutin:
        decision.acceleration_limit = -MAX_DECEL
        decision.reason = 'confirmed_cutin'
      if not context['longitudinal_active']:
        decision.acceleration_limit = None
      return decision
    except (KeyError, ValueError, TypeError, IndexError, OverflowError, ZeroDivisionError) as exc:
      self.reset()
      return reject(str(exc)[:100] or 'malformed_observation')

  def observe_objects(self, packet, geometry, masks, context):
    detections = validate_detections(packet['detections'], geometry)
    stamp, path = packet['timestamp_ns'], packet['path']
    tracks, threat = {}, False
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
      old = self.tracks.get(tid)
      count, crossing_until = 1, 0
      if old:
        dt = (stamp-old['stamp']) * 1e-9
        if 0 < dt <= .2 and abs(x-old['x']) < 4 and abs(offset-old['offset']) < 1.:
          count = old['count']+1
          crossing_until = old['crossing_until']
          inward = (abs(old['offset'])-abs(offset))/dt
          if inward > .3 and abs(old['offset']) > 1.0 and abs(offset) < 2.8:
            crossing_until = stamp+600_000_000
      tracks[tid] = {'stamp': stamp, 'x': x, 'offset': offset, 'count': count, 'crossing_until': crossing_until}
      # Image/ground estimates are only a weak, capped pre-deceleration cue.
      # The normal model/radar planner retains lead following and emergency braking.
      if (count >= 3 and crossing_until >= stamp and abs(offset) < 2.5
          and x < max(8., context['speed']*2.5) and abs(context['curvature']*context['speed']) < .12):
        threat = True
    self.tracks = tracks
    return threat
