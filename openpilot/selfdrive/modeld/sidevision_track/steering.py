"""Local, bounded cross-track refinement for the opt-in track session."""
from collections import deque
from dataclasses import dataclass
from statistics import median

from .geometry import interpolate, road_section
from .guidance import Guidance
from .runtime import curvature_delta_limit, forward_source_path, turn_steering_speed_ok

# Never manufacture a turn on a straight native command. Allow shallower bends
# than the original turn-only policy, under the same final consumer limits.
MIN_CURVATURE = .0005
MAX_CURVATURE = .12


@dataclass(frozen=True, slots=True)
class Estimate:
  kind: str
  offset: float
  lookahead: float
  near_gap: float = 0.
  source_y: float = 0.
  stripe_distances: tuple[float, float, float] | None = None


def _follows_turn(path, distances, direction, offsets=(0., 0., 0.)):
  """Check direction and increasing bearing, not merely the sign of a lateral translation."""
  if distances[0] < path['x'][0] or distances[-1] > path['x'][-1]:
    return False
  a, b, c = (direction * (interpolate(path, x)[0] + d) for x, d in zip(distances, offsets, strict=True))
  return a < b < c and c > .25 and c-a > .18 and c/distances[-1] - a/distances[0] > .008


def _turn_in_view(estimate, context, direction):
  position = context.get('position')
  if position is None:
    return False
  current, summary = forward_source_path({k: list(getattr(position, k)) for k in ('x', 'y', 'z')})
  return (summary['ready'] and _follows_turn(current, estimate.stripe_distances or _distances(estimate.lookahead), direction)
          and abs(interpolate(current, estimate.lookahead)[0] - estimate.source_y) < .5)


def _distances(lookahead):
  return (.8 * lookahead, lookahead, 1.2 * lookahead)


def _traffic_near_path(detections, geometry, path, lookahead):
  for detection in detections:
    if detection['class_id'] not in (0, 1, 2, 3, 5, 7) or detection['confidence'] < .3:
      continue
    left, _, right, bottom = detection['box']
    if left < 2 or right > geometry.width-2 or bottom > geometry.height-2:
      return True
    try:
      # A confidently separate roadside box need not suppress every turn.
      # Check its full contact interval, including objects spanning the path.
      edges = [geometry.ground(u, bottom, path) for u in (left, right)]
      gaps = [y-interpolate(path, x)[0] for x, y in edges]
      if min(x for x, _ in edges) < 1.5*lookahead and min(gaps) < 2.5 and max(gaps) > -2.5:
        return True
    except ValueError:
      return True
  return False


def _single_boundary(geometry, masks, path, sections, side, lookahead, source_y, context, direction):
  edge = sections[0].unmarked
  # Sample the same boundary at tenths of the preview distance. At most one
  # extra slice may bracket a dashed gap at the edge of the original span.
  points = {8: sections[0], 10: sections[1], 12: sections[2]}
  extra = [9, 11]
  if points[8].open_pavement:
    extra.append(7)
  elif points[12].open_pavement:
    extra.append(13)
  for i in extra:
    x = lookahead * (i / 10)
    if not path['x'][0] <= x <= path['x'][-1]:
      return None, 'short_visual_path'
    points[i] = road_section(geometry, masks, path, x, allow_unmarked=bool(direction))

  if any(s is None or s.unmarked != edge or (not s.open_pavement and getattr(s, side) is None) for s in points.values()):
    return None, 'inconsistent_line_side'
  if edge and any(s.left is not None and s.right is not None for s in points.values()):
    return None, 'ambiguous_visual_path'
  visible = [(i, getattr(s, side)) for i, s in sorted(points.items()) if not s.open_pavement]
  if len(visible) < 3 or len(points)-len(visible) > 2 or visible[0][0] != min(points) or visible[-1][0] != max(points):
    return None, 'visual_boundaries_missing'
  (start, near), *interior, (end, far) = visible
  slope = (far-near)/(end-start)
  # Projection quantizes thin stripes differently across rows. Check all
  # actual measurements against the slope, without filling in missing paint.
  if abs(far-near) > .5 or any(abs(d-(near+(i-start)*slope)) > .18 for i, d in interior):
    return None, 'inconsistent_line_shape'
  if len(visible) == len(points):
    center, middle = 10, median(d for _, d in interior)
  else:
    center, middle = min(interior, key=lambda item: abs(2*item[0]-start-end))
  if abs(middle-(near+(center-start)*slope)) > .12:
    return None, 'inconsistent_line_shape'
  direction = direction or (1 if context['curvature'] > 0 else -1)
  distances = tuple(lookahead * (i / 10) for i in (start, center, end))
  if not (_follows_turn(path, distances, direction) and
          _follows_turn(path, distances, direction, (0., middle-near, far-near))):
    return None, 'visual_turn_mismatch'
  # Normalize to the usual 0.8 to 1.2 span. Looking farther must not
  # increase gain when a gap straddles the last sample.
  return Estimate(side+'_edge' if edge else side, 4*slope, lookahead, near, source_y, distances), ''


def _measure(geometry, masks, packet, context, direction, *, driver_turn=False):
  path, speed = packet['path'], context['speed']
  # Shorten the preview on tight arcs so the inside stripe stays in view.
  # Aim at most half a radian into the bend, while keeping the main near slice
  # above 6 m. A clipped line must still fail the camera visibility check.
  lookahead = max(8., min(12. if direction else 16., 4. + speed * 1.2, .5 / abs(context['curvature'])))
  distances = _distances(lookahead)
  if distances[0] < path['x'][0] or distances[-1] > path['x'][-1]:
    return None, 'short_visual_path'
  if direction and not _follows_turn(path, distances, direction):
    return None, 'source_turn_mismatch'
  source_y = interpolate(path, lookahead)[0]
  allow_road = bool(direction)
  from .native_road import ModelRoad
  if isinstance(masks, ModelRoad):
    if _traffic_near_path(packet['detections'], geometry, path, lookahead):
      return None, 'limited_view_traffic'
    sections = [masks.section(geometry, path, x) for x in distances]
  else:
    sections = [road_section(geometry, masks, path, x, allow_unmarked=allow_road) for x in distances]
  if any(s is None for s in sections):
    return None, 'visual_boundaries_missing'
  unmarked = all(s.unmarked for s in sections)
  if any(s.unmarked for s in sections) and not unmarked:
    return None, 'ambiguous_visual_path'
  # Open pavement never supplies a direction, width or center.
  if sections[0].open_pavement and sections[-1].open_pavement:
    return None, 'visual_boundaries_missing'
  left = all(s.left is not None or s.open_pavement for s in sections)
  right = all(s.right is not None or s.open_pavement for s in sections)
  if not left and not right:
    return None, 'inconsistent_line_side'
  single = left != right
  if not single and any(s.open_pavement for s in sections):
    return None, 'ambiguous_visual_path'
  if single or unmarked or driver_turn:
    if speed <= 0.:
      return None, 'turn_steering_speed'
    # A detection can veto weak geometry. It never chooses a steering direction.
    if _traffic_near_path(packet['detections'], geometry, path, lookahead):
      return None, 'limited_view_traffic'

  if single:
    side = 'left' if left else 'right'
    return _single_boundary(geometry, masks, path, sections, side, lookahead, source_y, context, direction)

  offsets = [(s.left+s.right)/2 for s in sections]
  widths = [s.right-s.left for s in sections]
  if max(widths)-min(widths) > .6 or max(offsets)-min(offsets) > .25 or max(map(abs, offsets)) > .5:
    return None, 'ambiguous_visual_path'
  if direction and not _follows_turn(path, distances, direction, offsets):
    return None, 'visual_turn_mismatch'
  if unmarked:
    for fraction in (.9, 1.1):
      s = road_section(geometry, masks, path, lookahead * fraction, allow_unmarked=True)
      if (s is None or not s.unmarked or s.left is None or s.right is None or abs((s.left+s.right)/2-offsets[1]) > .2
          or abs(s.right-s.left-widths[1]) > .5):
        return None, 'ambiguous_visual_path'
  return Estimate('road' if unmarked else 'lane', median(offsets), lookahead, source_y=source_y), ''


class SteeringEvidence:
  """History is private to one direction, route, model mode and type of visual boundary."""

  def __init__(self):
    self.measurements = deque(maxlen=5)
    self.reset()

  def reset(self, reason='observing'):
    self.measurements.clear()
    self.speed_limited = self.guided_turn_confirmed = False
    self.key, self.estimate, self.reason = None, None, reason

  @property
  def count(self):
    return len(self.measurements) if self.estimate is not None else 0

  def expire(self, context):
    # A 20 Hz model loop can revisit the very same expired mailbox several
    # times between two fresh camera observations. Drop all authority now.
    # Only consecutive measured geometry can be compared on the next frame.
    self.estimate = None
    self.guided_turn_confirmed = False
    guidance = context.get('guidance', Guidance())
    if (self.key != (guidance, context['curvature'] > 0) or not context['lateral_active'] or context['lane_change']
        or (self.speed_limited and not turn_steering_speed_ok(context['speed']))
        or not MIN_CURVATURE <= abs(context['curvature']) <= MAX_CURVATURE or context['speed'] <= 0.
        or (guidance.direction and context['curvature']*guidance.direction < .003)):
      self.reset()

  def update(self, context, *, observation=None):
    self.guided_turn_confirmed = False
    guidance = context.get('guidance', Guidance())
    base, speed = context['curvature'], context['speed']
    if (not context['lateral_active'] or context['lane_change'] or (speed == 0. and (guidance.direction or abs(base) < .003))
        or not MIN_CURVATURE <= abs(base) <= MAX_CURVATURE or guidance.blocked):
      self.reset(guidance.blocked or 'lateral_unavailable')
      return 0., self.reason
    direction = guidance.direction
    if direction and base * direction < .003:
      self.reset('native_turn_mismatch')
      return 0., self.reason
    key = (guidance, base > 0)
    if self.key != key:
      self.reset()
      self.key = key
    if observation is not None:
      estimate, reason = _measure(*observation, context, direction, driver_turn=guidance.mode == 'driver')
      if estimate is None:
        self.reset(reason)
        return 0., self.reason
      last = self.measurements[-1] if self.measurements else None
      stable = (last is not None and last.kind == estimate.kind and abs(estimate.offset-last.offset) < .2
                and abs(estimate.near_gap-last.near_gap) < .2 and abs(estimate.lookahead-last.lookahead) < 1.
                and estimate.offset*last.offset >= 0.)
      if not stable:
        self.measurements.clear()
      self.measurements.append(estimate)
      self.estimate = estimate
      self.reason = 'confirming_visual_path'
    estimate = self.estimate
    if estimate is None:
      return 0., self.reason
    edge = estimate.kind in ('left_edge', 'right_edge')
    unmarked = estimate.kind == 'road' or edge
    single = estimate.kind in ('left', 'right') or edge
    if single and guidance.mode == 'noo_straight':
      self.reset('turn_direction_conflict')
      return 0., self.reason
    if single and not direction:
      direction = 1 if base > 0 else -1
    # Recheck current motion on repeated model ticks without counting them as camera evidence.
    if direction and not _turn_in_view(estimate, context, direction):
      self.reset('current_turn_mismatch')
      return 0., self.reason
    required = 5 if unmarked else 4 if single else 3
    self.guided_turn_confirmed = bool(guidance.direction) and self.count >= required
    # An inferred path sign alone cannot lift the unguided single-line cap.
    # A validated ATC/NOO turn keeps its evidence across speed changes.
    self.speed_limited = guidance.mode == 'driver' or (single and not guidance.direction)
    if self.speed_limited and not turn_steering_speed_ok(speed):
      self.reset('turn_steering_speed')
      return 0., self.reason
    if self.count < required:
      return 0., self.reason
    offsets = [e.offset for e in list(self.measurements)[-required:]]
    # One sample pitch of apparent gap change can be raster quantization.
    threshold = .125 if single else .10 if unmarked else .05
    if abs(estimate.offset) < threshold or abs(median(offsets)) < threshold or any(v * estimate.offset < 0 for v in offsets):
      return 0., 'visual_path_centered'

    # Two-sided corrections can soften an excessive turn as well as tighten it.
    # No source can reverse the selected native turn, even on a sign conflict.
    guided_gain = direction and guidance.mode != 'driver'
    gain = .15 if unmarked else .20 if single else .35 if guided_gain else .25
    limit = curvature_delta_limit(speed, base)
    delta = gain * 2 * max(-.35, min(.35, estimate.offset)) / estimate.lookahead**2
    mode = 'noo' if guidance.mode == 'noo_straight' else guidance.mode
    category = {'left': 'left_line', 'right': 'right_line', 'road': 'unmarked'}.get(estimate.kind, estimate.kind)
    return max(-limit, min(limit, delta)), f'{mode}_turn_{category}_assist'
