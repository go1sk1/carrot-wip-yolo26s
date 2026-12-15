"""Read-only metric road estimates from the camera-matched local driving model."""
from bisect import bisect_left
import math

from .geometry import Section, interpolate
from .runtime import finite

SOURCE = 'modelV2-v1'


def boundaries(model):
  """Keep the ego stripes and road edges, never the adjacent lane's stripes.

  Lines have their own spatial grid. position is sampled at time indices.
  A missing or low-quality pair supplies no substitute lane width.
  """
  result = {}
  for key, lines, indices, scores, size in (
    ('lane', 'laneLines', (1, 2), 'laneLineProbs', 4),
    ('edge', 'roadEdges', (0, 1), 'roadEdgeStds', 2),
  ):
    raw, quality = getattr(model, lines, ()), getattr(model, scores, ())
    if len(raw) != size or len(quality) != size:
      continue
    if not all(finite(quality[i]) and (.65 <= quality[i] <= 1. if key == 'lane' else 0. < quality[i] <= .5)
               for i in indices):
      continue
    pair = []
    for i in indices:
      line = raw[i]
      xs, ys = list(line.x), list(line.y)
      if (len(xs) != 33 or len(ys) != 33 or not all(finite(v) and abs(v) <= 300. for v in xs+ys)
          or any(a >= b for a, b in zip(xs, xs[1:], strict=False))):
        break
      pair.append((xs, ys))
    if len(pair) == 2:
      result[key] = pair
  return result


def _at(line, x):
  xs, ys = line
  if not xs[0] <= x <= xs[-1]:
    raise ValueError('outside_model_boundary')
  i = max(1, bisect_left(xs, x))
  slope = (ys[i]-ys[i-1])/(xs[i]-xs[i-1])
  if abs(slope) > 1.:
    raise ValueError('invalid_model_boundary')
  return ys[i-1]+(x-xs[i-1])*slope


class ModelRoad:
  def __init__(self, data):
    self.lines = data

  def bounds(self, path, x):
    center = interpolate(path, x)[0]
    lane, edge = (self.lines.get(k) for k in ('lane', 'edge'))
    if not (lane or edge):
      raise ValueError('model_boundaries_missing')
    left, right = (_at(line, x) - center for line in (lane or edge))
    if lane and not (-2.45 <= left <= -1.05 and 1.05 <= right <= 2.45 and 2.5 <= right-left <= 4.5):
      raise ValueError('model_lane_conflict')
    if edge:
      a, b = (_at(line, x) - center for line in edge)
      if (not -12. <= a <= -1.05 or not 1.05 <= b <= 12. or b-a < 2.7
          or (lane and (a > left+.2 or b < right-.2))):
        raise ValueError('model_road_conflict')
    else:
      a, b = left, right
    return left, right, a, b

  def contact(self, path, x, offset, half_width):
    """Return distance from the near flank to the ego lane, in metres."""
    left, right, a, b = self.bounds(path, x)
    if not .12 <= half_width <= 1.6:
      raise ValueError('unreliable_vehicle_width')
    if 'edge' in self.lines and not a <= offset <= b:
      raise ValueError('vehicle_off_road')
    if 'lane' not in self.lines:
      # Broad road edges cannot establish a lane crossing. Use only the
      # actual swept path of the car for an edge-only observation.
      return abs(offset)-half_width
    return max(left-offset, offset-right)-half_width

  def section(self, geometry, path, x):
    """Only a visible, two-sided lane can refine steering. Never steer from the path alone."""
    if 'lane' not in self.lines:
      return None
    try:
      self.bounds(path, x)
      y, _ = interpolate(path, x)
      slope = (interpolate(path, x+.5)[0]-interpolate(path, x-.5)[0])
      norm = math.hypot(1., slope)
      if abs(slope) > .75:
        return None
      gaps = []
      for line in self.lines['lane']:
        # Intersect the measured line with the normal of the planned arc.
        lo, hi = -2.6, 2.6
        for _ in range(10):
          d = (lo+hi)*.5
          at = x-d*slope/norm
          if _at(line, at) > y+d/norm:
            lo = d
          else:
            hi = d
        if abs(_at(line, at)-y-d/norm) > .02:
          return None
        u, v = geometry.project(at, y+d/norm, interpolate(path, at)[1])
        if not (1 < u < geometry.width-1 and 1 < v < geometry.height-1):
          return None
        gaps.append(d)
      left, right = gaps
      if -2.45 <= left <= -1.05 and 1.05 <= right <= 2.45 and 2.5 <= right-left <= 4.5:
        return Section(left, right)
    except ValueError:
      pass
    return None
