"""Causal, camera-only measurements for a vehicle entering the ego lane.

The detector supplies boxes and IDs only. All distances, history and checks
are local. The planner evaluates the gap against the current driving profile.
"""
from dataclasses import dataclass
from statistics import median

# Camera contact checks from 203877094f. Only the two numerical helpers are local.
from .longitudinal import MAX_AGE_NS, finite


@dataclass(frozen=True, slots=True)
class Contact:
  stamp: int
  kind: int
  clipped: bool
  side: int
  distance: float
  lateral: float
  offset: float
  clearance: float
  edge: float
  center: float
  height: float


def append_contact(past, point, *, same_vehicle=False):
  """Keep one continuous measurement convention within one camera track."""
  if past:
    p = past[-1]
    compatible = p.kind == point.kind or (same_vehicle and p.kind in (2, 5, 7) and point.kind in (2, 5, 7))
    if (not compatible or (p.clipped, p.side) != (point.clipped, point.side)
        or not 0 < point.stamp-p.stamp < MAX_AGE_NS
        or abs(point.distance-p.distance) > min(3., .16*p.distance)
        or abs(point.offset-p.offset) > .8 or abs(point.edge-p.edge) > .10
        or not .8 <= point.height/p.height <= 1.25):
      past = ()
  return tuple(q for q in past[-19:] if point.stamp-q.stamp <= 800_000_000) + (point,)


def partial_body_motion(samples, lane_width):
  """Grade visible motion of a vehicle already straddling a real lane. Never a contact."""
  if len(samples) < 4 or not 2.5 <= lane_width <= 4.8:
    return None
  a, b, p, c = samples[-4:]
  if (not 130_000_000 <= c.stamp-a.stamp <= 300_000_000
      or any(q.clipped or q.kind not in (5, 7) or q.side != c.side or q.clearance >= 0 for q in (a, b, p, c))
      or any(not 0 < y.stamp-x.stamp <= 110_000_000 for x, y in ((a, b), (b, p), (p, c)))
      or not 6. <= c.distance < 45. or not -.5 <= c.clearance / lane_width <= -.18
      or not .50 <= c.lateral / lane_width <= .95):
    return None
  # The inner edge alone also moves as a parallel truck grows in the image.
  # Check scale, range, edge and lane penetration against two older samples.
  # An approach still needs unique, independently inward-moving radar below.
  if (c.distance > .5*(a.distance+b.distance) - .5 or c.distance > p.distance + .15
      or c.height < 1.025*max(a.height, b.height) or c.height < .99*p.height
      or c.edge < max(a.edge, b.edge) + .003 or c.edge < p.edge - .001
      or min(a.clearance, b.clearance) - c.clearance < .12 or c.offset > p.offset + .03):
    return None
  lateral = .5*(a.lateral+b.lateral) - c.lateral
  offset = .5*(a.offset+b.offset) - c.offset
  if lateral >= .10 and offset >= .08 and c.clearance <= -.20*lane_width:
    return 'entering'
  return 'approach' if min(lateral, offset) >= 0. else None


def straddling_car(samples, width):
  """A passenger car first seen across the line. Never a longitudinal contact."""
  if len(samples) < 5 or width is None or not 2.5 <= width <= 4.8:
    return False
  seq = samples[-5:]
  a, _, mid, _, c = seq
  if (not 180_000_000 <= c.stamp-a.stamp <= 350_000_000 or not 6 <= c.distance <= 40
      or any(p.kind != 2 or p.clipped or p.side != c.side or p.clearance >= 0 for p in seq)
      or not -.42 <= c.clearance/width <= -.12 or not .50 <= c.lateral/width <= .85):
    return False
  # A widening silhouette or a moving painted line alone cannot qualify.
  # Require the centre and inner edge to move in the image, and the car
  # to approach both the lane centre and the projected path in two steps.
  for p, q in zip(seq, seq[1:], strict=False):
    if (not 35_000_000 <= q.stamp-p.stamp <= 100_000_000 or q.clearance > p.clearance+.02
        or q.offset > p.offset+.02 or q.distance > p.distance+.10 or q.height < .99*p.height
        or q.center < p.center-.001 or q.edge < p.edge-.001):
      return False
  return all(p.lateral-q.lateral >= .08 and p.offset-q.offset >= .08 and p.clearance-q.clearance >= .08
             and q.edge-p.edge >= .002 and q.center-p.center >= .002 and p.distance-q.distance >= .25
             and q.height >= 1.012*p.height for p, q in ((a, mid), (mid, c)))


def visual_entry(track_id, samples, lane_width):
  """Return a current entry measurement, never a latched brake request."""
  if len(samples) < 5 or not 0 <= track_id <= 0xffffffff:
    return None
  p, c = samples[-2:]
  if (p.clearance >= 0. or c.clearance > -(.08 if c.clipped else .015*lane_width)
      or c.clearance > p.clearance+.04 or c.edge < p.edge-.001
      or c.distance > p.distance+.25 or c.height < .97*p.height
      or c.stamp-samples[0].stamp < 240_000_000):
    return None

  # A projected lane shift, a growing box, or an object first seen in
  # the lane cannot alone establish a crossing. Use the visible inner
  # corner for partial vehicles, never infer the hidden centre or width.
  n = len(samples)//3
  first, middle, last = samples[:n], samples[n:-n], samples[-n:]
  if sum(q.clearance >= .03*lane_width for q in samples[:-2]) < 2:
    return None
  a, b = first[len(first)//2], middle[len(middle)//2]
  if (a.clearance <= 0. or not a.edge < b.edge < c.edge or c.edge-a.edge < (.008 if c.clipped else .005)
      or (not c.clipped and c.center-a.center < .5*(c.edge-a.edge))
      or a.clearance-c.clearance < .12 or a.offset-c.offset < .12 or a.lateral-c.lateral < .08
      or c.offset > p.offset+.05 or c.distance >= 45.):
    return None

  # Require both calibrated ground range and independent scale change.
  # Width increases as a clipped vehicle clears the image edge. Its
  # height and bottom contact point must corroborate actual closing.
  x0, xm, x1 = (median(q.distance for q in group) for group in (first, middle, last))
  h0, hm, h1 = (median(q.height for q in group) for group in (first, middle, last))
  dt = (median(q.stamp for q in last)-median(q.stamp for q in first))*1e-9
  # One noisy contact can move away slightly even as both trends close.
  # Reject consecutive outward measurements and retain the per-frame
  # jump, current-vs-median and withdrawal checks above.
  if (dt <= 0. or x0-x1 < max(.25, .018*x0) or xm > x0+.10 or xm-x1 < .10
      or h1 < 1.02*h0 or hm < .99*h0 or h1 < hm or c.distance > x1+.15
      # Sub-14-row wide boxes require a full row of median height
      # increase on the 400-row input. Subpixel growth is insufficient.
      or (h0 <= .035 and h1 - h0 < .0025)
      or c.distance >= p.distance >= samples[-3].distance or c.height < .99*h1):
    return None
  by_range = (x0-x1)/dt
  by_scale = x1*(h1/h0-1.)/dt
  closing = min(by_range, by_scale)
  if (not all(finite(v) for v in (x1, by_range, by_scale)) or closing < .4
      or max(by_range, by_scale) > 3.*closing):
    return None
  return {'trackId': track_id, 'distance': max(c.distance, x1), 'closingSpeed': closing, 'clipped': c.clipped}
