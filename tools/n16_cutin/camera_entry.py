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
