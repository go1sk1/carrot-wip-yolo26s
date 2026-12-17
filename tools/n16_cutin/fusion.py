"""Synchronize independently tracked cameras in the calibrated wide view.

Only the wide pipeline can produce longitudinal measurements. Fusion operates
on copies of this frame's visible objects, never on the control inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .tracking import Box, _rotation

MAX_SKEW_NS = 8_000_000
RANK = {'approach': 1, 'entering': 2, 'confirmed': 3}
ROAD_ID = 1 << 30


def paired(wide, road):
  if not isinstance(wide, dict) or not isinstance(road, dict):
    return False
  for v in (wide, road):
    if type(v.get('frame')) is not int or type(v.get('capture_ns')) is not int or v['capture_ns'] <= 0:
      return False
  return wide['frame'] == road['frame'] and abs(wide['capture_ns'] - road['capture_ns']) <= MAX_SKEW_NS


def projection(wide, road):
  """Use the same full-frame pinhole intrinsics and rotation as lane projection."""
  if (wide.camera != 'wide' or road.camera != 'road' or wide.frame != road.frame or
      abs(wide.source_ns - road.source_ns) > MAX_SKEW_NS or wide.model_ns != road.model_ns or
      len(wide.wide_rotation) != 3 or not all(abs(x) < .25 for x in wide.wide_rotation)):
    raise ValueError('Unpaired cameras')
  rotate = _rotation(wide.wide_rotation)
  rw, rh = road.shape
  ww, wh = wide.shape
  rf, wf = road.lane.focal, wide.lane.focal
  if not (0 < wf < rf and min(rw, rh, ww, wh) > 0):
    raise ValueError('Camera calibration unavailable')

  def transform(box):
    xs, ys = [], []
    for x in (box.x1, box.x2):
      for y in (box.y1, box.y2):
        z, dx, dy = rotate(1., (x - .5) / rf, (y - .5) * rh / (rf * rw))
        if z <= 0:
          return None
        xs.append(.5 + wf * dx / z)
        ys.append(.5 + wf * ww * dy / (wh * z))
    if not all(math.isfinite(x) for x in xs + ys):
      return None
    a, b, c, d = max(0., min(xs)), max(0., min(ys)), min(1., max(xs)), min(1., max(ys))
    return replace(box, x1=a, y1=b, x2=c, y2=d) if a < c and b < d else None

  return transform


@dataclass
class Object:
  box: Box
  track: dict | None
  clipped: bool
  side_clip: int = 0


def same_outline(a, b):
  if (a.cls == 3) != (b.cls == 3):
    return False
  overlap = a.overlap(b)
  if overlap >= .90:
    return True
  # Multiple proposals can cover the lower portion of one car. Require
  # the same ground contact and at least one common vertical edge.
  w = max(a.x2 - a.x1, b.x2 - b.x1)
  h = max(a.y2 - a.y1, b.y2 - b.y1)
  return (overlap >= .55 and abs(a.y2 - b.y2) <= .10 * h and
          min(abs(a.x1 - b.x1), abs(a.x2 - b.x2)) <= .10 * w)


def objects(result, transform=None):
  by_box = {tuple(t['box']): t for t in result['tracks']}
  output = []
  for item in sorted(result['detections'], key=lambda d: -d['confidence']):
    raw = Box(*item['box'], item['confidence'], item['kind'])
    box = transform(raw) if transform else raw
    if box is None:
      continue
    track = by_box.get(tuple(round(x, 5) for x in item['box']))
    # A single query can contain competing class scores for the same vehicle.
    for prior in output:
      if not same_outline(box, prior.box):
        continue
      if track and prior.track and (track['side'] != prior.track['side'] or
                                    abs(track['range_estimate'] - prior.track['range_estimate']) > 2.):
        continue
      if track and (not prior.track or RANK.get(track['state'], 0) > RANK.get(prior.track['state'], 0)):
        prior.track = track
      break
    else:
      edge = int(raw.x2 > .995) - int(raw.x1 < .005)
      output.append(Object(box, track, bool(edge) or raw.y2 > .985, edge))
  return output


def similarity(wide, road):
  a, b = wide.box, road.box
  if (a.cls == 3) != (b.cls == 3):
    return 0.
  if wide.track and road.track:
    if wide.track['side'] != road.track['side']:
      return 0.
    da, db = wide.track['range_estimate'], road.track['range_estimate']
    if abs(da - db) > max(3., .4 * max(da, db)):
      return 0.
  wa, wb = a.x2 - a.x1, b.x2 - b.x1
  ha, hb = a.y2 - a.y1, b.y2 - b.y1
  dx, dy = abs(a.mid - b.mid), abs(a.y2 - b.y2)
  # The regular view can contain only a sliver of the vehicle. Match its
  # visible inner edge and ground contact, never extrapolate a hidden box.
  if road.side_clip and wb < .45 * wa and .50 * ha <= hb <= 1.35 * ha:
    edge_error = abs(a.x1 - b.x1) if road.side_clip > 0 else abs(a.x2 - b.x2)
    extends = a.x2 > b.x2 if road.side_clip > 0 else a.x1 < b.x1
    if extends and edge_error <= min(.016, .15 * wa) and dy <= .25 * ha:
      return .40 - 5 * edge_error - 2 * dy
  if dy > max(.018, .5 * max(ha, hb)) or dx > max(.012, .56 * max(wa, wb)):
    return 0.
  overlap = a.overlap(b)
  # A clipped regular-camera observation can be just the visible corner.
  ix = max(0., min(a.x2, b.x2) - max(a.x1, b.x1))
  iy = max(0., min(a.y2, b.y2) - max(a.y1, b.y1))
  cover = ix * iy / min(wa * ha, wb * hb)
  if overlap < .24 and cover < (.53 if road.clipped else .66):
    return 0.
  if not road.clipped and dx > .39 * max(wa, wb):
    return 0.
  return overlap + .25 * cover


class Fusion:
  def __init__(self):
    self.clear()

  def clear(self):
    self.alias = {}
    self.entered = {}

  def merge(self, result, other, transform):
    wide, road = objects(result), objects(other, transform)
    candidates = [(similarity(a, b), i, j) for i, a in enumerate(wide) for j, b in enumerate(road)]
    matches, used = {}, set()
    for score, i, j in sorted(candidates, reverse=True):
      if score > 0 and i not in matches and j not in used:
        matches[i] = j
        used.add(j)
    groups = [(obj, road[matches[i]] if i in matches else None) for i, obj in enumerate(wide)]
    groups.extend((None, obj) for j, obj in enumerate(road) if j not in used)
    aliases, entered, ids = {}, {}, set()
    tracks, detections = [], []
    for a, b in groups:
      box = (a or b).box
      coords = [box.x1, box.y1, box.x2, box.y2]
      detections.append({'box': coords, 'confidence': box.score, 'kind': box.cls,
                         'source': 'both' if a and b else 'wide' if a else 'road'})
      visible = [(k, v.track) for k, v in (('wide', a), ('road', b)) if v and v.track]
      if not visible:
        continue
      keys = [(k, tr['id']) for k, tr in visible]
      # Preserve identity across handoffs, but never coalesce two distinct
      # tracks merely because a previous association linked their IDs.
      options = [self.alias[k] for k in keys if k in self.alias]
      options.extend(tid + (ROAD_ID if k == 'road' else 0) for k, tid in keys)
      uid = next((x for x in options if x not in ids), None)
      if uid is None:
        uid = max(ids) + 1
      ids.add(uid)
      aliases.update(dict.fromkeys(keys, uid))
      origin, chosen = max(visible, key=lambda pair: RANK.get(pair[1]['state'], 0))
      tr = dict(chosen, id=uid, box=[round(v, 5) for v in coords], camera=origin, entry=None)
      if tr['state'] == 'confirmed' and tr.get('entered_at') is not None:
        tr['entered_at'] = entered[uid] = self.entered.get(uid, tr['entered_at'])
      tracks.append(tr)
    self.alias, self.entered = aliases, entered
    return dict(result, detections=detections, boxes=len(detections), tracks=tracks, dual_active=True,
                matched_vehicles=len(matches), road_frame=other['frame'])
