"""Visual identity only, after authenticated observations have already been sent."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from pathlib import Path
from typing import NamedTuple

from .tracking import Box

DISPLAY_DUPLICATE_IOU = 0.90
MAX_TRACKS = 32
MAX_PREDICT_FRAMES = 3
MAX_MATCH_FRAMES = MAX_PREDICT_FRAMES + 1
MAX_PREDICT_NS = 160_000_000  # three missing 20 Hz exposures, with clock jitter
MAX_MATCH_NS = 210_000_000    # the following real observation can recover the ID


# Optional per-car calibration. Called by the viewer and the passive recorder
# only. The tracker, alert publisher and vehicle consumer do not use its output.
NOTICE_FILE = Path('/run/carrot-data/n16-cutin/models/notice-v1.json')


def notice_features(track):
  pos, gap = track['lateral_lane_widths'], track['gap']
  if not all(type(x) in (float, int) and math.isfinite(x) for x in (pos, gap)):
    raise ValueError('Invalid track geometry')
  if not -.5 <= gap < 0 or not .5 <= abs(pos) <= 2 or not .03 <= abs(pos) - .5 - gap <= 1.:
    raise ValueError('Unsupported lane geometry')
  if track['side'] != ('left' if pos < 0 else 'right'):
    raise ValueError('Inconsistent side')
  return 1., (abs(pos) - .8) * 10., (gap + .08) * 10.


def notice_model_id(weights):
  return hashlib.sha256(json.dumps(weights, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read_notice_model(path=NOTICE_FILE):
  try:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2048:
      return None
    data = json.loads(path.read_bytes())
    weights = data['weights']
    if (data['schema'] != 'notice-geometry-v1' or type(weights) is not list or len(weights) != 3
        or not all(type(x) is float and math.isfinite(x) and abs(x) <= 5. for x in weights)
        or min(weights[1:]) <= 0 or data['id'] != notice_model_id(weights)):
      return None
    return data['id'][:16], tuple(weights)
  except (ValueError, TypeError, OSError, KeyError, RecursionError):
    return None


def live_notice_review(observer, current, link, model, now):
  """Apply identical freshness, session and braking checks to the view and its audit log."""
  if not model or not current or observer.get('state') != 'observing':
    return None
  history = observer.get('radar_history') or {}
  app = link.get('application') or {}
  if (not isinstance(history, dict) or not isinstance(app, dict) or not link.get('session')
      or history.get('session') != link['session'] or history.get('frame') != current.get('frame')
      or not history.get('model') or history['model'] != current.get('driving_model')
      or history['model'] != link.get('driving_model') or link.get('connected') is not True
      or app.get('applied') is not False or app.get('supported') is not True):
    return None
  for stamp, limit in ((observer.get('updated'), .25), (history.get('updated'), .25),
                       (link.get('updated'), .2), (link.get('video_at'), .25)):
    if type(stamp) not in (float, int) or not 0 <= now - stamp < limit:
      return None
  age, delay = app.get('age_ms'), link.get('roundtrip_ms')
  if (not all(type(x) in (float, int) and 0 <= x < 200 for x in (age, delay))
      or age + delay + (now - link['updated']) * 1000 >= 200):
    return None
  return notice_review(current, model)


def notice_review(result, model):
  """Add evidence for reviewing a warning. Never change the input or silence an alert."""
  if not model or not result:
    return None
  try:
    if (result.get('preview_only') or result.get('display_only') or result.get('ego_path')
        or result.get('measurements') != [] or result.get('camera_measurements')
        or result['plan']['would_decelerate'] is not False):
      return None
    tracks = result['tracks']
    if not 1 <= len(tracks) <= MAX_TRACKS or any(t['entry'] is not None for t in tracks):
      return None
    name, weights = model
    radar = result.get('radar') or {}
    if (radar.get('state') != 'ok' or not 0 <= radar['age_ms'] < 90
        or not 0 < radar['scan_ns'] <= result['source_ns'] < radar['scan_ns'] + 90_000_000):
      return None
    rows = []
    for track in tracks:
      if track['state'] not in ('approach', 'entering', 'confirmed'):
        continue
      if track['state'] == 'approach' or track['basis'] != 'real':
        return None
      values = notice_features(track)
      margin = sum(w*x for w, x in zip(weights, values, strict=True))
      # This is a ranking score, not a calibrated probability of safety.
      score = 1. / (1. + math.exp(-margin))
      hits = [m for m in radar.get('matches', ()) if m['track_id'] == track['id']]
      if len(hits) > 1:
        return None
      # Radar y is positive on the left. Image x grows to the right.
      side = 1 if track['side'] == 'left' else -1
      basis = None
      # Always preserve the original wording inside the tracker's confirmation band.
      if (track['clipped'] is False and .35 <= track['confidence'] <= 1. and track['gap'] >= -.15
          and abs(track['lateral_lane_widths']) > .82 and score > .5):
        hit = hits[0] if hits else {}
        if (hit.get('decision') == 'matched' and hit['side'] == track['side'] and hit['candidates'] == 1
            and 2.8 <= side*hit['y_rel'] <= 5. and abs(hit['vy_rel']) <= .15
            and 4 <= hit['d_rel'] <= 40 and -.5 < track['inward'] < .5):
          basis = 'side_radar'
        elif (track['state'] == 'entering' and score >= .90 and abs(track['lateral_lane_widths']) >= 1.
              and track['gap'] >= -.1 and hit.get('decision') in ('no_match', 'ambiguous')):
          basis = 'outer_box'
      rows.append(dict(track_id=track['id'], score=round(score, 5), basis=basis))
    if rows:
      return dict(model=name, tracks=rows, boundary=all(x['basis'] is not None for x in rows))
  except (KeyError, TypeError, AttributeError, ArithmeticError, ValueError):
    return None
  return None


class _NoticePoint(NamedTuple):
  stamp: int
  distance: float
  height: float
  outward: float
  speed: float


class ApproachFilter:
  """Reject an outside, opposing vehicle only in the post-publication notice copy."""
  def __init__(self):
    self.history = {}

  @staticmethod
  def opposing(points, side, radar):
    # A stationary car closes at our own speed. Require *more* than that
    # in both ground range and independent image scale, over the same time.
    if len(points) < 3:
      return False
    first, middle, last = points[0], points[len(points)//2], points[-1]
    dt = (last.stamp - first.stamp)*1e-9
    if (not .14 <= dt <= .35 or not first.distance > middle.distance > last.distance
        or not first.height < middle.height < last.height):
      return False
    ego = max(p.speed for p in points)
    by_range = (first.distance - last.distance)/dt
    by_scale = last.distance*(last.height/first.height - 1)/dt
    slow, fast = sorted((by_range, by_scale))
    if slow < ego + 3. or fast > 1.65*slow or last.height < 1.06*first.height:
      return False
    # The K5 matcher already required three consecutive scans, a unique
    # bearing and two camera associations. Never override conflicting data.
    if radar and radar.get('decision') != 'no_match':
      sign = 1 if side == 'left' else -1
      return (radar.get('decision') == 'matched' and radar['side'] == side and sign*radar['y_rel'] > 1.5
              and sign*radar['vy_rel'] >= -.5 and radar['v_rel'] + ego < -4.
              and slow*.75 <= -radar['v_rel'] <= fast*1.25)
    # With camera evidence alone require a larger margin plus a silhouette
    # moving away from the image centre, not sweeping in across our lane.
    return (slow > ego + max(6., ego*.30) and last.outward > first.outward + .006
            and first.outward <= middle.outward <= last.outward)

  def update(self, result, sample, stream, yaw):
    previous, self.history = self.history, {}
    car = sample.motion
    if (not stream[0] or sample.ego_change or sample.ego_path or not car.healthy or car.override
        or car.gear not in ('drive', 'low', 'sport', 'eco') or not 0 <= car.speed <= 50
        or yaw is None or not abs(yaw) <= .04 or len(result['tracks']) > MAX_TRACKS):
      return result
    radar = {m['track_id']: m for m in result.get('radar', {}).get('matches', ())}
    excluded = set()
    for tr in result['tracks']:
      if (tr['state'] not in ('approach', 'adjacent') or tr.get('entry') or tr['clipped']
          or tr['gap'] < .025 or tr['confidence'] < .45 or not 4. <= tr['range_estimate'] <= 45.):
        continue
      left, top, right, bottom = tr['box']
      side = tr['side']
      x = (.5 - (left+right)*.5) * (1 if side == 'left' else -1)
      if not (side in ('left', 'right') and x > 0 and .004 < left < right < .996 and .004 < top < bottom < .996):
        continue
      key = stream, tr['id'], side, tr['kind'], tr['basis'], tr.get('camera', 'wide')
      stamp = sample.source_ns
      point = _NoticePoint(stamp, tr['range_estimate'], bottom-top, x, car.speed)
      past = previous.get(key, ())
      if past:
        t, d, h, u, speed = past[-1]
        if (not 0 < stamp-t <= 110_000_000 or not .8 <= point.height/h <= 1.25
            or abs(d-point.distance) > min(4., .2*d) or abs(x-u) > .08 or abs(speed-car.speed) > 1.):
          past = ()
      points = tuple(p for p in past[-7:] if stamp-p.stamp <= 350_000_000) + (point,)
      self.history[key] = points
      if tr['state'] == 'approach' and self.opposing(points, side, radar.get(tr['id'])):
        excluded.add(tuple(tr['box']))
    if not excluded:
      return result

    def filtered(view):
      # A fused ID may differ from the wide ID. Fusion keeps the same
      # rounded wide box for this exposure. Never mask an actual entry.
      return dict(view, tracks=[dict(t, state='adjacent', notice_suppressed='oncoming')
                                if t['state'] == 'approach' and tuple(t['box']) in excluded else t
                                for t in view['tracks']])

    out = filtered(result)
    if 'wide_view' in result:
      out['wide_view'] = filtered(result['wide_view'])
    return out


@dataclass
class VisualTrack:
  uid: int
  box: Box
  frame: int
  stamp: int
  hits: int = 1
  vx: float = 0.
  vy: float = 0.

  def position(self, now):
    dt = (now - self.stamp) * 1e-9
    b = self.box
    # Do not extend prediction beyond half a body even after a noisy match.
    def move(v, length):
      return min(length * .5, max(-length * .5, v * dt))
    x, y = move(self.vx, b.x2 - b.x1), move(self.vy, b.y2 - b.y1)
    return replace(b, x1=b.x1 + x, x2=b.x2 + x, y1=b.y1 + y, y2=b.y2 + y)

  def update(self, box, frame, stamp):
    dt = (stamp - self.stamp) * 1e-9
    self.vx = .65 * self.vx + .35 * (box.mid - self.box.mid) / dt
    self.vy = .65 * self.vy + .35 * (box.y2 - self.box.y2) / dt
    self.box, self.frame, self.stamp = box, frame, stamp
    self.hits += 1

  def estimate(self, frame, stamp, box, occupied, *, between=False):
    frames, age = frame - self.frame, stamp - self.stamp
    # While the next road inference is pending, cover its exposure at 5 Hz.
    # An actual miss (and every wide-camera prediction) keeps the shorter cap.
    limit, duration = (MAX_MATCH_FRAMES, MAX_MATCH_NS) if between else (MAX_PREDICT_FRAMES, MAX_PREDICT_NS)
    if (self.hits < 2 or not 0 < frames <= limit or not 0 < age <= duration
        or not inside(self.box) or not inside(box)):
      return None
    if any(box.overlap(other) > .06 or self.box.overlap(other) > .12 for other in occupied):
      return None
    return {'box': [box.x1, box.y1, box.x2, box.y2], 'kind': box.cls, 'confidence': 0.,
            'visual_id': self.uid, 'track_id': 0, 'cutin_state': None,
            'estimated': True, 'age_ms': round(age * 1e-6, 1), 'age_frames': frames}


def inside(box):
  return .004 < box.x1 and box.x2 < .996 and .004 < box.y1 and box.y2 < .996


class DisplayTracker:
  """Match one camera for display only. Each view owns its own history."""
  def __init__(self):
    self.next_id = 1
    self.clear()

  def clear(self):
    self.stream = self.previous = None
    self.live = []

  def update(self, result, stream, *, turning=False, sparse=False):
    rows = measured(result)
    frame, stamp = result['frame'], result.get('source_ns')
    if (turning or type(stamp) is not int or stamp <= 0 or len(rows) > MAX_TRACKS):
      self.clear()
      return rows
    if self.stream != stream:
      self.clear()
    if self.previous is not None:
      last, previous = self.previous
      if frame <= last or stamp <= previous:
        return rows
      # At 5 Hz two real road detections are four exposures apart. Allow
      # matching that next observation without extending any estimate.
      stride = sparse and frame - last == MAX_MATCH_FRAMES and stamp - previous <= MAX_MATCH_NS
      if not stride and (frame - last > MAX_PREDICT_FRAMES or stamp - previous > MAX_PREDICT_NS):
        self.clear()
    self.stream, self.previous = stream, (frame, stamp)
    boxes = [Box(*d['box'], d['confidence'], d['kind']) for d in rows]
    prior = [t for t in self.live if frame - t.frame <= MAX_MATCH_FRAMES and stamp - t.stamp <= MAX_MATCH_NS]
    predicted = [t.position(stamp) for t in prior]
    matches = {}
    for i, a in enumerate(predicted):
      for j, b in enumerate(boxes):
        if (a.cls == 3) != (b.cls == 3) or a.x2 <= b.x1 or a.x1 >= b.x2:
          continue
        score = a.overlap(b)
        if score >= .32:
          matches[i, j] = score

    used, seen = set(), set()
    active = []
    for (i, j), score in sorted(matches.items(), key=lambda p: -p[1]):
      if i in used or j in seen:
        continue
      # Ambiguous neighbours get fresh IDs, not a guessed handoff or a third box.
      if any(other >= score - .08 and (k == i) != (l == j) for (k, l), other in matches.items()):
        continue
      track = prior[i]
      track.update(boxes[j], frame, stamp)
      used.add(i)
      seen.add(j)
      active.append(track)
      rows[j]['visual_id'] = track.uid

    for j, box in enumerate(boxes):
      if j not in seen:
        rows[j]['visual_id'] = self.next_id
        active.append(VisualTrack(self.next_id, box, frame, stamp))
        self.next_id += 1
    for i, (track, b) in enumerate(zip(prior, predicted, strict=True)):
      if i in used or len(active) >= MAX_TRACKS:
        continue
      row = track.estimate(frame, stamp, b, boxes)
      if row is None:
        continue
      active.append(track)  # Do not renew the timestamp or velocity on predicted boxes.
      boxes.append(b)
      rows.append(row)
    self.live = active
    return rows

  def road_view(self, road, stream, *, turning=False):
    """One update per actual road inference, including an empty result."""
    source = dict(road, source_ns=road['capture_ns'])
    rows = self.update(source, stream, turning=turning, sparse=road.get('mode') != 'dual')
    # The independent video feed can advance between detector runs. Hand
    # the viewer only real anchors. A repaint must never add a hit or renew one.
    anchors = []
    if self.previous == (road['frame'], road['capture_ns']):
      anchors = [dict(vars(t), box=vars(t.box)) for t in self.live if t.hits >= 2]
    return dict(road, display=rows, anchors=anchors)


def road_estimates(road, image):
  """Project only onto a received road image, without advancing the tracker."""
  frame, stamp = image['frame'], image['capture_ns']
  occupied, rows = [], []
  for a in road['anchors']:
    track = VisualTrack(**dict(a, box=Box(**a['box'])))
    box = track.position(stamp)
    between = (track.frame, track.stamp) == (road['frame'], road['capture_ns'])
    row = track.estimate(frame, stamp, box, occupied, between=between)
    if row is not None:
      row['between'] = between
      occupied.append(box)
      rows.append(row)
  return rows


def recent_road_boxes(road):
  """Indices of isolated measurements eligible for one adjacent video refresh."""
  rows = road['display']
  if not rows or len(rows) > MAX_TRACKS:
    return []
  stable = {a['uid'] for a in road['anchors']}
  boxes = [Box(*d['box'], d['confidence'], d['kind']) for d in rows]
  return [i for i, (d, box) in enumerate(zip(rows, boxes, strict=True))
          if d.get('visual_id') and not d.get('estimated') and (box.score >= .70 or d['visual_id'] in stable)
          and inside(box) and all(j == i or box.overlap(other) <= .06 for j, other in enumerate(boxes))]


def measured(current):
  """Resolve competing class scores for the viewer only, using this frame's tracks."""
  # Tracker.sample stores the original normalized detection rounded to five places.
  # A session-wide alert or the side of the road cannot identify an individual car.
  tracks = {tuple(t['box']): t for t in current.get('tracks', []) if t.get('box')}
  kept = []
  for d in sorted(current.get('detections', []), key=lambda item: -item['confidence']):
    box = Box(*d['box'], d['confidence'], d['kind'])
    track = tracks.get(tuple(round(v, 5) for v in d['box']), {})
    track_id = track.get('id', 0)
    state = track.get('state')
    alert = state if state in ('approach', 'entering', 'confirmed') else None
    for other, row in kept:
      if track_id and row['track_id'] and track_id != row['track_id']:
        continue
      if box.overlap(other) >= DISPLAY_DUPLICATE_IOU:
        # Keep the strongest label, even when the tracker matched a second proposal.
        if track_id and not row['track_id']:
          row.update(track_id=track_id, cutin_state=alert)
        break
    else:
      kept.append((box, dict(d, track_id=track_id, cutin_state=alert)))
  return [row for _, row in kept]
