"""Visual identity only, after authenticated observations have already been sent."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import NamedTuple

from .fusion import boundary_evidence, notice_features as notice_features, notice_model_id as notice_model_id, read_geometry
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


def read_notice_model(path=NOTICE_FILE):
  return read_geometry(path, 'notice-geometry-v1')


def live_notice_review(observer, current, link, model, now):
  """Apply identical freshness, session and braking checks to the view and its audit log."""
  if not current or observer.get('state') != 'observing' or not (model or current.get('cutin_decision')):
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
  decision = current.get('cutin_decision')
  if (isinstance(decision, dict) and decision.get('model') == observer.get('decision_model')
      and decision.get('frame') == current.get('frame') and decision.get('boundary') is True):
    return decision
  return notice_review(current, model)


def notice_review(result, model):
  return boundary_evidence(result, model)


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
    excluded = {}
    for tr in result['tracks']:
      if tr.get('basis') == 'ego_path':
        continue  # No lane gap. This track already requires compensated forward motion.
      hit = radar.get(tr['id']) or {}
      if (tr['state'] == 'approach' and tr.get('clipped') and not tr.get('entry') and tr['gap'] >= .05
          and hit.get('receding_side') is True and hit.get('side') == tr['side']):
        excluded[tuple(tr['box'])] = 'receding_side'
        continue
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
        excluded[tuple(tr['box'])] = 'oncoming'
    if not excluded:
      return result

    def filtered(view):
      # A fused ID may differ from the wide ID. Fusion keeps the same
      # rounded wide box for this exposure. Never mask an actual entry.
      return dict(view, tracks=[dict(t, state='adjacent', notice_suppressed=excluded[tuple(t['box'])])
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
  confident_at: int = 0
  large_until: int = 0
  rechecked_at: int = 0

  def mark_label(self, row, stamp):
    # Label only. The raw class and confidence of this exposure never change.
    if row['kind'] in (5, 7) and stamp <= self.large_until:
      row['large_vehicle'] = True
    return row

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
    if self.box.cls in (5, 7) and box.cls in (5, 7):
      if self.box.cls != box.cls and self.box.overlap(box) >= .60:
        self.large_until = stamp + 750_000_000
    else:
      self.large_until = 0
    # A stable, repeatedly measured outline can also use the same .35
    # reference as the immediately preceding frame. Only a primary YOLO
    # detection advances this clock. A secondary match never does.
    if box.score >= .45 or (self.hits >= 3 and box.score >= .35 and self.box.overlap(box) >= .80):
      self.confident_at = stamp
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
    row = {'box': [box.x1, box.y1, box.x2, box.y2], 'kind': box.cls, 'confidence': 0.,
           'visual_id': self.uid, 'track_id': 0, 'cutin_state': None,
           'estimated': True, 'age_ms': round(age * 1e-6, 1), 'age_frames': frames}
    return self.mark_label(row, stamp)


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
    self.history = {}

  def interrupt(self):
    # An unmeasured interval may preserve an ID, never velocity, alert,
    # secondary acceptance, or the right to draw another predicted box.
    self.live = []

  def _resume(self, frame, stamp, boxes, assigned, prior):
    # One bounded list of real, accepted camera measurements per vehicle.
    # Predictions and lower-scoring proposals never enter or renew a list.
    # An expired motion track can still have a valid real-image history.
    # It must not block reacquisition after the last drawable estimate.
    active = {track.uid for track in prior}
    candidates = {}
    for uid, points in list(self.history.items()):
      last, at, old = points[-1]
      if not 0 < frame - last <= 8 or not 0 < stamp - at <= 410_000_000:
        del self.history[uid]
        continue
      if uid in active or not inside(old):
        continue
      nearby = [j for j, b in enumerate(boxes) if old.overlap(b) >= .20]
      if not nearby:
        continue
      # Drop an ambiguous resumption. A visible neighbour cannot inherit it
      # on a later frame after one of the two boxes disappears.
      if len(nearby) != 1 or nearby[0] in assigned:
        del self.history[uid]
        continue
      j = nearby[0]
      b = boxes[j]
      # A single missed exposure must not erase an unambiguous outline
      # merely because this frame's real detection was below .35. The
      # lower scoring proposals never reach this loop.
      family = old.cls == b.cls or {old.cls, b.cls} == {5, 7}
      overlap = old.overlap(b)
      strong = any(p.score >= .45 for _, _, p in points[-4:]) or b.score >= .45
      short = (family and overlap >= .80 and strong
               and ((frame - last <= 2 and stamp - at <= 110_000_000)
                    or (frame - last <= 4 and stamp - at <= 210_000_000 and len(points) >= 4
                        and sum(1 for _, _, p in points[-4:] if p.overlap(old) >= .75) >= 3)))
      # A network gap can overlap a three-image model restart. Preserve
      # the number only on a stable trajectory and a new confident return.
      # This never extends the lifetime of a drawn box or a driving track.
      delayed = frame - last > 6 or stamp - at > 310_000_000
      if (not inside(b) or (old.cls == 3) != (b.cls == 3) or not b.valid(virtual_wide=True)
          or (delayed and (not family or b.score < .60 or len(points) < 8 or overlap < .70
                           or sum(1 for _, t, p in points[-6:] if at-t <= 360_000_000 and p.overlap(old) >= .65) < 4))
          or (not short and (len(points) < 3 or b.score < .35))
          or overlap < (.65 if old.cls == b.cls else .70 if family else .72)
          or not .78 <= (b.y2 - b.y1) / (old.y2 - old.y1) <= 1.28
          or not .78 <= (b.x2 - b.x1) / (old.x2 - old.x1) <= 1.28):
        del self.history[uid]
        continue
      candidates.setdefault(j, []).append(uid)
    for ids in candidates.values():
      if len(ids) > 1:
        for uid in ids:
          del self.history[uid]
    return {j: ids[0] for j, ids in candidates.items() if len(ids) == 1}

  def _record(self, rows, boxes, frame, stamp):
    # Keep the trail local. The recorder needs only its length and origin.
    for row, box in zip(rows, boxes, strict=True):
      uid = row['visual_id']
      points = self.history.get(uid, ())
      points = tuple(p for p in points[-21:] if stamp - p[1] <= 1_100_000_000) + ((frame, stamp, box),)
      self.history[uid] = points
      row['image_hits'] = len(points)
      row['first_frame'] = points[0][0]
    if len(self.history) > MAX_TRACKS:
      newest = sorted(self.history, key=lambda uid: self.history[uid][-1][1], reverse=True)
      self.history = {uid: self.history[uid] for uid in newest[:MAX_TRACKS]}

  @staticmethod
  def secondary(track, prediction, proposals, neighbours, occupied, frame, stamp):
    # A current lower score may localise an established vehicle. It cannot
    # start a track, advance a strong timestamp or become a cut-in measurement.
    if (not proposals or track.hits < 2 or not 0 < frame - track.frame <= 2
        or not 0 < stamp - track.stamp <= 110_000_000 or not inside(track.box)
        or not inside(prediction) or (track.box.score < .35 and not (0 < track.confident_at < stamp <= track.confident_at + 150_000_000))):
      return None
    chosen = None
    for b in proposals:
      if (not .12 <= b.score < .25 or not inside(b) or b.bottom_clipped
          or (b.cls == 3) != (track.box.cls == 3)
          or prediction.overlap(b) < .62 or track.box.overlap(b) < .48
          or not .79 <= (b.y2 - b.y1) / (track.box.y2 - track.box.y1) <= 1.26
          or any(b.overlap(other) > .12 for other in occupied)
          or any(other is not prediction and b.overlap(other) > .30 for other in neighbours)):
        continue
      if chosen is not None and chosen.overlap(b) < DISPLAY_DUPLICATE_IOU:
        return None
      if chosen is None or b.score > chosen.score:
        chosen = b
    return chosen

  @staticmethod
  def _truck_fragments(rows, boxes, prior, stamp):
    # A close truck can return one full outline and two partial proposals
    # (cab and bed). Require a current full measurement firmly anchored to
    # a single preceding truck. Never combine adjacent tracks or contacts.
    if len(rows) < 3 or not prior:
      return set()
    drop = set()
    for i, parent in enumerate(boxes):
      if parent.cls != 7 or parent.score < .55 or parent.x2-parent.x1 < .18 or i in drop:
        continue
      near = [t for t in prior if t.box.overlap(parent) >= .22]
      if (len(near) != 1 or near[0].hits < 3 or stamp-near[0].stamp > 110_000_000
          or near[0].box.cls != 7 or near[0].box.overlap(parent) < .82):
        continue
      parts = [j for j, b in enumerate(boxes) if j != i and b.overlap(parent) >= .22]
      if len(parts) != 2 or any(rows[j].get('track_id') or rows[j].get('cutin_state') for j in parts):
        continue
      left, right = sorted((boxes[j] for j in parts), key=lambda b: b.mid)
      if (not all(b.cls == parent.cls and b.score <= parent.score-.10 and .36 <= b.overlap(parent) <= .86
                  and parent.x1-.003 <= b.x1 < b.x2 <= parent.x2+.003 and parent.y1-.003 <= b.y1 < b.y2 <= parent.y2+.003
                  for b in (left, right)) or left.overlap(right) < .22
          or abs(left.x1-parent.x1) > .006 or abs(right.x2-parent.x2) > .006):
        continue
      drop.update(parts)
    return drop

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
        self.interrupt()
    self.stream, self.previous = stream, (frame, stamp)
    boxes = [Box(*d['box'], d['confidence'], d['kind']) for d in rows]
    prior = [t for t in self.live if frame - t.frame <= MAX_MATCH_FRAMES and stamp - t.stamp <= MAX_MATCH_NS]
    fragments = self._truck_fragments(rows, boxes, prior, stamp)
    if fragments:
      rows = [r for j, r in enumerate(rows) if j not in fragments]
      boxes = [b for j, b in enumerate(boxes) if j not in fragments]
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
      track.mark_label(rows[j], stamp)

    resumes = self._resume(frame, stamp, boxes, seen, prior)
    for j, box in enumerate(boxes):
      if j not in seen:
        uid = resumes.get(j)
        if uid is None:
          uid = self.next_id
          self.next_id += 1
        rows[j]['visual_id'] = uid
        active.append(VisualTrack(uid, box, frame, stamp))
    self._record(rows, boxes, frame, stamp)
    proposals = getattr(result.get('detections'), 'secondary', ())
    for i, (track, b) in enumerate(zip(prior, predicted, strict=True)):
      if i in used or len(active) >= MAX_TRACKS:
        continue
      found = self.secondary(track, b, proposals, predicted, boxes, frame, stamp)
      if found is not None:
        rows.append({'box': [found.x1, found.y1, found.x2, found.y2], 'confidence': found.score,
                     'kind': found.cls, 'track_id': 0, 'visual_id': track.uid, 'cutin_state': None, 'secondary': True})
        track.mark_label(rows[-1], stamp)
        boxes.append(found)
        active.append(track)
        continue
      row = track.estimate(frame, stamp, b, boxes)
      if row is None:
        continue
      active.append(track)  # Do not renew the timestamp or velocity on predicted boxes.
      boxes.append(b)
      rows.append(row)
    self.live = active
    return rows

  def handoff(self, row, frame):
    """Transfer up to four real observations. No velocity or labels."""
    item = {k: row[k] for k in ('visual_id', 'kind', 'box', 'confidence')}
    points = self.history.get(item['visual_id'], ())
    if len(points) > 1 and points[-1][0] == frame:
      item['trail'] = [[f, ns, b.x1, b.y1, b.x2, b.y2, b.score, b.cls] for f, ns, b in points[-4:-1]]
    return item

  @staticmethod
  def _trail(values, frame, stamp):
    if not isinstance(values, list) or not 0 < len(values) <= 3:
      return ()
    history = []
    for point in reversed(values):
      if not isinstance(point, list) or len(point) != 8 or any(type(x) not in (int, float) for x in point):
        return ()
      f, ns, *coords = point
      b = Box(*coords)
      if (type(f) is not int or type(ns) is not int or type(b.cls) is not int or not b.valid(virtual_wide=True)
          or not 0 < f < frame or not 0 < ns < stamp or frame-f > 8 or stamp-ns > 410_000_000):
        return ()
      history.append((f, ns, b))
      frame, stamp = f, ns
    return tuple(reversed(history))

  def seed(self, view, stream):
    """Let the viewer's CPU worker continue this sensor's most recent measured IDs only."""
    frame, stamp = view.get('frame'), view.get('source_ns', view.get('capture_ns'))
    rows = view.get('display') or []
    if (not stream or type(frame) is not int or type(stamp) is not int or min(frame, stamp) <= 0
        or not 0 < len(rows) <= MAX_TRACKS or (self.stream == stream and self.previous
        and (frame <= self.previous[0] or stamp <= self.previous[1]))):
      return
    anchors = {}
    for d in rows:
      key = d.get('visual_id')
      if type(key) is not int or key <= 0 or d.get('estimated') or d.get('secondary') or d.get('road_match') or d.get('image_match'):
        continue
      box = Box(*d['box'], d['confidence'], d['kind'])
      # A measured large vehicle entering the edge may match the next
      # measurement. An edge cannot seed a prediction or secondary proposal.
      edge = not inside(box) and (box.score < .70 or (box.x2-box.x1)*(box.y2-box.y1) < .025)
      if not box.valid(virtual_wide=True) or edge or key in anchors:
        continue
      anchors[key] = box, self._trail(d.get('trail'), frame, stamp)
    self.clear()
    self.stream, self.previous = stream, (frame, stamp)
    # Earlier photos inform identity only. Start motion at one hit, even
    # when several genuine older observations were supplied.
    for key, (box, trail) in anchors.items():
      self.next_id = max(self.next_id, key+1)
      self.history[key] = trail + ((frame, stamp, box),)
      self.live.append(VisualTrack(key, box, frame, stamp))

  def missing(self, road, stream):
    """Find recent road detections worth another look. No extrapolated image is an anchor."""
    if self.stream != stream or not self.history or len(road['detections']) > MAX_TRACKS:
      return []
    frame, stamp = road['frame'], road['capture_ns']
    occupied = [Box(*d['box'], d['confidence'], d['kind']) for d in road['detections']]
    anchors = []
    for points in self.history.values():
      last, at, b = points[-1]
      if (len(points) >= 2 and 0 < frame - last <= 3 and 0 < stamp - at <= MAX_PREDICT_NS and inside(b)
          and max(p[2].score for p in points[-4:]) >= .40 and not any(b.overlap(q) >= .20 for q in occupied)):
        anchors.append(b)
    return anchors

  @staticmethod
  def recover_boxes(anchors, detections, boxes):
    # Accept a new YOLO result only when the old outline and the new
    # one agree uniquely. A missed image, history or estimate cannot
    # produce a box, a lane measurement or a crossing alert.
    occupied = [Box(*d['box'], d['confidence'], d['kind']) for d in detections]
    found = []
    for b in sorted(boxes, key=lambda box: -box.score):
      if (len(occupied) >= MAX_TRACKS or not b.valid() or b.bottom_clipped or not inside(b)
          or any(b.overlap(q) >= .20 for q in occupied)):
        continue
      nearby = [old for old in anchors if old.overlap(b) >= .20]
      if len(nearby) != 1:
        continue
      old = nearby[0]
      if (old.cls == 3) != (b.cls == 3) or old.overlap(b) < (.55 if old.cls == b.cls else .72):
        continue
      if any(q is not b and q.overlap(old) >= .35 and q.overlap(b) < .75 for q in boxes):
        continue
      found.append(b)
      occupied.append(b)
    return found

  def road_view(self, road, stream, *, turning=False):
    """One update per actual road inference, including an empty result."""
    source = dict(road, source_ns=road['capture_ns'])
    rows = self.update(source, stream, turning=turning, sparse=road.get('mode') != 'dual')
    # This runs after committing the observation. Pass calibration only
    # to the viewer so it can compare the two actual photos at that time.
    project = getattr(road.get('detections'), 'project', None)
    if not turning and project and road.get('mode') == 'dual':
      for d in rows[:12]:
        if d.get('estimated'):
          continue
        q = project(Box(*d['box'], d['confidence'], d['kind']))
        if q is not None:
          d['wide_outline'] = [q.x1, q.y1, q.x2, q.y2]
    recovered = {d['visual_id'] for d in rows if d.get('road_recheck') and d.get('visual_id')}
    for t in self.live:
      if t.uid in recovered:
        t.rechecked_at = road['capture_ns']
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
          if d.get('visual_id') and not d.get('estimated') and not d.get('secondary') and (box.score >= .70 or d['visual_id'] in stable)
          and inside(box) and all(j == i or box.overlap(other) <= .06 for j, other in enumerate(boxes))]


def mark_paired_notices(result):
  """Bind a published notice to the actual detection on the originating camera."""
  road = result.get('road_view')
  if not road or road.get('mode') != 'dual' or result['frame'] != road.get('frame'):
    return
  boxes = road['detections']
  identities = getattr(boxes, 'local_tracks', {})
  if identities:
    # Use the camera's own unprojected box. This side information is never
    # serialized with an observation or applied to a different exposure.
    boxes.notices = []
    for tr in result.get('tracks', ()):
      original = identities.get(tr['id'])
      if (tr.get('camera') == 'road' and original and original['side'] == tr['side']
          and tr['state'] in ('approach', 'entering', 'confirmed')):
        boxes.notices.append({'id': tr['id'], 'box': original['box'], 'state': tr['state']})
  wide = result.get('wide_view')
  if wide:
    stages = {tuple(t['box']): t['state'] for t in result.get('tracks', ())
              if t.get('entry_basis') == 'camera_radar_body' and t.get('camera') == 'wide'}
    if stages:
      wide['tracks'] = [dict(t, state=stages[tuple(t['box'])]) if tuple(t['box']) in stages else t for t in wide['tracks']]


def include_center(rows, center):
  """Resolve the two YOLO scales of this wide exposure in full-sensor coordinates."""
  if not center:
    return rows
  # Reuse a strong, complete outline. Never hide a contact or transfer its
  # alert to one of two vehicles which the lower resolution joined together.
  kept = [(Box(*r['box'], r['confidence'], r['kind']), r) for r in rows]
  for d in sorted(center, key=lambda r: -r['confidence']):
    b = Box(*d['box'], d['confidence'], d['kind'])
    overlaps = []
    for i, (other, _) in enumerate(kept):
      common = max(0., min(b.x2, other.x2) - max(b.x1, other.x1)) * max(0., min(b.y2, other.y2) - max(b.y1, other.y1))
      small = min((b.x2 - b.x1) * (b.y2 - b.y1), (other.x2 - other.x1) * (other.y2 - other.y1))
      if common > 0 and (common >= .58 * small or b.overlap(other) >= .32):
        overlaps.append(i)
    if overlaps:
      if len(overlaps) != 1:
        continue
      i = overlaps[0]
      other, row = kept[i]
      overlap = b.overlap(other)
      if row.get('native_center') or (b.cls == 3) != (other.cls == 3):
        continue
      if overlap >= .65:
        # The regular outline and the native crop both detected this
        # vehicle. Keep the higher confidence when the outlines agree.
        row['native_confirmed'] = True
      if (row.get('cutin_state') or b.score < max(.55, other.score + .10)
          or (overlap < .5 and other.score >= .50 and not nested_car(d, d['box'], row))):
        continue
      kept.pop(i)
    elif len(kept) >= MAX_TRACKS:
      continue
    kept.append((b, dict(d, native_center=True, track_id=0, cutin_state=None)))
  return [row for _, row in kept]


def measured(current):
  """Resolve competing class scores for the viewer only, using this frame's tracks."""
  # Tracker.sample stores the original normalized detection rounded to five places.
  # A session-wide alert or the side of the road cannot identify an individual car.
  notices = getattr(current.get('detections'), 'notices', ())
  tracks = {tuple(t['box']): t for t in current.get('tracks', notices) if t.get('box')}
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
  rows = include_center([row for _, row in kept], current.get('center_detections'))
  for d in current.get('recheck_detections', ()):
    rows.append(dict(d, road_recheck=True, track_id=0, cutin_state=None))
  return rows


@dataclass
class PicturePatch:
  """One real detection. A visual match never changes the source or the template."""
  box: Box
  x: int
  y: int
  crop: object
  frame: int
  stamp: int
  received: float
  stopped: bool
  repeated: bool
  verified_pair: bool = False
  checks: int = 0
  missed: bool = False
  large_vehicle: bool = False
  native: bool = False
  paired: bool = False

  def settled(self):
    b = self.box
    return (self.stopped and self.repeated and (self.checks >= 2 or (self.verified_pair and self.checks >= 1))
            and b.score >= .40 and (b.x2-b.x1)*(b.y2-b.y1) >= .006)

  def verified_predecessor(self, box, frame, stamp):
    # At 20 Hz each new detection replaces a patch after just one visual
    # comparison. Preserve that evidence only for this adjacent pair.
    return (self.stopped and not self.missed and self.checks == 1 and self.frame+1 == frame
            and 0 < stamp-self.stamp < 80_000_000 and self.box.cls == box.cls
            and min(self.box.score, box.score) >= .5 and self.box.overlap(box) >= .8)


class PictureTracker:
  """Check YOLO crops on fresh viewer JPEGs, separately for each camera."""

  def __init__(self):
    self.clear()

  def clear(self):
    self.context = self.last = self.decoded = self.output = None
    self.scene = None
    self.images = deque(maxlen=6)
    self.templates = []
    self.measured_frame = -1

  def grey(self, photo, size):
    if self.decoded is not None and self.decoded[0] == photo[0]:
      return self.decoded[1:]
    # Only the viewer needs OpenCV. Decode half-size luminance, once per
    # picture even when inference arrives separately from the video.
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(photo[4], np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    if image is None or image.shape != (size[1]//2, size[0]//2):
      raise ValueError('Invalid preview dimensions')
    overview = cv2.resize(image, (32, 20), interpolation=cv2.INTER_AREA)
    self.decoded = photo[0], image, overview
    return image, overview

  @staticmethod
  def discontinuity(previous, current):
    # Similar small patches at the horizon can survive a completely different
    # view. Require a large change across the picture, not just a passing car.
    import cv2
    difference = cv2.absdiff(previous, current)
    return cv2.mean(difference)[0] >= 10 and cv2.countNonZero(cv2.compare(difference, 20, cv2.CMP_GT)) >= difference.size // 8

  def observe(self, result, size):
    if not result:
      return
    index = result.get('frame')
    stamp = result.get('source_ns', result.get('capture_ns'))
    if type(index) is not int or not self.measured_frame < index <= self.last[0]:
      return
    self.measured_frame = index
    # A late detector result can only seed the original JPEG, never the
    # newest one. An explicit empty inference retires all previous patches.
    previous, self.templates = self.templates, []
    photo = next((p for p in self.images if p[:2] == (index, stamp)), None)
    if (not photo or type(stamp) is not int or self.last[1]-stamp >= 240_000_000
        or result.get('native_only') or result.get('late_preview')):
      return
    rows = result['display'] if 'display' in result else measured(result)
    if len(rows) > MAX_TRACKS:
      return
    boxes = [Box(*d['box'], d['confidence'], d['kind']) for d in rows
             if not d.get('estimated') and not d.get('secondary') and not d.get('detail') and d.get('kind') in (2, 3, 5, 7)]
    # The wide preview has much less central detail. Its empty pass
    # does not invalidate an unprocessed native window. Only the current
    # picture match can display one of these short-lived patches.
    if size == (640, 400) and result.get('center_skipped') and not result.get('center_detections'):
      self.templates = [p for p in previous if p.native and p.repeated and p.checks and 0 < index-p.frame <= 2
                        and 0 < stamp-p.stamp <= 110_000_000 and all(p.box.overlap(b) < .12 for b in boxes)]
    if not boxes or len(self.templates) >= 12:
      return
    native = {tuple(d['box']): d.get('image_hits', 0) for d in rows if d.get('native_center') or d.get('native_confirmed')}
    paired = {tuple(d['box']) for d in rows if d.get('road_match') and not d.get('secondary')}
    large = {tuple(d['box']) for d in rows if d.get('large_vehicle')}
    image, self.scene = self.grey(photo, size)
    h, w = image.shape
    for box in boxes:
      if not (0 <= box.x1 < box.x2 <= 1 and 0 <= box.y1 < box.y2 <= 1 and .25 <= box.score <= 1):
        continue
      # A close truck may reach the top of the road view. Require a
      # significant visible area, then a stricter check at the image edge.
      if not inside(box) and (box.score < .50 or (box.x2-box.x1)*(box.y2-box.y1) < .010):
        continue
      x, y, r, b = round(box.x1*w), round(box.y1*h), round(box.x2*w), round(box.y2*h)
      if r-x < 8 or b-y < 7 or r-x > w*.85 or b-y > h*.9:
        continue
      prior = [p for p in previous if (p.box.cls == 3) == (box.cls == 3) and p.box.overlap(box) >= .55]
      crop = image[y:b, x:r].copy()
      if crop.std() >= 7:
        pair = len(prior) == 1 and prior[0].verified_predecessor(box, index, stamp)
        outline = box.x1, box.y1, box.x2, box.y2
        # A CPU exposure directly before GPU recovery also counts as a
        # second real detection, even when the two processes have new IDs.
        consecutive = (len(prior) == 1 and prior[0].frame+1 == index and 0 < stamp-prior[0].stamp < 80_000_000
                       and prior[0].box.cls == box.cls and prior[0].box.overlap(box) >= .75 and box.score >= .60)
        recent = outline in native and (native[outline] >= 2 or consecutive)
        self.templates.append(PicturePatch(box, x, y, crop, *photo[:4], repeated=bool(prior) or recent, verified_pair=pair,
                                           large_vehicle=outline in large, native=recent, paired=outline in paired))
      if len(self.templates) == 12:
        return
    # At a stop a detector can miss just one car in a queue. Require two
    # real observations and fresh visual evidence. Never renew its clock.
    for p in previous:
      if (photo[3] and p.settled() and not p.missed and not p.native and len(self.templates) < 12
          and all(p.box.overlap(b) < .12 for b in boxes)):
        p.missed = True
        self.templates.append(p)

  @staticmethod
  def match(image, item, stationary, long_stop):
    import cv2
    box, x, y, crop = item.box, item.x, item.y, item.crop
    h, w = crop.shape
    rows, cols = image.shape
    # Search from the last real detection, never from successive guesses.
    dx, dy = (2, 2) if stationary else (min(17, max(3, w//3)), min(9, max(2, h//4)))
    if long_stop:
      dx = dy = 1
    left, top = max(0, x-dx), max(0, y-dy)
    search = image[top:y+h+dy, left:x+w+dx]
    scores = cv2.matchTemplate(search, crop, cv2.TM_CCOEFF_NORMED)
    _, score, _, (u, v) = cv2.minMaxLoc(scores)
    # A passing car can change size between two inferences. For a
    # borderline match check both sizes against the ORIGINAL crop only.
    if not stationary and .48 < score < .78 and w >= 12 and h >= 9 and box.score >= .5 and inside(box):
      for ratio in (.90, 1.10):
        sw, sh = round(w*ratio), round(h*ratio)
        if sw > search.shape[1] or sh > search.shape[0]:
          continue
        scaled = cv2.resize(crop, (sw, sh))
        _, confidence, _, (cx, cy) = cv2.minMaxLoc(cv2.matchTemplate(search, scaled, cv2.TM_CCOEFF_NORMED))
        if confidence >= .86 and cv2.mean(cv2.absdiff(search[cy:cy+sh, cx:cx+sw], scaled))[0] <= 18:
          return replace(box, x1=(left+cx)/cols, y1=(top+cy)/rows, x2=(left+cx+sw)/cols, y2=(top+cy+sh)/rows)
    if score < (.97 if long_stop else .90 if stationary else .78) or (not inside(box) and score < .86):
      return None
    found = search[v:v+h, u:u+w]
    # Check the vehicle interior separately so that a background edge
    # or the horizon alone cannot carry a box over an occlusion.
    ix, iy = w//6, h//6
    error = cv2.absdiff(found, crop)[iy:h-iy, ix:w-ix]
    if cv2.mean(error)[0] > (6 if long_stop else 11 if stationary else 22):
      return None
    a, b = (left+u-x)/cols, (top+v-y)/rows
    moved = replace(box, x1=box.x1+a, y1=box.y1+b, x2=box.x2+a, y2=box.y2+b)
    if not (0 <= moved.x1 and moved.x2 <= 1 and 0 <= moved.y1 and moved.y2 <= 1):
      return None
    return moved if inside(moved) or score >= .86 else None

  def verify(self, size):
    frame, stamp, received, stopped = self.last[:4]
    matched, keep, rows = [], [], []
    image = None
    for p in self.templates:
      p.stopped = p.stopped and stopped
      age = max((stamp-p.stamp)*1e-6, (received-p.received)*1000)
      limit = 2200 if p.stopped else 360
      # Two real detections, then at least twelve fresh pictures. Beyond
      # 2.2 s accept only an almost unchanged crop at its original position.
      if p.settled() and p.checks >= 12:
        limit = 4000
      if not 0 < age < limit or frame-p.frame > limit//50:
        continue
      if not p.repeated and (p.box.score < .40 or (age >= 360 and p.checks < 3)):
        if age < 360:
          keep.append(p)
        continue
      if image is None:
        image, overview = self.grey(self.last, size)
        changed = self.discontinuity(self.scene, overview)
        self.scene = overview
        if changed:
          # Do not let delayed inference from before the change re-seed
          # the new picture. A measurement for this exposure is still valid.
          self.images.clear()
          self.images.append(self.last)
          keep.clear()
          break
      strict = p.stopped and (age >= 360 or p.missed)
      found = self.match(image, p, strict, age >= 2200)
      if found is None or any(found.overlap(other) > .60 for other in matched):
        continue
      p.checks += 1
      keep.append(p)
      matched.append(found)
      rows.append({'kind': found.cls, 'box': [found.x1, found.y1, found.x2, found.y2],
                   'source_frame': p.frame, 'age_ms': round(age, 2), 'limit_ms': limit,
                   'confirmed_stop': p.settled() and not p.missed, **({'large_vehicle': True} if p.large_vehicle else {}),
                   **({'paired_match': True} if p.paired and p.repeated else {}),
                   **({'native_center': True, 'verified_car': p.repeated and p.box.cls == 2 and p.box.score >= .65} if p.native else {})})
    self.templates = keep
    if image is not None:
      return {'frame': frame, 'capture_ns': stamp, 'reviewed': self.measured_frame, 'boxes': rows}
    return None

  def update(self, image, jpeg, size, received, context, stopped, result):
    frame, stamp = image.get('frame'), image.get('capture_ns')
    if not context or type(frame) is not int or type(stamp) is not int or frame < 0 or stamp <= 0:
      self.clear()
      return None
    if self.context != context:
      self.clear()
    if self.last:
      i, t, at = self.last[:3]
      if (frame, stamp) == (i, t):
        before = self.measured_frame
        self.observe(result, size)
        if self.measured_frame != before:
          self.output = None
          # A CPU pass can arrive just after the next road JPEG. Check its
          # newly measured patches against the actual JPEG, once, using the
          # original capture and receipt times. Never count a held patch twice.
          if (at == received and result.get('cpu') is True and (size == (384, 240) or result.get('native_center'))
              and self.measured_frame == frame - 1 and 0 < stamp - (result.get('source_ns') or result.get('capture_ns', 0)) < 100_000_000):
            self.templates = [p for p in self.templates if p.frame == self.measured_frame]
            self.output = self.verify(size)
        # The HTTP and WebSocket readers share one RoadFeed. Give both
        # the same match, without a second check or a new expiry clock.
        return self.output if at == received else None
      if not (0 < frame-i <= 5 and 0 < stamp-t < 250_000_000 and 0 <= received-at < .25):
        self.clear()
    self.context = context
    self.last = (frame, stamp, received, stopped, jpeg)
    self.images.append(self.last)
    exact = result and result.get('frame') == frame
    if not exact:
      self.observe(result, size)
    self.output = self.verify(size)
    if exact:
      self.observe(result, size)
      if not self.templates:
        self.output = None
    return self.output


class DisplayLeads:
  def __init__(self):
    self.clear()

  def clear(self):
    self.samples = []
    self.calibrations = []

  @staticmethod
  def _push(sm, name, history, limit):
    if not (sm.valid.get(name) and sm.alive.get(name)):
      return []
    t = sm.logMonoTime[name]
    if history:
      if t < history[-1][0]:
        return []
      if t == history[-1][0]:
        return history
    return (history + [(t, sm[name])])[-limit:]

  def update(self, sm):
    self.samples = self._push(sm, 'radarState', self.samples, 4)
    self.calibrations = self._push(sm, 'liveCalibration', self.calibrations, 2)

  def calibration_at(self, stamp):
    for t, calibration in reversed(self.calibrations):
      if 0 <= stamp - t < 1_000_000_000:
        return calibration
    return None

  def at(self, stamp):
    for t, state in reversed(self.samples):
      if 0 <= stamp - t <= 100_000_000:
        return state
    return None


def detail_focus(sm, radar, frames, camera, leads):
  """Display-only coordinates for a measured K5 front lead. No planner messages."""
  from .radar import _CAMERA_OFFSET, _decode
  from .tracking import _rotation
  from .wire import paired

  wide, road = frames.get('wide'), frames.get('road')
  if not paired(wide, road) or radar.get('state') != 'ok':
    return None
  if not all(sm.valid[k] and sm.alive[k] for k in ('radarState', 'liveTracks', 'liveCalibration', 'carState')):
    return None
  if not all((f.get('source_width'), f.get('source_height')) == (1928, 1208) for f in (wide, road)):
    return None
  stamp = min(wide['capture_ns'], road['capture_ns'])
  state, calib, cs = leads.at(stamp), leads.calibration_at(stamp), sm['carState']
  if state is None or calib is None or str(sm['liveCalibration'].calStatus) != 'calibrated':
    return None
  main = state.leadOne
  if not (main.status and main.radar and main.radarTrackId >= 0 and not any(state.radarErrors.to_dict().values())
          and str(calib.calStatus) == 'calibrated' and not (cs.leftBlinker or cs.rightBlinker)
          and abs(cs.yawRate) < .06 and cs.canValid):
    return None
  scan, points = _decode(radar['scans'][-1])
  if scan > stamp and len(radar['scans']) >= 2:
    scan, points = _decode(radar['scans'][-2])
  if not 0 <= stamp - scan < 90_000_000 or main.radarTrackId not in points:
    return None
  distance, left, speed, side = points[main.radarTrackId]
  if not (12. <= distance < 60. and abs(left) < 4. and abs(side) < 2. and abs(main.dRel - distance) <= 2.5
          and abs(main.yRel - left) <= .8 and abs(main.vRel - speed) <= 2.5):
    return None
  height, = calib.height
  if not (.7 <= height <= 2.5 and all(len(a) == 3 and all(abs(x) < .25 for x in a)
                                      for a in (calib.rpyCalib, calib.wideFromDeviceEuler))):
    return None
  point = _rotation(calib.rpyCalib)(distance + _CAMERA_OFFSET, -left, height)
  focus = {'frame': wide['frame'], 'track': main.radarTrackId, 'scan': scan, 'distance': distance, 'speed': speed}
  for name, frame, focal, pos in (('road', road, 2648., point), ('wide', wide, 567., _rotation(calib.wideFromDeviceEuler)(*point))):
    x, y, z = pos
    if not x > 1.:
      return None
    mx, my = x * 1928 / focal, x * 1208 / focal
    focus[name] = [frame['capture_ns'], .5 + y / mx, .5 + z / my, mx, my]
  sample = camera.latest_detail(wide['frame'])
  if sample and sample.get('camera') in ('road', 'wide'):
    name = sample['camera']
    if (sample.get('frame') == wide['frame'] and sample.get('capture_ns') == focus[name][0]
        and isinstance(sample.get('jpeg'), str) and 0 < len(sample['jpeg']) <= 16384
        and (name == 'road' or distance >= 25.)):
      focus['sample'] = sample
  return focus


def detail_candidate(sample, detections):
  """Back-project native pixels to the full image. Require a plausible lead footprint."""
  name = sample['camera']
  _, x, y, mx, my = sample[name]
  top = 364 if name == 'road' else 428
  candidates = []
  for p in detections:
    if not (.25 <= p.score <= 1. and .01 < p.x1 < p.x2 < .99 and .01 < p.y1 < p.y2 < .99):
      continue
    b = Box((772 + p.x1*384)/1928, (top + p.y1*240)/1208, (772 + p.x2*384)/1928, (top + p.y2*240)/1208, p.score, p.cls)
    w, h = (b.x2-b.x1)*mx, (b.y2-b.y1)*my
    if 1. <= w <= 3.5 and .65 <= h <= 4.5 and abs((b.y2-y)*my) <= 1. and abs((b.mid-x)*mx) <= w/2+.35:
      candidates.append(b)
  if not candidates:
    return None
  # Multiple class labels can describe the same pixels. Reject distinct
  # footprints, including partially overlapping vehicles mid-merge.
  best = max(candidates, key=lambda b: b.score)
  return best if all(best.overlap(b) >= DISPLAY_DUPLICATE_IOU for b in candidates) else None


def detail_motion(previous, current, name, bound):
  if any(current.get(k) != previous.get(k) for k in ('session', 'model', 'track')):
    return False
  elapsed = current[name][0] - previous[name][0]
  return (0 < current['scan'] - previous['scan'] <= bound + 60_000_000 and 0 < elapsed <= bound
          and abs(previous['distance'] + previous['speed'] * elapsed * 1e-9 - current['distance']) < 1.5
          and abs(previous['speed'] - current['speed']) < 2.5)


class LeadDetail:
  """Low-priority CPU evidence for the viewer. Never feed the vehicle or its trackers."""
  def __init__(self):
    self.last = None
    self.attempts = self.confirmations = 0
    self.due = 0.
    self.cursor = None

  def match(self, sample, detections):
    previous = self.last
    self.last = None
    box = detail_candidate(sample, detections)
    if box is None:
      return None
    name = sample['camera']
    self.last = ({k: v for k, v in sample.items() if k != 'jpeg'}, box)
    if previous is None:
      return None
    prev, other = previous
    if not (prev['camera'] == name and 1 <= sample['frame'] - prev['frame'] <= 6
            and detail_motion(prev, sample, name, 320_000_000) and box.overlap(other) >= .5):
      return None
    self.confirmations += 1
    return dict(self.last[0], box=[box.x1, box.y1, box.x2, box.y2], kind=box.cls, confidence=box.score)


def clear_outline(out, detections):
  for other in detections:
    l, t, r, bottom_y = other['box']
    overlap = max(0., min(r, out[2]) - max(l, out[0])) * max(0., min(bottom_y, out[3]) - max(t, out[1]))
    if overlap >= .3 * min((r-l)*(bottom_y-t), (out[2]-out[0])*(out[3]-out[1])):
      return False
  return True


def nested_car(road, outline, wide):
  # A wide proposal can span a car plus the structure behind its roof.
  # Only refine a weaker, non-alerting truck/bus box. Require the same
  # ground edge and a substantially smaller, independently measured car.
  if (road['kind'] != 2 or road['confidence'] < max(.60, wide['confidence']+.08)
      or wide['kind'] not in (5, 7) or wide.get('cutin_state')):
    return False
  l, t, r, b = outline
  x, y, u, v = wide['box']
  overlap = max(0., min(u, r)-max(x, l))*max(0., min(v, b)-max(y, t))
  area = (r-l)*(b-t)
  return (overlap >= .80*area and .27*(u-x)*(v-y) <= area <= .60*(u-x)*(v-y)
          and abs(v-b) <= .20*(b-t) and t-y >= .4*(b-t))


def same_notice(road, outline, wide):
  """A measured wide outline can show an existing alert only after the two current images agree."""
  if (road.get('cutin_state') not in ('approach', 'entering', 'confirmed') or road.get('secondary')
      or wide.get('cutin_state') or wide.get('secondary') or wide.get('estimated') or not (wide.get('native_center') or wide.get('native_confirmed'))
      or not (wide['kind'] == road['kind'] or {wide['kind'], road['kind']} == {5, 7})):
    return False
  return Box(*outline, road['confidence'], road['kind']).overlap(Box(*wide['box'], wide['confidence'], wide['kind'])) >= .55


def matched_wide_boxes(current, wide_jpeg, road_jpeg):
  """Verify measured road-only detections on both current JPEGs. No previous positions."""
  import cv2
  import numpy as np

  road = current['road_view']
  tracks = road.get('display') or []
  measured_rows = [d for d in current['display'] if not d.get('estimated')]
  priority = sorted((d for d in tracks if d.get('wide_outline') and not d.get('estimated') and d['kind'] in (2, 5, 7)
                     and (.25 <= d['confidence'] <= 1. or (d.get('secondary') and .12 <= d['confidence'] < .25))),
                    key=lambda d: -d['confidence'])
  wide = regular = None
  extra = []
  for d in priority[:6]:
    box, source = d['wide_outline'], d['box']
    if not clear_outline(box, extra):
      continue
    rivals = [row for row in measured_rows if not clear_outline(box, (row,))]
    notice = len(rivals) == 1 and same_notice(d, box, rivals[0])
    if rivals and not notice and (len(rivals) > 1 or not nested_car(d, box, rivals[0])):
      continue
    x, y, r, b = [round(i*n) for i, n in zip(box, (640, 400, 640, 400), strict=True)]
    l, t, u, v = [round(i*n) for i, n in zip(source, (384, 240, 384, 240), strict=True)]
    w, h = r-x, b-y
    if (not (1 < l < u < 382 and 1 < t < v < 238 and 10 <= w <= 110 and 10 <= h <= 90
             and 2*w <= u-l <= 4*w and 2*h <= v-t <= 4*h and 6 < x < r < 634 and 54 < y < b < 234)):
      continue
    if wide is None:
      wide, regular = (cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_GRAYSCALE) for buf in (wide_jpeg, road_jpeg))
      if wide is None or wide.shape != (400, 640) or regular is None or regular.shape != (240, 384):
        return []
    # Allow a small residual calibration offset, not a search for a car
    # elsewhere. Verify the interior as well as the silhouette to prevent
    # a shared horizon or lane line from matching an unrelated vehicle.
    patch = cv2.resize(regular[t:v, l:u], (w, h), interpolation=cv2.INTER_AREA)
    dx, dy = min(6, round(w*.23)), min(6, round(h*.23))
    crop = wide[y-dy:b+dy, x-dx:r+dx]
    _, score, _, (i, j) = cv2.minMaxLoc(cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED))
    if score < (.80 if rivals and not notice else .72):
      continue
    actual = crop[j:j+h, i:i+w]
    a, c = max(1, h//6), max(1, w//6)
    center, target = patch[a:-a, c:-c], actual[a:-a, c:-c]
    if (min(center.std(), target.std()) < 5. or abs(center.mean()-target.mean()) > 35.
        or cv2.matchTemplate(target, center, cv2.TM_CCOEFF_NORMED)[0, 0] < .56):
      continue
    # Horizontal edges alone (a guard rail or the horizon) can score
    # highly even in unrelated scenes. Require vertical edges and texture.
    def texture(gray):
      pixels = gray.astype(np.float32)
      return (cv2.Sobel(pixels, cv2.CV_32F, 1, 0), pixels - cv2.GaussianBlur(pixels, (5, 5), 1.1),
              pixels - pixels.mean(axis=1, keepdims=True))

    if not all(cv2.matchTemplate(a1, a2, cv2.TM_CCORR_NORMED)[0, 0] >= limit
               for a1, a2, limit in zip(texture(patch), texture(actual), (.50, .35, .50), strict=True)):
      continue
    aligned = [z + step for z, step in zip(box, ((i-dx)/640, (j-dy)/400)*2, strict=True)]
    other = [row for row in measured_rows if row not in rivals]
    if not clear_outline(aligned, other + extra):
      continue
    if notice:
      if same_notice(d, aligned, rivals[0]):
        extra.append(dict(rivals[0], cutin_state=d['cutin_state']))
      continue
    if rivals and not nested_car(d, aligned, rivals[0]):
      continue
    extra.append({'box': aligned, 'kind': d['kind'], 'confidence': d['confidence'], 'road_match': True,
                  'secondary': bool(d.get('secondary')), 'track_id': d.get('track_id', 0), 'cutin_state': d.get('cutin_state'),
                  'large_vehicle': bool(d.get('large_vehicle'))})
  return extra


def project_detail(result, focus, name, session, frame, received, now, detections, size):
  """Use a current independent radar position for each estimated box. Never reuse an earlier overlay."""
  if not (result and focus and session and result.get('session') == focus.get('session') == session
          and result.get('camera') == name and focus.get('frame') == frame and result['track'] == focus['track']
          and result['model'] == focus['model'] and abs(focus['received'] - received) < .085
          and 0 <= now - focus['received'] < .1 and 0 <= now - result['received'] < .16):
    return None
  delta = frame - result['frame']
  stamp, x, y, mx, my = focus[name]
  old, cx, cy, sx, sy = result[name]
  # The browser charges time since this JPEG was received separately.
  age = max((stamp-old)*1e-6, (received - result['received'])*1000)
  if not (0 <= delta <= 3 and 0 <= age < 160 and now - received >= 0. and age + (now - received)*1000 < 160 and (delta == 0) == (stamp == old)
          and 0 <= now - result['received'] + result['source_age'] < .20):
    return None
  if not delta and result['scan'] != focus['scan']:
    return None
  if delta and not detail_motion(result, focus, name, MAX_PREDICT_NS):
    return None
  a, b, c, d = result['box']
  left, right = x + (a-cx)*sx/mx, x + (c-cx)*sx/mx
  top, bottom = y + (b-cy)*sy/my, y + (d-cy)*sy/my
  if not (.01 < left < right < .99 and .01 < top < bottom < .99):
    return None
  w, h = size
  out = [left*w, top*h, right*w, bottom*h]
  if not clear_outline(out, detections):
    return None
  return {'box': out, 'confidence': result['confidence'], 'kind': result['kind'], 'detail': True,
          'estimated': delta > 0, 'age_frames': delta, 'age_ms': age}


def _lead_kind(a, b):
  return a == b or (a in (5, 7) and b in (5, 7))


def _paired_candidate(current, focus):
  # Fusion already mapped these measured boxes into wide coordinates.
  # A display estimate or a separately delivered road JPEG is ineligible.
  _, x, y, mx, my = focus['wide']
  candidate = None
  for item in current['detections']:
    if item.get('source') != 'road' or item.get('estimated'):
      continue
    l, t, r, bottom = item['box']
    width, height = (r-l)*mx, (bottom-t)*my
    if (1. <= width <= 3.5 and .65 <= height <= 4.5 and abs((bottom-y)*my) <= 1.
        and abs(((l+r)*.5-x)*mx) <= width/2+.35):
      if candidate is not None:
        return None
      candidate = Box(l, t, r, bottom, item['confidence'], item['kind'])
  return candidate


class PairedLead:
  """Per-viewer alignment of a measured road box. Keep only five exposures of geometry."""

  def __init__(self):
    self.recent = deque(maxlen=5)

  def observe(self, result, focus, current, session, received, now, detections, size):
    road = (current or {}).get('road_view')
    if not (session and focus and current and focus['session'] == session
            and current.get('dual_active') is True and current.get('camera') == 'wide'
            and not current.get('preview_only') and not current.get('road_limited')
            and current.get('driving_model') == focus['model'] and 25. <= focus['distance'] < 60.
            and 0 <= now - received < .05 and received == focus['received']
            and 0 <= focus['source_age'] + now - received < .15
            and road and road.get('mode') == 'dual' and current['frame'] == current.get('road_frame') == road['frame'] == focus['frame']
            and current['source_ns'] == focus['wide'][0] and road['capture_ns'] == focus['road'][0]
            and abs(road['capture_ns'] - current['source_ns']) <= 8_000_000
            and 0 <= min(road['capture_ns'], current['source_ns']) - focus['scan'] < 90_000_000):
      self.recent.clear()
      return None
    if self.recent:
      last = self.recent[-1][0]
      if (any(focus[k] != last[k] for k in ('session', 'model', 'track')) or focus['frame'] != last['frame']+1
          or not 20_000_000 <= focus['wide'][0] - last['wide'][0] <= 80_000_000 or focus['scan'] < last['scan']):
        self.recent.clear()
    z = _paired_candidate(current, focus)
    self.recent.append((focus, z))
    if not (z and z.cls in (2, 5, 7) and .4 <= z.score <= 1. and result and result.get('camera') == 'wide'):
      return None

    # The prior confirmed crop only identifies and aligns a current box.
    # Never draw the old box or extend its prediction deadline.
    step = focus['frame'] - result['frame']
    if not (step in (3, 4) and len(self.recent) > step and 0 < now - result['received'] < .25
            and detail_motion(result, focus, 'wide', 220_000_000)):
      return None
    past, other = self.recent[-1-step]
    if (not other or not .30 <= other.score <= 1.
        or any(past[k] != result[k] for k in ('session', 'model', 'track', 'frame', 'wide', 'road', 'received', 'scan'))):
      return None
    crop = Box(*result['box'], result['confidence'], result['kind'])
    if not (_lead_kind(z.cls, crop.cls) and _lead_kind(other.cls, crop.cls) and other.overlap(crop) >= .4):
      return None
    _, x, y, mx, my = focus['wide']
    _, cx, cy, sx, sy = past['wide']
    ref = Box(x + (crop.x1-cx)*sx/mx, y + (crop.y1-cy)*sy/my,
              x + (crop.x2-cx)*sx/mx, y + (crop.y2-cy)*sy/my, crop.score, crop.cls)
    # Estimate the optical offset from simultaneous detections of the same
    # object. A fixed pixel shift would not follow the camera calibration.
    dx = crop.mid-other.mid
    dy = .5*(crop.y1+crop.y2-other.y1-other.y2)
    if not (abs(dx) <= .4*(z.x2-z.x1) and abs(dy) <= .4*(z.y2-z.y1) and z.overlap(ref) >= .4):
      return None
    aligned = replace(z, x1=z.x1+dx, y1=z.y1+dy, x2=z.x2+dx, y2=z.y2+dy)
    if not (.01 < aligned.x1 < aligned.x2 < .99 and .01 < aligned.y1 < aligned.y2 < .99 and aligned.overlap(ref) >= .55):
      return None
    w, h = size
    out = [aligned.x1*w, aligned.y1*h, aligned.x2*w, aligned.y2*h]
    if not clear_outline(out, detections) or not clear_outline([z.x1*w, z.y1*h, z.x2*w, z.y2*h], detections):
      return None
    return {'box': out, 'confidence': z.score, 'kind': z.cls, 'estimated': True, 'detail': True, 'paired_lead': True,
            'age_ms': 0., 'age_frames': 0}
