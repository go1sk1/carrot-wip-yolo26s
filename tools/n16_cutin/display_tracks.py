"""Visual identity only, after authenticated observations have already been sent."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .tracking import Box

DISPLAY_DUPLICATE_IOU = 0.90
MAX_TRACKS = 32
MAX_PREDICT_FRAMES = 3
MAX_MATCH_FRAMES = MAX_PREDICT_FRAMES + 1
MAX_PREDICT_NS = 160_000_000  # three missing 20 Hz exposures, with clock jitter
MAX_MATCH_NS = 210_000_000    # the following real observation can recover the ID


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

  def estimate(self, frame, stamp, box, occupied):
    frames, age = frame - self.frame, stamp - self.stamp
    if (self.hits < 2 or not 0 < frames <= MAX_PREDICT_FRAMES or not 0 < age <= MAX_PREDICT_NS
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
    row = track.estimate(frame, stamp, box, occupied)
    if row is not None:
      occupied.append(box)
      rows.append(row)
  return rows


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
