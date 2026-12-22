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


def _clear_detail(out, detections):
  for other in detections:
    l, t, r, bottom_y = other['box']
    overlap = max(0., min(r, out[2]) - max(l, out[0])) * max(0., min(bottom_y, out[3]) - max(t, out[1]))
    if overlap >= .3 * min((r-l)*(bottom_y-t), (out[2]-out[0])*(out[3]-out[1])):
      return False
  return True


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
  if not _clear_detail(out, detections):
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
    if not _clear_detail(out, detections) or not _clear_detail([z.x1*w, z.y1*h, z.x2*w, z.y2*h], detections):
      return None
    return {'box': out, 'confidence': z.score, 'kind': z.cls, 'estimated': True, 'detail': True, 'paired_lead': True,
            'age_ms': 0., 'age_frames': 0}
