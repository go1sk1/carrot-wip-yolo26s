"""K5 front radar evidence for already confirmed camera contacts.

The relay only forwards physical, pre-exposure measurements. Radar never
creates a vehicle, grants an exposure, confirms a crossing or sets a target.
"""

from __future__ import annotations

import base64
from collections import Counter, deque
import math
import struct
import time

from .wire import RADAR_SKEW_NS, entries, finite

# All times are from the comma boot clock. Each scan carries its own time.
_POINT = struct.Struct('<Hffff')
_TIME = struct.Struct('<Q')
_MAX_POINTS = 32
_CAMERA_OFFSET = 1.52  # openpilot.selfdrive.controls.radar_constants.RADAR_TO_CAMERA
_KEY = 'front_radar_v1'


def _valid(tid, d, y, v, vy):
  return (0 <= tid <= 65535 and .3 < d < 60 and abs(y) < 7 and abs(v) < 75 and abs(vy) < 20)


def encode_scan(stamp, radar):
  """Exclude SCC, predictions and corner detections. Never truncate a crowded scene."""
  if type(stamp) is not int or stamp <= 0 or any(radar.errors.to_dict().values()):
    raise ValueError('invalid radar')
  points = radar.points
  if len(points) > 128:
    raise ValueError('too many points')
  blob = bytearray(_TIME.pack(stamp))
  ids = set()
  for p in points:
    if not p.measured or str(p.radarSource) != 'frontRadar':
      continue
    d, y = p.dRel, p.yRel
    if not (.3 < d < 60 and abs(y) < 7):
      continue
    row = p.trackId, d, y, p.vRel, p.yvRel
    if not _valid(*row) or row[0] in ids or len(ids) == _MAX_POINTS:
      raise ValueError('invalid or ambiguous scan')
    ids.add(row[0])
    blob.extend(_POINT.pack(*row))
  return base64.b64encode(blob).decode('ascii')


def _decode(payload):
  if type(payload) is not str or len(payload) > 800:
    raise ValueError('bad scan size')
  blob = base64.b64decode(payload, validate=True)
  if not _TIME.size <= len(blob) <= _TIME.size + _MAX_POINTS * _POINT.size:
    raise ValueError('bad scan length')
  stamp, = _TIME.unpack_from(blob)
  points = {}
  for row in _POINT.iter_unpack(blob[_TIME.size:]):
    if not _valid(*row) or row[0] in points:
      raise ValueError('invalid radar point')
    points[row[0]] = row[1:]
  return stamp, points


class RadarRelay:
  """Small causal history independent of the model and JPEG schedule."""
  def __init__(self):
    self.scans = deque(maxlen=9)
    self.vehicle = None
    self.retry = 0.
    self.session = None
    self.reason = 'warming'

  def clear(self):
    self.scans.clear()
    self.reason = 'warming'

  def update(self, sm, params, session):
    try:
      if session != self.session:
        self.clear()
        self.session = session
        self.vehicle, self.retry = None, 0.
      if self.vehicle is None and time.monotonic() >= self.retry:
        self.retry = time.monotonic() + 2.
        from openpilot.cereal import car
        raw = params.get('CarParams')
        if raw:
          with car.CarParams.from_bytes(raw) as cp:
            eligible = (not cp.radarUnavailable and cp.radarDelay == 0. and params.get_int('EnableRadarTracks') > 0
                        and not params.get_bool('RadarTrackFlip'))
            self.vehicle = cp.carFingerprint if eligible else ''
      if self.vehicle != 'KIA_K5_DL3_24':
        self.reason = 'vehicle_unavailable' if self.vehicle is None else 'unsupported_vehicle'
        return
      if not sm.alive['liveTracks'] or not sm.valid['liveTracks']:
        self.clear()
        self.reason = 'unavailable'
        return
      if not sm.updated['liveTracks']:
        return
      stamp = sm.logMonoTime['liveTracks']
      if self.scans:
        gap = stamp - self.scans[-1][0]
        if not 20_000_000 <= gap <= 85_000_000:
          self.clear()
          if gap <= 0:
            self.reason = 'out_of_order'
            return
      self.scans.append((stamp, encode_scan(stamp, sm['liveTracks'])))
      self.reason = 'warming'
    except Exception:
      # An optional cereal stream must never stop the camera relay.
      self.clear()
      self.reason = 'invalid_scan'

  def packet(self, camera_ns):
    if type(camera_ns) is not int or camera_ns <= 0:
      return {'state': 'no_capture'}
    scans = [s for s in self.scans if s[0] <= camera_ns]
    if len(scans) < 3:
      return {'state': self.reason}
    if camera_ns - scans[-1][0] >= RADAR_SKEW_NS:
      return {'state': 'stale'}
    return {'state': 'ok', 'at': camera_ns, 'scan_ns': scans[-1][0], 'scans': [s[1] for s in scans[-3:]]}


def _continuous(scans, key):
  t1, last = scans[-1]
  d, y, v, _ = last[key]
  for t, points in scans[:-1]:
    if key not in points:
      return False
    x, side, speed, _ = points[key]
    if abs(x + speed*(t1-t)*1e-9 - d) > 1. or abs(side-y) > .8 or abs(speed-v) > 2.5:
      return False
  return True


def steady_side(points, side):
  """Require all three associated scans to support a stable lateral position."""
  sign = 1 if side == 'left' else -1
  return (len(points) == 3 and side in ('left', 'right')
          and all(2.8 <= sign*p[1] <= 5. and abs(p[3]) <= .2 for p in points)
          and max(p[1] for p in points) - min(p[1] for p in points) <= .12)


def entering_body(track, points, speed):
  """Corroborate a current camera approach for the warning, without issuing a range."""
  large = (track['kind'] in ('truck', 'bus') and track.get('partial_body') in ('approach', 'entering')
           and track['confidence'] >= .45)
  car = (track['kind'] == 'car' and track.get('partial_car') is True and track['confidence'] >= .60
         and not track.get('partial_body') and -.42 <= track.get('gap', 1.) <= -.12)
  if (not (large or car) or track['state'] not in ('adjacent', 'approach') or track['side'] not in ('left', 'right')
      or track.get('basis') != 'real' or track.get('entry') or track.get('clipped') or len(points) != 3):
    return False
  sign = 1 if track['side'] == 'left' else -1
  if car and (any(-sign*p[3] < .30 for p in points) or sign*(points[0][1]-points[-1][1]) < .06):
    return False
  # A single noisy lateral velocity must not turn a neighbouring truck into
  # an entry. Check measured position AND velocity over the same three scans.
  return (all(1.5 <= sign*y <= 3.6 and .15 <= -sign*vy <= 3.5 and 2. <= -v <= speed - 1.
              and 3. <= d <= min(45., -4. * v) for d, y, v, vy in points)
          and all(q[0] < p[0] and sign*(q[1]-p[1]) <= .01 for p, q in zip(points, points[1:], strict=False))
          and sign * (points[0][1] - points[-1][1]) >= .04)


def receding_side(track, points):
  """Veto only a clipped, outside approach when the adjacent vehicle is pulling away."""
  return (track.get('state') == 'approach' and track.get('clipped') is True and track.get('basis') == 'real'
          and not track.get('entry') and track.get('gap', -1) >= .05
          and steady_side(points, track['side']) and all(p[2] >= .1 for p in points))


def _project(scans, ts, calibration):
  from .tracking import _rotation
  angles = calibration['rpyCalib'], calibration['wideFromDeviceEuler']
  height, = calibration['height']
  if (calibration['calStatus'] != 'calibrated' or not .7 <= height <= 2.5
      or not all(len(a) == 3 and all(abs(x) < .25 for x in a) for a in angles)):
    raise ValueError('missing calibration')
  device, wide = (_rotation(a) for a in angles)
  stamp, points = scans[-1]
  dt = (ts - stamp)*1e-9
  for key, (d, y, v, vy) in points.items():
    x = d + _CAMERA_OFFSET + v*dt
    if x < 1.:
      continue
    forward, lateral, _ = wide(*device(x, -(y+vy*dt), height))
    if forward > 1.:
      yield key, x, .5 + 567./1928 * lateral / forward


def _candidates(tracks, projections):
  matches = {}
  for tr in tracks:
    left, _, right, _ = tr['box']
    x = tr['range_estimate']
    # Count even unstable competitors before considering track history.
    matches[tr['id']] = [(k, d) for k, d, u in projections if left-.003 <= u <= right+.003 and abs(d-x) <= max(2., .20*x)]
  return matches


def _correct(entry, row, scans, car_speed):
  """A unique, repeated match may refine the gap calculation, never the limits."""
  sign = 1 if row['side'] == 'left' else -1
  k = row['radar_id']
  points = [p[k] for _, p in scans]
  _, y, v, _ = points[-1]
  x = row['camera_depth']
  if (entry['clipped'] or not .3 <= y*sign <= 5.5 or not .4 <= entry['closingSpeed'] <= car_speed
      or abs(x-entry['distance']) > max(1.5, .15*entry['distance'])
      or not all(car_speed + p[2] >= 1. for p in points)):
    return 'inconsistent', entry
  closing = -v
  if not (.4 <= closing <= car_speed and abs(closing-entry['closingSpeed']) <= 2.):
    return 'speed_disagreement', entry
  # Both measured displacement and lateral velocity must show a sustained
  # departure. This cancels only this auxiliary contact, never the native plan.
  shift = sign*(y-points[0][1])
  if shift > .08 and all(sign*p[3] > .45 for p in points) and all(sign*(b[1]-a[1]) > 0 for a, b in zip(points, points[1:])):
    return 'moving_out', None
  inward = (shift < -.04 and all(sign*p[3] < -.2 for p in points)
            and all(sign*(b[1]-a[1]) < 0 for a, b in zip(points, points[1:])))
  # Without independent inward evidence the correction may only reduce urgency.
  dx = max(-1. if inward else 0., min(1., .5*(x-entry['distance'])))
  dv = max(-.5, min(.5 if inward else 0., .5*(closing-entry['closingSpeed'])))
  corrected = dict(entry, distance=entry['distance']+dx, closingSpeed=entry['closingSpeed']+dv)
  if not 3 <= corrected['distance'] < 45:
    return 'range_limit', entry
  return ('refined' if dx or dv else 'agrees'), corrected


class RadarFusion:
  """Use the final camera IDs, before the authenticated measurement is sent."""
  def __init__(self):
    self.clear()

  def clear(self):
    self.previous = None
    self.links = {}

  def notice_after_pair(self, sample, result, events, session, job):
    """Check a strict second view completed after the immutable wide reply.

    This matcher has its own history. In particular, an observer with no
    paired control grant can still report an approaching large vehicle.
    """
    road = result.get('road_view') or {}
    if (not job or job.pair_entry or job.display_only or not result.get('dual_active')
        or road.get('mode') != 'dual' or road.get('frame') != sample.frame
        or type(road.get('capture_ns')) is not int or abs(road['capture_ns'] - sample.source_ns) > 8_000_000
        or result.get('measurements') != [] or result.get('camera_measurements') or result.get('camera_contact')
        or sample.ego_change or sample.ego_path or sample.motion.override or not sample.motion.healthy
        or not any(t.get('kind') in ('truck', 'bus', 'car') and t.get('gap', 1.) < 0 for t in result.get('tracks', ()))):
      self.clear()
      return result
    view = dict(result, measurements=[], road_ns=road['capture_ns'])
    matched = self.apply(sample, view, events.raw, events, session)
    if any(t.get('entry_basis') == 'camera_radar_body' for t in matched['tracks']):
      return dict(result, tracks=matched['tracks'])
    return result

  def apply(self, sample, result, data, events, session):
    try:
      raw = data.get(_KEY)
      if not raw or raw.get('state') != 'ok':
        self.clear()
        state = raw.get('state') if isinstance(raw, dict) else None
        if state not in ('warming', 'unavailable', 'invalid_scan', 'stale', 'out_of_order',
                         'unsupported_vehicle', 'vehicle_unavailable', 'no_capture'):
          state = 'unavailable'
        return dict(result, radar={'state': state})
      if (sample.camera != 'wide' or sample.shape != (1928, 1208) or data.get('preview_only') is not False
          or data.get('n16_ready') is not True or not session or data['cutin_link']['session'] != session
          or data['cutin_link']['model'] != data['driving_model'] or raw['at'] != sample.source_ns
          or type(raw['scans']) is not list or len(raw['scans']) != 3):
        raise ValueError('misaligned radar')
      scans = [_decode(b) for b in raw['scans']]
      stamp = scans[-1][0]
      oldest = min(sample.source_ns, result.get('road_ns', sample.source_ns))
      if (raw.get('scan_ns') != stamp or not 0 < stamp <= oldest or sample.source_ns-stamp >= RADAR_SKEW_NS
          or not all(0 < a[0] and 20_000_000 <= b[0]-a[0] <= 85_000_000 for a, b in zip(scans, scans[1:]))):
        self.clear()
        return dict(result, radar={'state': 'stale'})
      car = events.get('carState')
      diag = dict(state='ok', scan_ns=stamp, age_ms=round((sample.source_ns-stamp)*1e-6, 2),
                  points=len(scans[-1][1]), left_bsm=car.get('leftBlindspot'), right_bsm=car.get('rightBlindspot'),
                  matches=[])
      stream = (session, data['driving_model'], data.get('dual_camera'), sample.ego_path is not None)
      if self.previous:
        old_stream, frame, ts, prior_stamp = self.previous
        if not (stream == old_stream and 0 < sample.frame-frame <= 3 and 0 < sample.source_ns-ts <= 155_000_000
                and 0 < stamp-prior_stamp <= 155_000_000):
          self.clear()
      self.previous = stream, sample.frame, sample.source_ns, stamp
      previous, self.links = self.links, {}
      tracks = result['tracks']
      if not tracks or not scans[-1][1]:
        diag['state'] = 'no_tracks' if not tracks else 'no_points'
        return dict(result, radar=diag)
      if len(tracks) > 32 or len({t['id'] for t in tracks}) != len(tracks):
        raise ValueError('invalid track list')
      proj = list(_project(scans, sample.source_ns, events.get('liveCalibration', .72)))
      candidates = _candidates(tracks, proj)
      bearings = {key: u for key, _, u in proj}
      detections = [item['box'] for item in result.get('detections', ())]
      if len(detections) > 128:
        raise ValueError('too many detections')
      counts = Counter(k for values in candidates.values() for k, _ in values)
      original = result['measurements']
      by_id = {e['trackId']: e for e in original}
      changes = {}
      notices = {}
      for tr in tracks:
        tid = tr['id']
        hits = candidates[tid]
        row = dict(track_id=tid, side=tr['side'], candidates=len(hits), decision='no_match')
        diag['matches'].append(row)
        if not hits:
          continue
        if len(hits) != 1 or counts[hits[0][0]] != 1:
          row['decision'] = 'ambiguous'
          continue
        key, x = hits[0]
        # A second detection at the projected bearing can belong to an
        # untracked vehicle. Do not use either depth in that case.
        u = bearings[key]
        if detections and sum(box[0]-.003 <= u <= box[2]+.003 for box in detections) != 1:
          row['decision'] = 'ambiguous'
          continue
        d, y, v, vy = scans[-1][1][key]
        row.update(radar_id=key, d_rel=round(d, 3), y_rel=round(y, 3), v_rel=round(v, 3), vy_rel=round(vy, 3),
                   camera_depth=round(x, 3), decision='unstable')
        if not _continuous(scans, key):
          continue
        points = [values[key] for _, values in scans]
        if (not sample.ego_change and sample.motion.healthy and not sample.motion.override and abs(car['yawRate']) <= .04
            and receding_side(tr, points)):
          row['receding_side'] = True
        # A fresh ID association has to survive another independent camera
        # exposure and radar scan. A clipped or display-only track cannot seed it.
        if (tr.get('clipped') or tr['side'] not in ('left', 'right') or sample.ego_change or sample.motion.override
            or not sample.motion.healthy or abs(car['yawRate']) > .04 or not finite(car['yawRate'])):
          row['decision'] = 'geometry_hold'
          continue
        identity = tid, tr['side'], tr.get('basis'), tr.get('camera', 'wide')
        self.links[identity] = key, scans[-1]
        prior = None if tr.get('motion_id_restored') else previous.get(identity)
        if not prior or prior[0] != key or not _continuous((prior[1], scans[-1]), key):
          row['decision'] = 'new_match'
          continue
        row['decision'] = 'matched'
        paired_ns = (result.get('road_view') or {}).get('capture_ns', sample.source_ns)
        if ((tr.get('partial_body') or tr.get('partial_car')) and not sample.ego_path and type(paired_ns) is int
            and stamp <= paired_ns and entering_body(tr, points, sample.motion.speed)):
          # Measured body intrusion is actionable as a notice. No outside
          # crossing was observed. It cannot populate the contact list.
          stage = 'entering' if tr['kind'] == 'car' else tr['partial_body']
          notices[tid] = dict(tr, state=stage, changed=stage != tr['state'], entry_basis='camera_radar_body',
                              entered_at=sample.source_ns * 1e-9 if stage == 'entering' else None)
        if tr['state'] in ('entering', 'confirmed') and tid not in by_id:
          row['steady_side'] = steady_side([points[key] for _, points in scans], tr['side'])
        if tr['state'] != 'confirmed' or tid not in by_id or not sample.motion.active:
          continue
        entry = by_id[tid]
        why, updated = _correct(entry, row, scans, sample.motion.speed)
        row.update(decision=why, camera_distance=entry['distance'], camera_closing=entry['closingSpeed'])
        if updated != entry:
          changes[tid] = updated
          if updated is not None:
            row.update(fused_distance=updated['distance'], fused_closing=updated['closingSpeed'])
      output = dict(result, radar=diag)
      if notices:
        output['tracks'] = [notices.get(t['id'], t) for t in tracks]
      if changes:
        corrected = [changes.get(e['trackId'], e) for e in original]
        output['measurements'] = entries([e for e in corrected if e is not None])
        output['camera_measurements'] = original
        output['plan'] = dict(result['plan'], basis='camera_only')
        if not output['measurements']:
          output['sent_empty_reason'] = 'radar_moving_out'
      return output
    except Exception:
      # The camera result remains untouched on unsupported/malformed input.
      self.clear()
      return dict(result, radar={'state': 'invalid'})
