"""Timestamped detection and longitudinal replay. Outputs are local observations only."""

from __future__ import annotations

import io
import time

from .longitudinal import DecelPlan, MAX_AGE_NS
from .snapshot import Hold, MAX_INPUT, MAX_RESULT, SD_SIZE, WIDE_SIZE
from .tracking import MAX_GAP, PathTracker, Tracker, virtual_view


class DetectionRows(list):
  """Weak proposals stay in process for one exposure. JSON only contains accepted rows."""
  def __init__(self, boxes):
    super().__init__({'box': [b.x1, b.y1, b.x2, b.y2], 'kind': b.cls, 'confidence': b.score} for b in boxes)
    self.secondary = getattr(boxes, 'secondary', ())


def filter_hood(boxes, camera, shape, lane=None, *, preview=False):
  """Reject only low, central passenger-car reflections in the verified wide FOV."""
  if camera != 'wide' or shape != (1928, 1208) or not boxes:
    return boxes
  # Normalized full-frame coordinates, after undoing the detector's letterbox.
  # On the road require the bottom to be below BOTH closest projected lane
  # points. This excludes only boxes the tracker cannot measure, with a margin
  # for the tracker's near-duplicate check. Parked previews have no lane data.
  bottom = 0.80
  if not preview:
    if lane is None or not lane.left or not lane.right:
      return boxes
    bottom = max(bottom, lane.left[0][0] + 0.02, lane.right[0][0] + 0.02)
  filtered = [
    b for b in boxes if not (
      b.cls == 2 and b.y2 >= bottom and b.score < 0.75 and 0.44 <= b.y1 <= 0.56
      and 0.30 <= b.x2 - b.x1 <= 0.50 and 0.39 <= b.mid <= 0.61
    )
  ]
  return boxes if len(filtered) == len(boxes) else filtered


# Geometry of the optional native center_v1 crop. The full camera calibration
# stays in the original field of view. Never use the crop as a camera sample.
CENTER_SIZE = (352, 240)
CENTER_ORIGIN = (788, 452)


def decode_jpeg(blob, expected=SD_SIZE):
  from PIL import Image
  import numpy as np

  with Image.open(io.BytesIO(blob), formats=('JPEG',)) as picture:
    if expected not in (SD_SIZE, WIDE_SIZE, CENTER_SIZE) or picture.size != expected or picture.mode != 'RGB':
      raise Hold('bad_jpeg')
    return np.asarray(picture)[:, :, ::-1]


class Pipeline:
  """One camera, no frame queue, at most one unconsumed visual measurement."""

  def __init__(self):
    self.tracker = Tracker()
    self.path_tracker = PathTracker()
    self.decel = DecelPlan()
    self.clear()

  def clear(self, *, verified_gap=False, interrupted=False):
    if interrupted:
      self.tracker.interrupt()
    elif verified_gap:
      self.tracker.pause()
    else:
      self.tracker.clear()
    self.path_tracker.clear()
    self.decel.reset()
    self.pending = None
    self.previous = None

  def infer(self, sample, detector, clock=time.monotonic, *, decoder=None):
    start = clock()
    if not 0 <= sample.age(start) < MAX_INPUT:
      self.clear()
      raise Hold('camera_stale')
    try:
      pixels = (decoder or decode_jpeg)(sample.jpeg, sample.preview_size)
      if sample.age(clock()) >= MAX_INPUT:
        raise Hold('decode_late')
      boxes = filter_hood(detector(pixels), sample.camera, sample.shape, sample.lane)
      result = self.evaluate(sample, boxes, clock())
      result['detections'] = DetectionRows(boxes)
      end = clock()
      if not 0 <= sample.age(end) < MAX_RESULT or (end - start) >= 0.030:
        raise Hold('detector_late')
      if result['plan_age_ms'] + (end - result.pop('_evaluated')) * 1000 >= MAX_AGE_NS * 1e-6:
        raise Hold('plan_late')
      result['elapsed_ms'] = round((end - start) * 1000, 3)
      result['estimated_age_ms'] = round(sample.age(end) * 1000, 3)
      return result
    except Exception:
      self.clear()
      raise

  def evaluate(self, sample, boxes, now):
    age = sample.age(now)
    if not 0 <= age < MAX_RESULT:
      self.clear()
      raise Hold('result_expired')
    car = sample.motion
    source = sample.source_ns
    # Convert elapsed time on this device to the source clock. The minimum
    # one-way transport delay is unknowable from a HUD snapshot.
    at = source + round(age * 1e9)
    path = sample.ego_path
    motion_path = path or sample.motion_path
    if ((sample.lane is None) == (path is None)
        or (motion_path and (sample.camera != 'wide' or not car.healthy
                             or car.gear not in ('drive', 'low', 'sport', 'eco')))):
      self.clear()
      raise Hold('lane_unavailable')
    stream = motion_path.stream if motion_path else None
    identity = sample.camera, path is not None, stream, car.override
    if self.previous is not None:
      (camera, was_path, prior, override), frame, stamp = self.previous
      switched = was_path != (path is not None)
      comparable = prior is not None and stream is not None
      if (camera != sample.camera or source - stamp > MAX_GAP * 1e9 or sample.frame - frame > 6
          or override != car.override or ((switched or comparable) and prior != stream)):
        self.clear()
      elif sample.frame <= frame or source <= stamp:
        raise Hold('repeated_frame')
      elif switched:
        # Only the independent, ego-compensated observations can span
        # this transition. A previous control decision cannot.
        self.tracker.clear()
        self.pending = None
        self.decel.reset()
    dt = min(0.1, (source - self.previous[2]) * 1e-9) if self.previous else 0.05
    self.previous = identity, sample.frame, source
    observed = []
    if motion_path is not None:
      observed = self.path_tracker.observe(sample.frame, source, boxes, motion_path, lane=sample.lane,
                                           allow_entry=car.active and not sample.ego_change and not car.override)
    else:
      self.path_tracker.clear()
    tracks = self.tracker.observe(sample.frame, source * 1e-9, boxes, sample.lane, sample.ego_change)
    if path or sample.ego_change:
      tracks = observed
    elif observed:
      # Exactly one row per measured box. Keep a paint-based contact
      # when available. An independent entry must pass both the physical
      # footprint test and any visible boundary on the last two exposures.
      by_box = {tuple(t['box']): i for i, t in enumerate(tracks)}
      for other in observed:
        i = by_box.get(tuple(other['box']))
        if i is None:
          tracks.append(other)
          continue
        tr = tracks[i]
        if other['side'] != tr['side']:
          continue
        tr['motion_id'] = other['id']
        if other['entry'] and not tr['entry']:
          tracks[i] = other
        elif other['state'] == 'approach' and tr['state'] == 'adjacent':
          tr.update(state='approach', changed=other['changed'], entry_basis='ego_motion')
    confirmed = [t for t in tracks if not sample.ego_change and t['entry'] and t['state'] == 'confirmed']
    # A preview can arrive before its matching model. Never move the model's
    # timestamp forward. Only evaluate a deferred measurement once, with fresh
    # corroboration from the same track and the new driver's inputs.
    pending, self.pending = self.pending, None
    selected, stamp = confirmed, source
    if source > sample.model_ns:
      selected = []
      if confirmed and car.active and car.healthy and not car.override and car.gear in ('drive', 'low', 'sport', 'eco'):
        self.pending = (source, confirmed)
        if pending is not None:
          prior, old = pending
          # IDs survive label flicker only after a strong geometric match.
          live = {(t['id'], t['clipped']) for t in confirmed}
          if prior <= sample.model_ns and 0 < at - prior < MAX_AGE_NS:
            selected = [t for t in old if (t['id'], t['clipped']) in live]
            if selected:
              stamp = prior
    plan = self.decel.step(car, selected, stamp, sample.model_ns, at, dt, strength=sample.strength)
    if plan['reason'] == 'stale_or_repeat' and stamp > sample.model_ns:
      plan['reason'] = 'awaiting_model' if self.pending else 'no_aligned_contact'
    return {
      'frame': sample.frame,
      'camera': sample.camera,
      'cruise': sample.cruise,
      'n16_ms': round(sample.model_ms, 3),
      'boxes': len(boxes),
      'tracks': tracks,
      'ego_path': {'yaw_rad_s': round(path.yaw, 5), 'speed_m_s': round(path.speed, 3)} if path else None,
      'native_path': [] if path else [[p[1], p[0]] for p in sample.lane.path if 0 <= p[0] <= 1 and 0 <= p[1] <= 1],
      'native_lanes': [] if path or sample.lane.virtual_width else [[[p[1], p[0]] for p in line] for line in (sample.lane.left, sample.lane.right)],
      'virtual_lane': virtual_view(sample.lane, *sample.preview_size),
      'source_ns': source,
      'measurements': [t['entry'] for t in confirmed] if car.healthy and not car.override and (not path or car.active) else [],
      'plan': plan,
      'plan_age_ms': (at - stamp) * 1e-6,
      '_evaluated': now,
      'control_output': False,
    }
