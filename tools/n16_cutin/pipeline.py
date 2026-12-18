"""Timestamped detection and longitudinal replay. Outputs are local observations only."""

from __future__ import annotations

import io
import time

from .longitudinal import DecelPlan, MAX_AGE_NS
from .snapshot import Hold, MAX_INPUT, MAX_RESULT, OPTIONAL_LIMIT_MS, SD_SIZE, WIDE_SIZE
from .tracking import MAX_GAP, Tracker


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
  return [
    b for b in boxes if not (
      b.cls == 2 and b.y2 >= bottom and b.score < 0.75 and 0.44 <= b.y1 <= 0.56
      and 0.30 <= b.x2 - b.x1 <= 0.50 and 0.39 <= b.mid <= 0.61
    )
  ]


def decode_jpeg(blob, expected=SD_SIZE):
  from PIL import Image
  import numpy as np

  with Image.open(io.BytesIO(blob), formats=('JPEG',)) as picture:
    if expected not in (SD_SIZE, WIDE_SIZE) or picture.size != expected or picture.mode != 'RGB':
      raise Hold('bad_jpeg')
    return np.ascontiguousarray(np.asarray(picture)[:, :, ::-1])


def detection_input(sample):
  pixels = decode_jpeg(sample.jpeg, sample.preview_size)
  # Yield the larger engine on the same frames that already skip road work.
  # Keep full FOV and the original capture identity and viewer image.
  limited = sample.preview_size == WIDE_SIZE and sample.model_ms >= OPTIONAL_LIMIT_MS
  if limited:
    import cv2
    pixels = cv2.resize(pixels, SD_SIZE, interpolation=cv2.INTER_AREA)
  return pixels, limited


class Pipeline:
  """One camera, no frame queue, at most one unconsumed visual measurement."""

  def __init__(self):
    self.tracker = Tracker()
    self.decel = DecelPlan()
    self.clear()

  def clear(self):
    self.tracker.clear()
    self.decel.reset()
    self.pending = None
    self.previous = None

  def infer(self, sample, detector, clock=time.monotonic):
    start = clock()
    if not 0 <= sample.age(start) < MAX_INPUT:
      self.clear()
      raise Hold('camera_stale')
    try:
      pixels, limited = detection_input(sample)
      if sample.age(clock()) >= MAX_INPUT:
        raise Hold('decode_late')
      boxes = filter_hood(detector(pixels), sample.camera, sample.shape, sample.lane)
      result = self.evaluate(sample, boxes, clock())
      result['wide_limited'] = limited
      result['detections'] = [{'box': [b.x1, b.y1, b.x2, b.y2], 'confidence': b.score, 'kind': b.cls} for b in boxes]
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
    if self.previous is not None:
      stream, frame, stamp = self.previous
      if stream != sample.camera or source - stamp > MAX_GAP * 1e9 or sample.frame - frame > 6:
        self.clear()
      elif sample.frame <= frame or source <= stamp:
        raise Hold('repeated_frame')
    dt = min(0.1, (source - self.previous[2]) * 1e-9) if self.previous else 0.05
    self.previous = sample.camera, sample.frame, source
    tracks = self.tracker.observe(sample.frame, source * 1e-9, boxes, sample.lane, sample.ego_change)
    confirmed = [t for t in tracks if t['entry'] and t['state'] == 'confirmed']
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
          live = {(t['id'], t['kind'], t['clipped']) for t in confirmed}
          if prior <= sample.model_ns and 0 < at - prior < MAX_AGE_NS:
            selected = [t for t in old if (t['id'], t['kind'], t['clipped']) in live]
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
      'native_path': [[p[1], p[0]] for p in sample.lane.path if 0 <= p[0] <= 1 and 0 <= p[1] <= 1],
      'native_lanes': [[[p[1], p[0]] for p in line] for line in (sample.lane.left, sample.lane.right)],
      'source_ns': source,
      'measurements': [t['entry'] for t in confirmed] if car.healthy and not car.override else [],
      'plan': plan,
      'plan_age_ms': (at - stamp) * 1e-6,
      '_evaluated': now,
      'control_output': False,
    }
