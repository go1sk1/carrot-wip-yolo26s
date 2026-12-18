"""Optional synchronized camera worker with a bounded deadline and wide-only fallback."""

from __future__ import annotations

import base64
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as WorkerTimeout
from dataclasses import dataclass

from .fusion import Fusion, paired, projection
from .pipeline import decode_jpeg
from .snapshot import Hold, Input, MAX_INPUT, MAX_RESULT, OPTIONAL_LIMIT_MS
from .tracking import Tracker


@dataclass
class Job:
  future: object
  start: float
  sample: object
  transform: object
  received: float
  pair_entry: bool = False


class DualCamera:
  def __init__(self, schema, primary, clock=time.monotonic):
    self.clock = clock
    self.primary = primary
    self.reader = Input(schema, 'road')
    self.tracker = Tracker()
    self.fusion = Fusion()
    self.pool = self.peer = self.pending = None
    self.session = None
    self.fault = False
    self.reason = 'off'

  def clear(self):
    self.tracker.clear()
    self.fusion.clear()

  @property
  def has_road_contact(self):
    return any(camera == 'road' for camera, _ in self.fusion.first)

  def close(self):
    if self.pool is not None:
      self.pool.shutdown(wait=True, cancel_futures=True)
      self.pool = self.pending = None
    if self.peer is not None:
      self.peer.model.close()
      self.peer = None
    self.clear()

  def _detect(self, jpeg):
    if self.peer is None:
      from .detector import Detector
      self.peer = Detector(self.primary.model.new_context(), self.primary.size)
    return self.peer(decode_jpeg(jpeg))

  def _skip(self, reason):
    self.reason = reason
    self.clear()
    return None

  def begin(self, data, received, wide=None, events=None):
    session = data.get('cutin_link', {}).get('session')
    if session != self.session:
      self.reader = Input(self.reader.schema, 'road')
      self.session = session
      self.clear()
    if data.get('dual_camera') is not True:
      if self.pool and (self.pending is None or self.pending.done()):
        self.close()
      self.fault = False
      return self._skip('off')
    if self.fault:
      return self._skip('road_fault')
    # Leave the last 5 ms of the 20 Hz cycle to the driving model. The
    # optional road view cannot delay the primary wide measurement.
    if wide is not None and not 0 < wide.model_ms < OPTIONAL_LIMIT_MS:
      return self._skip('n16_priority')
    cameras = data.get('cameras', {})
    frame = cameras.get('road')
    if not paired(cameras.get('wide'), frame):
      return self._skip('road_unpaired')
    if self.pending is not None:
      if not self.pending.done():
        return self._skip('road_busy')
      # A timed-out worker may finish later. Its result is never reused.
      if isinstance(self.pending.exception(), (RuntimeError, MemoryError)):
        self.fault = True
        return self._skip('road_fault')
      self.pending = None
    sample = transform = None
    start = self.clock()
    try:
      if wide is not None:
        sample = self.reader.sample(received, data, start, events=events)
        transform = projection(wide, sample)
        jpeg = sample.jpeg
      elif data.get('preview_only') is True:
        if ((frame['width'], frame['height']) != (384, 240) or not 0 <= start - received < MAX_INPUT or
            not 0 <= data['sent'] - frame['capture_ns'] * 1e-9 < MAX_INPUT):
          return self._skip('preview_stale')
        jpeg = base64.b64decode(frame['jpeg'], validate=True)
        if not 0 < len(jpeg) <= 20480:
          return self._skip('jpeg_size')
      else:
        return self._skip('no_sample')
      if self.pool is None:
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='road')
      self.pending = self.pool.submit(self._detect, jpeg)
      grant = (sample is not None and data.get('pair_entry') is True and data.get('n16_ready') is True
               and data.get('preview_only') is False and sample.motion.active and sample.motion.healthy
               and not sample.motion.override and not sample.ego_change
               and sample.motion.gear in ('drive', 'low', 'sport', 'eco'))
      return Job(self.pending, start, sample, transform, received, grant)
    except (ValueError, KeyError, TypeError, ArithmeticError):
      return self._skip('road_input')
    except (RuntimeError, MemoryError):
      self.fault = True
      return self._skip('road_fault')

  def finish(self, job, result):
    if job is None:
      return result
    try:
      # Leave time for association within the observer's 30 ms budget.
      boxes = job.future.result(timeout=max(0., job.start + .025 - self.clock()))
      self.pending = None
      now = self.clock()
      if now - job.start >= .030 or not 0 <= now - job.received < MAX_RESULT:
        raise Hold('road_late')
      s = job.sample
      if s is None:
        # Parked previews have no verified calibration. Never paint road
        # coordinates directly on a wide image or issue a measurement.
        fused = dict(result, dual_active=True, road_boxes=len(boxes))
      else:
        if (not 0 <= s.age(now) < MAX_RESULT or result['frame'] != s.frame or
            result['camera'] != 'wide'):
          raise Hold('road_expired')
        tracks = self.tracker.observe(s.frame, s.source_ns * 1e-9, boxes, s.lane, s.ego_change)
        detections = [{'box': [b.x1, b.y1, b.x2, b.y2], 'kind': b.cls, 'confidence': b.score} for b in boxes]
        other = {'frame': s.frame, 'tracks': tracks, 'detections': detections, 'source_ns': s.source_ns,
                 'pair_entry': job.pair_entry, 'speed': s.motion.speed}
        fused = self.fusion.merge(result, other, job.transform)
      end = self.clock()
      if end - job.start >= .030 or (s is not None and s.age(end) >= MAX_RESULT):
        raise Hold('road_late')
      self.reason = 'paired'
      fused['elapsed_ms'] = round((end - job.start) * 1000, 3)
      return fused
    except (WorkerTimeout, ValueError, KeyError, TypeError, ArithmeticError, OSError):
      self._skip('road_unavailable')
    except Exception:
      self.fault = True
      self._skip('road_fault')
    return result
