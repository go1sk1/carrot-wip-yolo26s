"""Offline YOLO26s cut-in event replay. No Jetlink, device, networking or command publishers."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
from collections import Counter, deque
from dataclasses import asdict
from pathlib import Path
from statistics import median

from .detector import onnx_detector
from .recording import Recording, digest, pictures
from .tracking import MAX_GAP, Tracker

ROOT = Path(__file__).resolve().parents[2]


def image_evidence(samples):
  """Check recent outside evidence and independent motion of the car in the image.

  A lane projection can sweep across a parallel vehicle, particularly at long range.
  Reject expansion in place and changes of box height that only change the ground estimate.
  Units are fractions of the full image, independent of the network input resolution.
  """
  outside = [s for s in samples if s[1] >= 0.015]
  if len(outside) < 2 or samples[-1][0] - outside[0][0] < 140_000_000:
    return 'outside_unverified'
  old, new = outside[:4], list(samples)[-2:]
  edge = median(s[2] for s in new) - median(s[2] for s in old)
  if edge < 0.012:
    return 'weak_corner_motion'
  if not any(s[4] for s in old + new) and median(s[3] for s in new) - median(s[3] for s in old) < 0.006:
    return 'weak_center_motion'
  return None


class Episodes:
  """One event per contiguous approach. A missing track cannot finish an earlier crossing."""

  def __init__(self):
    self.active = {}
    self.finished = set()
    self.history = {}
    self.events = []
    self.holds = []
    self.last = None

  def finish(self, key, result, reason, point):
    event = self.active.pop(key)
    event.update(result=result, reason=reason, end=point)
    if result == 'confirmed':
      event['confirmed'] = point
    self.events.append(event)

  def interrupt(self, reason):
    for key in list(self.active):
      self.finish(key, 'unknown', reason, self.last)
    self.finished.clear()
    self.history.clear()

  def observe(self, point, tracks, hold):
    if hold:
      if self.holds and self.holds[-1]['reason'] == hold and self.holds[-1]['end'] == self.last:
        self.holds[-1]['end'] = point
        self.holds[-1]['frames'] += 1
      else:
        self.holds.append({'start': point, 'end': point, 'reason': hold, 'frames': 1})
      self.interrupt(hold)
    else:
      current = {t['id'] for t in tracks}
      for key in self.active.keys() - current:
        self.finish(key, 'unknown', 'lost_or_ambiguous', self.last)
      self.finished.intersection_update(current)
      for key in self.history.keys() - current:
        del self.history[key]
      for t in tracks:
        key, state = t['id'], t['state']
        if key in self.finished:
          if state in ('cleared', 'unknown', 'adjacent'):
            self.finished.remove(key)
            self.history.pop(key, None)
          continue
        history = self.history.setdefault(key, deque())
        if state in ('unknown', 'cleared'):
          history.clear()
        while history and point['eof_ns'] - history[0][0] > 1_600_000_000:
          history.popleft()
        x1, _, x2, _ = t['box']
        sign = 1 if t['side'] == 'left' else -1
        history.append((point['eof_ns'], t['gap'], x2 if sign == 1 else -x1, sign * (x1 + x2) / 2, t['clipped']))
        if state in ('approach', 'entering', 'confirmed'):
          event = self.active.setdefault(key, {'track': key, 'side': t['side'], 'kind': t['kind'], 'start': point, 'crossing': None, 'confirmed': None})
          if t['gap'] <= 0 and event['crossing'] is None:
            event['crossing'] = point
          elif t['gap'] > 0:
            event['crossing'] = None
          if state == 'confirmed':
            event.update(box=t['box'], score=t['confidence'], estimated_range_m=t['range_estimate'], observer=point)
            reason = image_evidence(history)
            self.finish(key, 'unknown' if reason else 'confirmed', reason or 'sustained_entry', point)
            self.finished.add(key)
        elif key in self.active:
          if state == 'canceled':
            self.finish(key, 'canceled', 'approach_stopped', point)
          else:
            self.finish(key, 'unknown', 'track_reset', point)
    self.last = point


def point_for(row, origin):
  return {'index': row.index, 'frame': row.frame, 'eof_ns': row.eof, 'seconds': round((row.eof - origin) / 1e9, 6)}


def _dump(value):
  return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def compute(video, recording, detector, directory, stride):
  import cv2
  import numpy as np

  cv2.setNumThreads(1)
  tracker, episodes = Tracker(), Episodes()
  timings, holds = [], Counter()
  prev = None
  origin = recording.index[0].eof
  with (directory / 'frames.jsonl').open('w', encoding='utf-8') as timeline:
    for row, frame in pictures(video, recording):
      scene = recording.scene(row)
      if row.index % stride:
        # A low-rate detector must not bridge a turn, pose outage or missing
        # model packet just because it occurred between two inference slots.
        if scene.hold:
          tracker.clear()
          episodes.interrupt(scene.hold)
        continue
      point = point_for(row, origin)
      hold = scene.hold
      if prev and (row.eof - prev.eof > MAX_GAP * 1e9 or row.frame - prev.frame > 6):
        hold = 'frame_gap'
      prev = row
      tracks, boxes, elapsed = [], [], None
      if hold:
        holds[hold] += 1
        tracker.clear()
      else:
        image = frame.to_ndarray(format='bgr24')
        started = time.perf_counter_ns()
        boxes = detector(image)
        tracks = tracker.observe(row.frame, row.eof / 1e9, boxes, scene.lane)
        elapsed = round((time.perf_counter_ns() - started) / 1e6, 3)
        timings.append(elapsed)
      episodes.observe(point, tracks, hold)
      result = dict(
        **point,
        hold=hold,
        speed_mps=scene.speed,
        yaw_rate=scene.yaw_rate,
        model_age_ms=scene.model_age_ms,
        pc_detection_ms=elapsed,
        boxes=[asdict(b) for b in boxes],
        tracks=tracks,
      )
      timeline.write(_dump(result) + '\n')
  episodes.interrupt('end_of_segment')
  events = sorted(episodes.events, key=lambda e: (e['start']['index'], e['track']))
  (directory / 'events.json').write_text(json.dumps({'events': events, 'holds': episodes.holds}, indent=2) + '\n', encoding='utf-8')
  summary = {
    'decoded': len(recording.index),
    'inferred': len(timings),
    'held': sum(holds.values()),
    'hold_reasons': dict(holds),
    'events': dict(Counter(e['result'] for e in events)),
    'confirmed_by_side': dict(Counter(e['side'] for e in events if e['result'] == 'confirmed')),
  }
  if timings:
    summary['pc_detection_ms'] = dict(zip(('median', 'p95', 'p99', 'max'), np.percentile(timings, [50, 95, 99, 100]).round(3).tolist(), strict=True))
  return summary


def replay(video, rlog, model, out, *, schema_root=ROOT, stride=1, reference='modelV2', movie=True):
  if video.suffix not in ('.ts', '.hevc') or rlog.suffix != '.zst' or not 1 <= stride <= 4:
    raise ValueError('Expected road HEVC or qcamera.ts, rlog.zst and stride 1..4')
  if out.exists():
    raise FileExistsError(out)
  hashes = {name: digest(path) for name, path in [('video', video), ('rlog', rlog), ('onnx', model)]}
  recording = Recording.read(rlog, video.suffix == '.ts', schema_root.resolve())
  detector = onnx_detector(model)
  out.parent.mkdir(parents=True, exist_ok=True)
  # Do not expose partial results if a late stream/index mismatch invalidates the segment.
  with tempfile.TemporaryDirectory(dir=out.parent, prefix='.replay-') as temp:
    result = Path(temp) / 'result'
    result.mkdir()
    summary = compute(video, recording, detector, result, stride)
    summary.update(
      schema=1,
      control_output=False,
      model='YOLO26s',
      input_size=list(detector.size),
      segment=recording.index[0].segment,
      sensor=recording.sensor,
      camera='qcamera' if recording.low_res else 'fcamera',
      reference=reference,
      stride=stride,
      sha256=hashes,
      duration_s=round((recording.index[-1].eof - recording.index[0].eof) / 1e9, 6),
    )
    (result / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    if movie:
      from .review import render

      render(video, recording, result, summary)
    if out.exists():
      raise FileExistsError(out)
    result.rename(out)
  return summary


def main():
  p = argparse.ArgumentParser(description=__doc__)
  for field in ('video', 'rlog', 'model', 'out'):
    p.add_argument('--' + field, type=Path, required=True)
  p.add_argument('--schema-root', type=Path, default=ROOT, help='Compatible openpilot checkout')
  p.add_argument('--stride', type=int, choices=range(1, 5), default=1, help='Use every Nth indexed frame')
  p.add_argument('--reference', default='modelV2', help='Label for the logged driving model, e.g. N16 or CD210')
  p.add_argument('--no-movie', action='store_false', dest='movie')
  print(_dump(replay(**vars(p.parse_args()))))


if __name__ == '__main__':
  main()
