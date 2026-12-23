"""Passive SSD driving records; a fresh P gear seals and verifies each trip.

An independent low-priority service reads existing status files at 2 Hz. It
never requests camera frames, changes settings or publishes control messages.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import threading
import time
import uuid

from .display_tracks import live_notice_review, read_notice_model
from .snapshot import screen_timing, wide_result
from .wire import atomic, dumps

ROOT = Path('/run/carrot-data/n16-cutin/driving')
RUNTIME = Path('/run/n16-cutin')
NOTICE_MODEL = read_notice_model()
PENDING = re.compile(r'pending-[a-f0-9]{32}\.jsonl\Z')
MAX_ACTIVE = 512 * 1024 * 1024
MAX_TOTAL = 4 * 1024 * 1024 * 1024
RESERVE = 512 * 1024 * 1024


def read(path):
  try:
    with path.open('rb') as f:
      data = f.read(256 * 1024 + 1)
    value = json.loads(data) if len(data) <= 256 * 1024 else None
    return value if isinstance(value, dict) else {}
  except (OSError, ValueError):
    return {}


def fresh(stamp, now, limit):
  return type(stamp) in (int, float) and math.isfinite(stamp) and 0 <= now - stamp < limit


def recovery_totals(observer, now):
  # The 2 Hz recorder would otherwise miss most three-frame restarts.
  # Totals are scoped to the observer process, not to one trip or planner.
  counts = observer.get('counts')
  started = observer.get('started_at')
  if (not isinstance(counts, dict) or not fresh(observer.get('updated'), now, .3)
      or not fresh(started, now, math.inf) or started > observer['updated']):
    return None
  keys = ('n16_recovery', 'n16_gap', 'n16_timing', 'camera_stale', 'lane_unavailable', 'observing',
          'wide_display_frames', 'wide_display_boxes', 'road_display_frames', 'road_display_boxes', 'verified_model_gap',
          'wide_secondary', 'road_secondary', 'cooldown', 'detector_late', 'late_input', 'decode_late',
          'dual_frames', 'road_priority', 'road_spaced', 'body_notices', 'receding_side_suppressed',
          'center_frames', 'center_boxes', 'center_late', 'extra_rejected', 'road_matched_frames',
          'road_rechecks', 'road_recovered', 'road_recheck_late')
  filtered = {k: v for k, v in counts.items()
              if isinstance(k, str) and (k in keys or re.fullmatch(r'recovery_after_[a-zA-Z0-9_]{1,32}', k))
              and type(v) is int and 0 <= v < 2**63}
  if not filtered or len(filtered) > 48:
    return None
  return {'started_at': started, 'updated': observer['updated'], 'counts': filtered}


def radar_snapshot(observer, link, now):
  history = observer.get('radar_history') or {}
  session = link.get('session')
  if (not session or history.get('session') != session or not fresh(history.get('updated'), now, 1.5)
      or history.get('model') != link.get('driving_model')):
    return {}
  feedback = link.get('feedback') or {}
  plans = {}
  if feedback.get('session') == session:
    plans = {(p['frame'], p['source_ns']): p for p in feedback.get('plans', ())}
  events = []
  for e in history.get('recent', ())[-16:]:
    age = link.get('peer_ns', 0) - e['source_ns']
    if 0 <= age < 1_500_000_000:
      events.append(dict(e, plan=plans.get((e['frame'], e['source_ns']))))
  return {'radar': dict(frame=history['frame'], state=history['state'], points=history['points'],
                        counts=history['counts'], sample=history.get('sample'), recent=events)}


class RadarJournal:
  """Emit bounded diagnostic records off the observation and planning threads."""
  def __init__(self):
    self.last = -math.inf
    self.last_event = None

  def emit(self, row, now, version):
    radar = row.get('radar')
    if not radar:
      return
    recent = radar['recent']
    event = recent[-1] if recent else None
    if event == self.last_event and now - self.last < 30.:
      return
    payload = dict(event='yolo_radar', version=version, frame=radar['frame'], state=radar['state'],
                   points=radar['points'], counts=radar['counts'], control_enabled=row['control_enabled'],
                   strength=row['strength'], contacts=recent[-3:], sample=radar.get('sample'))
    if len(dumps(payload)) > 6000:
      payload['contacts'] = recent[-1:]
    data = dumps(payload)
    if len(data) <= 6000:
      print(data.decode('utf-8'), flush=True)
      self.last, self.last_event = now, event


def camera_timing(link, observer, now, video, road, canvas):
  """2 Hz diagnostic sample. Keep source, receiver and page clocks separate."""
  session = link.get('session')
  if not session or not link.get('connected') or not fresh(link.get('updated'), now, .3):
    return None
  out = {}
  for key, packet, field in (('wide', video, 'frame'), ('road', road, 'road_video')):
    image = packet.get(field)
    if (not isinstance(image, dict) or packet.get('session') != session
        or not fresh(packet.get('received'), now, .35)):
      continue
    frame, stamp, reply = image.get('frame'), image.get('capture_ns'), packet.get('reply_ns')
    if not (type(frame) is int and 0 < frame < 2**32 and type(stamp) is int and type(reply) is int
            and 0 < stamp <= reply < 2**63 and reply - stamp < 200_000_000):
      continue
    sample = {'frame': frame, 'capture_ns': stamp, 'reply_ns': reply, 'received': packet['received']}
    sent = packet.get('sent')
    if type(sent) in (int, float) and stamp * 1e-9 <= sent <= reply * 1e-9 + 1e-8:
      sample['sent'] = sent
    out[key] = sample
  if out:
    for key in ('reconnects', 'video_frames'):
      n = link.get(key)
      if type(n) is int and 0 <= n < 2**63:
        out[key] = n
    counts = link.get('transfer_counts')
    if isinstance(counts, dict):
      keys = ('replies', 'slow_replies', 'one_skipped', 'multi_skipped', 'timing_attached',
              'timeout_open', 'timeout_send', 'timeout_headers', 'timeout_body', 'timeout_elapsed',
              'service_refused', 'exchange', 'response_rejected', 'response_format', 'camera_packet', 'session_wait')
      out['transfer_counts'] = {k: counts[k] for k in keys if type(counts.get(k)) is int and 0 <= counts[k] < 2**63}
    for key in ('wide_video', 'road_video'):
      values = link.get(key)
      if isinstance(values, dict):
        out[key] = {k: values[k] for k in ('frames', 'gaps_90ms', 'gaps_350ms', 'max_gap_ms', 'max_capture_gap_ms')
                    if type(values.get(k)) in (int, float) and 0 <= values[k] < 2**53}
    # Tag only the exact observation. A newer JPEG can precede its result.
    current = observer.get('current') or {}
    wide = out.get('wide')
    if (wide and observer.get('state') == 'observing' and current.get('driving_model') == link.get('driving_model')
        and current.get('source_ns') == wide['capture_ns'] and current.get('frame') == wide['frame']
        and fresh(observer.get('updated'), now, .25) and observer['updated'] >= wide['received']):
      wide['result_at'] = observer['updated']
      paired = current.get('road_view') or {}
      other = out.get('road')
      if (other and paired.get('frame') == other['frame'] and paired.get('capture_ns') == other['capture_ns']
          and observer['updated'] >= other['received']):
        other['result_at'] = observer['updated']
    independent = observer.get('road_display') or {}
    if ('road' in out and independent.get('session') == session and independent.get('frame') == out['road']['frame']
        and independent.get('capture_ns') == out['road']['capture_ns'] and independent.get('received') == out['road']['received']):
      duration = independent.get('elapsed_ms')
      if type(duration) in (int, float) and 0 <= duration < 240:
        out['road']['elapsed_ms'] = duration
  if canvas.get('session') == session and fresh(canvas.get('updated'), now, .8):
    page = screen_timing(canvas.get('values'), session)
    if page:
      out['page'] = dict(page, received=canvas['updated'])
  return out or None


def measured_view(view, keys):
  # Preserve the origin of a real ID across lane holds. No pixels, motion,
  # predictions, low-score proposals or alert state belong to this history.
  result = {k: view[k] for k in keys if k in view}
  fields = ('visual_id', 'image_hits', 'first_frame', 'box', 'kind', 'confidence', 'native_center', 'native_confirmed', 'road_recheck')
  rows = [{k: d[k] for k in fields if k in d} for d in (view.get('display') or ())
          if isinstance(d, dict) and d.get('visual_id') and d.get('image_hits') and not d.get('secondary')
          and not d.get('estimated') and not d.get('image_match') and not d.get('road_match')]
  if rows:
    result['image_tracks'] = rows
  return result


def snapshot(link, observer, now, frame=None, cpu=None):
  if link.get('connected') is not True or not fresh(link.get('updated'), now, .3):
    return None
  app = link.get('application') or {}
  vehicle = app.get('vehicle') or {}
  age = vehicle.get('age_ms')
  delay = link.get('roundtrip_ms', 0)
  if (vehicle.get('fresh') is not True or type(age) not in (int, float) or type(delay) not in (int, float)
      or not 0 <= age + delay + (now - link['updated']) * 1000 < 300
      or vehicle.get('gear') not in ('park', 'drive', 'reverse', 'neutral')):
    return None
  # Match a detection only to the current authenticated receiver session.
  current = observer.get('current') or {}
  frame = frame or {}
  detection_live = (observer.get('state') == 'observing' and fresh(observer.get('updated'), now, .25)
                    and current.get('driving_model') == link.get('driving_model')
                    and frame.get('session') == link.get('session') and current.get('source_ns', 0) > 0)
  result_keys = ('frame', 'camera', 'source_ns', 'driving_model', 'n16_ms', 'elapsed_ms', 'center_ms', 'center_detections', 'cruise', 'tracks',
                 'detections', 'display', 'plan', 'measurements', 'dual_active', 'road_view', 'ego_path',
                 'radar', 'camera_measurements', 'cutin_decision')
  detection = {k: current[k] for k in result_keys if k in current} if detection_live else None
  review = live_notice_review(observer, current, link, NOTICE_MODEL, now) if detection else None
  if review and 'cutin_decision' not in detection:
    detection['notice_review'] = review
  if detection and isinstance(detection.get('road_view'), dict):
    road = detection['road_view']
    detection['road_view'] = {k: road[k] for k in ('frame', 'capture_ns', 'detections', 'display') if k in road}
  app_keys = ('sampled_ns', 'age_ms', 'supported', 'applied', 'long_active', 'beforeAcceleration',
              'afterAcceleration', 'commanded_acceleration', 'frameId', 'sourceTimestampNs',
              'reason', 'controller_confirmed', 'selected_plan_ns', 'plan_source')
  # Screen-only boxes are never measurements. Preserve camera identities
  # independently, even when the main observation has been cancelled.
  views = {}
  session = link.get('session')
  wide = wide_result(observer, session, now)
  if wide and wide.get('driving_model') == link.get('driving_model'):
    views['wide_display'] = measured_view(wide, ('frame', 'source_ns', 'n16_ms', 'elapsed_ms', 'detections', 'center_detections'))
  if session and observer.get('state') == 'lane_unavailable':
    for road in (observer.get('road_display'), cpu):
      if (not isinstance(road, dict) or road.get('session') != session or not fresh(road.get('received'), now, .2)
          or (road is cpu and road.get('driving_model') != link.get('driving_model'))
          or type(road.get('capture_ns')) is not int
          or road.get('capture_ns', 0) <= views.get('road_display', {}).get('capture_ns', 0)):
        continue
      views['road_display'] = measured_view(road, ('frame', 'capture_ns', 'elapsed_ms', 'cpu', 'detections', 'recheck_detections'))
  # Keep a short confirmed intervention even if the 2 Hz recorder samples
  # on either side of it. The timestamp identifies the original plan.
  feedback = link.get('feedback') or {}
  change = feedback.get('last_change') if isinstance(feedback, dict) and session and feedback.get('session') == session else None
  if isinstance(change, dict) and fresh(change.get('at'), now, 1.5):
    views['recent_cutin_change'] = change
  try:
    views.update(radar_snapshot(observer, link, now))
  except (KeyError, ValueError, TypeError, AttributeError):
    pass
  return {**views, 'gear': vehicle['gear'], 'vehicle': dict(vehicle), 'detection_state': observer.get('state'),
          'detection': detection, 'application': {k: app[k] for k in app_keys if k in app},
          'recovery_totals': recovery_totals(observer, now),
          'control_enabled': link.get('control_enabled'), 'strength': link.get('strength')}


def sync_directory(path):
  fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
  try:
    os.fsync(fd)
  finally:
    os.close(fd)


class Recorder:
  def __init__(self, root=ROOT, runtime=RUNTIME):
    self.root, self.runtime = Path(root), Path(runtime)
    self.radar_journal = RadarJournal()
    self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if self.root.resolve() != self.root or self.runtime.resolve() != self.runtime:
      raise ValueError('Unexpected recording directory')
    self.active = self.root / '.active.jsonl'
    if self.active.is_symlink():
      raise ValueError('Unexpected recording link')
    self.boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    self.install = read(self.root.parent / 'install.json')
    self.state_lock = threading.Lock()
    self.last_saved = read(self.root / 'last-save.json')
    self.saving = False
    self.repair_tail()
    self.report('recording' if self.active.exists() else 'waiting', 0)

  def repair_tail(self):
    if not self.active.exists():
      return
    # A sudden power loss can leave one incomplete final line. Keep every
    # complete durable sample, including samples from an earlier boot.
    with self.active.open('r+b') as f:
      size = f.seek(0, os.SEEK_END)
      f.seek(max(0, size - 65536))
      tail = f.read()
      if tail and not tail.endswith(b'\n'):
        end = tail.rfind(b'\n')
        if end < 0 and size > 65536:
          raise ValueError('Recording tail exceeds sample bound')
        f.truncate(max(0, size - len(tail) + end + 1))
        f.flush()
        os.fsync(f.fileno())

  def report(self, state, percent=0, **extra):
    with self.state_lock:
      atomic(self.runtime / 'recording.json', dumps({
        'state': state, 'percent': max(0, min(100, int(percent))),
        'updated': time.monotonic(), 'boot_id': self.boot,
        'last_saved': self.last_saved, **extra,
      }))

  def tick(self, link, observer, now=None):
    cpu = read(self.runtime / 'road-cpu.json') if observer.get('state') == 'lane_unavailable' else None
    video = read(self.runtime / 'video.json')
    value = snapshot(link, observer, time.monotonic() if now is None else now, video, cpu)
    if value is None:
      return None
    gear = value['gear']
    try:
      self.radar_journal.emit(value, time.monotonic() if now is None else now, self.install.get('component_version'))
    except (OSError, ValueError, TypeError, KeyError):
      pass
    if self.active.exists() and self.active.stat().st_size == 0:
      self.active.unlink()
    if gear == 'park' and not self.active.exists():
      return None
    if self.active.exists() and self.active.stat().st_size >= MAX_ACTIVE:
      if gear != 'park':
        if not self.saving:
          self.report('error', error='주행기록 임시 공간이 가득 찼습니다. P단에서 저장해 주세요.')
        return None
    elif not (gear == 'park' and self.active.exists()):
      total = sum(p.stat().st_size for p in self.root.iterdir() if p.is_file() and not p.is_symlink())
      if shutil.disk_usage(self.root).free < RESERVE or total >= MAX_TOTAL:
        # Preserve existing user records; never delete trips to make room.
        if not self.saving:
          self.report('error', error='주행기록 저장공간을 확인해 주세요. 기존 기록은 보존됩니다.')
        return None
      row = dict(value, schema=1, utc=datetime.now(timezone.utc).isoformat(),
                 monotonic_s=time.monotonic(), boot_id=self.boot,
                 source=self.install.get('source_commit'), version=self.install.get('component_version'))
      # Discard optional timing before any existing field, never slow
      # the camera or append pixels, paths or browser identifiers.
      try:
        remote = read(self.runtime / 'road-video.json')
        canvas = read(self.runtime / 'screen-timing.json')
        timing = camera_timing(link, observer, time.monotonic() if now is None else now, video, remote, canvas)
        if timing:
          cpu = read(self.runtime / 'road-cpu-state.json')
          if fresh(cpu.get('updated'), time.monotonic() if now is None else now, 2.5):
            timing['cpu'] = {k: cpu[k] for k in ('frames', 'wide_frames', 'detail_frames', 'center_frames', 'center_late', 'center_busy')
                             if type(cpu.get(k)) is int and 0 <= cpu[k] < 2**63}
          row['camera_timing'] = timing
      except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        pass
      data = dumps(row) + b'\n'
      if len(data) > 65536 and 'camera_timing' in row:
        row.pop('camera_timing')
        data = dumps(row) + b'\n'
      if len(data) > 65536 and 'recent_cutin_change' in row:
        row.pop('recent_cutin_change')
        data = dumps(row) + b'\n'
      if len(data) > 65536 and row.get('detection', {}) and 'notice_review' in row['detection']:
        row['detection'].pop('notice_review')
        data = dumps(row) + b'\n'
      if len(data) > 65536 and row.get('detection') and 'cutin_decision' in row['detection']:
        row['detection'].pop('cutin_decision')
        row['detection']['tracks'] = [{k: v for k, v in t.items() if k != 'candidate_state'} for t in row['detection']['tracks']]
        data = dumps(row) + b'\n'
      if len(data) > 65536:
        # Optional diagnostics must never displace an existing driving record.
        row.pop('wide_display', None)
        row.pop('road_display', None)
        row.pop('recovery_totals', None)
        row.pop('radar', None)
        if row.get('detection'):
          row['detection'].pop('radar', None)
          row['detection'].pop('camera_measurements', None)
        data = dumps(row) + b'\n'
      if len(data) > 65536:
        raise ValueError('Driving sample exceeds size limit')
      fd = os.open(self.active, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
      with os.fdopen(fd, 'ab') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if gear == 'park':
      target = self.root / ('pending-' + uuid.uuid4().hex + '.jsonl')
      self.active.rename(target)
      sync_directory(self.root)
      return target
    if not self.saving:
      self.report('recording')
    return None

  def finalize(self, source):
    source = Path(source)
    if source.parent != self.root or not PENDING.fullmatch(source.name) or source.is_symlink() or source.resolve() != source:
      raise ValueError('Unexpected pending record')
    stage = self.root / ('.saving-' + uuid.uuid4().hex + '.gz')
    size, done, rows = source.stat().st_size, 0, 0
    digest = hashlib.sha256()
    began = time.monotonic()
    self.saving = True
    self.report('saving', 0, bytes_done=0, bytes_total=size)
    try:
      if shutil.disk_usage(self.root).free < size + RESERVE:
        raise OSError('Insufficient space to verify saved driving record')
      with source.open('rb') as src, stage.open('xb') as raw:
        with gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=1, mtime=0) as out:
          for chunk in iter(lambda: src.read(256 * 1024), b''):
            out.write(chunk)
            digest.update(chunk)
            rows += chunk.count(b'\n')
            done += len(chunk)
            self.report('saving', 75 * done / max(1, size), bytes_done=done, bytes_total=size)
        raw.flush()
        os.fsync(raw.fileno())
      checked = hashlib.sha256()
      done = 0
      with gzip.open(stage, 'rb') as f:
        for chunk in iter(lambda: f.read(256 * 1024), b''):
          checked.update(chunk)
          done += len(chunk)
          self.report('saving', 75 + 20 * done / max(1, size), bytes_done=done, bytes_total=size)
      if checked.digest() != digest.digest() or done != size:
        raise ValueError('Saved driving record verification failed')
      name = 'drive-' + digest.hexdigest() + '.jsonl.gz'
      final = self.root / name
      if final.exists():
        # A previous boot may have committed the file before clearing pending.
        existing = hashlib.sha256()
        if final.is_symlink():
          raise ValueError('Unexpected saved record link')
        with gzip.open(final, 'rb') as f:
          for chunk in iter(lambda: f.read(256 * 1024), b''):
            existing.update(chunk)
        if existing.digest() != digest.digest():
          raise ValueError('Existing saved record does not match')
        stage.unlink()
      else:
        stage.rename(final)
      info = {'file': name, 'sha256': digest.hexdigest(), 'samples': rows,
              'uncompressed_bytes': size, 'compressed_bytes': final.stat().st_size,
              'saved_utc': datetime.now(timezone.utc).isoformat(), 'trigger': 'verified_park_gear'}
      atomic(final.with_suffix('.json'), dumps(info))
      sync_directory(self.root)
      atomic(self.root / 'last-save.json', dumps(info))
      source.unlink()
      sync_directory(self.root)
      self.last_saved = info
      # A tiny trip can finish between two viewer polls. Keep the verified
      # 100% indication visible before acknowledging completion; new driving
      # samples continue independently during this short feedback interval.
      self.report('saving', 100, bytes_done=size, bytes_total=size)
      time.sleep(max(0., 1. - (time.monotonic() - began)))
      self.report('complete', 100, bytes_done=size, bytes_total=size)
      return info
    except Exception as exc:
      self.report('error', error='주행기록 저장 실패 · 임시 기록은 보존됩니다.', detail=type(exc).__name__)
      raise
    finally:
      self.saving = False
      if stage.is_file() and not stage.is_symlink() and stage.resolve() == stage:
        stage.unlink()


def main():
  os.umask(0o077)
  ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
  if ROOT.resolve() != ROOT:
    raise ValueError('Unexpected recording root')
  lock = (ROOT / '.recorder.lock').open('a')
  fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
  recorder = Recorder()
  print(dumps(dict(event='yolo_radar_ready', version=recorder.install.get('component_version'),
                   source=recorder.install.get('source_commit'))).decode('utf-8'), flush=True)
  # An interrupted compression never owns the only copy of a trip. Resume
  # pending records and remove only this recorder's incomplete output files.
  for p in ROOT.iterdir():
    if re.fullmatch(r'\.saving-[a-f0-9]{32}\.gz', p.name) and p.is_file() and not p.is_symlink() and p.resolve() == p:
      p.unlink()
  stop = threading.Event()
  for sig in (signal.SIGTERM, signal.SIGINT):
    signal.signal(sig, lambda *_: stop.set())
  future = None
  retry_at = 0.
  with ThreadPoolExecutor(max_workers=1) as pool:
    while not stop.is_set():
      try:
        recorder.tick(read(RUNTIME / 'link.json'), read(RUNTIME / 'status.json'))
        if future is None or future.done():
          if future is not None:
            try:
              future.result()
            except Exception:
              retry_at = time.monotonic() + 30
            future = None
          pending = sorted(p for p in ROOT.iterdir() if PENDING.fullmatch(p.name))
          if pending and time.monotonic() >= retry_at:
            future = pool.submit(recorder.finalize, pending[0])
      except (OSError, ValueError, TypeError):
        if not recorder.saving:
          try:
            recorder.report('error', error='주행기록 상태를 확인해 주세요. 기존 기록은 보존됩니다.')
          except OSError:
            pass
      stop.wait(.5)


if __name__ == '__main__':
  main()
