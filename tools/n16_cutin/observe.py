"""Jetson-only observer. Read existing data, write a single private RAM status file."""

from __future__ import annotations

import argparse
import base64
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, TimeoutError as WorkerTimeout
import json
import os
from pathlib import Path
import subprocess
import time
from typing import NamedTuple

from .bootstrap import N16_HOSTS, verified_boot
from .transport import MailboxWake
from .viewer import SPRINGBOK_HOST
from .display_tracks import ApproachFilter, DisplayTracker, mark_paired_notices, nested_car
from .dual import DualCamera
from .fusion import decide_cutin, read_decision_model
from .radar import RadarFusion
from .pipeline import DetectionRows, Pipeline, decode_jpeg, filter_hood
from .snapshot import (Events, Hold, Input, MAX_INPUT, OPTIONAL_LIMIT_MS, SD_SIZE, WIDE_SIZE,
                       camera_payload, camera_size, check_alignment, driving_health, ego_changing, input_bytes, read_packet)
from .wire import HOLD_REASONS, SCHEMA, N16, SPRINGBOCK, PARALLAX, NativeBlob, atomic, dumps, host_model, paired, supported, valid_center

JETLINK = Path('/opt/carrot-jetlink')
HEALTH = Path('/dev/shm/carrot-jetlink-health.json')
STATUS = Path('/run/n16-cutin/status.json')


BOOT_READY = Path('/run/carrot-jetlink-boot-ready.json')
# Match the active boot and graph even when the detector updates before
# the paired computers. The v8 and standard releases share the same ONNX.
PARALLAX_HOST = 'f37770ba7124ec9e510a517f872d1b89f3df2e8b'
NOO_V8_HOST = '5464db606e7ffb466571506115b85c81d788e53a'
NOO_V8_STUDY_HOST = '03ca2d120c5311dd56a7182542527f0072952987'
NOO_V8_LAB_HOST = '48ede67f2da13254e6a94a203ea16cb031e37fd6'
# During staged updates the paired devices can still be running the
# previous V4.2.14 or an older signed host. Only NOO boots expose NOO status.
NOO_V8_PREVIOUS_HOSTS = ('cc2894a857bb91195caf42b95b82f3bb1fa466e9',
                         '3662d56dcfc3fb98909fa145ef1c7a37fb60c86b',
                         '729a89f5f415aa5153c870f4915c5eff86d236fd',
                         '9adb91e82842196d8073c7a3d07991e66b511e3c',
                         'cc8d3154df5f2c1ca054f19f7924b15052e494a4',
                         '9fe970106cebc7c000443aaa7657aafe88c6759d',
                         '723ee648db66446adb5bb86dbd9378e3c53f6bb6',
                         '61263f3e465f4a6cf06065744364f1596f0309a6', 'f144298a2e8ad34f73c627ff20b58c1784e969d9', '7163939a3178100ec4d1f4a42a3c2ac70e212124')
PARALLAX_PREVIOUS_HOSTS = ('32af7d9ef2c5c72ba8be66899c0980ef18c92c5f',
                           '9eaffe2e8fe047cbedf8668b7ac9623109edcf5c',
                           'cebfcc53bf73b3288e691549167d05c3b499fe89',
                           '8214bed1ef9c159cf1bddee8de7bfef6444390d8',
                           '8b9029c9e5afc45975b0340d5e7971c9dc63eb45', 'd5ab51ed56c23fd32110091f1d5f816c29a6f1c4', '723d12a1cb66a0b30d7a9b4e2e349b67799ec967',
                           *NOO_V8_PREVIOUS_HOSTS)
# Retain the verified signed boot pairs during a staged update.
PARALLAX_412_HOSTS = ('0f5b271bddd437b04a57b0afe5ae0ed2d3153be8', 'd9a5ab5f0cf94cc3243a4782dc0491d69d1a5038')
PARALLAX_410_HOSTS = ('3a1d8764d581b355288674040cacd6f271649017', 'f22b8e540bbe4f75f38fcc9fe1a44729bc3d7a58',
                      'daf7a4b2923159752460642ae5e5684546e6995c')
# The previously registered parallel host belongs to V4.1.2 only.
PARALLAX_OPTIMIZED_HOST = '696b0f6b4f15ed4b7adb515184a856e08300bb94'
PARALLAX_404_HOSTS = ('b52e892490164294f42c16846cb92fd4a14c4652', 'bc1c018a1b5c731ea5097f190d8f7b0e982134d7')
HOSTS = {N16: N16_HOSTS, SPRINGBOCK: (SPRINGBOK_HOST,),
         PARALLAX: (PARALLAX_HOST, NOO_V8_HOST, NOO_V8_STUDY_HOST, NOO_V8_LAB_HOST, PARALLAX_OPTIMIZED_HOST,
                    *PARALLAX_PREVIOUS_HOSTS, *PARALLAX_412_HOSTS,
                    *PARALLAX_410_HOSTS, *PARALLAX_404_HOSTS)}


def resources(expected=None):
  try:
    model = json.loads((JETLINK / 'cache/last-loaded.json').read_bytes())
    source = (JETLINK / 'current/SOURCE_COMMIT').read_text().strip()
    h = json.loads(HEALTH.read_bytes())
  except (OSError, ValueError):
    raise Hold('host_health') from None
  sha = model.get('sha256') if isinstance(model, dict) else None
  if (not isinstance(sha, str) or source not in HOSTS.get(sha, ())
      or (expected is not None and (not supported(expected) or host_model(expected) != sha))):
    raise Hold('wrong_model')
  if (JETLINK / 'boot-update-required').is_file() and not verified_boot(JETLINK, BOOT_READY, (source,)):
    raise Hold('waiting_for_boot_model')
  if not (isinstance(h, dict) and type(h.get('updated')) in (float, int) and 0 <= time.monotonic() - h['updated'] < 4.0
          and h.get('severity') == 'ok' and h.get('thermal_severity') == 'ok'
          and type(h.get('temp_c')) in (float, int) and 0 < h['temp_c'] < 78.0):
    raise Hold('host_health')
  available = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
  if available < 1500 * 1024:
    raise Hold('host_memory')
  return sha


def ready(samples, received, data, start, clock=time.monotonic, *, events=None):
  s = samples.sample(received, data, clock(), events=events) if events is not None else samples.sample(received, data, clock())
  resources(data.get('cutin_link', {}).get('model', N16))
  if clock() - start >= 0.018:
    raise Hold('late_input')
  return s


def inference_slot(next_allowed, start, sample, path, tag, clock=time.monotonic, sleep=time.sleep):
  """Absorb one short arrival jitter without a frame queue or GPU burst."""
  now = clock()
  delay = next_allowed - now
  if delay > 0:
    # Do not wait through a fault cooldown, or spend the 18 ms input budget
    # on a capture that would already be too old on waking.
    # A fully timed wide exposure gets one extra poll only if there is
    # spare input budget. Keep the same 40 ms spacing and 18 ms deadline.
    # Recheck the mailbox after the wait so a newer image always wins.
    precise = (getattr(sample, 'camera', None) == 'wide' and sample.model_ns > 0
               and abs(sample.source_ns - sample.model_ns) <= 8_000_000 and 0 < sample.model_ms < OPTIONAL_LIMIT_MS
               and 0 <= sample.age(next_allowed) < MAX_INPUT - .025)
    if (delay > (.010 if precise else .005) or next_allowed - start >= .018 or
        not 0 <= sample.age(next_allowed) < MAX_INPUT or path is None):
      raise Hold('cooldown')
    sleep(delay)
    try:
      if path.stat().st_mtime_ns != tag:
        raise Hold('cooldown')
    except FileNotFoundError:
      raise Hold('no_hud') from None
    now = clock()
    if now < next_allowed:
      raise Hold('cooldown')
    if now - start >= .018:
      raise Hold('late_input')
    if not 0 <= sample.age(now) < MAX_INPUT:
      raise Hold('camera_stale')
  return now + .040


def pace_after_gap(next_allowed, sample, clock=time.monotonic, sleep=time.sleep):
  """Release the mailbox until the next launch can actually be served."""
  # Only after one verified, fully processed skip. A following exposure
  # may already have arrived while the previous one was being processed.
  # Do not consume its tag early or queue it. The sender can replace it.
  # Leave 8 ms for the ordinary read, health check and inference_slot.
  if (sample.camera == 'wide' and sample.model_ns > 0 and abs(sample.source_ns - sample.model_ns) <= 8_000_000
      and 0 < sample.model_ms < OPTIONAL_LIMIT_MS and 0 <= sample.age(next_allowed) < MAX_INPUT):
    delay = next_allowed - clock() - .008
    if 0 < delay <= .032:
      sleep(delay)


def gap_cause(previous, current):
  # Only label an already rejected discontinuity. A relay can also advance
  # its sequence on a settings change, so a jump is not proof of USB loss.
  if not isinstance(previous, dict) or not isinstance(current, dict):
    return 'frame_gap'
  for key in ('mailbox_seq', 'snapshot_seq'):
    before, after = previous.get(key), current.get(key)
    if type(before) is not int or type(after) is not int or after <= before:
      return 'frame_gap'
    if after > before + 1:
      return key + '_gap'
  return 'model_frame_gap'


class ModelPriority:
  """Only admit optional GPU work after consecutive healthy driving outputs."""
  def __init__(self):
    self.reset()

  def reset(self, cause='start'):
    self.last = self.sequences = None
    self.streak = 0
    self.cause = cause

  def held(self, state, *, checked):
    # A failed projection after a complete, healthy timing check does
    # not imply a skipped N16 frame. A missing model array during the
    # check itself must still restart the streak.
    if state == 'lane_unavailable' and checked:
      return
    if state not in ('repeated_frame', 'cooldown', 'n16_recovery', 'n16_gap'):
      self.reset(state if state in HOLD_REASONS else 'other')

  def bridge(self, events, link):
    """Validate one real, unobserved model output before checking the current one.

    Nothing here carries a camera, issues a contact or counts a reconstructed
    time. Invalid or missing evidence leaves the normal gap handling untouched.
    """
    record = link.pop('timing_v1', None)
    if self.streak != 3 or not isinstance(record, dict) or not self.last or not self.sequences:
      return False
    try:
      session, frame, eof, drop = self.last
      before = self.sequences
      model = link['model']
      if (not session or not supported(model) or link['session'] != session or before['model'] != model
          or events.raw.get('driving_model') != model or record['driving_model'] != model
          or events.raw.get('preview_only') is not False or events.raw.get('n16_ready') is not True
          or any(type(seq) is not int or seq < 0 for seq in
                 (record['seq'], link['mailbox_seq'], before['mailbox_seq'], link['snapshot_seq'], before['snapshot_seq']))
          or link['mailbox_seq'] != before['mailbox_seq'] + 1 or record['seq'] != before['snapshot_seq'] + 1
          or link['snapshot_seq'] != record['seq'] + 1
          or not 0 < before['now_ns'] < link['now_ns'] < before['now_ns'] + 150_000_000
          or not before['now_ns'] * 1e-9 < record['sent'] < events.sent <= link['now_ns'] * 1e-9):
        return False
      missed = Events(events.schema, record)
      _, mid = driving_health(missed.get)
      _, current = driving_health(events.get)
      if (mid['frameId'] != frame + 1 or current['frameId'] != frame + 2
          or not 0 < mid['timestampEof'] - eof < 75_000_000
          or not 0 < current['timestampEof'] - mid['timestampEof'] < 75_000_000
          or not current['frameDropPerc'] <= mid['frameDropPerc'] <= drop
          or not 0 < record['mono']['modelV2'] < events.raw['mono']['modelV2']
          or not 0 <= record['sent'] - mid['timestampEof'] * 1e-9 < MAX_INPUT
          or mid['meta']['cutinModelSha256'] != model or current['meta']['cutinModelSha256'] != model):
        return False
      self.check(missed, session)
      return True
    except Exception:
      # Malformed optional cereal must not discard the current health check.
      return False

  def check(self, events, session, *, link=None):
    try:
      _, model = driving_health(events.get)
      frame, eof, drop = model['frameId'], model['timestampEof'], model['frameDropPerc']
      if type(frame) is not int or type(eof) is not int or frame < 0 or eof <= 0:
        raise Hold('n16_timing')
    except (ValueError, KeyError, TypeError):
      self.reset()
      raise
    previous, previous_link = self.last, self.sequences
    self.last = session, frame, eof, drop
    self.sequences = link
    if previous is None or session != previous[0]:
      if previous is not None:
        self.cause = 'session'
      self.streak = 0
    elif frame != previous[1] + 1 or not 0 < eof - previous[2] < 75_000_000 or drop > previous[3]:
      # A gap in this observer's stream may also be a missed USB snapshot.
      # Yield conservatively without fabricating a native camera fault.
      self.streak = 0
      if frame <= previous[1]:
        self.cause = 'frame_order'
      elif frame > previous[1] + 1:
        self.cause = gap_cause(previous_link, link)
      else:
        self.cause = 'drop_rise' if drop > previous[3] else 'capture_gap'
      raise Hold('n16_gap')
    self.streak = min(self.streak + 1, 3)
    if self.streak < 3:
      raise Hold('n16_recovery')


class WideDecode:
  """One speculative CPU decode during geometry and host checks. No CUDA or frame queue."""

  def __init__(self, counts):
    self.counts = counts
    self.pool = self.work = None

  def start(self, frame, data, received, now):
    if (not frame or data.get('driving_model') not in (SPRINGBOCK, PARALLAX, N16)
        or data.get('preview_only') is not False or data.get('n16_ready') is not True
        or camera_size(frame, 'wide') != WIDE_SIZE or not 0 <= now - received < .018):
      return None
    blob = frame.get('jpeg')
    if not isinstance(blob, NativeBlob) or not 0 < len(blob) <= 20480:
      return None
    if self.work is not None and not self.work.done():
      self.counts['cpu_wide_busy'] += 1
      return None
    try:
      if self.pool is None:
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='wide-jpeg')
      self.work = future = self.pool.submit(decode_jpeg, blob, WIDE_SIZE)
    except (OSError, RuntimeError):
      self.counts['cpu_wide_unavailable'] += 1
      return None
    self.counts['cpu_wide_started'] += 1
    # Give the decoder a chance to enter libjpeg before the Python lane
    # projection takes the GIL. Do not wait for a signal or a fixed delay.
    time.sleep(0)

    def take(jpeg, size):
      # A result belongs only to the immutable bytes in this packet. Never
      # look up a frame by number across sessions or reuse pixels after a hold.
      if jpeg is not blob or size != WIDE_SIZE:
        return decode_jpeg(jpeg, size)
      if future.done():
        self.counts['cpu_wide_ready'] += 1
      elif future.cancel():
        self.counts['cpu_wide_inline'] += 1
        return decode_jpeg(jpeg, size)
      try:
        return future.result(timeout=.006)
      except WorkerTimeout:
        self.counts['cpu_wide_timeout'] += 1
        raise Hold('decode_late') from None

    return take

  def close(self):
    if self.pool:
      self.pool.shutdown(wait=True, cancel_futures=True)


class WideImage(NamedTuple):
  pixels: object
  frame: int
  stamp: int
  launch: float
  deadline: float
  model_ms: float
  preview_size: tuple = WIDE_SIZE


class WideDisplay:
  """Image-space detections after a lane hold. Never creates a driving Sample."""
  def __init__(self, clock=time.monotonic):
    self.clock = clock
    self.priority = ModelPriority()
    self.session = None
    self.last_frame = self.last_ns = 0
    self.until = 0.

  def prepare(self, events, data, received, start, next_allowed, checked, *, mailbox=None, sleep=time.sleep, decoder=None):
    link = data['cutin_link']
    session = link.get('session')
    frame = data.get('cameras', {}).get('wide')
    if not (session and frame and data.get('n16_ready') is True and data.get('preview_only') is False):
      return None
    if self.session != session:
      self.session, self.last_frame, self.last_ns = session, 0, 0
      self.priority.reset()
    if checked:
      # Projection failed AFTER the primary three-frame timing check.
      self.priority.reset()
      model = events.get('modelV2')
    elif hasattr(events, 'timing_only'):
      # Incomplete arrays never enter the driving cache or count toward
      # its recovery. Validate timing on a separate, display-only streak.
      model = events.timing_only
      self.priority.check(dict(events.cache, modelV2=model), session)
      events.get('liveCalibration', .72)
      events.get('carState')
    else:
      return None
    now = self.clock()
    size, index = camera_size(frame, 'wide'), frame['frame']
    due = max(next_allowed, self.until)
    if (not size or type(index) is not int or not self.last_frame < index < 2**32
        or not 0 <= now - received < .018 or (now < due and (not mailbox or not checked or due - now > .010))):
      return None
    capture, sent = frame['capture_time'], data['sent']
    check_alignment(sent, capture, index, model, events.get('wideRoadCameraState'))
    blob, stamp = camera_payload(frame, capture)
    # Account for time spent waiting for a poll, plus the entire USB RTT.
    age = (link['now_ns'] - stamp) * 1e-9
    transport = link['roundtrip_ms'] * .001
    if (stamp <= self.last_ns or not 0 <= sent - capture < MAX_INPUT
        or not 0 <= age < MAX_INPUT or not 0 <= transport < .018):
      return None
    deadline = received + MAX_INPUT - age - transport
    launch = display_launch(data, received, min(deadline, start + .018, received + .018))
    model_ms = model['modelExecutionTime'] * 1000
    if max(now, due) >= launch:
      return None
    if now < due and (not 0 < model_ms < OPTIONAL_LIMIT_MS or abs(stamp - model['timestampEof']) > 8_000_000
                      or due + .025 >= deadline):
      return None
    resources(link['model'])
    pixels = (decoder or decode_jpeg)(blob, size)
    if now < due:
      # Absorb only short USB jitter within the original launch deadline.
      # Decode while waiting, then abandon a superseded exposure.
      sleep(max(0., due - self.clock()))
    if now < due or (mailbox is not None and link.get('received') == received):
      path, tag = mailbox
      if path.stat().st_mtime_ns != tag:
        return None
    if not due <= self.clock() < launch:
      return None
    return WideImage(pixels, index, stamp, launch, deadline, model_ms, size)

  def infer(self, item, detect, driving, received):
    pixels, index, stamp, launch, deadline, model_ms, size = item
    start = self.clock()
    if start >= launch:
      return None
    self.last_frame, self.last_ns = index, stamp
    self.until = start + .040
    try:
      boxes = detect(pixels)
    except (ValueError, TypeError, OSError):
      self.until = start + 1.
      return None
    end = self.clock()
    if end - start >= .030 or end >= deadline:
      self.until = end + 1.
      return None
    return dict(frame=index, source_ns=stamp, received=received, camera='wide', session=self.session,
                driving_model=driving, display_only=True, preview_size=size,
                elapsed_ms=round((end - start) * 1000, 3),
                n16_ms=round(model_ms, 3),
                detections=DetectionRows(boxes))


def display_launch(data, received, latest):
  """Reserve time for the next 20 Hz drive output. Only trims optional GPU work."""
  link = data['cutin_link']
  published = data.get('mono', {}).get('modelV2')
  if (link.get('model') not in (PARALLAX, SPRINGBOCK, N16) or link.get('received') != received
      or type(published) is not int or type(link.get('now_ns')) is not int or not 0 < published <= link['now_ns']):
    return latest
  # Only subtract timestamps on the same device. Charge the entire request
  # round trip, 7 ms for the pass and a 2 ms margin. A prediction limits
  # admission only. Keep actual image expiry and overrun checks separate.
  elapsed = (link['now_ns'] - published) * 1e-9 + link['roundtrip_ms'] * .001
  return min(latest, received + .041 - elapsed)


class ExtraDetections:
  """Optional YOLO passes for this exposure, after committing the driving result."""

  def __init__(self, clock=time.monotonic):
    self.clock = clock
    self.session = None
    self.last_frame = self.last_ns = 0
    self.due = 0.

  def measure(self, data, view, dual, status, screen, stream, *, turning=False, mailbox=None):
    if not view or turning:
      return
    try:
      self._measure(data, view, dual, status, screen, stream, mailbox)
    except Exception:
      # Optional JPEG/OpenCV failures must not cancel a completed observation.
      status.counts['extra_rejected'] += 1
      self.due = self.clock() + 1.

  @staticmethod
  def merged_vehicle(status, view):
    # Decide only which of two optional inferences to schedule first.
    # A car seen clearly in the preceding center crop may now be inside
    # a much larger truck proposal. Never reuse the old car as a detection.
    prior = status.info.get('last_center') or {}
    if (prior.get('session') != view['session'] or prior.get('driving_model') != view['driving_model']
        or prior.get('frame') != view['frame'] - 1 or not 0 < view['source_ns'] - prior['source_ns'] <= 65_000_000):
      return False
    return any(nested_car(old, old['box'], new) for old in prior['display'] if old['kind'] == 2 and old.get('trail')
               for new in view['detections'] if new['kind'] in (5, 7))

  def _measure(self, data, view, dual, status, screen, stream, mailbox):
    from .detector import center_detections, road_recheck
    from .pipeline import CENTER_SIZE
    link = data['cutin_link']
    session = link.get('session')
    cameras = data['cameras']
    wide = cameras['wide']
    index, stamp = view['frame'], view['source_ns']
    received = view['received']
    model = dual.primary.road_small
    if (not session or view.get('session') != session or view.get('camera') != 'wide'
        or not supported(link.get('model')) or view.get('driving_model') != link['model']
        or data.get('driving_model') != link['model'] or data.get('n16_ready') is not True
        or data.get('dual_camera') is not True or data.get('road_stream') is not True or data.get('preview_only') is not False
        or camera_size(wide, 'wide') != WIDE_SIZE or (wide.get('source_width'), wide.get('source_height')) != (1928, 1208)
        or type(index) is not int or type(stamp) is not int or not 0 < index == wide['frame'] or not 0 < stamp == wide['capture_ns']
        or model is None or dual.fault or not 0 < view['n16_ms'] < OPTIONAL_LIMIT_MS):
      return
    if self.session != session:
      self.session, self.last_frame, self.last_ns = session, 0, 0
    # The same 320 engine belongs to the road worker until its future is complete.
    if (index <= self.last_frame or stamp <= self.last_ns or (self.last_ns and stamp - self.last_ns < 40_000_000) or
        (dual.pending is not None and (not dual.pending.done() or dual.pending.exception() is not None))):
      return
    now = self.clock()
    age = (link['now_ns'] - stamp) * 1e-9
    transport = link['roundtrip_ms'] * .001
    if (not 0 <= age < MAX_INPUT or not 0 <= transport < .018 or not 0 <= now - received < .022 or now < self.due):
      return
    deadline = min(received + .030, received + MAX_INPUT - age - transport)
    latest_pass = display_launch(data, received, deadline - .007)
    launch = min(received + .022, latest_pass)
    if now >= launch:
      if now < min(received + .022, deadline - .007):
        status.counts['extra_drive_priority'] += 1
      return
    self.last_frame, self.last_ns = index, stamp
    counts = status.counts
    crop = data.get('center_v1')
    jobs = []
    if valid_center(crop, wide):
      jobs.append((crop['jpeg'], CENTER_SIZE, center_detections, deadline))

    # Recheck only a recent measured vehicle missing from this synchronized
    # road pass. When a late exposure leaves room for only one inference,
    # give a nearby missing target priority over a general extra search.
    road = cameras.get('road')
    targets = ()
    if (screen and road and camera_size(road, 'road') == SD_SIZE and paired(wide, road)
        and screen.get('frame') == index and road['capture_ns'] == screen.get('capture_ns')
        and screen.get('session') == session and (screen.get('mode') == 'dual' or screen.get('matched_slot'))):
      targets = status.road_tracker.missing(screen, stream)
    if targets:
      road_age = (link['now_ns'] - road['capture_ns']) * 1e-9
      end_by = min(deadline, received + MAX_INPUT - road_age - transport)
      jpeg = road.get('jpeg')
      if 0 <= road_age < MAX_INPUT and ((isinstance(jpeg, str) and 0 < len(jpeg) <= 27308)
                                        or (isinstance(jpeg, bytes) and 0 < len(jpeg) <= 20480)):
        near = any(b.x2-b.x1 >= .10 and b.y2-b.y1 >= .12 for b in targets)
        first = near and min(launch, end_by - .007) - self.clock() < .009
        if first and jobs and self.merged_vehicle(status, view):
          first = False
        jobs.insert(0 if first else len(jobs), (jpeg, SD_SIZE, road_recheck, end_by))

    for position, (jpeg, size, infer, end_by) in enumerate(jobs):
      # A second job may use the remaining slot only with a full 7 ms
      # reserve. Both jobs still end within the same 30 ms / image limit.
      latest = min(latest_pass if position else launch, end_by - .007)
      if self.clock() >= latest:
        continue
      image = decode_jpeg(input_bytes(jpeg), size)
      if mailbox is not None:
        path, tag = mailbox
        if path.stat().st_mtime_ns != tag:
          counts['extra_superseded'] += 1
          return
      start = self.clock()
      if start >= latest:
        continue
      # No waiting for a free slot, no deferred work on a later capture.
      self.due = start + .030
      boxes = infer(model, image)
      end = self.clock()
      if end >= end_by:
        counts['center_late' if size == CENTER_SIZE else 'road_recheck_late'] += 1
        self.due = end + 1.
        return
      elapsed = round(1000 * (end - start), 3)
      if size == CENTER_SIZE:
        view['center_detections'] = DetectionRows(boxes)
        view['center_ms'] = elapsed
        counts['center_frames'] += 1
        counts['center_boxes'] += len(boxes)
      else:
        extra = status.road_tracker.recover_boxes(targets, screen['detections'], boxes)
        screen['recheck_detections'] = DetectionRows(extra)
        screen['recheck_ms'] = elapsed
        counts['road_rechecks'] += 1
        counts['road_recovered'] += len(extra)


class RoadDisplay:
  """Rate-limited road boxes. Neither a lane projection nor a viewer grants control."""
  INDEPENDENT = frozenset(('observing', 'no_wide_preview', 'camera_stale', 'repeated_frame', 'unaligned',
                           'wideRoadCameraState_invalid', 'wideRoadCameraState_stale', 'liveCalibration_invalid',
                           'liveCalibration_stale', 'wide_engine_unavailable'))

  def __init__(self, clock=time.monotonic):
    self.clock = clock
    self.priority = ModelPriority()
    self.starts = deque(maxlen=5)
    self.until = 0.
    self.reset()

  def reset(self):
    self.priority.reset()
    self.session = None
    self.lanes_missing = False
    self.last_frame = self.last_ns = 0

  def prepare(self, state, events, packet, received, busy, next_allowed, *, wide_slot=None):
    # Single-camera mode uses the already published native model for the
    # ordinary viewer. Do not admit additional display-only GPU work.
    if packet.get('dual_camera') is not True:
      self.reset()
      return None
    independent = packet.get('road_stream') is True
    if events is None or (state not in ('lane_unavailable', 'n16_recovery') and not (independent and state in self.INDEPENDENT)):
      self.reset()
      return None
    session = packet.get('cutin_link', {}).get('session')
    if (not session or packet.get('n16_ready') is not True or packet.get('preview_only') is not False
        or (not independent and packet.get('road_view') is not True) or packet.get('view_paused')):
      self.reset()
      return None
    if self.session != session:
      self.reset()
      self.session = session
    self.lanes_missing |= state == 'lane_unavailable'
    # Old peers remain viewer-only. The separate streak never grants a
    # driving observation, even when the wide input is completely absent.
    try:
      health = dict(events.cache, modelV2=events.timing_only) if hasattr(events, 'timing_only') else events
      self.priority.check(health, session)
      model = health.get('modelV2')
      now = self.clock()
      if (not (independent or self.lanes_missing) or busy or now < max(self.until, next_allowed)
          or not 0 < model['modelExecutionTime'] * 1000 < OPTIONAL_LIMIT_MS
          or not 0 <= now - received < .018):
        return None
      cameras = packet.get('cameras', {})
      road = cameras.get('road') or packet.get('display_road')
      if not road or camera_size(road, 'road') != SD_SIZE:
        return None
      index, stamp = road['frame'], road['capture_ns']
      sent = packet['sent']
      # A valid, budgeted wide exposure can use its normal paired road slot
      # even if projection failed. A separate/late JPEG remains capped at 5 Hz.
      wide = cameras.get('wide')
      matched = (state == 'lane_unavailable' and independent and wide_slot is not None
                 and wide is not None and road is cameras.get('road') and paired(wide, road)
                 and wide_slot == (wide['frame'], wide['capture_ns']) and abs(index - model['frameId']) <= 2)
      if matched:
        if ((self.starts and now - self.starts[-1] < .030)
            or (self.last_ns and stamp - self.last_ns < 40_000_000)):
          return None
      elif len(self.starts) == 5 and now - self.starts[0] < 1. - 1e-9:
        return None
      # Measure publication-to-send on the comma's clock. A late USB
      # snapshot must not start more work mid-cycle on the Jetson.
      link = packet['cutin_link']
      queued = (link['now_ns'] - packet['mono']['modelV2']) * 1e-9
      transport = link['roundtrip_ms'] * .001
      if (type(index) is not int or not 0 < index < 2**32 or type(stamp) is not int or stamp <= self.last_ns
          or (self.last_frame and index < self.last_frame + (1 if matched else 4))
          or not abs(stamp - road['capture_time'] * 1e9) <= 2
          or not 0 <= queued < (.030 if matched else .018) or not 0 <= transport < .018 or not 0 <= sent - stamp * 1e-9 < MAX_INPUT
          or not 0 <= sent - model['timestampEof'] * 1e-9 < MAX_INPUT):
        return None
      camera = events.get('roadCameraState')
      if (abs(camera['frameId'] - index) > 2 or abs(camera['timestampEof'] - stamp) > 106_000_000
          or abs(model['timestampEof'] - stamp) > 106_000_000 or (not independent and abs(model['frameId'] - index) > 2)):
        return None
      if matched:
        # The two cameras share one already admitted exposure. Charge the
        # full queue and round trip to the frame age, as for the wide slot.
        # A late standalone road JPEG has no such reservation.
        age = (link['now_ns'] - stamp) * 1e-9
        if not 0 <= age < MAX_INPUT or abs(model['timestampEof'] - stamp) > 8_000_000:
          return None
        deadline = received + MAX_INPUT - age - transport
        launch = min(deadline - .007, received + .018)
      else:
        deadline = received + MAX_INPUT - (sent - stamp * 1e-9) - transport
        launch = min(deadline, received + .018 - queued - transport)
      launch = display_launch(packet, received, launch)
      if now >= launch:
        return None
      blob = input_bytes(road['jpeg'])
      if not 0 < len(blob) <= 20480:
        return None
      if state != 'observing':
        resources(link.get('model', N16))  # ready() already checked the live wide path.
      return (dict(road, matched_slot=True) if matched else road), blob, launch, deadline
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError):
      return None

  def started(self, road, start):
    self.last_frame, self.last_ns = road['frame'], road['capture_ns']
    self.starts.append(start)

  def result(self, road, boxes, start, received, deadline):
    end = self.clock()
    if end - start >= .030 or end >= deadline:
      self.until = end + 1.
      return None
    return {'frame': road['frame'], 'capture_ns': road['capture_ns'], 'session': self.session, 'received': received,
            **({'matched_slot': True} if road.get('matched_slot') else {}),
            'elapsed_ms': round((end - start) * 1000, 2),
            'detections': DetectionRows(boxes)}

  def on_hold(self, state, events, packet, received, detector, busy, next_allowed):
    item = self.prepare(state, events, packet, received, busy, next_allowed)
    if not item:
      return None
    road, blob, launch, deadline = item
    try:
      image = decode_jpeg(blob)
      start = self.clock()
      if start >= launch:
        return None
      self.started(road, start)
      return self.result(road, detector(image), start, received, deadline)
    except (ValueError, TypeError, OSError):
      return None

  def begin(self, events, packet, received, dual, job, *, ego_path=False, wide_slot=None):
    if packet.get('road_stream') is not True and not ego_path:
      self.reset()
      return None
    # The primary already has an inference slot. Never queue behind a
    # running or timed-out road job and never duplicate a strict pair.
    busy = job is not None or dual.fault or (dual.pending is not None and not dual.pending.done())
    item = self.prepare('lane_unavailable' if ego_path else 'observing', events, packet, received, busy, 0., wide_slot=wide_slot)
    if not item:
      return None
    return self.submit(dual, *item)

  def preview(self, packet, received, dual, job, shown=None):
    """Manual offroad preview has no live model timing or driving sample."""
    self.priority.reset()
    if (packet.get('dual_camera') is not True or job is not None or packet.get('road_stream') is not True or packet.get('road_view') is not True
        or packet.get('preview_only') is not True or packet.get('n16_ready') is not False):
      return None
    try:
      road = packet.get('display_road')
      session = packet['cutin_link']['session']
      if not session or not road or camera_size(road, 'road') != SD_SIZE:
        return None
      # An independent mailbox may still offer the last completed pair.
      # Do not spend the idle slot detecting the same exposure again.
      if (shown and shown.get('session') == session and shown.get('frame') == road['frame']
          and shown.get('capture_ns') == road['capture_ns']):
        return None
      if self.session != session:
        self.reset()
        self.session = session
      now = self.clock()
      age = packet['sent'] - road['capture_ns'] * 1e-9
      if (road['capture_ns'] <= self.last_ns or now < self.until or not 0 <= age < MAX_INPUT
          or not 0 <= now - received < .018 or (len(self.starts) == 5 and now - self.starts[0] < 1. - 1e-9)):
        return None
      blob = base64.b64decode(road['jpeg'], validate=True)
      if 0 < len(blob) <= 20480:
        deadline = received + MAX_INPUT - age
        return self.submit(dual, road, blob, min(received + .018, deadline), deadline)
    except (ValueError, KeyError, TypeError, ArithmeticError):
      pass
    return None

  def submit(self, dual, road, blob, launch, deadline):
    start = self.clock()
    if start >= launch:
      return None
    try:
      future = dual.submit_display(blob, launch)
    except (RuntimeError, MemoryError):
      dual.fault = True
      return None
    if future is not None:
      self.started(road, start)
      return future, road, start, deadline
    return None

  def finish(self, work, received, events):
    if not work:
      return None
    future, road, start, deadline = work
    try:
      boxes = future.result(timeout=max(0., min(deadline, start + .025) - self.clock()))
    except Hold as exc:
      # A rejected decode used a submission slot but did not touch the GPU.
      if str(exc) != 'late_input':
        self.until = self.clock() + 1.
      return None
    except (WorkerTimeout, ValueError, TypeError, OSError, RuntimeError, MemoryError):
      self.until = self.clock() + 1.
      return None
    screen = self.result(road, boxes, start, received, deadline)
    if screen and events is not None:
      # Geometry is optional decoration, computed after box detection and
      # after transmission of the driving observation.
      try:
        from .tracking import project, virtual_view
        model, calibration, camera = events.get('modelV2'), events.get('liveCalibration', .72), events.get('roadCameraState')
        shape = road['source_width'], road['source_height']
        lane = project(model, calibration, camera['sensor'], shape)
        corridor = getattr(events, 'corridor', None)
        if (lane is None and corridor and abs(model['frameId'] - road['frame']) <= 2 and
            abs(model['timestampEof'] - road['capture_ns']) <= 106_000_000):
          screen['virtual_lane'] = virtual_view(corridor.project(calibration, camera['sensor'], shape), 384, 240)
        if lane:
          def pixels(line):
            return [[round(x * 384, 2), round(y * 240, 2)] for y, x, _ in line]
          screen.update(lanes_pixels=[pixels(lane.left), pixels(lane.right)], path_pixels=pixels(lane.path))
      except (ValueError, KeyError, TypeError, ArithmeticError, IndexError):
        pass
    return screen


def native_lead_marker(model, calibration, sensor, shape, *, path=()):
  """Project a native model lead's estimated ground point, never a vehicle box.

  Use the same calibrated full-camera projection as the existing road lines.
  A missing road surface, invalid camera, or out-of-view estimate gives no marker.
  This record is consumed by the viewer only.
  """
  try:
    import math
    from .tracking import _camera
    lead = model['current_lead']
    x, y = lead[:2]
    if not all(type(v) in (int, float) and math.isfinite(v) for v in lead[:2]) or not 1.5 <= x <= 65:
      return None
    lines, probabilities = model['laneLines'], model['laneLineProbs']
    usable = len(lines) == len(probabilities) == 4 and all(.35 <= p <= 1 for p in probabilities[1:3])
    heights = []
    for line in lines[1:3] if usable else ():
      for i, (a, b) in enumerate(zip(line['x'], line['x'][1:], strict=False)):
        if a <= x <= b and b > a:
          heights.append(line['z'][i] + (line['z'][i+1] - line['z'][i]) * (x-a)/(b-a))
          break
    projection = _camera(calibration, sensor, shape, False)
    if projection is None:
      return None
    if len(heights) == 2:
      ground = sum(heights) / 2
    else:
      # Only interpolate along the current model's verified ground samples.
      # Never extend a short path to reach a distant vehicle.
      ground = next((za + (zb - za) * (x - a) / (b - a)
                     for (a, _, za), (b, _, zb) in zip(path, path[1:], strict=False) if a <= x <= b and b > a), None)
      if ground is None:
        return None
    pixels, _ = projection
    points = pixels(dict(x=[x], y=[y], z=[ground]), minimum=1)
    if points:
      row, col, _ = points[0]
      if 0 < row < 1 and 0 < col < 1:
        return [round(col * 384, 2), round(row * 240, 2)]
  except (KeyError, TypeError, ValueError, IndexError, ArithmeticError, AttributeError):
    pass
  return None


def native_road_screen(events, packet, received, *, clock=time.monotonic, counts=None, camera_history=None):
  """Display-only native geometry for the exact ordinary-camera exposure.

  Used by the independent viewer and by the observer after publishing.
  No detector, control publisher or synthetic vehicle box.
  """
  if (packet.get('dual_camera') is True or packet.get('road_stream') is not True or packet.get('road_view') is False
      or packet.get('preview_only') is not False or packet.get('view_paused')
      or packet.get('n16_ready') is not True):
    return None
  def miss(reason):
    if counts is not None:
      counts['native_road_' + reason] += 1
    return None
  try:
    session = packet['cutin_link']['session']
    headers = packet.get('native_road_headers')
    if headers is None:  # Older receiver sending a sampled display JPEG.
      headers = [packet.get('cameras', {}).get('road') or packet.get('display_road')]
    candidates = [h for h in headers if h and camera_size(h, 'road') == SD_SIZE]
    if not session or not candidates:
      return miss('no_image')
    camera = events.get('roadCameraState')
    model = events.get('modelV2')
    if camera_history is not None and 'native_road_headers' in packet:
      # At 20 Hz the camera state may advance during model execution.
      # Only its own validated, adjacent state can identify that exposure.
      previous = camera_history.pop() if camera_history else None
      owner = session, packet['cutin_link'].get('model')
      camera_history.append((owner, received, camera))
      if previous and previous[0] == owner and 0 < received - previous[1] < .100:
        prior = previous[2]
        if (camera['frameId'] == prior['frameId'] + 1 and camera['sensor'] == prior['sensor']
            and 0 < camera['timestampEof'] - prior['timestampEof'] < 100_000_000
            and abs(camera['timestampEof'] - model['timestampEof']) > 8_000_000
            and abs(prior['timestampEof'] - model['timestampEof']) <= 8_000_000):
          camera = prior
    # modeld copies both VIPC fields from its main image. A poll can skip
    # that CameraState entirely. In this case require *both* original
    # identifiers exactly, plus a valid immediately following road state.
    # The newer state supplies the sensor only, never the image timestamp.
    candidates = [h for h in candidates if type(h['frame']) is int and 0 < h['frame'] < 2**32
                  and type(h['capture_ns']) is int and h['capture_ns'] > 0]
    current = next((h for h in candidates if camera['frameId'] == h['frame']
                    and abs(camera['timestampEof'] - h['capture_ns']) <= 8_000_000), None)
    road = current if current and abs(model['timestampEof'] - current['capture_ns']) <= 8_000_000 else None
    if (not road and 'native_road_headers' in packet and camera['frameId'] == model['frameId'] + 1
        and 25_000_000 <= camera['timestampEof'] - model['timestampEof'] <= 75_000_000):
      road = next((h for h in candidates if h['frame'] == model['frameId'] and h['capture_ns'] == model['timestampEof']), None)
    if not road:
      return miss('model_mismatch' if current else 'camera_mismatch')
    frame, stamp = road['frame'], road['capture_ns']
    age = packet['sent'] - stamp * 1e-9
    transport = packet['cutin_link']['roundtrip_ms'] * .001
    elapsed = clock() - received
    if not (0 <= age < MAX_INPUT and 0 <= transport < .018 and 0 <= elapsed
            and age + transport + elapsed < MAX_INPUT):
      return miss('stale')
    from .tracking import _camera, _stations, project
    calibration = events.get('liveCalibration', .72)
    shape = road['source_width'], road['source_height']
    lane = project(model, calibration, camera['sensor'], shape)
    screen = dict(frame=frame, capture_ns=stamp, received=received, session=session,
                  independent=True, native_only=True, mode='display', detections=[])

    def pixels(line):
      return [[round(x * 384, 2), round(y * 240, 2)] for y, x, _ in line]

    path = ()
    if lane:
      screen.update(lanes_pixels=[pixels(lane.left), pixels(lane.right)], path_pixels=pixels(lane.path))
    elif projection := _camera(calibration, camera['sensor'], shape, False):
      # Stopped cars may have no forward path. Conversely, a road with
      # weak paint can still have a well-constrained native driving path.
      project_line, _ = projection
      lines, probs = model['laneLines'], model['laneLineProbs']
      if len(lines) == len(probs) == 4 and all(.35 <= p <= 1 for p in probs[1:3]):
        boundaries = [pixels(project_line(line)) for line in lines[1:3]]
        if all(len(line) >= 3 for line in boundaries):
          screen['lanes_pixels'] = boundaries
      heights = calibration.get('height', ())
      if len(heights) == 1 and .7 <= heights[0] <= 2.5:
        path = _stations(model['position'], heights[0])
        if len(path) >= 3:
          x, y, z = zip(*path, strict=True)
          center = project_line(dict(x=x, y=y, z=z), minimum=3)
          if len(center) >= 3:
            screen['path_pixels'] = pixels(center)
    lead = model.get('current_lead')
    # An already valid native model estimate, not a radar reading or YOLO box.
    if lead and type(lead[0]) in (int, float) and 0 < lead[0] < 300:
      screen['native_lead_m'] = round(lead[0], 1)
      marker = native_lead_marker(model, calibration, camera['sensor'], shape, path=path)
      if marker is not None:
        screen['native_lead_point'] = marker
    if not (screen.get('lanes_pixels') or screen.get('path_pixels') or 'native_lead_m' in screen):
      return miss('empty')
    if age + transport + clock() - received >= MAX_INPUT:
      return miss('stale')
    return screen
  except Exception:
    return miss('unavailable')  # Optional display evidence must never interrupt the observer.


class LatePreview:
  """At most one screen-only job in an idle slot after a parked wide preview."""

  def __init__(self, frame, session, received):
    self.frame, self.session, self.received = frame, session, received
    self.work = None
    self.arrival = None
    self.previous = None

  def tick(self, display, dual, status, path, tag):
    try:
      return self._tick(display, dual, status, path, tag)
    except (OSError, ValueError, TypeError, ArithmeticError, KeyError, RuntimeError, AttributeError):
      return None  # Discard a late or invalid screen sample.

  def _tick(self, display, dual, status, path, tag):
    now = display.clock()
    if (not self.session or not 0 <= now - self.received < (.034 if self.work else .018)
        or status.last != 'preview_observing' or status.info.get('control_output') is not False):
      return None
    if self.work and not self.work[0].done():
      return self
    link = json.loads((STATUS.parent / 'link.json').read_bytes())
    now = display.clock()
    if (link.get('session') != self.session or link.get('state') != 'receiving'
        or link.get('parked') is not True or link.get('connected') is not True or link.get('driving_model')
        or link.get('dual_camera') is not True or link.get('road_stream') is not True
        or not 0 <= now - link['updated'] < .08):
      return None
    # A parked preview can have only a millisecond left to pick up the
    # matching road JPEG. Don't parse the previous one on every check.
    video_path = STATUS.parent / 'road-video.json'
    stat = video_path.stat()
    key = stat.st_ino, stat.st_mtime_ns
    if not self.work and self.previous == key:
      return self
    video = json.loads(video_path.read_bytes())
    image = video['road_video']
    if video.get('session') != self.session or not paired(self.frame, image):
      if not self.work and video.get('session') == self.session and image['frame'] < self.frame['frame']:
        self.previous = key
        return self
      return None
    arrival = video['received']
    age = video['source_age']
    now = display.clock()
    if not (self.received <= arrival <= now and 0 <= now - arrival < .035 and 0 <= age < MAX_INPUT
            and now - arrival + age < MAX_INPUT and path.stat().st_mtime_ns == tag):
      return None
    if not self.work:
      if (now < display.until or (len(display.starts) == 5 and now - display.starts[0] < 1.)
          or dual.pool is None or dual.peer is None or dual.fault):
        return None
      if self.session != display.session:
        display.reset()
        display.session = self.session
      if image['capture_ns'] <= display.last_ns or image['frame'] <= display.last_frame:
        return None
      blob = base64.b64decode(image['jpeg'], validate=True)
      if not 0 < len(blob) <= 20480:
        return None
      self.arrival = arrival
      self.work = display.submit(dual, image, blob, self.received + .018, min(self.received + .034, arrival + MAX_INPUT - age))
      return self if self.work else None
    if self.arrival != arrival or image['capture_ns'] != self.work[1]['capture_ns']:
      return None
    screen = display.finish(self.work, arrival, None)
    if screen is not None:
      # Only this exact exposure can use the result. Never refresh the
      # original status time, rewrite a camera pair or send a second output.
      body = json.loads(STATUS.read_bytes())
      active = body.get('current') or {}
      if (body['state'] == 'preview_observing' and body['updated'] == status.written and active.get('preview_only') is True
          and active.get('frame') == self.frame['frame'] and active.get('source_ns') == self.frame['capture_ns']
          and path.stat().st_mtime_ns == tag):
        body['road_display'] = dict(screen, independent=True, late_preview=True)
        increments = {'road_late_preview': 1, 'road_display_frames': 1, 'road_display_boxes': len(screen['detections'])}
        totals = {name: status.counts.get(name, 0) + n for name, n in increments.items()}
        body['counts'] = {**status.counts, **totals}
        atomic(STATUS, dumps(body))
        # A failed publish must not advance the recognition counters.
        for name, total in totals.items():
          status.counts[name] = total
    return None


def load_schema():
  import capnp

  release = (JETLINK / 'current').resolve(strict=True)
  cereal = release / 'openpilot/cereal'
  car = release / 'opendbc_repo/opendbc/car'
  return capnp.load(str(cereal / 'log.capnp'), imports=[str(f) for f in (cereal, cereal / 'include', car, car / 'include')])


def preview_infer(frame, received, data, detector, camera):
  started = time.monotonic()
  size = camera_size(frame, camera)
  if not size or not 0 <= started - received < 0.15 or not 0 <= data['sent'] - frame['capture_time'] < 0.15:
    raise Hold('preview_stale')
  blob = base64.b64decode(frame['jpeg'], validate=True)
  if len(blob) > 20480:
    raise Hold('jpeg_size')
  shape = (frame.get('source_width'), frame.get('source_height'))
  boxes = filter_hood(detector(decode_jpeg(blob, size)), camera, shape, preview=True)
  elapsed = (time.monotonic() - started) * 1000
  if elapsed >= 30:
    raise Hold('detector_late')
  return {
    'frame': frame['frame'],
    'source_ns': frame.get('capture_ns'),
    'camera': camera,
    'cruise': False,
    'n16_ms': None,
    'preview_only': True,
    'boxes': len(boxes),
    'detections': DetectionRows(boxes),
    'tracks': [],
    'measurements': [],
    'native_path': [],
    'elapsed_ms': elapsed,
    'estimated_age_ms': (time.monotonic() - received) * 1000,
    'plan': {'would_decelerate': False, 'planned_a': None, 'native_a': None, 'reason': 'parked_camera_test'},
    'control_output': False,
  }


def host_inactive():
  try:
    value = subprocess.check_output(['systemctl', 'show', 'carrot-jetlink.service', '-p', 'MainPID', '--value'], text=True, timeout=1)
    return value.strip() == '0'
  except (OSError, subprocess.SubprocessError):
    return False


def boot_resources():
  available = int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])
  temperatures = []
  for path in Path('/sys/class/thermal').glob('thermal_zone*/temp'):
    try:
      value = float(path.read_text()) / 1000
      if 0 < value < 150:
        temperatures.append(value)
    except (OSError, ValueError, TypeError):
      pass
  if available < 1800 * 1024 or not temperatures or max(temperatures) >= 78:
    raise Hold('host_health')


class BootWindow:
  """Observe this boot's USB release decision before the native server takes work.

  No gear or control dependencies. A running server, an observer restart or a
  stale boot marker cannot open this one-shot path. Never wait in the host.
  """
  def __init__(self, host=JETLINK, ready=Path('/run/carrot-jetlink-boot-ready.json'), health=HEALTH):
    self.host, self.ready, self.health = host, ready, health
    self.last_wait = None
    self.consumed = False
    self.loading = False

  def native_started(self):
    # The boot gate also writes carrot-jetlink-bootstrap.json on receipt
    # of Wi-Fi provisioning, before the inference server has even loaded.
    return self.health.exists() or (self.ready.parent / 'carrot-jetlink/control.sock').exists()

  def claim(self):
    from .bootstrap import verified_n16_boot
    if self.consumed:
      return False
    self.consumed = True
    if self.native_started() or not (self.host / 'boot-update-required').is_file():
      return False
    now = time.monotonic()
    if not self.ready.exists():
      self.last_wait = now
      self.consumed = False
      raise Hold('waiting_for_boot_model')
    if self.last_wait is None or not 0 <= now - self.last_wait < 0.75:
      return False
    self.loading = verified_n16_boot(self.host, self.ready) and not self.native_started()
    return self.loading

  def check(self):
    from .bootstrap import verified_n16_boot
    if not self.loading or self.native_started() or not verified_n16_boot(self.host, self.ready):
      raise Hold('host_health')
    boot_resources()


class RecoveryPacer:
  """Stagger optional GPU work without polling vehicle state or blocking modeld."""

  def __init__(self, input_path, schema=None):
    self.input_path = input_path
    self.schema = schema
    self.next_at = 0.

  def slot(self):
    from .bootstrap import prewarm_allowed

    delay = self.next_at - time.monotonic()
    if delay > 0:
      time.sleep(delay)
    if self.input_path:
      # During N16 inference the relay replaces this file after modelV2.
      # Wait for the next boundary, never for a particular gear, camera or
      # cruise mode. The bounded wait also permits a disconnected restart.
      try:
        tag = self.input_path.stat().st_mtime_ns
      except FileNotFoundError:
        pass
      else:
        wait_for_packet(self.input_path, tag)
        if self.schema is not None:
          try:
            received, data = read_packet(self.input_path)
            if data.get('n16_ready') is True and not data.get('preview_only'):
              if time.monotonic() - received >= MAX_INPUT:
                raise Hold('hud_expired')
              events = Events(self.schema, data)
              try:
                driving_health(events.get)
              except Hold as exc:
                # Missing lane arrays must not prevent a restart of the
                # display engine. Retain every health and timing check.
                if str(exc) != 'lane_unavailable' or not hasattr(events, 'timing_only'):
                  raise
                driving_health(dict(events.cache, modelV2=events.timing_only).get)
          except Hold as exc:
            if str(exc) != 'no_hud':
              raise
          except (KeyError, ValueError, TypeError):
            raise Hold('n16_timing') from None
    # New hosts may warm only after the signed host has loaded and its
    # boot marker and health have been checked. Keep early warmup N16-only.
    loaded = resources()
    if loaded not in (SPRINGBOCK, PARALLAX) and not prewarm_allowed():
      raise Hold('waiting_for_boot_model')
    self.next_at = time.monotonic() + 0.040


def warm(path, input_path=None, startup_before_host=False, boot=None, *, schema=None):
  # Only deserialize the existing verified plan. Building stays offroad-only.
  from .detector import Detector, Trt, wide_plan, road_plan
  import numpy as np
  from PIL import Image

  Image.init()
  pacer = RecoveryPacer(input_path, schema) if not startup_before_host and boot is None else None

  def check():
    if startup_before_host:
      if not host_inactive():
        raise Hold('host_health')
      boot_resources()
    elif boot is not None:
      boot.check()
    else:
      pacer.slot()

  check()
  engine = Trt(path, before_load=check if pacer else None)
  large = None
  compact = None
  try:
    detector = Detector(engine, engine.size)
    blank = np.zeros((240, 384, 3), dtype=np.uint8)
    for _ in range(3):
      check()
      detector(blank)
    extra = wide_plan(path) if path.name == 'cutin-384x256.plan' else None
    if extra is not None:
      check()
      try:
        large = Trt(extra, before_load=check)
      except Hold:
        raise
      except (ValueError, OSError):
        # A device-local plan can become incompatible after a runtime update.
        # Keep the verified small engine. CUDA faults still stop the process.
        large = None
    if large is not None:
      detector.wide = Detector(large, large.size)
      blank = np.zeros((WIDE_SIZE[1], WIDE_SIZE[0], 3), dtype=np.uint8)
      for _ in range(3):
        check()
        detector(blank)
    road = road_plan(path) if path.name == 'cutin-384x256.plan' else None
    if road is not None:
      check()
      try:
        compact = Trt(road, before_load=check)
      except Hold:
        raise
      except (ValueError, OSError):
        compact = None
      if compact is not None:
        detector.road_small = Detector(compact, compact.size)
        check()
        detector.road_small(np.zeros((240, 384, 3), dtype=np.uint8))
    if pacer:
      resources()
    return detector
  except Exception:
    if compact is not None:
      compact.close()
    if large is not None:
      large.close()
    engine.close()
    raise


def road_turning(events):
  # The independent feed also runs without a wide sample or usable lanes.
  try:
    model = events.timing_only if hasattr(events, 'timing_only') else events.get('modelV2')
    return ego_changing(events.get('carState'), model)
  except Exception:
    # Unreadable optional metadata, including a malformed Cap'n Proto
    # message, must only suppress estimates inside the hold handler.
    return True


# The planner always receives an unavailable response on a hold. Only a
# measured camera identity may survive these brief, in-session interruptions.
IMAGE_INTERRUPTS = frozenset(('n16_timing', 'n16_gap', 'n16_recovery', 'camera_stale', 'lane_unavailable',
                              'no_wide_preview', 'unaligned', 'late_input', 'decode_late'))


class Status:
  def __init__(self, camera, engine):
    self.counts = Counter()
    self.history = deque(maxlen=24)
    self.info = {'camera': camera, 'engine': engine.name, 'control_output': False, 'pid': os.getpid(), 'started_at': time.monotonic()}
    self.last = None
    self.written = 0.0
    self.road_tracker = DisplayTracker()
    self.wide_tracker = DisplayTracker()
    self.road_stream = None
    self.last_hold_model = None

  def note_radar(self, session, model, result):
    # Run only after the camera packet has been published. Keep short
    # contact events across the recorder's 500 ms sampling interval.
    data = result.get('radar')
    if not data:
      return
    summary = self.info.get('radar_history', {})
    if summary.get('session') != session or summary.get('model') != model:
      summary = {'session': session, 'model': model, 'counts': {}, 'recent': []}
      self.info['radar_history'] = summary
    counts = summary['counts']
    state = data['state']
    counts[state] = counts.get(state, 0) + 1
    summary.update(state=state, updated=time.monotonic(), frame=result['frame'], points=data.get('points', 0))
    summary['sample'] = dict(age_ms=data.get('age_ms'), scan_ns=data.get('scan_ns'),
                             matches=data.get('matches', [])[:3])
    contacts = result.get('camera_measurements', result['measurements'])
    ids = {e['trackId'] for e in contacts}
    rows = []
    for row in data.get('matches', ()):
      why = row['decision']
      counts[why] = counts.get(why, 0) + 1
      if row['track_id'] in ids:
        rows.append(row)
    if contacts:
      stamp = min(result['source_ns'], result.get('road_ns', result['source_ns']))
      event = dict(frame=result['frame'], source_ns=stamp, state=state, age_ms=data.get('age_ms'),
                   scan_ns=data.get('scan_ns'), matches=rows[:3], left_bsm=data.get('left_bsm'), right_bsm=data.get('right_bsm'))
      summary['recent'] = [*summary['recent'][-15:], event]

  def save_health(self, session, model, reason, row):
    if any(v is not None and type(v) not in (bool, int, float) for v in row.values()) or len(dumps(row)) > 512:
      return False
    health = self.info.get('health_holds', {})
    if health.get('session') != session or health.get('model') != model:
      health = {'session': session, 'model': model, 'samples': {}}
    health['samples'][reason] = row
    self.info['health_holds'] = health
    return True

  def note_camera_hold(self, state, link, timing):
    # Called after revocation. Record the time spent before the input check
    # separately from later preparation / JPEG work, without any image data.
    try:
      if timing and link.get('session') and supported(link.get('model')):
        now = time.monotonic()
        row = dict(timing, at=now, since_receipt_ms=round((now - link['received']) * 1000, 2))
        self.save_health(link['session'], link['model'], state, row)
    except (KeyError, TypeError, ValueError, ArithmeticError):
      pass

  def note_health_hold(self, state, events, link, previous):
    """One snapshot per fault type, only after the unavailable response. No raw messages or alert text."""
    try:
      session, model = link.get('session'), link.get('model')
      if not session or not supported(model):
        return
      reason = {'cameraOdometry_invalid': 'odometry', 'pose_unhealthy': 'pose', 'n16_timing': 'timing',
                'driving_warning': 'location_alert'}.get(state)
      if reason is None:
        return
      drive = events.cache.get('selfdriveState', {})
      if reason == 'location_alert' and not drive.get('alertType', '').startswith('locationdTemporaryError/'):
        return
      pose = events.cache.get('livePose', {})
      raw = events.raw
      row = {'at': time.monotonic(), 'odom_valid': raw['valid'].get('cameraOdometry') is True,
             'odom_alive': raw['alive'].get('cameraOdometry') is True,
             'odom_ns': raw['mono'].get('cameraOdometry'), 'pose_ns': raw['mono'].get('livePose'),
             'inputs_ok': pose.get('inputsOK'), 'sensors_ok': pose.get('sensorsOK'), 'posenet_ok': pose.get('posenetOK')}
      if reason == 'location_alert':
        row.update(alert_ns=raw['mono'].get('selfdriveState'), enabled=drive.get('enabled'), active=drive.get('active'))
        # An alert can remain visible after disengagement.
        if row['enabled'] is True:
          reason = 'location_alert_enabled'
      try:
        m = events.get('modelV2')
      except Hold:
        m = getattr(events, 'timing_only', None)
      if m is not None:
        row.update(frame=m['frameId'], eof_ns=m['timestampEof'], frame_age=m['frameAge'],
                   model_ms=round(m['modelExecutionTime'] * 1000, 3), drop_pct=round(m['frameDropPerc'], 4))
        # The observer can miss snapshots. This is not a native camera drop count.
        # Timing holds reset ModelPriority.last. Keep only diagnostic history
        # across consecutive holds, never feed it into the admission check.
        if previous is None and self.last_hold_model and self.last_hold_model[3] == model:
          previous = self.last_hold_model
        if previous and previous[0] == session and 0 < m['timestampEof'] - previous[2] <= 500_000_000:
          row.update(previous_observed_frame=previous[1], observed_eof_delta_ms=round((m['timestampEof'] - previous[2]) * 1e-6, 3))
      if self.save_health(session, model, reason, row) and m is not None:
        self.last_hold_model = (session, m['frameId'], m['timestampEof'], model)
    except Exception:
      # Missing or malformed optional evidence cannot interfere with recovery.
      return

  def update(self, state, result=None, *, screen=None, stream=None, turning=False, wide=None):
    # This runs after publishing the observation. A reused dual result has
    # two display routes but counts as only one camera exposure.
    had_screen = 'road_display' in self.info
    reset = stream != self.road_stream or turning
    self.info['road_turning'] = turning
    self.road_stream = stream
    if reset:
      self.road_tracker.clear()
      self.info.pop('road_display', None)
      self.info.pop('last_road', None)
      self.info.pop('last_center', None)
    if state in ('repeated_frame', 'cooldown') and screen is None and not (reset and had_screen):
      self.counts[state] += 1
      return
    self.counts[state] += 1
    now = time.monotonic()
    had_wide = self.info.pop('wide_display', None) is not None
    if wide is not None and state == 'lane_unavailable':
      identity = stream, wide['driving_model'], wide.get('preview_size')
      wide['display'] = self.wide_tracker.update(wide, identity, turning=turning)
      self.info['wide_display'] = wide
      # Scheduling hint only. No pixels or old detections survive a gap.
      self.info['last_wide_pass'] = dict(session=wide['session'], received=wide['received'])
      self.counts['wide_display_frames'] += 1
      self.counts['wide_display_boxes'] += len(wide['detections'])
      if extra := sum(d.get('secondary') is True for d in wide['display']):
        self.counts['wide_secondary'] += extra
    elif turning or (state != 'observing' and state not in IMAGE_INTERRUPTS):
      self.wide_tracker.clear()
    elif state in IMAGE_INTERRUPTS:
      self.wide_tracker.interrupt()
    # A short, measured-only hint for the independent CPU viewer. Never
    # retain pixels, estimates, motion, contact or control fields here.
    prior = self.info.get('last_center', {})
    if (reset or now - prior.get('received', -1.) >= .25 or (state != 'observing' and state not in IMAGE_INTERRUPTS)):
      self.info.pop('last_center', None)
    source = wide if wide is not None else result
    if source and 'center_detections' in source and not turning:
      rows = [self.wide_tracker.handoff(r, source['frame']) for r in source.get('display', ())
              if r.get('visual_id') and (r.get('native_center') or r.get('native_confirmed'))
              and not r.get('estimated') and not r.get('secondary')]
      if rows:
        hint = {k: source[k] for k in ('frame', 'source_ns', 'received', 'session', 'driving_model')}
        self.info['last_center'] = dict(hint, display=rows)
      else:
        self.info.pop('last_center', None)
    paired = (result or {}).get('road_view')
    road = screen if screen is not None else paired
    if road is not None and road.get('native_only') is True:
      self.road_tracker.clear()  # Geometry-only records are not detections.
    elif road is not None:
      road = self.road_tracker.road_view(road, stream, turning=turning)
      if extra := sum(d.get('secondary') is True for d in road['display']):
        self.counts['road_secondary'] += extra
      if paired is not None and paired['frame'] == road['frame'] and paired['capture_ns'] == road['capture_ns']:
        result = dict(result, road_view=dict(paired, display=road['display']))
    # A hold may clear the road overlay before the independent CPU
    # worker starts. Keep only IDs and measured outlines for reassociation.
    last = self.info.get('last_road', {})
    if screen is not None or state not in IMAGE_INTERRUPTS or (last and now - last['received'] >= .25):
      self.info.pop('last_road', None)
    elif not reset:
      prior = self.info.get('road_display') or {}
      if prior.get('driving_model') and 0 <= now - prior.get('received', -1.) < .25:
        rows = [self.road_tracker.handoff(r, prior['frame']) for r in prior.get('display', ())
                if r.get('visual_id') and not r.get('estimated') and not r.get('secondary')]
        if rows:
          hint = {k: prior[k] for k in ('frame', 'capture_ns', 'received', 'session', 'driving_model')}
          self.info['last_road'] = dict(hint, display=rows)
    if screen is not None:
      if screen.get('native_only') is True:
        self.counts['native_road_frames'] += 1
      else:
        self.counts['road_display_frames'] += 1
        if screen.get('matched_slot'):
          self.counts['road_matched_frames'] += 1
        self.counts['road_display_boxes'] += len(screen['detections'])
      self.info['road_display'] = road
    elif state not in ('lane_unavailable', 'n16_recovery', 'preview_observing', 'cooldown') and state not in RoadDisplay.INDEPENDENT:
      if state in IMAGE_INTERRUPTS:
        self.road_tracker.interrupt()
      else:
        self.road_tracker.clear()
      self.info.pop('road_display', None)
    elif now - self.info.get('road_display', {}).get('received', -1.) >= .240:
      self.info.pop('road_display', None)
    if result is not None:
      if extra := sum(d.get('secondary') is True for d in result.get('display', ())):
        self.counts['wide_secondary'] += extra
      if state == 'observing' and self.info.get('road_state') == 'n16_priority':
        self.counts['road_priority'] += 1
      if result.get('road_limited'):
        self.counts['road_limited'] += 1
      if result.get('dual_active'):
        self.counts['dual_frames'] += 1
      if result['cruise']:
        self.counts['cruise_frames'] += 1
      if result.get('cutin_decision'):
        self.counts['boundary_decisions'] += 1
      for track in result['tracks']:
        if track.get('notice_suppressed') == 'oncoming':
          self.counts['oncoming_notice_suppressed'] += 1
        if track.get('entry_basis') == 'camera_radar_body':
          self.counts['body_notices'] += 1
          if track.get('kind') == 'car':
            self.counts['car_body_notices'] += 1
        if track.get('motion_id_restored'):
          self.counts['motion_id_restored'] += 1
        if track.get('notice_suppressed') == 'receding_side':
          self.counts['receding_side_suppressed'] += 1
      changed = [(t['side'], t['kind'], t['state']) for t in result['tracks'] if t['changed']]
      plan = result['plan']
      if plan['would_decelerate']:
        self.counts['would_decelerate'] += 1
      if changed or plan['would_decelerate']:
        self.history.append(
          {'frame': result['frame'], 'at': now, 'changes': changed, 'planned_a': plan['planned_a'], 'native_a': plan['native_a'], 'reason': plan['reason']}
        )
    elif wide is None and not had_wide and screen is None and state == self.last and now - self.written < 1.0 and not (reset and had_screen):
      return
    body = dict(self.info, updated=now, state=state, counts=dict(self.counts), last_events=list(self.history), current=result)
    tmp = STATUS.with_suffix('.tmp')
    tmp.write_text(json.dumps(body, allow_nan=False, separators=(',', ':')))
    tmp.replace(STATUS)
    self.last, self.written = state, now


def wait_for_packet(path, previous_tag, clock=time.monotonic, sleep=time.sleep):
  """Keep the 100 ms idle reporting interval but wake as soon as the receiver replaces the packet."""
  if path is None:
    sleep(0.1)
    return
  until = clock() + 0.1
  while clock() < until:
    try:
      if path.stat().st_mtime_ns != previous_tag:
        return
      sleep(0.002)
    except FileNotFoundError:
      sleep(0.005)


# The receiver replaces one file atomically. After a short input hold,
# checking the tag immediately costs no USB traffic. The outer loop sleeps
# 2 ms on an unchanged file and cannot count the same packet twice.
INPUT_HOLDS = frozenset(('n16_gap', 'n16_recovery', 'n16_timing', 'lane_unavailable', 'no_wide_preview',
                         'camera_stale', 'unaligned', 'repeated_frame', 'late_input'))


def pause_after_hold(state, input_path, pause, last_launch, screen, clock=time.monotonic, sleep=time.sleep):
  # A model overlay performs no inference and must not add a display sleep.
  if input_path and state in INPUT_HOLDS and (screen is None or screen.get('native_only')) and last_launch < pause:
    return
  # Retain the pacing after display inference, including discarded results,
  # and the existing backoff for faults, thermal protection and cooldown.
  sleep(max(0., pause + .015 - clock()) if screen is not None else .015)


def require_new_frame(received, ready_at):
  # Pre-restart packets must never seed a new track or become measurements.
  if not received > ready_at:
    raise Hold('awaiting_new_frame')


def observation(sample, result, session, model=N16):
  if not supported(model):
    raise ValueError('Unknown driving model')
  packet = {'schema': SCHEMA, 'model': model, 'session': session, 'available': True,
            'camera': sample.camera, 'source_ns': sample.source_ns, 'frame': sample.frame,
            'entries': result['measurements']}
  if 'camera_measurements' in result:
    packet.update(camera_entries=result['camera_measurements'], radar_ns=result['radar']['scan_ns'])
  if not packet['entries'] and 'boxes' in result:
    if 'sent_empty_reason' in result:
      reason = result['sent_empty_reason']
    elif sample.motion.override:
      reason = 'driver_override'
    elif not sample.motion.healthy:
      reason = 'motion_unavailable'
    elif sample.ego_change:
      reason = 'ego_change'
    elif not result['boxes'] and not result.get('road_boxes'):
      reason = 'no_boxes'
    else:
      reason = 'no_crossing' if result.get('tracks') else 'no_track'
    packet['empty_reason'] = reason
  if result.get('road_ids'):
    packet.update(camera='dual', wide_ns=sample.source_ns, road_ns=result['road_ns'],
                  source_ns=min(sample.source_ns, result['road_ns']), road_ids=result['road_ids'])
  return packet


def finish_frame(dual, job, sample, result, session, outbound=None, *, model=N16, radar=None, events=None, decision_model=None):
  # Exactly one observation per capture. Keep the fast path for unpaired,
  # display-only, and first wide contacts when the other worker is still busy.
  paired = job is not None and job.pair_entry
  if paired and result['measurements'] and not job.future.done() and not dual.has_road_contact:
    paired = False
    job.pair_entry = False
  if paired:
    result = dual.finish(job, result)
  if radar is not None and events is not None:
    # Process only the selected camera contacts. A late road display can
    # never contribute evidence to a previously issued wide measurement.
    result = radar.apply(sample, result, getattr(events, 'raw', {}), events, session)
    # Resolve the detector state before serializing. A late camera cannot
    # change a committed result, so defer to the base tracker in that case.
    if decision_model and outbound is not None and (paired or job is None or getattr(job, 'display_only', False)):
      result = decide_cutin(sample, result, decision_model)
  if outbound is not None:
    packet = observation(sample, result, session, model)
    atomic(outbound, dumps(packet))
    # A late display-only road result must not rewrite the reason that
    # accompanied the already transmitted wide observation.
    if not paired and job is not None and 'empty_reason' in packet:
      result['sent_empty_reason'] = packet['empty_reason']
  return result if paired else dual.finish(job, result)


class ViewBudget:
  """Only change road YOLO input, never the wide sensor or displayed JPEG."""
  def __init__(self):
    self.until = self.switch_by = 0.
    self.stream = None
    self.spaced_until = 0.
    self.last_road = -1.
    self.clear_run = 0
    self.clear_frame = self.clear_ns = 0
    self.fill_road = False

  @staticmethod
  def live_session(packet):
    if (packet.get('n16_ready') is True and packet.get('preview_only') is False
        and any(packet.get(k) is True for k in ('dual_camera', 'road_stream', 'road_view', 'view_paused'))):
      return packet.get('cutin_link', {}).get('session')
    return None

  def pressure(self, packet, now, *, severe=True):
    session = self.live_session(packet)
    if session:
      if self.stream != session:
        self.last_road, self.spaced_until = -1., 0.
      self.stream, self.until = session, now + .75
      self.switch_by = self.until + .25
      self.clear_run = 0
      if severe:
        self.spaced_until = self.until

  def select(self, detector, packet, model_ms, now):
    session = self.live_session(packet)
    if not session or self.stream != session:
      self.stream, self.until = session, 0.
      self.last_road, self.spaced_until = -1., 0.
    if session and model_ms is not None and model_ms >= OPTIONAL_LIMIT_MS:
      self.pressure(packet, now, severe=model_ms >= 50.)
    # A hold still requires the normal ModelPriority recovery. Only after
    # that gate, three fresh, consecutive pairs with measured headroom
    # may restore the compact road cadence. Never shorten a safety hold.
    self.fill_road = False
    cameras = packet.get('cameras') or {}
    wide, road = cameras.get('wide'), cameras.get('road')
    if (session and now < self.spaced_until and detector.road_small is not None
        and packet.get('dual_camera') is True and packet.get('road_stream') is True and not packet.get('view_paused')
        and model_ms is not None and 0 < model_ms < 42. and paired(wide, road)):
      frame, stamp = wide['frame'], wide['capture_ns']
      consecutive = frame == self.clear_frame + 1 and 40_000_000 <= stamp - self.clear_ns <= 65_000_000
      self.clear_run = self.clear_run + 1 if consecutive else 1
      self.clear_frame, self.clear_ns = frame, stamp
      self.fill_road = self.clear_run >= 3 and now - self.last_road >= .040
    else:
      self.clear_run = 0
    if now < self.until and detector.road_small is None:
      self.spaced_until = self.until
    # None selects the existing 384x256 road context. The 45/50 ms
    # guards still apply before any optional inference is launched.
    return detector.road_small if now < self.until else None

  def keep_scale(self, result, now):
    # A switch back to the larger road engine can split a straddling
    # vehicle into two competing outlines. Finish a short run at the
    # current scale, without revisiting a frame or adding a GPU job.
    if (now < self.until and result.get('dual_active') is True
        and any(t.get('camera') == 'road' and t.get('basis') == 'real' and t.get('kind') in ('truck', 'bus')
                and t.get('clipped') is False and -.5 <= t.get('gap', 1.) <= -.10
                and t.get('confidence', 0.) >= .45 for t in result.get('tracks', ()))):
      self.until = min(self.switch_by, max(self.until, now + .155))

  def defer(self, now):
    # After an actual timing hold (or without the optional engine), space
    # road submissions by two nominal ticks. The JPEG stream is independent.
    return now < self.spaced_until and now - self.last_road < .080


def wide_display(result):
  # The display tracker always follows the wide sensor's own boxes.
  # Leave the previously published observation and fused contacts intact.
  wide = result.pop('wide_view', None)
  if wide is None:
    return result
  view = dict(wide, frame=result['frame'], source_ns=result.get('source_ns'))
  if 'center_detections' in result:
    view['center_detections'] = result['center_detections']
  return view


def note_center_skip(path, sample, received, session, model, started):
  """Inform only the low-priority viewer that this launch was skipped."""
  if not session or sample.ego_change:
    return
  try:
    atomic(path, dumps({'frame': sample.frame, 'source_ns': sample.source_ns, 'received': received,
                        'session': session, 'driving_model': model, 'observer_start': started}))
  except (OSError, ValueError):
    pass  # The viewer can still time out the unmatched exposure itself.


def publish_approach(path, sample, result, session):
  # Run after both views have finished, even when a wide measurement was
  # already sent. Never wait for the second view in the control path.
  if sample.camera != 'wide' or not any(t.get('state') in ('approach', 'entering', 'confirmed') for t in result.get('tracks', ())):
    return
  try:
    atomic(path, dumps({'session': session, 'frame': sample.frame, 'source_ns': sample.source_ns}))
  except (OSError, ValueError):
    pass  # A failed display write must not interrupt observation.


def observe(path, camera, input_path=None, startup_before_host=False):
  os.umask(0o077)
  status = Status(camera, path)
  decision_model = read_decision_model() if input_path else None
  if decision_model:
    status.info['decision_model'] = decision_model[0]
  status.update('initializing')
  schema = load_schema()
  samples = Input(schema, camera)
  pipeline = Pipeline()
  display = DisplayTracker()
  notices = ApproachFilter()
  budget = ViewBudget()
  road_display = RoadDisplay()
  native_cameras = deque(maxlen=1)
  lane_free_display = WideDisplay()
  priority = ModelPriority()
  boot = BootWindow() if input_path and not startup_before_host else None
  while True:
    try:
      early = boot if boot and boot.claim() else None
      if early:
        status.info['boot_warm_started_at'] = time.monotonic()
        status.update('initializing')
      before_host = startup_before_host and host_inactive()
      if not before_host and not early and 'recovery_started_at' not in status.info:
        status.info['recovery_started_at'] = time.monotonic()
        status.update('recovering')
      detector = warm(path, input_path, before_host, early, schema=schema)
      status.info['startup_at_boot_gate'] = early is not None
      status.info['engine_ready'] = True
      status.info['wide_640'] = camera == 'wide' and detector.wide is not None
      status.info['wide_640x192'] = status.info['wide_640'] and detector.wide.size == (640, 192)
      status.info['wide_640x256'] = status.info['wide_640'] and detector.wide.size == (640, 256)
      status.info['road_320'] = detector.road_small is not None
      status.info['cuda_graphs'] = {
        label: net.model.graph is not None for label, net in
        [('base', detector), ('wide', detector.wide), ('road_320', detector.road_small)] if net is not None
      }
      status.info['ready_at'] = time.monotonic()
      status.info['startup_before_host'] = before_host
      break
    except Hold as exc:
      status.update(str(exc))
      time.sleep(0.1 if str(exc) == 'waiting_for_boot_model' else 0.4)
  # The SD fallback shares its shape with the road camera. Bind by camera
  # once for both driving and parked previews. Road workers keep the original.
  detect = detector.detect_wide if camera == 'wide' else detector
  dual = DualCamera(schema, detector)
  wide_decode = WideDecode(status.counts)
  extra = ExtraDetections()
  radar = RadarFusion()
  notice_radar = RadarFusion()
  last_packet = None
  last_file = None
  last_preview = None
  late_preview = None
  link = {}
  next_allowed = 0.0
  wake = MailboxWake(input_path)
  wait_input = wake.wait if wake.fd >= 0 else time.sleep
  camera_stream = None
  try:
    while True:
      try:
        events = None
        timing_checked = False
        decoder = None
        road_stream = None
        start = time.monotonic()
        if input_path:
          try:
            tag = input_path.stat().st_mtime_ns
          except FileNotFoundError:
            raise Hold('no_hud') from None
          if tag == last_file:
            if late_preview is not None:
              late_preview = late_preview.tick(road_display, dual, status, input_path, tag)
            if last_packet is not None and start - last_packet >= MAX_INPUT:
              raise Hold('hud_expired')
            # Only the short parked wait for an unpaired frame needs
            # finer polling. Keep the launch and completion limits fixed.
            wait_input(.00075 if late_preview is not None and late_preview.work is None else .002)
            continue
          late_preview = None
          last_file = tag
        received, data = read_packet(input_path) if input_path else read_packet()
        if received == last_packet:
          time.sleep(0.002)
          continue
        last_packet = received
        require_new_frame(received, status.info['ready_at'])
        frame = data.get('cameras', {}).get(camera)
        link = data.get('cutin_link', {})
        driving = link.get('model', N16)
        if not supported(driving):
          raise Hold('wrong_model')
        road_stream = (link.get('session'), data.get('preview_only'), data.get('dual_camera'), data.get('road_stream'))
        if (road_stream, driving) != camera_stream:
          native_cameras.clear()
          pipeline.clear()
          dual.clear()
          status.wide_tracker.clear()
          status.road_tracker.clear()
          camera_stream = road_stream, driving
        if frame and camera_size(frame, camera) == WIDE_SIZE and not status.info['wide_640']:
          raise Hold('wide_engine_unavailable')
        if frame and not input_path:
          atomic(STATUS.parent / 'video.json', dumps({'frame': frame, 'received': received, 'session': link.get('session', 'hud'), 'camera': camera}))
        if frame and data.get('preview_only') is True:
          notices.history.clear()
          radar.clear()
          notice_radar.clear()
          priority.reset('preview')
          identity = (link.get('session'), frame['frame'], frame.get('capture_ns'))
          if identity == last_preview:
            raise Hold('repeated_frame')
          if data.get('dual_camera') is True or data.get('road_view') is True:
            resources()
          dual.compact = budget.select(detector, data, None, start)
          job = dual.begin(data, received)
          work = (road_display.preview(data, received, dual, job, status.info.get('road_display'))
                  if camera == 'wide' and input_path else None)
          # Parked camera previews have no live driving model timing.
          result = dual.finish(job, preview_infer(frame, received, data, detect, camera))
          status.info['road_state'] = dual.reason
          last_preview = identity
          atomic(
            STATUS.parent / 'outbound.json',
            dumps(
              {
                'schema': SCHEMA,
                'model': link.get('model', N16),
                'session': link.get('session'),
                'available': False,
                'preview_only': True,
                'source_ns': frame['capture_ns'],
                'frame': frame['frame'],
                'camera': camera,
              }
            ),
          )
          result['display'] = display.update(wide_display(result), (link.get('session'), camera, 'preview', frame['width'], data.get('dual_camera')))
          screen = road_display.finish(work, received, None)
          if data.get('road_stream') is True and result.get('road_view'):
            screen = dict(result['road_view'], received=received, session=link.get('session'))
          if screen:
            screen['independent'] = True
          status.update('preview_observing', result, screen=screen, stream=road_stream)
          if (camera == 'wide' and input_path and dual.reason == 'road_unpaired' and job is None and work is None
              and data.get('n16_ready') is False and not data.get('driving_model') and data.get('dual_camera') is True
              and data.get('road_stream') is True and data.get('road_view') is True and not data.get('view_paused')
              and not data['cameras'].get('road') and not data.get('road_omitted')):
            late_preview = LatePreview(frame, link.get('session'), received)
          continue
        if input_path and data.get('n16_ready') is not True:
          raise Hold('n16_not_ready')
        events = Events(schema, data)
        previous = priority.last
        bridged = priority.bridge(events, link)
        if bridged:
          # Keep only bounded identity and warning evidence. The radar
          # matcher independently checks new scan IDs, motion and age.
          # Reset all contacts, crossing evidence and pending measurements.
          notices.history.clear()
          pipeline.clear(verified_gap=True)
          dual.clear(verified_gap=True)
          status.wide_tracker.interrupt()
          status.road_tracker.interrupt()
          display.clear()
          status.counts['verified_model_gap'] += 1
        priority.check(events, link.get('session'), link=link)
        timing_checked = True
        if input_path and camera == 'wide':
          decoder = wide_decode.start(frame, data, received, time.monotonic())
        sample = ready(samples, received, data, start, events=events)
        try:
          next_allowed = inference_slot(next_allowed, start, sample, input_path, last_file)
        except Hold as skipped:
          if (str(skipped) == 'cooldown' and input_path and camera == 'wide'
              and valid_center(data.get('center_v1'), data.get('cameras', {}).get('wide'))):
            note_center_skip(STATUS.parent / 'center-cooldown.json', sample, received, link.get('session'), driving,
                             status.info['started_at'])
          raise
        dual.compact = budget.select(detector, data, sample.model_ms, start)
        defer = budget.defer(start)
        # A recovered display job cannot earn a paired control slot, change
        # the next regular slot or authorize an optional GPU recheck.
        fill = defer and budget.fill_road and not sample.ego_change
        job = dual.begin(data, received, sample, events, defer_road=defer, fill_display=fill) if camera == 'wide' else None
        work = (road_display.begin(events, data, received, dual, job, ego_path=sample.ego_path is not None,
                                   wide_slot=(sample.frame, sample.source_ns))
                if camera == 'wide' and input_path and not defer else None)
        if fill and job is not None:
          status.counts['road_compact_fill'] += 1
        if not defer and (job is not None or work is not None):
          budget.last_road = start
        elif defer:
          status.counts['road_spaced'] += 1
        result = pipeline.infer(sample, detect, decoder=decoder) if decoder else pipeline.infer(sample, detect)
        outbound = STATUS.parent / 'outbound.json' if input_path else None
        result = finish_frame(dual, job, sample, result, link.get('session'), outbound, model=driving,
                              radar=radar if input_path else None, events=events, decision_model=decision_model)
        result.update(driving_model=driving, session=link.get('session'), received=received)
        if samples.timing and samples.timing['offset_over_ms'] >= 10:
          status.counts['observed_clock_excess_10ms'] += 1
        if outbound is not None:
          # The camera/radar packet is already committed. Only the HUD and
          # viewer use this copy. Missing optional evidence retains the alert.
          try:
            result = notice_radar.notice_after_pair(sample, result, events, link.get('session'), job)
            result = notices.update(result, sample, (link.get('session'), driving, data.get('dual_camera')),
                                    events.get('carState').get('yawRate'))
          except (ValueError, KeyError, TypeError, ArithmeticError, AttributeError, IndexError):
            notices.history.clear()
          publish_approach(STATUS.parent / 'approach.json', sample, result, link.get('session'))
          try:
            status.note_radar(link.get('session'), driving, result)
          except Exception:
            status.counts['radar_diagnostic_error'] += 1
        screen = road_display.finish(work, received, events)
        if camera == 'wide' and input_path and data.get('dual_camera') is not True:
          screen = native_road_screen(events, data, received, counts=status.counts, camera_history=native_cameras)
        if dual.compact is not None and ((screen and not screen.get('native_only')) or result.get('road_view')):
          result['road_limited'] = True
          budget.keep_scale(result, start)
        mark_paired_notices(result)
        if data.get('road_stream') is True and result.get('road_view'):
          # Reuse every already-computed dual view. Never run an extra
          # inference for the same capture just to feed the background UI.
          screen = dict(result['road_view'], received=received, session=link.get('session'), driving_model=driving)
          status.counts['road_reused'] += 1
        if screen:
          screen['independent'] = True
        # Only the viewer receives gap predictions. Keep them after observation()
        # and out of both camera trackers, their alerts and all braking decisions.
        stream = road_stream, driving, sample.preview_size
        if input_path and camera == 'wide' and not defer:
          extra.measure(data, result, dual, status, screen, road_stream, turning=sample.ego_change,
                        mailbox=(input_path, last_file))
        if (camera == 'wide' and 'center_detections' not in result and not sample.ego_change
            and valid_center(data.get('center_v1'), data.get('cameras', {}).get('wide'))):
          result['center_skipped'] = True
        result['display'] = status.wide_tracker.update(wide_display(result), stream, turning=sample.ego_change)
        status.info['road_state'] = dual.reason
        status.update('observing', result, screen=screen, stream=road_stream, turning=sample.ego_change)
        if bridged and input_path:
          pace_after_gap(next_allowed, sample)
      except Hold as exc:
        state = str(exc)
        if input_path and state not in ('repeated_frame', 'cooldown') and link.get('session'):
          unavailable = {'schema': SCHEMA, 'model': link.get('model', N16), 'session': link.get('session'), 'available': False}
          if state in HOLD_REASONS:
            unavailable['hold'] = state
            unavailable['frame'] = priority.last[1] if priority.last is not None else None
          atomic(STATUS.parent / 'outbound.json', dumps(unavailable))
        priority.held(state, checked=timing_checked)
        if timing_checked and state in ('camera_stale', 'decode_late'):
          status.note_camera_hold(state, link, samples.timing)
        if state == 'n16_recovery':
          status.counts['recovery_after_' + priority.cause] += 1
        if state == 'n16_timing' and events is not None:
          budget.pressure(data, time.monotonic())
        if state not in ('repeated_frame', 'cooldown'):
          notices.history.clear()
          radar.clear()
          notice_radar.clear()
          keep_id = bool(state in IMAGE_INTERRUPTS and events is not None and link.get('session')
                         and data.get('n16_ready') is True and data.get('preview_only') is False and not road_turning(events))
          pipeline.clear(interrupted=keep_id)
          dual.clear(interrupted=keep_id)
          display.clear()
        if state in (
          'pose_unhealthy',
          'driving_warning',
          'host_health',
          'detector_late',
          'cameraOdometry_invalid',
          'livePose_invalid',
          'host_memory',
        ):
          next_allowed = time.monotonic() + 1.0
        # The original unavailable reply and all driving resets above must
        # finish first. Nothing from this path reaches outbound or approach.
        pause = time.monotonic()
        screen = wide = None
        if input_path and camera == 'wide' and events is not None:
          busy = dual.fault or (dual.pending is not None and not dual.pending.done())
          compact = budget.select(detector, data, None, pause)
          if state == 'lane_unavailable':
            # Verify the current wide slot first. Neither camera can enter a
            # driving sample here, including a strictly synchronized pair.
            dual.compact = compact
            item = None
            try:
              item = lane_free_display.prepare(events, data, received, start, next_allowed, timing_checked,
                                               mailbox=(input_path, last_file), decoder=decoder)
            except (ValueError, KeyError, TypeError, ArithmeticError, OSError):
              pass
            slot = (item.frame, item.stamp) if item is not None else None
            other = road_display.prepare(state, events, data, received, busy or budget.defer(pause), next_allowed, wide_slot=slot)
            work = road_display.submit(dual, *other) if other else None
            if item is not None:
              wide = lane_free_display.infer(item, detect, driving, received)
              next_allowed = max(next_allowed, lane_free_display.until)
            screen = road_display.finish(work, received, None)
            if wide is not None and not budget.defer(pause):
              extra.measure(data, wide, dual, status, screen, road_stream, turning=road_turning(events),
                            mailbox=(input_path, last_file))
            if wide is not None and time.monotonic() >= item.deadline:
              wide = None
          else:
            screen = road_display.on_hold(state, events, data, received, compact or detector, busy or budget.defer(pause), next_allowed)
          if data.get('dual_camera') is not True and state in RoadDisplay.INDEPENDENT | {'lane_unavailable', 'n16_recovery'}:
            screen = native_road_screen(events, data, received, counts=status.counts, camera_history=native_cameras)
          if screen and not screen.get('native_only'):
            budget.last_road = pause
          if compact is not None and screen and not screen.get('native_only'):
            status.counts['road_limited'] += 1
          if screen and data.get('road_stream') is True:
            screen['independent'] = True
        else:
          road_display.reset()
        check_turn = screen is not None or wide is not None or bool(status.road_tracker.live) or bool(road_stream and road_stream[-1])
        if events is not None and state in ('cameraOdometry_invalid', 'pose_unhealthy', 'n16_timing', 'driving_warning'):
          status.note_health_hold(state, events, link, previous)
        status.update(state, screen=screen, stream=road_stream, wide=wide,
                      turning=check_turn and (events is None or road_turning(events)))
        if state in ('no_hud', 'hud_expired'):
          link = {}  # Already invalidated. Do not resend the same idle state.
          wait_for_packet(input_path, last_file, sleep=wait_input)
        else:
          last_launch = road_display.starts[-1] if road_display.starts else 0.
          pause_after_hold(state, input_path, pause, last_launch, screen)
      except Exception as exc:
        road_display.reset()
        priority.reset('fault')
        notices.history.clear()
        radar.clear()
        notice_radar.clear()
        pipeline.clear()
        dual.clear()
        display.clear()
        status.update('fault_' + type(exc).__name__)
        # A device/runtime fault must end this process, never retry CUDA in a loop.
        if isinstance(exc, (RuntimeError, MemoryError)):
          raise
        time.sleep(0.25)
  finally:
    wake.close()
    wide_decode.close()
    dual.close()
    detector.close()


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--engine', type=Path, required=True)
  parser.add_argument('--camera', choices=('wide', 'road'), default='wide')
  parser.add_argument('--input', type=Path)
  parser.add_argument('--startup-before-host', action='store_true')
  args = parser.parse_args()
  observe(args.engine, args.camera, args.input, args.startup_before_host)


if __name__ == '__main__':
  main()
