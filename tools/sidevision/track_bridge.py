"""Opt-in private-USB observations for comma closed-track research sessions.

The signed viewer update never arms vehicle assistance by itself. Restarting
this observer requires a fresh user arm, while the original GPU schedule stays.
"""
import asyncio
from collections import deque
import base64
import hashlib
import json
import os
import re
import secrets
import time
from contextlib import suppress
from pathlib import Path
from typing import NamedTuple

import aiohttp

from .gpu_schedule import GPU_TIMINGS

SCHEMA = 'sidevision-track-observation-v1'
PROTOCOL = 'sidevision-track-session-v2'
ORIGIN = 'http://192.168.60.1:7000'
OBSERVATION_STREAM = 'sidevision-observation-stream-v1'
IDLE_PROTOCOL = 'sidevision-idle-v1'
STREAM_ORIGIN = 'http://192.168.60.1:7018'
# Time since the last successful status response, never a frame lifetime.
SESSION_HOLD_S = 6.
ACK_TIMEOUT_S = .20  # A reply deadline only. The camera timestamp belongs to the comma.


async def refuse_redirect(_session, _context, _params):
  # aiohttp follows redirects during a WebSocket upgrade unless interrupted.
  raise ValueError('트랙 연결 주소가 변경되었습니다.')


def compact_masks(masks, width, height):
  import cv2
  import numpy as np
  if masks is None or masks.dtype != np.bool_ or masks.shape != (2, height, width):
    return None
  # Max-pool thin lane paint; nearest-neighbor sampling can erase whole lines.
  height, width = masks.shape[1:]
  step = max(1, (width+159)//160, (height+99)//100)
  mh, mw = (height+step-1)//step, (width+step-1)//step
  # A top-left-anchored rectangular dilation followed by integer sampling is
  # exactly the same block maximum, including partially filled edge blocks.
  # The OpenCV uint8 path avoids a full padded copy and strided NumPy reduction.
  # Keep only the sampled rows before the horizontal pass. The rectangular
  # maximum is separable, including partial blocks at the bottom and right.
  column = np.ones((step, 1), dtype=np.uint8)
  def pool(layer):
    vertical = cv2.dilate(layer.view(np.uint8), column, anchor=(0, 0),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return cv2.dilate(vertical[::step], column.T, anchor=(0, 0),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)[:, ::step]
  small = [pool(layer) for layer in masks]
  layers = {name: base64.b64encode(np.packbits(small[i].ravel(), bitorder='little')).decode('ascii')
            for i, name in enumerate(('road', 'lane'))}
  return dict(width=mw, height=mh, **layers)


def checked_compact_masks(value, width, height):
  if type(width) is not int or type(height) is not int or not 16 <= width <= 2048 or not 16 <= height <= 1536:
    raise ValueError('Invalid control image dimensions')
  step = max(1, (width+159)//160, (height+99)//100)
  mw, mh = (width+step-1)//step, (height+step-1)//step
  if (not isinstance(value, dict) or set(value) != {'width', 'height', 'road', 'lane'}
      or type(value['width']) is not int or type(value['height']) is not int
      or (value['width'], value['height']) != (mw, mh)):
    raise ValueError('Invalid compact control mask dimensions')
  size = (mw*mh+7)//8
  for name in ('road', 'lane'):
    data = value[name]
    if not isinstance(data, str) or len(data) != 4*((size+2)//3) or len(base64.b64decode(data, validate=True)) != size:
      raise ValueError('Invalid compact control mask payload')
  return dict(value)


def pack_packet(record, masks, hashes, simulation):
  if type(record.get('source_frame_id')) is not int or type(record.get('source_timestamp_eof_ns')) is not int:
    return None
  layers = (checked_compact_masks(record['_compact_control_masks'], record['width'], record['height'])
            if '_compact_control_masks' in record else compact_masks(masks, record['width'], record['height']))
  if layers is None:
    return None
  detections = [{key: d[key] for key in ('track_id', 'class_id', 'confidence', 'box')} for d in record['detections'][:100]]
  return {'schema': SCHEMA, 'simulation': simulation, 'perception_sha256': hashes, 'session': record['session'],
              'source_frame_id': record['source_frame_id'], 'source_timestamp_eof_ns': record['source_timestamp_eof_ns'],
              'width': record['width'], 'height': record['height'], 'masks': layers, 'detections': detections}


def identity(paths):
  hashes = {}
  for name, path in paths.items():
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
      while data := stream.read(1024*1024):
        digest.update(data)
    hashes[name] = digest.hexdigest()
  return hashes


def configuration_id(config):
  return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def strength_levels(value):
  return (isinstance(value, dict) and value.keys() == {'steering', 'curve', 'cutin'}
          and all(type(v) is int and v in (-1, 0, 1) for v in value.values()))


def strength_history(path):
  """Only these bounded, non-identifying records may be included in a report."""
  from .app_updater import read_json
  try:
    entries = read_json(path, 8192)
    if not isinstance(entries, list):
      return []
    return [row for row in entries[-8:] if isinstance(row, dict)
            and row.keys() == {'event', 'unix_ms', 'session_issued_ns', 'saved', 'session'}
            and row['event'] in ('observed', 'saved', 'changed', 'session_start', 'session_end')
            and type(row['unix_ms']) is int and 0 < row['unix_ms'] < 10**15
            and (row['session_issued_ns'] is None or (type(row['session_issued_ns']) is int and 0 <= row['session_issued_ns'] < 2**63))
            and all(row[key] is None or strength_levels(row[key]) for key in ('saved', 'session'))]
  except (OSError, ValueError, TypeError):
    return []


def validate_configuration(value, hashes):
  if (not isinstance(value, dict) or set(value) != {'schema', 'enabled', 'token', 'perception_sha256'}
      or value['schema'] != 1 or value['enabled'] is not True or value['perception_sha256'] != hashes
      or not isinstance(value['token'], str) or len(value['token']) != 64
      or any(c not in '0123456789abcdef' for c in value['token'])):
    raise ValueError('페어링 정보가 현재 인식 모델과 맞지 않습니다. 다시 연결해 주세요.')
  return value


def save_configuration(path, value):
  from .app_updater import plain
  path = plain(path)
  path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
  pending = plain(path.with_name(path.name+'.'+secrets.token_hex(8)+'.pending'))
  try:
    fd = os.open(pending, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as stream:
      json.dump(value, stream, allow_nan=False, separators=(',', ':'))
      stream.flush()
      os.fsync(stream.fileno())
    os.replace(pending, path)
  finally:
    pending.unlink(missing_ok=True)


def automatic_policy(path):
  from .app_updater import read_json
  try:
    value=read_json(path,4096)
    if (value.get('schema')!=1 or type(value.get('enabled')) is not bool
        or value.get('paused_epoch') is not None and (not isinstance(value['paused_epoch'],str) or len(value['paused_epoch'])>256)):
      raise ValueError('invalid_automatic_track_policy')
    return {key:value.get(key) for key in ('schema','enabled','paused_epoch')}
  except (OSError,ValueError,TypeError,AttributeError):
    return dict(schema=1,enabled=False,paused_epoch=None)


def input_cadence(history):
  """Rates on the camera clock, restricted to one contiguous camera/arm pair."""
  frames = {}
  epoch = None
  for row in reversed(history):
    pair = (row.get('source_session'), row.get('session_id'))
    stamp = row.get('source_timestamp_ns')
    if not all(pair) or type(stamp) is not int or stamp <= 0 or (epoch and pair != epoch):
      break
    epoch = pair
    # A local skip can finish before an outstanding websocket receipt.
    # Count each camera timestamp once, regardless of receipt order.
    frames[stamp] = frames.get(stamp,False) or row['outcome']=='accepted'
  if len(frames) < 2:
    return {'samples':len(frames)}
  stamps = sorted(frames)
  accepted = [stamp for stamp in stamps if frames[stamp]]
  seconds = (stamps[-1]-stamps[0])/1e9
  # Both rates cover (first,last], including trailing failures in the divisor.
  return dict(samples=len(stamps), span_ms=round(seconds*1000,3),
              offered_hz=round((len(stamps)-1)/seconds,3),
              accepted_hz=round(sum(frames[t] for t in stamps[1:])/seconds,3),
              max_accepted_gap_ms=round(max(b-a for a,b in zip(accepted,accepted[1:]))/1e6,3)
                                  if len(accepted)>1 else None)


class ArrivalWindow:
  """Predict arrival from matched USB receipts. Only used to discard late work."""
  RESERVE_MS = 8.

  def __init__(self):
    self.samples = deque(maxlen=8)
    self.awaiting_feedback = False

  def observe(self, delivery, reply, started, now):
    # received_ns is the comma's authoritative check time, not the Jetson
    # clock. Pair it with our *send* time to include forward USB latency.
    native = reply.get('received_ns')
    stamp = delivery['source_timestamp_ns']
    age = delivery.get('source_age_ms')
    cache = delivery.get('source_cache') or {}
    late = (delivery.get('accepted') is False and delivery.get('reason') == 'stale_or_future_source'
            and type(age) in (int,float) and 200 < age <= 250
            and all(cache.get(k) is True for k in ('camera_present','camera_valid','model_present','model_valid')))
    if (delivery['transport'] != 'websocket' or not (delivery.get('accepted') or late)
        or type(native) is not int or not 0 < native < 2**64 or type(stamp) is not int
        or type(age) not in (int,float) or not 0 <= native-stamp <= (250_000_000 if late else 200_000_000)
        or abs((native-stamp)/1e6-age) > .001 or not 0 <= now-started <= .05
        or delivery.get('source_wait_ms', 0.) > 2.):
      return
    # Newer peers report the actual validation point, before any cleanup.
    # A late frame contributes delay evidence only, never an accepted input.
    checked = delivery.get('check_age_ms')
    if checked is not None:
      if not 0 <= checked <= age or late != (checked > 200):
        return
      native = stamp+round(checked*1e6)
    # Small deadline misses are already covered by the ordinary reserve.
    # Do not feed them back as persistent congestion or count cleanup time.
    if late and (native-stamp)/1e6 <= 200 + self.RESERVE_MS:
      return
    self.samples.append((delivery['session_id'], delivery['source_session'], started, stamp, native, late))
    self.awaiting_feedback = False

  def estimate(self, delivery, started):
    if delivery['transport'] != 'websocket' or type(delivery['source_timestamp_ns']) is not int:
      return None
    stamp = delivery['source_timestamp_ns']
    # Deltas within each device's clock only. Forget old routes, reconnects,
    # clock jumps and stalls. A single slow exchange cannot gate later frames.
    rows = [((native-stamp)/1e6+(started-sent)*1000, late, started-sent)
            for arm, camera, sent, source, native, late in self.samples
            if (arm, camera) == (delivery['session_id'], delivery['source_session'])
            and 0 < started-sent <= 1.5 and 0 < stamp-source <= 1_500_000_000]
    ages = sorted(age for age, _, _ in rows)
    if len(ages) < 3 or ages[-1]-ages[0] > 30.:
      return None
    baseline = min(ages[(len(ages)-1)//2], ages[0]+self.RESERVE_MS)
    # Only a verified recent miss can raise the reserve. Bound its influence
    # to 1s and twice the normal allowance above the fastest delivery.
    if self.awaiting_feedback:
      return baseline
    peak = max((age for age, late, elapsed in rows if late and elapsed <= 1.), default=baseline)
    return max(baseline, min(peak, ages[0]+2*self.RESERVE_MS))


def camera_age_floor(row, history):
  """Lower bound on camera age. Can shorten optional work, never grant it.

  Native checks happened *before* their local acknowledgements. Translate
  matched bounds using short differences within each clock, never their
  absolute origins. A local skip can use prior checks but cannot anchor one.
  """
  stamp = row.get('source_timestamp_ns')
  local = row.get('receive_to_send_ms')
  if (row.get('transport') != 'websocket' or type(stamp) is not int or stamp<=0
      or type(local) not in (int,float) or not 0 <= local < 200
      or not row.get('session_id') or not row.get('source_session')):
    return None
  received = row['received_monotonic_s'] - (row['round_trip_ms']+local)/1000
  return _matched_camera_age(row['session_id'], row['source_session'], stamp, received, history)


def _matched_camera_age(epoch, session, stamp, received, history):
  lower = None
  for ack in reversed(history):
    if (ack.get('session_id')!=epoch or ack.get('source_session')!=session
        or ack.get('transport')!='websocket' or not (ack.get('accepted') or ack.get('reason')=='stale_or_future_source')):
      continue
    checked=ack.get('check_age_ms')
    cache=ack.get('source_cache') or {}
    if (type(checked) not in (int,float) or not 0<=checked<=500
        or type(ack.get('source_timestamp_ns')) is not int or not 0<=ack['round_trip_ms']<=50
        or not all(cache.get(k) is True for k in ('camera_present','camera_valid','model_present','model_valid'))):
      continue
    elapsed=(received-ack['received_monotonic_s'])*1000
    delta=(stamp-ack['source_timestamp_ns'])/1e6
    if not -250<=elapsed<=1500 or not 0<=delta<=1500:continue
    age=checked+elapsed-delta
    if 0<=age<=500:lower=max(lower or 0.,age)
  return round(lower,3) if lower is not None else None


class CommaLog:
  """Read-only status history. No raw HUD text, credentials or vehicle identifiers."""
  CODE = re.compile(r'[A-Za-z][A-Za-z0-9_]{0,63}/[A-Za-z]{1,32}')
  SERVICES = ('selfdrive', 'events', 'can', 'odometry', 'pose')
  POSE_FLAGS = ('inputs_ok','sensors_ok','posenet_ok')
  HISTORIES = ('recent_handoffs','recent_pose_faults','recent_events','recent_can_faults')

  def __init__(self):
    from .comma_performance import CoreHistory
    self.cores = CoreHistory()
    self.last = None
    self.sample = {}
    self.link = None
    self.down = None
    self.changes = deque(maxlen=12)
    self.signature = None

  @classmethod
  def clean(cls, value):
    result = {}
    for key in cls.SERVICES:
      src = value.get(key)
      if not isinstance(src, dict):
        continue
      age = src.get('age_ms')
      if type(age) not in (float, int) or not 0 <= age <= 10000:
        continue
      part = result[key] = dict(age_ms=age, fresh=src.get('fresh') is True, valid=src.get('valid') is True)
      if key == 'odometry' and type(src.get('frame_id')) is int and 0 <= src['frame_id'] < 2**32:
        part['frame_id'] = src['frame_id']
      for flag in ('enabled','active','can_valid','timeout',*cls.POSE_FLAGS):
        if type(src.get(flag)) is bool:
          part[flag] = src[flag]
      for name, allowed in (('state', ('enabled','disabled','preEnabled','softDisabling','overriding')),
                            ('alert_status', ('normal','userPrompt','critical'))):
        if src.get(name) in allowed:
          part[name] = src[name]
      if cls.CODE.fullmatch(str(src.get('alert_type'))):
        part['alert_type'] = src['alert_type']
      if isinstance(src.get('codes'),list):
        part['codes'] = [code for code in src['codes'][:8] if isinstance(code,str) and cls.CODE.fullmatch(code)]
    if value.get('history_trimmed') is True:
      result['history_trimmed'] = True
    rows = value.get('recent_events')
    if isinstance(rows,list):
      events = result['recent_events'] = []
      for row in rows[-12:]:
        if not isinstance(row,dict) or not isinstance(row.get('codes'),list):
          continue
        age = row.get('age_ms')
        if type(age) not in (float,int) or not 0 <= age <= 600000:
          continue
        codes = [c for c in row['codes'][:4] if isinstance(c,str) and cls.CODE.fullmatch(c)]
        if codes:
          events.append(dict(age_ms=round(age,1),codes=codes))
          if type(row.get('mono_ns')) is int and 0 < row['mono_ns'] < 2**64:
            events[-1]['mono_ns'] = row['mono_ns']
    rows = value.get('recent_can_faults')
    if isinstance(rows,list):
      can = result['recent_can_faults'] = []
      for row in rows[-8:]:
        if not isinstance(row,dict) or row.get('source') not in ('carState','radarState'):
          continue
        age = row.get('age_ms')
        if type(age) not in (float,int) or not 0 <= age <= 600000:
          continue
        item = dict(source=row['source'], age_ms=round(age,1), valid=row.get('valid') is True)
        item.update({k:row[k] for k in ('can_valid','timeout','radar_can_error') if type(row.get(k)) is bool})
        if type(row.get('mono_ns')) is int and 0 < row['mono_ns'] < 2**64:
          item['mono_ns'] = row['mono_ns']
        for field in ('previous_sample_ms','last_healthy_ms','peer_healthy_ms','radar_car_age_ms','radar_model_age_ms'):
          v = row.get(field)
          if type(v) in (float,int) and 0 <= v <= 10000:
            item[field] = round(v,2)
        can.append(item)
    rows = value.get('recent_lane_changes')
    if isinstance(rows,list):
      lanes = result['recent_lane_changes'] = []
      for row in rows[-12:]:
        if not isinstance(row,dict):
          lanes.clear()
          continue
        start, stamp, age = row.get('start_ns'), row.get('mono_ns'), row.get('age_ms')
        phase, direction, atc = row.get('phase'), row.get('direction'), row.get('atc')
        if (type(start) is not int or type(stamp) is not int or not 0 < start <= stamp < 2**64
            or type(age) not in (float,int) or not 0 <= age <= 600000 or type(atc) is not bool
            or phase not in ('preLaneChange','laneChangeStarting','laneChangeFinishing','off','unknown')
            or direction not in ('left','right','none') or (lanes and start <= lanes[-1]['mono_ns'])
            or (atc and (direction == 'none' or phase not in ('laneChangeStarting','laneChangeFinishing')))):
          # Never let a malformed final row revive an earlier active maneuver.
          lanes.clear()
          continue
        lanes.append(dict(phase=phase,direction=direction,atc=atc,start_ns=start,mono_ns=stamp,age_ms=round(age,1)))
    rows = value.get('recent_pose_faults')
    if isinstance(rows,list):
      faults = result['recent_pose_faults'] = []
      for row in rows[-8:]:
        if not isinstance(row,dict) or row.get('source') not in ('odometry','pose'):
          continue
        age = row.get('age_ms')
        if type(age) not in (float,int) or not 0 <= age <= 600000:
          continue
        item = dict(source=row['source'], age_ms=round(age,1), valid=row.get('valid') is True)
        item.update({k:row[k] for k in cls.POSE_FLAGS if type(row.get(k)) is bool})
        if type(row.get('frame_id')) is int and 0 <= row['frame_id'] < 2**32:
          item['frame_id'] = row['frame_id']
        if type(row.get('mono_ns')) is int and 0 < row['mono_ns'] < 2**64:
          item['mono_ns'] = row['mono_ns']
        if row['source'] == 'odometry':
          for name, bound in (('model_ms',5000), ('previous_model_ms',5000), ('model_drop_percent',100),
                              ('model_eof_interval_ms',500)):
            if type(row.get(name)) in (float,int) and 0 <= row[name] <= bound:
              item[name] = row[name]
          for name in ('model_frame_age','previous_model_frame_id'):
            if type(row.get(name)) is int and 0 <= row[name] < 2**32:
              item[name] = row[name]
          if type(row.get('model_valid')) is bool:
            item['model_valid'] = row['model_valid']
        faults.append(item)
    rows = value.get('recent_handoffs')
    if isinstance(rows,list):
      history = result['recent_handoffs'] = []
      for row in rows[-8:]:
        if not isinstance(row,dict):
          continue
        age = row.get('age_ms')
        if type(age) not in (float,int) or not 0 <= age <= 600000:
          continue
        item = {flag:row.get(flag) is True for flag in ('enabled','disabled','critical','soft_disabling')}
        item['age_ms'] = round(age,1)
        if type(row.get('mono_ns')) is int and 0 < row['mono_ns'] < 2**64:
          item['mono_ns'] = row['mono_ns']
        if cls.CODE.fullmatch(str(row.get('alert_type'))):
          item['alert_type'] = row['alert_type']
        history.append(item)
    return result

  def update(self, remote, now, error=None):
    link = error is None
    if link:
      raw = remote.get('comma_status')
      self.sample = self.clean(raw) if isinstance(raw,dict) else {}
      self.last = now
    state = self.sample.get('selfdrive',{}) if link else {}
    can = self.sample.get('can',{}) if link else {}
    codes = self.sample.get('events',{}).get('codes',[]) if link else []
    row = dict(connected=link, codes=codes, **{k:state[k] for k in ('state','enabled','active','alert_type','alert_status') if k in state})
    row.update({k:can[k] for k in ('can_valid','timeout') if k in can})
    if link:
      row.update({k+'_fresh':self.sample[k]['fresh'] for k in self.SERVICES if k in self.sample})
      pose = self.sample.get('pose',{})
      row.update({k:pose[k] for k in self.POSE_FLAGS if k in pose})
      # Use the source clock only for deduplication. Keep a short warning
      # even if the current state was already healthy by the next poll.
      for key in self.HISTORIES:
        rows = self.sample.get(key)
        raw_rows = raw.get(key) if isinstance(raw,dict) else None
        if rows and raw_rows and isinstance(raw_rows[-1],dict):
          stamp = raw_rows[-1].get('mono_ns')
          if type(stamp) is int and 0 < stamp < 2**64:
            row[key] = dict(mono_ns=stamp, **{k:v for k,v in rows[-1].items() if k not in ('age_ms','mono_ns')})
    if not link:
      row['error'] = type(error).__name__
    if row == self.signature:
      return None
    self.signature = dict(row)
    if not link and self.down is None:
      self.down = now
    if link and self.down is not None:
      row['outage_ms'] = round(max(0, now-self.down)*1000)
      self.down = None
    self.link = link
    row['utc_s'] = round(time.time(),3)
    self.changes.append(row)
    return row

  def snapshot(self, now):
    age = max(0.,now-self.last)*1000 if self.last is not None else None
    live = bool(self.link and age is not None and age <= 1500)
    result = dict(connected=live, last_poll_age_ms=round(age) if age is not None else None,
                  recent_changes=list(self.changes))
    if self.down is not None:
      result['outage_ms'] = round(max(0,now-self.down)*1000)
    if age is not None and age <= 600000:
      for key in self.SERVICES:
        if key in self.sample:
          src = self.sample[key]
          elapsed = round(age+src['age_ms'],1)
          result[key] = dict(src,age_ms=elapsed,
                             fresh=live and src['valid'] and src['fresh'] and elapsed <= (2500 if key=='events' else 750))
      if self.sample.get('history_trimmed'):
        result['history_trimmed'] = True
      # Keep moving phase timestamps out of the alert-change signature.
      for key in (*self.HISTORIES, 'recent_lane_changes'):
        result[key] = [dict(row,age_ms=round(row['age_ms']+age,1))
                       for row in self.sample.get(key,[]) if row['age_ms']+age<=600000]
    return result


class SessionBinding(NamedTuple):
  config_id: str
  session_id: str
  issued_ns: int
  vehicle_epoch: str


class ReceiptGaps:
  """Observe ACK outages off the send path, including when no GPU result exists."""
  def __init__(self):
    self.history = deque(maxlen=8)
    self.epoch = self.ack = self.start = self.reported = self.recovery = None

  def accepted(self, epoch, now, frame):
    # Save the first recovery before a burst of other ACKs can overwrite it.
    # Only scalar assignments run on the receipt path.
    if self.epoch == epoch and self.start is not None and now >= self.start:
      if now-self.start >= .5 and self.recovery is None:
        self.recovery = now-self.start, frame
      self.start, self.reported = now, None
    self.ack = epoch, now, frame

  def sample(self, bridge, observer, now):
    hold = bridge.held_session
    epoch = hold.session_id if hold else bridge.remote.get('session_id') if bridge.remote.get('armed') is True else None
    if bridge.pending_disarm or not epoch:
      self.epoch = self.ack = self.start = self.reported = self.recovery = None
      return None
    if epoch != self.epoch:
      self.epoch, self.start, self.reported, self.recovery = epoch, now, None, None
      self.history.clear()
    ack = self.ack
    # End-to-end receipt gaps use Jetson time alone. These may include a
    # delayed ACK. Comma consumption and camera-time gaps are separate facts.
    resumed = self.recovery is not None
    if resumed:
      elapsed, frame = self.recovery
      self.recovery = None
    else:
      elapsed = now-self.start
      if elapsed < .5 or (self.reported is not None and now-self.reported < 1.):
        return None
      self.reported = now
      frame = ack[2] if ack and ack[0] == epoch else None
    row = dict(phase='resumed' if resumed else 'waiting', gap_ms=round(1000*elapsed,1),
               held=bool(hold), poll_age_ms=round(1000*max(0.,now-bridge.remote_at),1),
               pending=len(bridge.pending_acks), queued=bridge.queue.qsize(), accepted=bridge.sent,
               rejected=bridge.rejected, queue_dropped=bridge.queue_dropped, stream_failures=bridge.stream_failures,
               websocket=bridge.stream is not None)
    if frame is not None:
      row['ack_frame'] = frame
    counts = getattr(observer,'counts',{})
    road = (getattr(observer,'video_diagnostics',None) or {}).get('road',{})
    for source, fields in ((counts, ('received','processed','queue_dropped','stale_dropped','control_queue_dropped',
                                     'gpu_deferred','replaced_before_gpu','connected_sessions')),
                           (road, ('usb_requests','usb_responses','usb_frames','last_frame_id','usb_slow','usb_fresh_misses',
                                   'model_busy_pulls','model_yield_ms','priority_pulls','priority_preview_only','fallback_count'))):
      for key in fields:
        val = source.get(key)
        if type(val) is int and 0 <= val < 2**53:
          row['camera_queue_dropped' if key == 'queue_dropped' else key] = val
    if road.get('source') in ('usb_road','webrtc','waiting'):
      row['camera'] = road['source']
    if road.get('priority_reason') in ('busy','model_lag','model_drop','model_overruns','comma_cpu','atc_lane_change','atc_lane_pressure','lane_pressure',
                                       'recent_can_faults','recent_events','recent_pose_faults'):
      row['priority'] = road['priority_reason']
    self.history.append(row)
    return row

  async def run(self, bridge, observer):
    while True:
      await asyncio.sleep(.25)
      try:
        event = self.sample(bridge,observer,time.monotonic())
        if event is not None:
          await bridge.record_event('observation_gap', **event)
      except (OSError,TypeError,KeyError,ValueError,AttributeError):
        bridge.log_errors += 1


def return_allowance(rows, received):
  """Bound preference for an available newer frame. Never grant or drop work."""
  # Three *consecutive* same-session confirmed late commits. Reserve at most
  # 20 ms extra for the return/commit stages, never add USB pickup twice.
  costs = []
  for row in rows:
    timing = row.get('observer_timing') or {}
    local = row.get('received_monotonic_s')
    if (row.get('outcome') != 'accepted' or row.get('transport') != 'websocket'
        or type(local) not in (float,int) or not 0 <= received-local < .75):
      return 0.
    values = (row.get('commit_return_age_ms'), row.get('published_age_ms'), row.get('ingress_age_ms'),
              row.get('link_and_dispatch_ms'), timing.get('usb_pull_ms'), timing.get('usb_service_ms'))
    if not all(type(x) in (int,float) and 0 <= x < 200 for x in values):
      return 0.
    done, approved, ingress, residual, pull, service = values
    if not (ingress <= approved <= done and approved > 150 and service <= pull):
      return 0.
    # Subtract all USB pull time outside the server from the two-way
    # residual. This conservative estimate only influences pre-GPU replacement.
    tail = max(0., residual-(pull-service)) + (approved-ingress)
    costs.append(min(20., approved-150., tail))
    if len(costs) == 3:
      return sorted(costs)[1]
  return 0.


class TrackBridge:
  def __init__(self, root, args):
    self.root, self.args = Path(root), args
    self.path = self.root/'sessions/track-bridge.json'
    self.auto_path = self.root/'sessions/track-automatic.json'
    self.strength_path = self.root/'sessions/track-strength-history.json'
    self.strength_events = deque(strength_history(self.strength_path), maxlen=8)
    self.last_strength = None
    self.auto_policy = automatic_policy(self.auto_path)
    self.auto_state = dict(phase='waiting',error='')
    self.auto_next = 0.
    self.hashes, self.config, self.http = None, None, None
    self.tasks, self.queue = [], asyncio.Queue(maxsize=1)
    self.remote, self.remote_at = {}, 0.
    self.held_session = None
    self.recovery_floor = None
    self.recovery_count = 0
    self.last_status_ns = None
    self.comma_log = CommaLog()
    self.pending_disarm, self.command_lock = True, asyncio.Lock()
    self.error, self.sent, self.rejected = '', 0, 0
    self.last_delivery, self.log_errors, self.queue_dropped = None, 0, 0
    self.delivery_history, self.rejection_reasons = deque(maxlen=20), {}
    self.outcomes = dict(accepted=0, native_rejected=0, local_skipped=0, unconfirmed=0)
    self.timing_history = deque(maxlen=120)
    self.last_accepted = None
    self.cadence_pressure = None
    self.recent_failures = deque(maxlen=12)
    self.last_application_key = None
    self.display_cutin = None
    self.display_ready = asyncio.Event()
    self.display_result = None
    self.stream, self.stream_epoch = None, None
    self.stream_activity = 0.
    self.arrivals = ArrivalWindow()
    self.stream_retry_at, self.stream_failures = 0., 0
    self.pending_acks = deque()
    self.ack_ready = asyncio.Event()
    self.send_slot = asyncio.Event()
    self.send_slot.set()
    self.last_failure = None
    self.event_lock = asyncio.Lock()
    self.gaps = ReceiptGaps()
    self.observer = None
    self.last_adjusted_receipt = None
    self.event_path = Path(args.output)/'track-events.jsonl' if getattr(args,'output',None) is not None else None

  async def record_event(self, kind, **fields):
    if self.event_path is None:
      return
    row = dict(schema='sidevision-track-events-v1', kind=kind, jetson_monotonic_s=time.monotonic(), **fields)
    def append():
      if self.event_path.exists() and self.event_path.stat().st_size>=64*1024**2:
        self.event_path.rename(self.event_path.with_name(f'track-events.{time.time_ns()}.jsonl'))
      with self.event_path.open('a',encoding='utf-8') as stream:
        stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
        stream.flush()
    try:
      async with self.event_lock:
        await asyncio.to_thread(append)
    except (OSError, ValueError):
      self.log_errors += 1

  async def start(self):
    try:
      if self.args.simulation:
        raise ValueError('시뮬레이션에서는 트랙 보조를 활성화하지 않습니다.')
      paths = {key: getattr(self.args, key) for key in ('engine', 'road_engine', 'profile')}
      self.hashes = await asyncio.to_thread(identity, paths)
      from .app_updater import read_json
      try:
        self.config = validate_configuration(read_json(self.path, 4096), self.hashes)
      except FileNotFoundError:
        pass
      except (OSError, ValueError, TypeError):
        self.config = None
      trace = aiohttp.TraceConfig()
      trace.on_request_redirect.append(refuse_redirect)
      self.http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=.75), trust_env=False, trace_configs=[trace])
      self.tasks = [asyncio.create_task(self.monitor()), asyncio.create_task(self.send()),
                    asyncio.create_task(self.display_worker())]
      if self.observer is not None:
        self.tasks.append(asyncio.create_task(self.gaps.run(self,self.observer)))
    except (OSError, ValueError, TypeError) as exc:
      self.error = str(exc)[:180]

  async def request(self, path, packet=None, *, token=None, timeout=.75):
    headers = {'Cache-Control': 'no-cache'}
    if token:
      headers['Authorization'] = 'Bearer '+token
    method = 'GET' if packet is None else 'POST'
    async with self.http.request(method, ORIGIN+path, json=packet, headers=headers, allow_redirects=False,
                                 timeout=aiohttp.ClientTimeout(total=timeout)) as response:
      raw = bytearray()
      async for chunk in response.content.iter_chunked(4096):
        raw.extend(chunk)
        if len(raw) > 16384:
          raise ValueError('콤마 응답 크기가 올바르지 않습니다.')
      if response.status == 404:
        raise ValueError('콤마 당근웹에서 Git Pull 후 재시작해 주세요. 트랙 보조 API가 필요합니다.')
      if response.status != 200:
        try:
          failure = json.loads(raw)
        except (ValueError, UnicodeError):
          failure = {}
        messages = {
          'vehicle_ignition_required': '차량 신호가 없습니다. 차량에 연결하고 시동을 켠 뒤 정차·주행보조 해제 상태에서 보조를 시작하세요.',
          'fresh_vehicle_state_required': '최신 차량 신호를 확인할 수 없습니다. 시동과 콤마 차량 연결을 확인하세요.',
          'stationary_vehicle_required': '차량을 완전히 정차하고 가속페달에서 발을 뗀 뒤 다시 시도하세요.',
          'disengaged_controls_required': '주행보조를 해제한 뒤 다시 시도하세요.',
          'park_required': 'P단에 놓고 완전히 정차한 뒤 주행보조를 해제해 주세요.',
          'driver_turn_changed': '다른 화면에서 사거리 회전 보정을 변경했습니다. 최신 설정을 확인해 주세요.',
          'invalid_driver_turn': '사거리 회전 보정 설정을 확인해 주세요.',
          'strength_changed': '다른 화면에서 강도가 변경됐습니다. 최신 설정을 확인해 주세요.',
          'invalid_strength': '강도를 읽을 수 없습니다. 기본값을 복원한 뒤 저장해 주세요.',
        }
        code = failure.get('error_code') if isinstance(failure, dict) else None
        fallback = ('페어링 정보가 맞지 않습니다. 콤마 연결을 다시 진행하세요.' if response.status == 403 else
                    '콤마가 요청을 거부했습니다. 연결과 트랙 보조 설정을 확인해 주세요.')
        raise ValueError(messages.get(code, fallback))
      result = json.loads(raw)
      if not isinstance(result, dict) or result.get('protocol') != PROTOCOL:
        raise ValueError('콤마 트랙 보조 API 업데이트가 필요합니다.')
      return result

  async def remote_command(self, action, **extra):
    nonce = secrets.token_hex(16)
    packet = dict(schema=1, nonce=nonce, action=action, **extra)
    token = self.config['token'] if self.config is not None else None
    try:
      result = await self.request('/api/sidevision/track/session', packet, token=token)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as error:
      await self.record_event('session_command',action=action,accepted=False,error_type=type(error).__name__)
      raise
    if result.get('nonce') != nonce or result.get('ok') is not True:
      raise ValueError('콤마 요청의 응답을 확인할 수 없습니다.')
    await self.record_event('session_command',action=action,accepted=True,duration_s=result.get('duration_s'))
    return result

  def clear_queue(self):
    while not self.queue.empty():
      self.queue.get_nowait()

  def paired(self):
    return (self.config is not None and time.monotonic()-self.remote_at <= 1.5
            and self.remote.get('configured') is True and self.remote.get('config_id') == configuration_id(self.config))

  def armed(self):
    # The camera and early-result paths need no deep copy of controller telemetry.
    return not self.pending_disarm and self.paired() and self.remote.get('armed') is True

  def driver_turn_status(self):
    data = self.remote.get('driver_turn')
    if (not self.paired() or self.held_session or not isinstance(data, dict) or type(data.get('version')) is not int
        or data['version'] != 1 or type(data.get('enabled')) is not bool):
      return None
    return dict(enabled=data['enabled'], binding=self.remote['config_id'][:16],
                editable=data.get('editable') is True and not self.pending_disarm)

  async def set_driver_turn(self, binding, expected, enabled):
    if type(expected) is not bool or type(enabled) is not bool or expected == enabled:
      raise ValueError('사거리 회전 보정 설정을 확인해 주세요.')
    async with self.command_lock:
      state = self.driver_turn_status()
      if not state or not state['editable']:
        raise ValueError('콤마 연결 후 오프로드 또는 P단 정차 및 주행보조 해제 상태를 확인해 주세요.')
      if state['binding'] != binding or state['enabled'] != expected:
        raise ValueError('연결 또는 사거리 회전 보정 설정이 변경됐습니다. 최신 설정을 확인해 주세요.')
      # A preference change never pairs, starts or stops a session.
      result = await self.remote_command('driver_turn', expected=expected, enabled=enabled)
      if result.get('enabled') is not enabled:
        raise ValueError('콤마의 사거리 회전 보정 저장 응답을 확인할 수 없습니다.')
      self.remote = await self.request('/api/sidevision/track/status')
      self.remote_at = time.monotonic()
      confirmed = self.driver_turn_status()
      if not confirmed or confirmed['binding'] != binding or confirmed['enabled'] != enabled:
        raise ValueError('저장한 사거리 회전 보정과 콤마 상태가 일치하지 않습니다. 다시 확인해 주세요.')
      return self.status()

  def strength_status(self):
    data = self.remote.get('strength')
    if (not self.paired() or not isinstance(data, dict) or type(data.get('version')) is not int or data['version'] != 1
        or 'saved' not in data or (data['saved'] is not None and not strength_levels(data['saved']))):
      return None
    session = data.get('session') if self.armed() else None
    return dict(saved=data['saved'], session=session if strength_levels(session) else None,
                binding=self.remote['config_id'][:16], editable=data.get('editable') is True and not self.pending_disarm)

  async def set_strength(self, binding, expected, levels):
    if (not strength_levels(levels) or (expected is not None and not strength_levels(expected))
        or (expected is None and any(levels.values()))):
      raise ValueError('강도는 세 항목 모두 약·기본·강 중에서 선택해 주세요.')
    async with self.command_lock:
      state = self.strength_status()
      if not state or not state['editable']:
        raise ValueError('콤마 연결 후 P단 정차와 주행보조 해제 또는 오프로드 상태를 확인해 주세요.')
      if state['binding'] != binding or state['saved'] != expected:
        raise ValueError('연결 또는 강도가 변경됐습니다. 최신 설정을 확인해 주세요.')
      # The comma revalidates vehicle state and the previous values before writing.
      result = await self.remote_command('strength', expected=expected, levels=levels)
      if not strength_levels(result.get('saved')) or result['saved'] != levels:
        raise ValueError('콤마의 강도 저장 응답을 확인할 수 없습니다.')
      self.remote = await self.request('/api/sidevision/track/status')
      self.remote_at, self.error = time.monotonic(), ''
      confirmed = self.strength_status()
      if not confirmed or confirmed['binding'] != binding or confirmed['saved'] != levels:
        raise ValueError('저장한 강도와 콤마 상태가 일치하지 않습니다. 다시 확인해 주세요.')
      await self.observe_strength(saved=True)
      return self.status()

  def strength_diagnostics(self):
    # A cached event is historical evidence only. It never controls a future arm.
    return dict(schema='sidevision-strength-v1', labels={'-1':'약', '0':'기본', '1':'강'},
                response_percent={'-1':90, '0':100, '1':110}, history=list(self.strength_events))

  async def observe_strength(self, *, saved=False):
    state = self.strength_status()
    if state is None:
      return
    session = self.remote.get('session_id') if self.armed() else None
    issued = self.remote.get('session_issued_ns') if session else None
    key = (state['binding'], session, state['saved'], state['session'])
    previous = self.last_strength
    if not saved and key == previous:
      return
    self.last_strength = key
    event = 'saved' if saved else 'observed' if not previous or previous[0] != key[0] else 'changed'
    if not saved and session and (not previous or previous[1] != session):
      event = 'session_start'
    elif not saved and previous and previous[1] and not session:
      event = 'session_end'
    row = dict(event=event, unix_ms=time.time_ns()//1_000_000, saved=state['saved'], session=state['session'],
               session_issued_ns=issued if type(issued) is int and 0 <= issued < 2**63 else None)
    self.strength_events.append(row)
    await self.record_event('strength', session_id=session, **row)
    try:
      from .diagnostics import emit
      await asyncio.to_thread(save_configuration, self.strength_path, list(self.strength_events))
      emit('track_strength', **{k:v for k,v in row.items() if k != 'event'}, change=event)
    except (OSError, ValueError):
      self.log_errors += 1

  def stream_session(self):
    if self.armed() and self.remote.get('observation_stream') == OBSERVATION_STREAM:
      return self.remote.get('session_id')
    return None

  async def close_stream(self, ws):
    if self.stream is ws:
      self.stream, self.stream_epoch = None, None
    with suppress(aiohttp.ClientError, asyncio.TimeoutError, OSError):
      await asyncio.wait_for(ws.close(), .1)

  async def prepare_stream(self):
    # Negotiate off the frame path. HTTP stays usable during setup and with
    # older peers. Never resend a packet after a missing acknowledgement.
    epoch = self.stream_session()
    if self.stream is not None:
      if epoch and self.stream_epoch == epoch and not self.stream.closed:
        ws = self.stream
        if (ws.protocol != IDLE_PROTOCOL or self.pending_acks
            or time.monotonic()-self.stream_activity < 1.):
          return
        try:
          await asyncio.wait_for(ws.send_bytes(b'IDLE'), .05)
          self.stream_activity = time.monotonic()
          return
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
          self.stream_failures += 1
          await self.close_stream(ws)
          return
      await self.close_stream(self.stream)
    if not epoch or time.monotonic() < self.stream_retry_at:
      return
    try:
      ws = await asyncio.wait_for(self.http.ws_connect(STREAM_ORIGIN+'/api/sidevision/track/observations',
          headers={'Authorization': 'Bearer '+self.config['token'], 'X-Sidevision-Session': epoch},
          compress=0, max_msg_size=2049, protocols=(IDLE_PROTOCOL,)), .35)
    except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError):
      self.stream_failures += 1
      self.stream_retry_at = time.monotonic()+2.
      return
    if epoch != self.stream_session():
      await self.close_stream(ws)
      return
    self.stream, self.stream_epoch = ws, epoch
    self.arrivals = ArrivalWindow()
    self.stream_activity = time.monotonic()

  def offer_cutin_display(self, when, frame, stamp):
    # One pending confirmation, separate from the observation mailbox.
    self.display_cutin = (when, frame, stamp)
    self.display_ready.set()

  async def display_worker(self):
    while True:
      await self.display_ready.wait()
      self.display_ready.clear()
      await self.send_cutin_display()

  async def send_cutin_display(self):
    item, self.display_cutin = self.display_cutin, None
    if item is None or self.args.simulation:
      return
    when, frame, stamp = item
    if type(frame) is not int or type(stamp) is not int or not 0 <= time.monotonic()-when <= 1.2:
      return
    # A delayed status poll must not consume the HUD's visibility window.
    # Only the display POST can retry, always with the same camera timestamp.
    config = self.config
    attempts, result = 0, 'unpaired'
    while attempts < 2 and config is self.config and self.paired() and self.display_cutin is None:
      if not 0 <= time.monotonic()-when <= 1.2:
        break
      attempts += 1
      try:
        await self.request('/api/sidevision/track/cutin-display', {'frame':frame, 'stamp':stamp},
                           token=config['token'], timeout=.2)
        result = 'accepted'
        break
      except ValueError:
        result = 'rejected'
        break
      except (aiohttp.ClientError, asyncio.TimeoutError, OSError):
        result = 'unconfirmed'
        if attempts == 1:
          await asyncio.sleep(.05)
    self.display_result = dict(frame=frame, stamp=stamp, attempts=attempts, result=result,
                               delay_ms=round((time.monotonic()-when)*1000, 1))
    await self.record_event('cutin_display', **self.display_result)

  def log_comma(self, error=None):
    try:
      change = self.comma_log.update(self.remote,time.monotonic(),error)
      if change is not None:
        from .diagnostics import emit
        emit('comma_status', **change)
    except Exception:
      self.log_errors += 1  # A diagnostic fault cannot tear down the observation stream.

  def session_binding(self, data):
    # Never reconstruct authority from a timeout, an expired countdown, a
    # different boot/route, or the observer's persisted pairing alone.
    epoch, issued = data.get('session_id'), data.get('session_issued_ns')
    admission = data.get('automatic_admission')
    route = admission.get('vehicle_epoch') if isinstance(admission, dict) else None
    if (self.config is None or data.get('configured') is not True
        or data.get('config_id') != configuration_id(self.config)
        or data.get('armed') is not True or data.get('manual_session') is not True
        or 'expires_in_s' not in data or data['expires_in_s'] is not None
        or not isinstance(epoch, str) or not re.fullmatch('[a-f0-9]{32}', epoch)
        or type(issued) is not int or not 0 < issued < 2**63
        or not isinstance(route, str) or not 0 < len(route) <= 256):
      return None
    return SessionBinding(data['config_id'], epoch, issued, route)

  def stop_input(self):
    # A hold carries identity only. Nothing from it is usable by armed(),
    # strength, auto-admission, the sender or the control activity display.
    self.remote = {}
    self.clear_queue()
    self.display_cutin = None
    self.arrivals = ArrivalWindow()
    self.last_delivery = None
    self.cadence_pressure = None

  async def poll_status(self):
    # Called with command_lock. Only a timeout of this read-only GET qualifies.
    # A failed stop, restart, malformed response or link loss still disarms.
    deadline = self.remote_at + SESSION_HOLD_S
    if (self.held_session or self.remote.get('armed')) and time.monotonic() >= deadline:
      self.held_session, self.pending_disarm = None, True
    if self.pending_disarm and self.config is not None:
      await self.remote_command('disarm')
      self.pending_disarm = False
      self.remote = {}
    try:
      if self.held_session:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          raise asyncio.TimeoutError
        data = await self.request('/api/sidevision/track/status', timeout=min(.75, remaining))
      else:
        data = await self.request('/api/sidevision/track/status')
    except asyncio.TimeoutError as error:
      binding = self.held_session or self.session_binding(self.remote)
      if not binding or self.pending_disarm or not 0 <= time.monotonic()-self.remote_at < SESSION_HOLD_S:
        raise
      first = self.held_session is None
      if first:
        self.last_status_ns = self.remote.get('status_mono_ns')
      self.held_session = binding
      self.log_comma(error)
      self.stop_input()
      self.error = ''
      if self.stream is not None:
        await self.close_stream(self.stream)
      if first:
        await self.record_event('session_hold', reason='status_timeout')
      return False
    now = time.monotonic()
    if self.held_session:
      gap = now-self.remote_at
      if not 0 <= gap < SESSION_HOLD_S or self.session_binding(data) != self.held_session:
        raise ValueError('session_revalidation_failed')
      # Compare only timestamps from the same clock. Legacy comma versions
      # need a full native input lifetime to drain pre-recovery camera frames.
      stamp = data.get('status_mono_ns')
      if 'status_mono_ns' in data or self.last_status_ns is not None:
        if (type(stamp) is not int or type(self.last_status_ns) is not int
            or not self.held_session.issued_ns <= self.last_status_ns < stamp < 2**63):
          raise ValueError('invalid_recovery_clock')
      self.recovery_floor = (data['session_id'], now if stamp else now+.2, stamp or 0)
      self.stop_input()
      self.held_session = None
      self.recovery_count += 1
      await self.record_event('session_resumed', gap_ms=round(gap*1000))
    elif self.remote.get('armed') and now >= deadline:
      raise ValueError('status_deadline_exceeded')
    elif self.recovery_floor and data.get('session_id') != self.recovery_floor[0]:
      self.recovery_floor = None
    self.remote, self.remote_at, self.error = data, now, ''
    self.log_comma()
    return True

  def new_input(self, received, stamp):
    if self.recovery_floor is None:
      return True
    epoch, local_floor, camera_floor = self.recovery_floor
    return (self.remote.get('session_id') == epoch and type(received) in (int,float)
            and local_floor < received <= time.monotonic() and type(stamp) is int and stamp > camera_floor)

  async def monitor(self):
    while True:
      try:
        async with self.command_lock:
          current = await self.poll_status()
          if current:
            await self.process_status()
        if current:
          await self.automatic_step()
          await self.prepare_stream()
      except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError) as error:
        self.log_comma(error)
        self.held_session, self.pending_disarm = None, True
        self.stop_input()
        self.error = '콤마 연결 또는 트랙 API를 확인해 주세요. 당근웹 Git Pull이 필요할 수 있습니다.'
        if self.stream is not None:
          await self.close_stream(self.stream)
      delay = max(0., min(.5, self.remote_at + SESSION_HOLD_S - time.monotonic())) if self.held_session else .5
      await asyncio.sleep(delay)

  async def process_status(self):
    await self.observe_strength()
    status = self.status()
    application = status['application']
    key = tuple((application.get(axis,{}).get('sample') or {}).get('sampleMonoTime') for axis in ('lateral','longitudinal'))
    state = (application.get('available'), *(application.get(axis,{}).get('fresh',False) for axis in ('lateral','longitudinal')), *key)
    if state != self.last_application_key:
      self.last_application_key = state
      strength = status.get('strength') or {}
      await self.record_event('control_application', application=application,
                              strength={k:strength.get(k) for k in ('saved', 'session')})
    if not self.paired() or not self.remote.get('armed'):
      self.clear_queue()

  async def automatic_step(self):
    if not self.auto_policy['enabled'] or self.http is None or self.hashes is None:
      return
    if not self.remote or time.monotonic()-self.remote_at>1.5:
      self.auto_state=dict(phase='waiting_connection',error='');return
    admission=self.remote.get('automatic_admission')
    if not isinstance(admission,dict):
      self.auto_state=dict(phase='native_update_required',error='');return
    epoch=admission.get('vehicle_epoch')
    paused=self.auto_policy.get('paused_epoch')
    if paused:
      if not epoch or epoch==paused or admission.get('arm_ready') is not True:
        self.auto_state=dict(phase='paused',error='');return
      self.auto_policy['paused_epoch']=None
      await asyncio.to_thread(save_configuration,self.auto_path,self.auto_policy)
    if self.paired() and self.remote.get('armed') is True and not self.pending_disarm:
      self.auto_state=dict(phase='active',error='');return
    if time.monotonic()<self.auto_next:
      return
    action='arm' if self.paired() else 'pair'
    if admission.get('arm_ready' if action=='arm' else 'pair_ready') is not True:
      self.auto_state=dict(phase='waiting_stationary_disengaged',error='');return
    self.auto_next=time.monotonic()+3.
    self.auto_state=dict(phase='starting' if action=='arm' else 'pairing',error='')
    try:
      await self.command(action,automatic=True)
      await self.record_event('automatic_session_action',action=action,accepted=True)
      self.auto_state=dict(phase='active' if action=='arm' else 'waiting_stationary_disengaged',error='')
    except (aiohttp.ClientError,asyncio.TimeoutError,OSError,ValueError) as error:
      self.auto_state=dict(phase='waiting_stationary_disengaged',error=str(error)[:180])
      await self.record_event('automatic_session_action',action=action,accepted=False,error_type=type(error).__name__)

  async def set_automatic(self,enabled):
    if type(enabled) is not bool:raise ValueError('잘못된 자동 시작 설정입니다.')
    async with self.command_lock:
      value=dict(schema=1,enabled=enabled,paused_epoch=None)
      await asyncio.to_thread(save_configuration,self.auto_path,value)
      self.auto_policy=value;self.auto_next=0.
      self.auto_state=dict(phase='waiting_stationary_disengaged' if enabled else 'disabled',error='')
      await self.record_event('automatic_session_policy',enabled=enabled)
    return self.status()

  async def command(self, action, *, automatic=False):
    if self.http is None or self.hashes is None:
      raise ValueError(self.error or '트랙 보조 연결이 준비되지 않았습니다.')
    async with self.command_lock:
      if self.held_session and action != 'disarm':
        raise ValueError('통신 복구 중입니다. 보조 세션 확인을 기다려 주세요.')
      if automatic:
        admission=self.remote.get('automatic_admission') or {}
        if (not self.auto_policy['enabled'] or self.auto_policy.get('paused_epoch')
            or not self.remote or time.monotonic()-self.remote_at>1.5
            or admission.get('arm_ready' if action=='arm' else 'pair_ready') is not True):
          raise ValueError('automatic_session_not_admitted')
        if action=='arm' and self.remote.get('armed') is True and not self.pending_disarm:
          return self.status()
      if action == 'pair':
        from .cooperative import load_config
        if not await asyncio.to_thread(load_config, self.root, verify_models=True):
          raise ValueError('주행 모델 우선 인식 스케줄 설정이 필요합니다.')
        result = await self.remote_command('pair', perception_sha256=self.hashes)
        config = validate_configuration(result.get('configuration'), self.hashes)
        await asyncio.to_thread(save_configuration, self.path, config)
        self.config, self.pending_disarm = config, False
      elif action == 'arm':
        if self.config is None or not self.paired() or self.pending_disarm:
          raise ValueError('먼저 콤마 연결을 완료해 주세요.')
        await self.remote_command('arm', seconds=None)
        if self.auto_policy['enabled'] and not automatic:
          self.auto_policy['paused_epoch']=None
          await asyncio.to_thread(save_configuration,self.auto_path,self.auto_policy)
      elif action == 'disarm':
        held_route = self.held_session.vehicle_epoch if self.held_session else None
        self.held_session = None
        self.pending_disarm = True
        self.remote['armed'] = False
        self.clear_queue()
        if self.auto_policy['enabled']:
          self.auto_policy['paused_epoch']=held_route or (self.remote.get('automatic_admission') or {}).get('vehicle_epoch') or '@until_next_vehicle_session'
          await asyncio.to_thread(save_configuration,self.auto_path,self.auto_policy)
        if self.config is not None:
          await self.remote_command('disarm')
        self.pending_disarm = False
      else:
        raise ValueError('지원하지 않는 요청입니다.')
      self.remote = await self.request('/api/sidevision/track/status')
      self.remote_at, self.error = time.monotonic(), ''
      self.clear_queue()
      await self.observe_strength()
    return self.status()

  async def offer(self, record, masks, executor):
    if self.pending_disarm or not self.paired() or not self.remote.get('armed'):
      return False
    epoch = self.remote.get('session_id')
    # Compact results are already prepared by the resident worker. Scheduling
    # them on its occupied executor would put JPEG/recording back in the way.
    if '_compact_control_masks' in record:
      packet = pack_packet(record, None, self.hashes, False)
    else:
      packet = await asyncio.get_running_loop().run_in_executor(executor, pack_packet, record, masks, self.hashes, False)
    if (packet is not None and self.new_input(record.get('received_monotonic_s'), packet.get('source_timestamp_eof_ns'))
        and not self.pending_disarm and self.paired() and self.remote.get('armed')
        and epoch == self.remote.get('session_id')):
      timing = dict(record.get('observation_timing') or {})
      received = record.get('received_monotonic_s')
      if type(received) in (int,float) and 0 <= time.monotonic()-received <= 5:
        timing['receive_to_enqueue_ms'] = (time.monotonic()-received)*1000
      packet['observer_timing'] = {key:round(value,3) for key,value in timing.items()
        if key in GPU_TIMINGS + ('frame_queue_ms','detector_round_trip_ms','frame_sync_wait_ms','receive_to_enqueue_ms',
                   'worker_cadence_wait_ms','worker_overlap_ms','parallel_prepare_ms','detector_first',
                   'worker_start_ms','worker_elapsed_ms','worker_yuv_ms','detector_center_upload',
                   'usb_pull_ms','usb_unpack_ms','usb_service_ms','camera_pickup_ms','camera_dispatch_ms','rtp_complete_to_receive_ms')
        and type(value) in (int,float) and 0 <= value <= 5000}
      if self.queue.full():
        self.queue.get_nowait()
        self.queue_dropped += 1
      packet['_delivery_context'] = (epoch, received, time.monotonic())
      self.queue.put_nowait(packet)
      return True
    return False

  async def post_observation(self, raw, epoch):
    headers = {'Authorization': 'Bearer '+self.config['token'], 'Content-Type': 'application/json'}
    if epoch:
      headers['X-Sidevision-Session'] = epoch
    async with self.http.post(ORIGIN+'/api/sidevision/track/observation', data=raw, allow_redirects=False,
                              headers=headers, timeout=aiohttp.ClientTimeout(total=.1)) as response:
      data = bytearray()
      async for block in response.content.iter_chunked(512):
        data.extend(block)
        if len(data) > 2048:
          raise ValueError('oversized_receipt')
      return response.status, json.loads(data)

  def finish_delivery(self, delivery, started, reply=None, status=None, error=None):
    now = time.monotonic()
    delivery.update(received_monotonic_s=now, round_trip_ms=(now-started)*1000)
    if delivery['transport'] == 'http':
      delivery['http_round_trip_ms'] = delivery['round_trip_ms']
      if status is not None:
        delivery['http_status'] = status
    if not isinstance(reply, dict) or type(reply.get('accepted')) is not bool:
      reply = {}
      error = error or 'invalid_receipt'
    if delivery['transport'] == 'websocket' and reply.get('accepted'):
      age = reply.get('source_age_ms')
      if type(age) not in (int,float) or not 0 <= age <= 200:
        error = 'invalid_receipt'
    if error is None:
      # A streaming reply must identify the exact frame, timestamp and arm.
      # HTTP on older peers omitted some of these fields.
      for key in ('source_frame_id', 'source_timestamp_ns', 'session_id'):
        if key not in reply and delivery['transport'] == 'http':
          continue
        if type(reply.get(key)) is not type(delivery[key]) or reply.get(key) != delivery[key]:
          error = 'receipt_mismatch'
          break
    if error:
      delivery.update(accepted=False, error_type=error, reason=error)
    else:
      accepted = reply['accepted'] and status in (None, 200)
      delivery.update(accepted=accepted, reason='receiving' if accepted else 'observation_rejected')
      reason = reply.get('reason')
      if isinstance(reason,str) and reason.isascii() and len(reason)<=80 and reason.replace('_','').isalnum():
        delivery['reason'] = reason
      age = reply.get('source_age_ms')
      if type(age) in (int,float) and -5000 <= age <= 60000:
        delivery['source_age_ms'] = age
      for key in ('handler_ms','source_wait_ms','decode_dispatch_ms','refresh_ms','mailbox_wait_ms','stage_ms','validation_ms'):
        value = reply.get(key)
        if type(value) in (int,float) and 0 <= value <= 5000:
          delivery[key] = value
      ingress, checked = reply.get('ingress_age_ms'), reply.get('check_age_ms')
      if (type(ingress) in (int,float) and type(checked) in (int,float) and type(age) in (int,float)
          and -5000 <= ingress <= checked <= age <= 60000):
        delivery.update(ingress_age_ms=ingress, check_age_ms=checked)
        phase, expired = reply.get('expired_phase'), reply.get('expired_age_ms')
        if (not accepted and delivery['reason']=='stale_or_future_source' and 0 <= checked < 200
            and phase in ('validation','observation','commit') and type(expired) in (int,float)
            and 200 <= expired <= age):
          delivery.update(expired_phase=phase, expired_age_ms=expired,
                          check_to_expiry_ms=round(expired-checked,3), rejection_cleanup_ms=round(age-expired,3))
        published = reply.get('published_age_ms')
        if accepted and type(published) in (int,float) and 0 <= checked <= published < 200:
          delivery['published_age_ms'] = published
          delivery['remaining_at_publish_ms'] = round(200-published,3)
          done = reply.get('commit_return_age_ms')
          if type(done) in (int,float) and published <= done <= 5000:
            delivery['commit_return_age_ms'] = done
            delivery['commit_return_ms'] = round(done-published,3)
        timing = delivery.get('observer_timing', {})
        dispatch = timing.get('camera_dispatch_ms')
        local = delivery.get('receive_to_send_ms')
        if dispatch is not None and local is not None:
          # Subtract two durations, never absolute times from different boots.
          # Includes the outward camera and return observation links plus scheduling.
          residual = ingress-dispatch-local
          if -.1 <= residual <= 5000:
            delivery['link_and_dispatch_ms'] = round(max(0.,residual),3)
      from .control_application import source_cache_snapshot, source_path_snapshot
      for key, parse in (('source_path',source_path_snapshot), ('source_cache',source_cache_snapshot)):
        value = parse(reply.get(key))
        if value is not None:
          delivery[key] = value
    if not error:
      self.arrivals.observe(delivery, reply, started, now)
    outcome = ('accepted' if delivery['accepted'] else 'local_skipped' if error in ('expired_before_send','predicted_late')
               else 'unconfirmed' if error else 'native_rejected')
    self.outcomes[outcome] += 1
    delivery['outcome'] = outcome
    self.observe_cadence(delivery)
    if outcome!='unconfirmed':
      age_floor = camera_age_floor(delivery, (*self.delivery_history,delivery))
      if age_floor is not None:delivery['video_age_floor_ms']=age_floor
    self.timing_history.append(delivery)
    if outcome != 'accepted':
      self.recent_failures.append(delivery)
    self.last_delivery = delivery
    self.delivery_history.append(delivery)
    if delivery['accepted']:
      self.sent += 1
      if delivery.get('session_id') == self.remote.get('session_id') and type(delivery.get('source_frame_id')) is int:
        self.gaps.accepted(delivery['session_id'], now, delivery['source_frame_id'])
    else:
      self.rejected += 1
      self.last_failure = delivery
      reason = delivery['reason']
      if reason not in self.rejection_reasons and len(self.rejection_reasons)>=32:
        reason = 'other'
      self.rejection_reasons[reason] = self.rejection_reasons.get(reason,0)+1
    try:
      self.delivery_events.put_nowait(delivery)
    except asyncio.QueueFull:
      self.log_errors += 1
    return error is None

  def frame_age_floor(self, session, stamp, received, timing):
    # Camera EOF->dispatch is a duration on the comma. A recent ACK in
    # this same arm and camera can tighten the lower bound at USB receipt.
    # No estimate of future link latency is used to discard GPU work.
    dispatch = timing.get('camera_dispatch_ms')
    floor = dispatch if type(dispatch) in (int,float) and 0 <= dispatch <= 100 else 0.
    epoch = self.remote.get('session_id')
    if epoch and session and type(stamp) is int and stamp > 0:
      matched = _matched_camera_age(epoch, session, stamp, received, self.delivery_history)
      floor = max(floor, matched or 0.)
    return floor

  def replacement_sample(self, session, fid, stamp, received, age_floor):
    """Decide when to prefer a genuinely newer exposure, never grant GPU time."""
    arm = self.remote.get('session_id')
    if (not arm or not session or type(fid) is not int or type(stamp) is not int or stamp <= 0
        or type(age_floor) not in (int, float) or not 0 <= age_floor < 200):
      return None
    # Estimate both jobs plus the longer of their two waits. This reacts to
    # the current model's actual gaps, not to a static list of model names.
    costs, recent = [], []
    for row in reversed(self.delivery_history):
      if (row.get('session_id'), row.get('source_session')) != (arm, session):
        break
      prior = row.get('source_timestamp_ns')
      if type(prior) is not int or not 0 < stamp-prior <= 1_500_000_000:
        break
      if len(recent) < 3:
        recent.append(row)
      timing = row.get('observer_timing') or {}
      values = [timing.get(k) for k in ('road_run_ms','detector_run_ms','road_wait_ms','detector_wait_ms')]
      if all(type(v) in (int, float) and 0 <= v < 200 for v in values):
        costs.append(values[0]+values[1]+max(values[2:]))
        if len(costs) == 5:
          break
    if len(costs) < 3:
      return None
    # Leave one 20 Hz camera period for delivery and the next model read.
    cost = sorted(costs)[(len(costs)-1)//2]
    delay = max(0., 150.-age_floor-cost)
    # Without another verified receipt, fall back to the original policy.
    # No consecutive tightening during a GPU outage, reconnect or saturation.
    key = (arm,session,recent[0]['source_timestamp_ns'])
    if delay > 0 and getattr(self,'last_adjusted_receipt',None) != key:
      extra = return_allowance(recent,received)
      if extra > 0:
        self.last_adjusted_receipt = key
        delay = max(0., delay-extra)
    replace_at = received + delay/1000
    return session, received, arm, fid, stamp, replace_at

  def observe_cadence(self, delivery):
    # The source stamp and its age are both measured on the comma. Receipt
    # scheduling and return-link jitter must not affect the measured gap.
    pair = (delivery.get('source_session'), delivery.get('session_id'))
    stamp, age = delivery.get('source_timestamp_ns'), delivery.get('source_age_ms')
    if not all(pair):
      self.last_accepted = None
      return
    if delivery['outcome'] != 'accepted':
      self.cadence_pressure = (pair, 'input_rejected')
      return
    if type(stamp) is not int or stamp <= 0 or type(age) not in (int,float) or not 0 <= age <= 200:
      self.last_accepted = None
      return
    if self.last_accepted is not None:
      old_pair, old_stamp, old_age = self.last_accepted
      if pair == old_pair and stamp > old_stamp:
        gap = (stamp-old_stamp)/1e6 + age-old_age
        if gap > 0:
          delivery['receive_gap_ms'] = round(gap,3)
          if gap >= 150:
            self.cadence_pressure = (pair, 'input_gap')
    self.last_accepted = pair, stamp, age
    # Reserve one 50 ms camera period before the 200 ms expiry.
    if age >= 150:
      self.cadence_pressure = (pair, 'input_delay')

  def take_cadence_pressure(self, session):
    event, self.cadence_pressure = self.cadence_pressure, None
    if event and event[0] == (session, self.remote.get('session_id')):
      return event[1]
    return None

  async def log_deliveries(self):
    while True:
      await self.record_event('observation_delivery', **(await self.delivery_events.get()))

  def cd210_comparison(self):
    """Report only. Do not mix cameras/arms, infer safety or grant GPU time."""
    selected = []
    current = self.remote.get('session_id')
    for row in reversed(self.timing_history):
      if (not current or row.get('session_id') != current or not row.get('source_session')
          or (selected and row['source_session'] != selected[0]['source_session'])):
        break
      selected.append(row)
    ages = sorted(row['check_age_ms'] for row in selected if 'check_age_ms' in row)
    # JS-38 was one CD210 recording, not a guarantee for a different drive.
    result = dict(reference='JS-38', reference_model='cd210-research', reference_samples=120,
                  reference_accepted=116, reference_check_p50_ms=134.416,
                  samples=len(selected), checked=len(ages),
                  accepted=sum(r['outcome']=='accepted' for r in selected),
                  under_one_model_period_left=sum(150 < age < 200 for age in ages))
    if ages:
      result['check_p50_ms'] = round(ages[(len(ages)-1)//2],3)
      result['check_delta_ms'] = round(result['check_p50_ms']-result['reference_check_p50_ms'],3)
    if len(selected) == result['reference_samples']:
      result['accepted_delta'] = result['accepted']-result['reference_accepted']
    return result

  def input_diagnostics(self):
    """Bounded snapshot for a report. Never sort timing data on the send path."""
    def compact(row):
      fields = ('source_frame_id','outcome','reason','transport','source_age_ms','estimated_arrival_ms',
                'published_age_ms','remaining_at_publish_ms','commit_return_age_ms','commit_return_ms',
                'decode_dispatch_ms','refresh_ms','mailbox_wait_ms','validation_ms','stage_ms',
                'expired_phase','expired_age_ms','check_to_expiry_ms','rejection_cleanup_ms',
                'ingress_age_ms','check_age_ms','link_and_dispatch_ms','receive_to_send_ms','video_age_floor_ms',
                'source_wait_ms','handler_ms','send_queue_ms','round_trip_ms','receive_gap_ms')
      result = {k:row[k] for k in fields if k in row}
      result.update(row.get('observer_timing', {}))
      if 'estimated_arrival_ms' in row and 'source_age_ms' in row:
        result['estimate_error_ms'] = row.get('check_age_ms',row['source_age_ms'])-row['estimated_arrival_ms']
      if row['outcome']=='local_skipped':
        result.pop('round_trip_ms',None)
      return {k:round(v,3) if type(v) is float else v for k,v in result.items()}
    rows = [compact(row) for row in self.timing_history]
    stages = {}
    for k in sorted({k for row in rows for k in row if k.endswith('_ms')}):
      values = sorted(row[k] for row in rows if k in row)
      n = len(values)
      stages[k] = dict(samples=n, p50=values[(n-1)//2], p95=values[(95*n-1)//100], maximum=values[-1])
    counts = {k:sum(row['outcome']==k for row in rows) for k in self.outcomes}
    application = self.remote.get('application')
    raw = application.get('observation_supply') if isinstance(application,dict) else None
    supply = {}
    if isinstance(raw,dict):
      for field in ('checks','expired','unavailable','consecutive','longest','longest_span_ms'):
        value = raw.get(field)
        if type(value) in (int,float) and 0 <= value < 2**53:
          supply[field] = value
    return dict(schema=1, samples=len(rows), recent_counts=counts, stages_ms=stages,
                receipt_gaps=list(self.gaps.history), observation_supply=supply,
                camera_cadence=input_cadence(self.timing_history), cd210_comparison=self.cd210_comparison(),
                recent_failures=[compact(row) for row in self.recent_failures],
                event_log_errors=self.log_errors)

  async def read_receipts(self):
    # Exactly one reader, in wire order. A slow response need not block the
    # next frame. Keep at most two outstanding and never reuse a failed stream.
    while True:
      await self.ack_ready.wait()
      ws, delivery, started = self.pending_acks[0]
      try:
        left = ACK_TIMEOUT_S-(time.monotonic()-started)
        message = await asyncio.wait_for(ws.receive(), left)
        if message.type != aiohttp.WSMsgType.TEXT:
          raise ConnectionError('stream_closed')
        valid = self.finish_delivery(delivery, started, json.loads(message.data))
      except (asyncio.TimeoutError, aiohttp.ClientError, OSError, ValueError, RecursionError) as exc:
        kind = 'response_timeout' if isinstance(exc,asyncio.TimeoutError) else 'stream_disconnected'
        valid = self.finish_delivery(delivery, started, error=kind)
      self.pending_acks.popleft()
      if not valid:
        self.stream_failures += 1
        self.stream_retry_at = time.monotonic()+1.
        await self.close_stream(ws)
      if not self.pending_acks:
        self.ack_ready.clear()
      self.send_slot.set()

  async def send(self):
    self.delivery_events = asyncio.Queue(maxsize=32)
    workers = [asyncio.create_task(self.read_receipts()), asyncio.create_task(self.log_deliveries())]
    try:
      while True:
        await self.send_slot.wait()
        packet = await self.queue.get()
        started = time.monotonic()
        epoch, received, queued = packet.pop('_delivery_context', (self.remote.get('session_id'), None, started))
        if (self.pending_disarm or not self.paired() or not self.remote.get('armed')
            or epoch != self.remote.get('session_id')
            or not self.new_input(received, packet.get('source_timestamp_eof_ns'))):
          continue
        ws = self.stream if epoch and epoch == self.stream_epoch == self.stream_session() else None
        if self.pending_acks and self.pending_acks[0][0] is not ws:
          self.queue_dropped += 1
          continue
        delivery = dict(source_frame_id=packet['source_frame_id'],source_timestamp_ns=packet['source_timestamp_eof_ns'],
                        source_session=packet['session'],session_id=epoch,transport='websocket' if ws else 'http',
                        send_queue_ms=(started-queued)*1000,observer_timing=packet.pop('observer_timing',{}))
        if type(received) in (int,float) and 0 <= started-received <= 5.:
          delivery['receive_to_send_ms'] = round((started-received)*1000,3)
        # Local time since video receipt is a lower bound, never a substitute
        # for the authoritative camera-to-ingress test on the comma.
        if type(received) in (int,float) and not 0 <= started-received < .2:
          self.finish_delivery(delivery, started, error='expired_before_send')
          continue
        estimate = self.arrivals.estimate(delivery, started)
        if estimate is not None:
          delivery['estimated_arrival_ms'] = estimate
          if estimate > 200.:
            # Never adjust the camera timestamp, send a substitute frame, or
            # imply success. Record this local skip in the failure history.
            self.arrivals.awaiting_feedback = True
            self.finish_delivery(delivery, started, error='predicted_late')
            continue
        try:
          raw = json.dumps(packet, allow_nan=False, separators=(',', ':')).encode()
          if ws is None:
            status, reply = await self.post_observation(raw, epoch)
            self.finish_delivery(delivery, started, reply, status)
          else:
            await asyncio.wait_for(ws.send_bytes(raw), .05)
            self.stream_activity = time.monotonic()
            self.pending_acks.append((ws,delivery,started))
            if len(self.pending_acks) >= 2:
              self.send_slot.clear()
            self.ack_ready.set()
        except (aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError, RecursionError) as exc:
          kind = 'response_timeout' if isinstance(exc,asyncio.TimeoutError) else 'connection_or_timeout'
          self.finish_delivery(delivery, started, error=kind)
          if ws is not None:
            await self.close_stream(ws)
    finally:
      for task in workers:
        task.cancel()
      await asyncio.gather(*workers, return_exceptions=True)

  def status(self):
    paired = self.paired()
    age = time.monotonic()-self.remote_at
    armed = paired and not self.pending_disarm and self.remote.get('armed') is True
    held = self.held_session is not None and not self.pending_disarm and 0 <= age < SESSION_HOLD_S
    manual = armed and self.remote.get('manual_session') is True
    from .control_application import input_snapshot, snapshot
    application = snapshot(self.remote,age,bool(self.remote) and age<=1.5)
    application['input'] = input_snapshot(self.last_delivery,self.remote.get('session_id'),time.monotonic(),
                                          connected=bool(self.remote) and age<=1.5,armed=armed)
    automatic = self.auto_state
    if held:
      application['input']['reason'] = 'status_timeout'
      automatic = dict(phase='status_timeout', error='')
    elif not armed and automatic.get('phase') == 'active':
      automatic = dict(phase='waiting_connection', error='')
    return dict(supported=self.hashes is not None, paired=paired, armed=armed, manual_session=manual,
      session_held=held, hold_remaining_ms=round(1000*(SESSION_HOLD_S-age)) if held else 0,
      recoveries=self.recovery_count,
      connected=bool(self.remote) and age <= 1.5, error=self.error,
      expires_in_s=None if manual else max(0., self.remote.get('expires_in_s', 0.)-age) if armed else 0.,
      source_age_ms=self.remote.get('source_age_ms') if armed else None,
      control_request=armed and self.remote.get('control_request') is True,
      lateral_request=armed and self.remote.get('lateral_request') is True,
      longitudinal_request=armed and self.remote.get('longitudinal_request') is True,
      session_id=self.remote.get('session_id') if paired else None,
      latest_request=self.remote.get('latest_request') if paired else None,
      ingress_reason=self.remote.get('reason') if paired else None,
      automatic=dict(enabled=self.auto_policy['enabled'], **automatic),
      strength=self.strength_status(), driver_turn=self.driver_turn_status(),
      application=application,
      transport='websocket' if self.stream and self.stream_epoch == self.stream_session() else 'http',
      stream_failures=self.stream_failures, pending_receipts=len(self.pending_acks), last_failure=self.last_failure,
      outcomes=dict(self.outcomes),
      native_timing=self.remote.get('input_timing_version') == 1,
      idle_supported=bool(self.stream and getattr(self.stream,'protocol',None) == IDLE_PROTOCOL),
      last_delivery=self.last_delivery,log_errors=self.log_errors,queue_dropped=self.queue_dropped,
      recent_deliveries=list(self.delivery_history),rejection_reasons=dict(self.rejection_reasons),
      sent=self.sent, rejected=self.rejected)

  async def close(self):
    self.held_session = None
    self.pending_disarm = True
    self.clear_queue()
    for task in self.tasks:
      task.cancel()
    await asyncio.gather(*self.tasks, return_exceptions=True)
    if self.stream is not None:
      await self.close_stream(self.stream)
    if self.http is not None:
      if self.config is not None:
        with suppress(aiohttp.ClientError, asyncio.TimeoutError, OSError, ValueError):
          await self.remote_command('disarm')
      await self.http.close()

