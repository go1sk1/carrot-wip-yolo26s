"""Viewer-side incident diagnostics. Capture is read-only, memory bounded and independent of control."""

from __future__ import annotations

import asyncio
import base64
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import math
import secrets
import struct
import time
from copy import copy
from urllib.parse import urlsplit

from aiohttp import ClientSession, ClientTimeout, web

from .proxy import same_origin
from .wire import atomic

WINDOW = 5_000_000_000
TTL = 1800
STAGES = ('approach', 'entering', 'confirmed')
REASONS = ('driver_override', 'inactive', 'stale_or_repeat', 'invalid_motion', 'adequate_gap', 'no_crossing',
           'native_stronger', 'confirmed_cutin', 'awaiting_model', 'no_aligned_contact', 'expired_at_apply',
           'radar_moving_out', 'radar_gap_hold', 'radar_adequate_gap', 'radar_native_stronger')
CAMERAS = ('wide', 'road')
DRIVE = 'https://script.google.com/macros/s/AKfycbyJoSIAm1D-uDKZ77IUGDgGGaSwD6Du6qOEjaol_JXKJ88614aXAhTu_81JqZ7wDhqRVA/exec'


def number(v, digits=3):
  return round(v, digits) if type(v) in (int, float) and math.isfinite(v) and abs(v) <= 1e16 else None


def tag(value, allowed):
  return value if value in allowed else None


def vec(values, size=4):
  if isinstance(values, (tuple, list)) and len(values) == size:
    return [number(v, 5) for v in values]
  return None


def line(points):
  if not isinstance(points, list) or len(points) < 2:
    return []
  n = min(6, len(points))
  return [vec(points[round(i*(len(points)-1)/(n-1))], 2) for i in range(n)]


def brief(t):
  return [number(t.get('id')), tag(t.get('camera', 'wide'), CAMERAS), tag(t.get('side'), ('left', 'right')),
          tag(t.get('kind'), ('car', 'truck', 'bus', 'motorcycle')),
          tag(t.get('state'), (*STAGES, 'adjacent', 'canceled', 'cleared', 'unknown')),
          tag(t.get('basis'), ('real', 'virtual', 'ego_path')), vec(t.get('box')), number(t.get('confidence')),
          number(t.get('range_estimate')), number(t.get('lateral_lane_widths')), number(t.get('gap')),
          number(t.get('inward')), number((t.get('entry') or {}).get('closingSpeed')), t.get('notice_suppressed') == 'oncoming',
          number(t.get('clearance_m')), number(t.get('lateral_m')), t.get('clipped') is True]


def boxes(items):
  # Front-only boxes can be visible without being a candidate. Keep their display IDs separate.
  return [[number(t.get('visual_id')), number(t.get('track_id')), number(t.get('kind')),
           vec(t.get('box')), number(t.get('confidence')), t.get('estimated') is True]
          for t in items[:8] if isinstance(t, dict)]


def snapshot(result, link):
  tracks = result.get('tracks', [])
  ranked = sorted(tracks, key=lambda t: t.get('state') not in STAGES)
  vehicle = (link.get('application') or {}).get('vehicle', {})
  if vehicle.get('fresh') is not True or not 0 <= vehicle.get('age_ms', 999) < 250:
    vehicle = {}
  road = result.get('road_view') or {}
  radar = result.get('radar') or {}
  proposal = result.get('plan') or {}
  virtual = result.get('virtual_lane') or {}
  return dict(frame=result['frame'], speed=number(vehicle.get('speed_kph')), steer=number(vehicle.get('steeringAngleDeg')),
              ego_accel=number(vehicle.get('aEgo')), display_age_ms=number(result.get('estimated_age_ms')),
              dual=result.get('dual_active') is True, road_ids=[number(i) for i in result.get('road_ids', [])[:8]],
              prediction=[number(proposal.get('native_a')), number(proposal.get('planned_a')), tag(proposal.get('reason'), REASONS)],
              virtual_width_m=number(virtual.get('width_m')), virtual_pixels=[line(x) for x in virtual.get('lines', [])[:2]],
              cruise=result.get('cruise') is True, tracks=[brief(t) for t in ranked[:8]], omitted=max(0, len(tracks)-8),
              wide=boxes(result.get('display', result.get('detections', []))),
              road=boxes(road.get('display', road.get('detections', []))),
              lanes=[line(x) for x in result.get('native_lanes', [])[:2]], path=line(result.get('native_path')),
              radar=[[number(x.get('track_id')), number(x.get('d_rel')), number(x.get('y_rel')), number(x.get('vy_rel')), number(x.get('v_rel'))]
                     for x in radar.get('matches', [])[:8]],
              measured=[number(e.get('trackId')) for e in result.get('measurements', [])[:8]])


def plan(app):
  return [app.get('long_active') if type(app.get('long_active')) is bool else None, app.get('applied') is True,
          app.get('controller_confirmed') is True, number(app.get('beforeAcceleration')),
          number(app.get('afterAcceleration')), number(app.get('commanded_acceleration')), tag(app.get('reason'), REASONS),
          number(app.get('requested_acceleration'))]


class Scene:
  def __init__(self, stamp, now, active, history):
    self.key = secrets.token_hex(12)
    self.stamp, self.at = stamp, now
    self.wall = datetime.now(timezone.utc).isoformat(timespec='seconds')
    self.trigger = [brief(t) for t in active[:8]]
    self.records = {kind: dict(items) for kind, items in history.items()}

  def freeze(self):
    frozen = copy(self)
    frozen.records = {k: v.copy() for k, v in self.records.items()}
    return frozen

  def add(self, kind, stamp, value):
    if abs(stamp-self.stamp) <= WINDOW and len(self.records[kind]) < 230:
      self.records[kind][stamp] = value

  def info(self):
    return dict(id=self.key, utc=self.wall, targets=[t[0] for t in self.trigger], sides=list(dict.fromkeys(t[2] for t in self.trigger)),
                **{k: len(self.records[k]) for k in CAMERAS}, samples=len(self.records['rows']))

  def trace(self, stride=1, detailed=True):
    rows = self.records['rows']
    chosen = {}
    # 100 temporal bins survive the existing diagnostic list limit. Preserve the trigger exactly.
    for ns in sorted(rows):
      slot = min(99, (ns-self.stamp+WINDOW)//(100_000_000*stride))
      if slot not in chosen or abs(ns-self.stamp) < abs(chosen[slot]-self.stamp):
        chosen[slot] = ns
    frames = []
    for ns in sorted(chosen.values()):
      row = dict(rows[ns], ms=round((ns-self.stamp)/1e6), applied_plan=self.records['plans'].get(ns))
      if not detailed and ns != self.stamp:
        for k in ('wide', 'road', 'path', 'lanes', 'radar', 'virtual_pixels'):
          row.pop(k, None)
      frames.append(row)
    return dict(schema=1, event_utc=self.wall, trigger=self.trigger, event_frame=rows[self.stamp]['frame'],
                window_ms=[-5000, 5000], available_samples=len(rows), sample_spacing_ms=100*stride, detail=detailed,
                tracks_fields=('id camera side kind state basis box_xyxy confidence distance_m lateral_lanes gap_lanes '
                               'inward_lanes_s closing_m_s oncoming_excluded clearance_m lateral_m clipped'),
                prediction_fields='native_a planned_a reason; observer estimate only',
                boxes_fields='visual_id track_id class box_xyxy confidence estimated', coordinates='normalized; tracks in wide view; boxes camera-local',
                radar_fields='track_id distance_m y_m vy_m_s v_rel_m_s',
                plan_fields='long_active applied confirmed before after command reason request; null if unmatched',
                units='speed km/h, steer degrees, ego_accel and plan accelerations m/s^2, ms relative to first alert',
                frames=frames)


class Buffer:
  def __init__(self):
    self.scenes = deque(maxlen=3)
    self.queue = deque(maxlen=6)
    self.reset(None)

  def reset(self, session):
    self.session = session
    self.history = {kind: {} for kind in (*CAMERAS, 'rows', 'plans')}
    self.last = self.alert = 0
    self.ids = set()
    self.frames = {}
    self.sources = {}
    self.seen = 0

  def expire(self, now):
    while self.scenes and now-self.scenes[0].at > TTL:
      self.scenes.popleft()
    if self.session and now-self.seen > 6:
      self.reset(None)

  def add(self, kind, ns, value):
    bucket = self.history[kind]
    bucket[ns] = value
    while len(bucket) > 115 or (bucket and ns-next(iter(bucket)) > WINDOW):
      del bucket[next(iter(bucket))]
    for event in reversed(self.scenes):
      if event.session == self.session:
        event.add(kind, ns, value)

  def image(self, kind, packet):
    if not packet:
      return
    ns, frame, blob = packet.get('capture_ns'), packet.get('frame'), packet.get('jpeg')
    if type(ns) is not int or ns <= 0 or type(frame) is not int or not isinstance(blob, str) or not 8 <= len(blob) <= 27308:
      return
    bucket = self.history[kind]
    if bucket and ns <= next(reversed(bucket)):
      return
    if kind == 'wide':
      self.frames[ns] = frame
      if len(self.frames) > 32:
        del self.frames[next(iter(self.frames))]
    if bucket and ns-next(reversed(bucket)) < 85_000_000:
      return
    self.add(kind, ns, (frame, blob))

  def ingest(self, link, video, observer, road, now):
    self.expire(now)
    session = link.get('session')
    if not session or link.get('connected') is not True or link.get('parked') is True or not 0 <= now-link.get('updated', -10) < .75:
      return
    if session != self.session:
      self.reset(session)
    self.seen = now
    if video.get('session') == session and 0 <= now-video.get('received', -10) < .5:
      self.image('wide', video.get('frame'))
      self.image('road', video.get('road_video'))
    if road.get('session') == session and 0 <= now-road.get('received', -10) < .5:
      self.image('road', road.get('road_video'))
    result = observer.get('current') or {}
    ns = result.get('source_ns')
    valid = (observer.get('state') == 'observing' and 0 <= now-observer.get('updated', -10) < .28 and not result.get('preview_only')
             and result.get('driving_model') == link.get('driving_model') and type(ns) is int and ns > self.last
             and type(result.get('frame')) is int and self.frames.get(ns) == result['frame'])
    if valid:
      source = min(ns, result.get('road_ns', ns))
      self.sources[result['frame'], source] = ns
      if len(self.sources) > 32:
        del self.sources[next(iter(self.sources))]

    def record(frame, stamp, value):
      target = self.sources.get((frame, stamp))
      if target:
        previous = self.history['plans'].get(target)
        if not previous or (value[1], value[2]) > (previous[1], previous[2]):
          self.add('plans', target, value)

    app = link.get('application') or {}
    if app.get('supported') is True and number(app.get('age_ms')) is not None and 0 <= app['age_ms'] < 200:
      record(app.get('frameId'), app.get('sourceTimestampNs'), plan(app))
    feedback = link.get('feedback') or {}
    if feedback.get('session') == session:
      for p in feedback.get('plans', [])[-12:]:
        record(p['frame'], p['source_ns'], [True if p.get('applied') else None, p.get('applied') is True,
               p.get('controller_confirmed') is True, number(p.get('before')), number(p.get('after')),
               number(p.get('command')), tag(p.get('reason'), REASONS), None])
    if not valid:
      return
    self.last = ns
    row = snapshot(result, link)
    self.add('rows', ns, row)
    active = [t for t in result.get('tracks', ()) if t.get('state') in STAGES and t.get('notice_suppressed') != 'oncoming']
    if not active:
      return
    ids = {t['id'] for t in active}
    if not self.alert or not self.scenes or ns-self.alert > 1_200_000_000 or (ids-self.ids and ns-self.scenes[-1].stamp > 1_200_000_000):
      event = Scene(ns, now, active, self.history)
      event.session = session
      for values in event.records.values():
        for key in list(values):
          if abs(key-ns) > WINDOW:
            del values[key]
      self.scenes.append(event)
    self.ids, self.alert = ids, ns

  async def run(self, read):
    def poll():
      return read('link.json'), read('road-video.json')
    while True:
      try:
        # Keep both sides of an atomic video / detection update. A short-lived
        # displayed alert can disappear before the next independent file poll.
        now = time.monotonic()
        self.expire(now)
        if self.queue or self.session:
          link, road = await asyncio.to_thread(poll)
          now = time.monotonic()
          while self.queue:
            video, state = self.queue.popleft()
            self.ingest(link, video, state, {}, now)
          self.ingest(link, {}, {}, road, now)
      except (OSError, KeyError, ValueError, TypeError, AttributeError, ArithmeticError, IndexError):
        pass  # Incomplete diagnostic samples cannot interrupt the preview or the observer.
      await asyncio.sleep(.035)


def sha(raw):
  return hashlib.sha256(raw).hexdigest()


def camera_mp4(images, kind, event, request_id):
  """Use H.264 when available and retain a JPEG-in-MP4 fallback. Never add audio, GPS or new inference."""
  from PIL import Image
  from io import BytesIO

  def ints(*values):
    return struct.pack('>'+'I'*len(values), *values)

  def atom(name, data):
    return ints(8+len(data))+name.encode('ascii')+data

  def full(name, data, flags=0):
    return atom(name, ints(flags)+data)

  samples, index, size = [], [], None
  for stamp, (frame, data) in sorted(images.items()):
    try:
      b = base64.b64decode(data, validate=True)
      if len(b) > 20480 or not b.startswith(b'\xff\xd8') or not b.endswith(b'\xff\xd9'):
        continue
      with Image.open(BytesIO(b), formats=['JPEG']) as im:
        if im.size not in ((384, 240), (640, 400)) or (size and size != im.size) or im.getexif():
          continue
        size = im.size
      index.append([round((stamp-event.stamp)/1e6), frame])
      samples.append(b)
    except (OSError, ValueError, SyntaxError):
      continue
  if len(samples) < 2:
    raise ValueError('영상 표본 부족')
  width, height = size
  info = dict(camera=kind, request_id=request_id, event_frame=event.records['rows'][event.stamp]['frame'],
              ms_frame=index, timebase='ms relative to trigger')
  metadata = atom('udta', atom('js89', json.dumps(info).encode()))
  try:
    from fractions import Fraction
    import av
    output = BytesIO()
    with av.open(output, mode='w', format='mp4') as container:
      stream = container.add_stream('libx264', rate=10)
      codec = stream.codec_context
      codec.width, codec.height, codec.pix_fmt = width, height, 'yuv420p'
      codec.thread_count = 1
      codec.options = {'preset': 'ultrafast', 'crf': '20', 'tune': 'zerolatency'}
      stream.time_base = codec.time_base = Fraction(1, 1000)
      for jpeg, (ms, _) in zip(samples, index):
        with Image.open(BytesIO(jpeg), formats=['JPEG']) as image:
          frame = av.VideoFrame.from_image(image.convert('RGB'))
        frame.pts, frame.time_base = ms-index[0][0], Fraction(1, 1000)
        for packet in stream.encode(frame):
          container.mux(packet)
      for packet in stream.encode():
        container.mux(packet)
    encoded = output.getvalue()
    if encoded[4:8] == b'ftyp' and len(encoded)+len(metadata) <= 5*1024*1024:
      return encoded+metadata
  except (ImportError, OSError, RuntimeError, ValueError, AttributeError, TypeError):
    pass  # Some Jetson installations only provide JPEG decoding, without libx264.
  durations = [max(1, b[0]-a[0]) for a, b in zip(index, index[1:])] + [100]
  length, count = sum(durations), len(samples)
  header = atom('ftyp', b'isom'+ints(512)+b'isomiso2mp41')
  matrix = ints(65536, 0, 0, 0, 65536, 0, 0, 0, 1 << 30)
  mvhd = full('mvhd', ints(0, 0, 1000, length, 65536, 0x01000000, 0, 0)+matrix+bytes(24)+ints(2))
  tkhd = full('tkhd', ints(0, 0, 1, 0, length)+bytes(16)+matrix+ints(width << 16, height << 16), 7)
  mdhd = full('mdhd', ints(0, 0, 1000, length, 0x55c40000))
  hdlr = full('hdlr', ints(0)+b'vide'+bytes(12)+b'Jetson camera\0')
  jpeg = atom('jpeg', bytes(6)+b'\x00\x01'+bytes(16)+struct.pack('>HH', width, height)+
              ints(72 << 16, 72 << 16, 0)+b'\x00\x01'+bytes(32)+b'\x00\x18\xff\xff')
  tables = (full('stsd', ints(1)+jpeg)+full('stts', ints(count)+b''.join(ints(1, ms) for ms in durations))
            +full('stsc', ints(1, 1, count, 1))+full('stsz', ints(0, count, *map(len, samples)))
            +full('stco', ints(1, len(header)+8)))
  dinf = atom('dinf', full('dref', ints(1)+full('url ', b'', 1)))
  minf = atom('minf', full('vmhd', bytes(8), 1)+dinf+atom('stbl', tables))
  track = atom('trak', tkhd+atom('mdia', mdhd+hdlr+minf))
  return header+atom('mdat', b''.join(samples))+atom('moov', mvhd+track+metadata)


def stage_video(scene, request_id, directory):
  attachments = []
  for i, cam in enumerate(CAMERAS):
    images = scene.records[cam]
    if len(images) < 2:
      continue
    raw = camera_mp4(images, cam, scene, request_id)
    digest = sha(raw)
    filename = f'{digest[:8]}--{digest[8:18]}--{i}--qcamera.mp4'
    atomic(directory / (cam+'.mp4'), raw)
    attachments.append(dict(name=filename, camera=cam, bytes=len(raw), sha256=digest,
                            md5=hashlib.md5(raw, usedforsecurity=False).hexdigest()))  # Drive transport checksum
  if not attachments:
    raise ValueError('no video')
  return attachments


async def drive_call(payload):
  async with ClientSession(timeout=ClientTimeout(total=100, connect=15)) as session:
    resp = await session.post(DRIVE, json=payload, allow_redirects=False)
    try:
      if resp.status in (302, 303):
        url = resp.headers.get('Location', '')
        p = urlsplit(url)
        if p.scheme != 'https' or p.netloc != 'script.googleusercontent.com':
          raise ValueError('redirect')
        resp.release()
        resp = await session.get(url, allow_redirects=False)
      if resp.status != 200:
        raise ValueError('transfer')
      raw = bytearray()
      async for part in resp.content.iter_chunked(4096):
        raw.extend(part)
        if len(raw) > 65536:
          raise ValueError('reply')
      return json.loads(raw)
    finally:
      resp.release()


async def send_video(directory, state, progress, call=drive_call):
  files = state['files']
  manifest = dict(schema=1, id=state['id'], files=files, js_receipt=state['receipt'],
                  request_id=state['request_id'], kind='jetson-cutin')
  body = dict(schema=9, id=state['id'], key=state['key'], manifest=json.dumps(manifest, separators=(',', ':'), sort_keys=True))

  async def post(action, **args):
    reply = await call(dict(body, action=action, **args))
    if reply.get('ok') is not True or reply.get('id') != body['id'] or reply.get('paused') is True:
      raise ValueError('receipt')
    offsets = reply['offsets']
    if len(offsets) != len(files) or any(type(n) is not int or not 0 <= n <= f['bytes'] for n, f in zip(offsets, files)):
      raise ValueError('offset')
    return reply

  total = sum(f['bytes'] for f in files)
  reply = await post('begin')
  for idx, f in enumerate(files):
    if f['camera'] not in CAMERAS:
      raise ValueError('camera')
    path = directory / (f['camera']+'.mp4')
    if path.is_symlink() or path.stat().st_size != f['bytes'] or f['bytes'] > 5*1024*1024:
      raise ValueError('size')
    data = await asyncio.to_thread(path.read_bytes)
    if sha(data) != f['sha256']:
      raise ValueError('digest')
    while reply['offsets'][idx] < len(data):
      n = reply['offsets'][idx]
      progress('video', sum(reply['offsets']), total)
      part = data[n:n+512*1024]
      reply = await post('chunk', file=idx, offset=n, data=base64.b64encode(part).decode('ascii'), sha256=sha(part))
      if reply['offsets'][idx] != n+len(part):
        raise ValueError('incomplete')
      progress('video', sum(reply['offsets']), total)
  progress('verify', total, total)
  if not reply.get('complete'):
    reply = await post('finish')
  if (reply.get('complete') is not True or len(reply.get('files', ())) != len(files)
      or any(p != f['bytes'] or entry.get('bytes') != p or entry.get('md5_verified') is not True
             or entry.get('sha256_verified') is not True or not entry.get('id') or str(entry['id']).startswith('github:')
             for f, entry, p in zip(files, reply['files'], reply['offsets']))):
    raise ValueError('verification')



def make_report(legacy, root, diagnostics, request_id, event, video):
  if event is None:
    return legacy.bundle(root, diagnostics, request_id)
  # Use the existing redaction, old-trial retention policy and hard upload limit.
  for stride, detail in ((1, True), (2, True), (5, True), (5, False), (10, False)):
    trace = event.trace(stride, detail)
    trace['video_requested'] = video
    try:
      return legacy.bundle(root, dict(diagnostics, cutin_event=trace), request_id)
    except ValueError:
      if stride == 10:
        raise


class Intake:
  def __init__(self, base, legacy):
    self.base, self.legacy = base, legacy
    self.buffer = Buffer()
    self.directory = base.directory / '.cutin-private'
    self.progress = {}
    self.error = None
    self.with_video = False

  def phase(self, stage, sent=0, total=0):
    self.progress = dict(stage=stage, sent=sent, total=total, includes_video=self.with_video)

  def discard(self):
    if self.directory.is_symlink():
      raise ValueError('linked directory')
    for name in ('wide.mp4', 'road.mp4', 'pending.json', 'wide.tmp', 'road.tmp', 'pending.tmp'):
      (self.directory / name).unlink(missing_ok=True)

  def expire(self):
    if self.base.task is not None and not self.base.task.done():
      return
    if not self.directory.exists() or any(p.is_symlink() for p in (self.directory, *self.directory.parents)):
      return
    state = self.base.load()
    if state.get('attachment') != 'pending' or time.time() > state.get('expires', 0):
      if state.get('attachment') == 'pending':
        state.update(attachment='expired')
        self.base.save(state)
      self.discard()
      self.directory.rmdir()

  def status(self):
    state = self.base.load()
    value = self.base.status()
    if value['busy']:
      value.update(self.progress)
      if self.progress.get('stage') in ('wait', 'prepare'):
        value = dict(busy=True, state='preparing', **self.progress)
    if self.error and not value['busy']:
      value['notice'] = self.error
    if value.get('request_id'):
      value['attachment'] = state.get('attachment', 'none')
      value['event_utc'] = state.get('event_utc')
    value['events'] = [event.info() for event in reversed(self.buffer.scenes)]
    return value

  async def start(self, payload):
    base = self.base
    if not isinstance(payload, dict) or set(payload)-{'request_id', 'event', 'video', 'action'}:
      raise ValueError('bad request')
    rid, event_id, video = payload.get('request_id'), payload.get('event'), payload.get('video', False)
    action = payload.get('action', 'submit')
    if (not isinstance(rid, str) or not self.legacy.ID.fullmatch(rid) or type(video) is not bool
        or action not in ('submit', 'retry', 'omit') or (video and event_id is None)):
      raise ValueError('bad request')
    async with base.lock:
      if base.task is not None and not base.task.done():
        return self.status()
      if any(p.is_symlink() for p in (self.directory, *self.directory.parents)):
        raise ValueError('linked directory')
      base.directory.mkdir(parents=True, exist_ok=True)
      self.expire()
      old = base.load()
      retry = old.get('request_id') == rid
      pending = old.get('attachment') == 'pending'
      self.error = None
      if retry and action == 'omit' and pending:
        old.update(attachment='omitted')
        base.save(old)
        self.discard()
        return self.status()
      if action == 'omit' or (action == 'retry' and not retry):
        raise ValueError('unknown request')
      if retry and old.get('state') == 'complete' and not pending:
        return self.status()
      if not retry and old and (pending or old.get('state') != 'complete'):
        raise ValueError('unfinished request')
      if retry and (event_id or video or (pending and action != 'retry')):
        raise ValueError('retry must reuse the original selection')
      event = None
      if not retry and event_id is not None:
        self.buffer.expire(time.monotonic())
        event = next((s for s in self.buffer.scenes if s.key == event_id), None)
        if not event or (video and not any(len(event.records[k]) >= 2 for k in CAMERAS)):
          raise ValueError('scene unavailable')
      self.with_video = video or pending
      self.phase('prepare' if not retry else ('video' if old.get('state') == 'complete' else 'report'))
      base.task = asyncio.create_task(self.process(rid, old if retry else None, event, video))
      return self.status()

  async def prepare(self, rid, event, video):
    if event:
      # Pin the selected incident even if newer notices arrive during preparation.
      remaining = event.at + 5.1 - time.monotonic()
      if remaining > 0:
        self.phase('wait')
        await asyncio.sleep(remaining)
      event = event.freeze()
    self.phase('prepare')
    diagnostics = await self.base.collect()
    raw = await asyncio.to_thread(make_report, self.legacy, self.base.root, diagnostics, rid, event, video)
    state = dict(request_id=rid, state='prepared', sha256=sha(raw), bytes=len(raw),
                 created_utc=datetime.now(timezone.utc).isoformat(), event_utc=event.wall if event else None)
    if video:
      self.directory.mkdir(mode=0o700, exist_ok=True)
      files = await asyncio.to_thread(stage_video, event, rid, self.directory)
      # The owner can search for DL-<request prefix>. A random suffix prevents preclaiming that folder.
      info = dict(id='DL-'+rid[:12]+secrets.token_hex(10), key=secrets.token_hex(32), request_id=rid, files=files)
      atomic(self.directory/'pending.json', json.dumps(info).encode())
      state.update(attachment='pending', expires=time.time()+86400)
    atomic(self.base.directory/'report.json', raw)
    self.base.save(state)
    return state

  async def process(self, rid, state, event, video):
    try:
      if not state:
        state = await self.prepare(rid, event, video)
      if state['state'] != 'complete':
        self.phase('report')
        await self.base.submit(state)
      if state['state'] != 'complete' or state.get('attachment') != 'pending':
        return
      path = self.directory/'pending.json'
      if path.is_symlink() or path.stat().st_size > 8192:
        raise ValueError('invalid pending video')
      info = json.loads(path.read_bytes())
      if info['request_id'] != rid:
        raise ValueError('incorrect attachment')
      self.phase('video', 0, sum(f['bytes'] for f in info['files']))
      await send_video(self.directory, dict(info, receipt=state['receipt']), self.phase)
      state.update(attachment='verified')
      self.base.save(state)
      self.discard()
    except Exception:
      # Never include storage URLs, keys, payloads or subprocess diagnostics in an HTTP response.
      if not state:
        self.error = ('영상 파일 준비 실패 · 전송하지 않았습니다. 영상 선택을 해제하고 다시 시도할 수 있어요.'
                      if video else '진단 파일을 만들 수 없습니다. 저장 공간과 장면을 확인해 주세요.')
        if video:
          self.discard()
      elif state.get('attachment') == 'pending' and state.get('state') == 'complete':
        self.error = '영상 전송 또는 검증이 끝나지 않았습니다. 24시간 안에 영상만 다시 보낼 수 있어요.'
      else:
        self.error = '접수 상태를 확인할 수 없습니다. 저장된 접수를 확인해 주세요.'

  async def handle(self, request):
    headers = {'Cache-Control': 'no-store'}
    if request.method == 'POST':
      if not same_origin(request):
        raise web.HTTPForbidden()
      try:
        if not 0 < (request.content_length or 0) <= 512 or request.content_type != 'application/json':
          raise ValueError('bad request')
        data = await asyncio.wait_for(request.json(), 2)
        return web.json_response(await self.start(data), status=202, headers=headers)
      except (ValueError, OSError, TypeError, asyncio.TimeoutError):
        return web.json_response({'error': '접수 정보가 바뀌었습니다. 장면과 이전 접수 상태를 확인해 주세요.'}, status=409, headers=headers)
    return web.json_response(self.status(), headers=headers)


@contextmanager
def install(legacy, read, preview=None):
  """Adapt the archived viewer during its synchronous construction only."""
  original = legacy.add_routes

  def bind(app, root, collect):
    original(app, root, collect)  # Keep the stock download and manual export handlers.
    intake = Intake(legacy.Reports(root, collect), legacy)
    if preview is not None:
      preview.diagnostic_frames = intake.buffer.queue

    @web.middleware
    async def intercept(request, handler):
      if request.path == '/api/diagnostic-report' and request.method in ('GET', 'HEAD', 'POST'):
        return await intake.handle(request)
      return await handler(request)

    async def purge():
      while True:
        try:
          intake.expire()
        except (ValueError, OSError):
          pass
        await asyncio.sleep(60)

    async def monitor(application):
      tasks = [asyncio.create_task(intake.buffer.run(read)), asyncio.create_task(purge())]
      try:
        yield
      finally:
        if intake.base.task:
          tasks.append(intake.base.task)
        for task in tasks:
          task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    app.middlewares.append(intercept)
    app.cleanup_ctx.append(monitor)

  legacy.add_routes = bind
  try:
    yield
  finally:
    legacy.add_routes = original



PANEL = """<section id="diagnosticSubmission" class="panel" aria-label="진단로그 접수" data-cutin-report>
<div class="cr-heading"><strong>진단로그 접수</strong><span id="crLabel">확인 중</span></div>
<div id="crChoice">
<label for="crEvent">끼어들기 접근 기록</label>
<select id="crEvent" disabled><option value="">장면 확인 중</option></select>
<p id="crDetail"></p>
<label class="cr-opt"><input id="crVideo" type="checkbox" disabled autocomplete="off">
<span>선택한 장면의 영상도 MP4로 전송</span></label>
<p class="cr-note">경고 전후 최대 5초씩 첨부합니다. 번호판과 주변 모습이 담길 수 있습니다.
별도 Google Drive 폴더에 접근 권한이 있는 사람은 영상을 바로 볼 수 있습니다.</p>
</div>
<div id="crFlow" hidden>
<ol id="crSteps"><li>준비</li><li>로그 접수</li><li>영상 전송</li><li>검증</li></ol>
<div class="cr-heading"><span id="crStage"></span><span id="crCount"></span></div>
<progress id="crProgress" aria-label="영상 전송률" max="100" hidden></progress>
</div>
<div id="crResult" hidden>
<div class="cr-heading"><strong id="crReceipt"></strong><button id="copyReceipt" type="button">접수번호 복사</button></div>
<p id="copyReceiptStatus" role="status"></p><input id="receiptCopyText" aria-label="복사할 접수번호" readonly hidden>
<a id="reportIssue" target="_blank" rel="noopener noreferrer" hidden>접수 내용 보기</a>
<a id="reportFile" href="/api/diagnostic-report/file" download>전송 진단 파일 저장</a>
</div>
<p id="reportStatus" role="status" aria-live="polite">접수 정보 확인 중</p>
<button id="submitDiagnostic" type="button" disabled>진단로그 접수</button>
<button id="crOmit" type="button" hidden>남은 영상 전송 취소</button>
<p class="cr-note">진단 정보와 선택한 차량별 추적 기록은 공개 GitHub에 등록됩니다.
영상과 원본 주행 로그는 공개 파일에 포함되지 않습니다.</p>
</section>"""


def markup(html):
  panel = html.find('<section id="diagnosticSubmission"')
  end = html.find('</section>', panel)
  script = html.find('let reportState=null,', end)
  after = html.find('let updateVersion=null,', script)
  if not 0 <= panel < end < script < after:
    return html  # Preserve old versions whose controls do not match.
  return html[:panel] + PANEL + html[end+10:script] + html[after:]
