"""A single latest-packet receiver. Camera I/O never runs in modeld or the detector."""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import ctypes
import http.client
import json
import os
from pathlib import Path
import secrets
import select
import socket
import struct
import time
import threading

from . import usb_session  # noqa: TID251  Standalone Jetson package.
from .wire import BINARY_V1, decode_snapshot, encode_snapshot, supported, SCHEMA, MAX_RESULT, MAX_SNAPSHOT, atomic, dumps, mac, paired, read_key, valid_center, verify
from .feedback import Feedback
from .snapshot import camera_size

RUNTIME = Path('/run/n16-cutin')
DATA = Path('/run/carrot-data/n16-cutin')
HEADER = struct.Struct('<d')
IO_TIMEOUT = 0.070
IDLE_POLL = 0.040
# The next 20 Hz model output is normally 50 ms away. Resume the fast
# search early, and charge the packet's current age against this allowance.
FRAME_HEAD_START = 0.030
RETRY_DELAYS = (0.005, 0.010, 0.020, 0.040, 0.080, 0.160, 0.250)


def independent_road(wide, road):
  return (isinstance(wide, dict) and isinstance(road, dict)
          and all(type(v.get('frame')) is int and 0 < v['frame'] <= 0xffffffff
                  and type(v.get('capture_ns')) is int and v['capture_ns'] > 0 for v in (wide, road))
          and abs(road['frame'] - wide['frame']) <= 2 and abs(road['capture_ns'] - wide['capture_ns']) <= 100_000_000)


def detector_packet(packet):
  """Discard extra display JPEGs before writing the inference mailbox."""
  cameras = packet.get('cameras') or {}
  if packet.get('road_stream') is True:
    # Keep the strict dual image exactly as supplied by the relay. A screen
    # frame can only be read through display_road, never cameras.road.
    if packet.get('dual_camera') is not True and 'road' in cameras:
      return dict(packet, cameras={k: v for k, v in cameras.items() if k != 'road'})
    return packet
  if 'road_preview' in cameras:
    # A late picture cannot appear as cameras.road, even at an inference
    # boundary. Only the isolated lane-free viewer can read display_road.
    road = cameras['road_preview']
    cameras = {k: v for k, v in cameras.items() if k != 'road_preview'}
    packet = dict(packet, cameras=cameras)
    if (packet.get('road_view') is True and not packet.get('view_paused')
        and independent_road(cameras.get('wide'), road) and not road['frame'] % 4):
      packet['display_road'] = road
  if packet.get('road_view') is True and packet.get('dual_camera') is False:
    wide = cameras.get('wide') or {}
    index = wide.get('frame')
    if type(index) is int and index % 4:
      return dict(packet, cameras={'wide': wide}, road_interval=True)
  return packet


def camera_poll_delay(packet, now_ns):
  # Both timestamps come from the comma. No subtraction across USB clocks.
  # A late model or camera must neither delay a catch-up frame nor renew
  # the timer on an unchanged reply. Preview has no live model publisher.
  sent = packet.get('sent')
  if type(sent) not in (int, float) or not 0 < sent <= now_ns * 1e-9:
    return 0.0
  if packet.get('preview_only') is not True:
    mono = packet.get('mono')
    stamp = mono.get('modelV2') if isinstance(mono, dict) else None
    if packet.get('n16_ready') is not True or type(stamp) is not int or not 0 < stamp <= now_ns:
      return 0.0
    sent = min(sent, stamp * 1e-9)
  age = now_ns * 1e-9 - sent
  return FRAME_HEAD_START - age if 0 <= age < FRAME_HEAD_START else 0.0


class MailboxWake:
  """Linux rename notifications only shorten sleep. The caller still checks the file and its identity."""
  _header = struct.Struct('iIII')
  _moved_to = 0x80

  def __init__(self, path):
    self.fd = -1
    if not isinstance(path, Path):
      return
    self.name = os.fsencode(path.name)
    try:
      libc = ctypes.CDLL(None)
      self.fd = libc.inotify_init1(os.O_CLOEXEC | os.O_NONBLOCK)
      if self.fd >= 0 and libc.inotify_add_watch(self.fd, os.fsencode(path.parent), self._moved_to) < 0:
        self.close()
    except (AttributeError, OSError):
      self.close()

  def close(self):
    if self.fd >= 0:
      fd, self.fd = self.fd, -1
      os.close(fd)

  def wait(self, delay):
    if self.fd < 0:
      time.sleep(delay)
      return
    until = time.monotonic() + delay
    try:
      # Bound processing even if a busy viewer keeps replacing other files.
      while delay > 0 and select.select([self.fd], [], [], delay)[0]:
        data = os.read(self.fd, 8192)
        offset = 0
        while offset < len(data):
          _, mask, _, size = self._header.unpack_from(data, offset)
          offset += self._header.size
          if mask & self._moved_to and data[offset:offset+size].rstrip(b'\0') == self.name:
            return
          offset += size
        delay = until - time.monotonic()
    except (OSError, ValueError, struct.error):
      self.close()
      time.sleep(max(0., until - time.monotonic()))


class UsbConnection(http.client.HTTPConnection):
  def connect(self):
    self.sock = usb_session.connect_usb(self.host, self.port, self.timeout)


def display_frame(frame):
  if isinstance(frame, dict) and isinstance(frame.get('jpeg'), bytes):
    return dict(frame, jpeg=base64.b64encode(frame['jpeg']).decode('ascii'))
  return frame


class HttpPeer:
  def __init__(self, key, host, port, clock):
    self.key, self.host, self.port, self.clock = key, host, port, clock
    self.usb = key is None
    self.direct = False
    self.connection = None

  def post(self, body):
    if self.connection is None:
      factory = UsbConnection if self.usb else http.client.HTTPConnection
      self.connection = factory(self.host, self.port, timeout=IO_TIMEOUT)
    conn = self.connection
    headers = {'Content-Type': 'application/json', 'X-N16-MAC': mac(self.key, body)}
    if self.usb:
      headers['X-N16-USB'] = '1'
    # On Jetson, flush the short HTTP header and JSON together before reading the reply.
    cork = getattr(socket, 'TCP_CORK', None)
    if cork is None:
      conn.request('POST', '/n16-cutin/exchange', body, headers)
      return
    if conn.sock is None:
      conn.connect()
    sock = conn.sock
    sock.setsockopt(socket.IPPROTO_TCP, cork, 1)
    try:
      conn.request('POST', '/n16-cutin/exchange', body, headers)
    finally:
      sock.setsockopt(socket.IPPROTO_TCP, cork, 0)

  def close(self):
    if self.connection:
      self.connection.close()
      self.connection = None

  def request(self, body, request_id, started):
    self.io_stage = 'send'
    self.post(body)
    self.io_stage = 'headers'
    response = self.connection.getresponse()
    self.io_stage = 'body'
    raw = response.read(MAX_SNAPSHOT + 1)
    self.io_stage = 'elapsed'
    arrival = self.clock()
    if arrival - started >= IO_TIMEOUT:
      raise TimeoutError('Late camera response')
    if response.status != 200 or len(raw) > MAX_SNAPSHOT or not verify(self.key, raw, response.getheader('X-N16-MAC')):
      self.failure_stage = 'response_rejected'
      raise ValueError('Unauthenticated camera response')
    self.failure_stage = 'response_format'
    direct = self.direct and raw.startswith(BINARY_V1)
    value = decode_snapshot(raw, native=direct)
    if (
      not isinstance(value, dict)
      or value.get('schema') != SCHEMA
      or value.get('request_id') != request_id
      or not supported(value.get('model'))
      or (value.get('driving_model') is not None and value['driving_model'] != value['model'])
      or not isinstance(value.get('session'), str)
      or len(value['session']) != 32
      or type(value.get('now_ns')) is not int
      or value['now_ns'] <= 0
    ):
      raise ValueError('Invalid camera response')
    return value, raw, arrival, direct


class Receiver(HttpPeer):
  def __init__(self, key, host='192.168.60.1', port=7018, root=RUNTIME, clock=time.monotonic, poll_ms=5, *, direct=False):
    if poll_ms not in (5, 10, 20, 50):
      raise ValueError('Unsupported camera poll interval')
    super().__init__(key, host, port, clock)
    self.direct = direct
    self.returns = None
    self.next_auth_check = 0.0
    self.poll_interval = poll_ms * 0.001
    self.root = Path(root)
    self.session = None
    self.model = None
    self.snapshot_seq = None
    self.sent_result = None
    self.approach_tag = None
    self.received = 0
    self.state = 'camera_waiting'
    self.feedback = Feedback()
    self.late_road = None
    self.next_poll = 0.0
    self.camera_due = 0.0
    self.failures = 0
    self.reconnects = 0
    self.transfer_counts = Counter()
    self.io_stage = 'open'
    self.last_reply = None
    self.failure_stage = 'exchange'
    self.last_comma_ns = 0
    self.control_start_ns = 0
    self.discard_through_ns = 0
    self.last_video_ns = 0
    self.video_at = None
    self.video_frames = 0
    self.wide_stats = Counter()
    self.road_at = None
    self.last_road_ns = 0
    self.road_stream = False
    self.latest_road = None
    self.road_headers = ()
    self.offered_ns = 0
    self.offered_frame = 0
    self.road_stats = Counter()
    self.view_check = self.view_until = 0.
    self.wide_640 = False
    self.check_engine_at = 0.

  def high_resolution(self, now):
    # Do not ask a new comma for 640 until this observer has warmed the
    # matching plan. Old receivers omit this capability and stay at 384.
    if now >= self.check_engine_at:
      self.check_engine_at = now + .5
      try:
        status = json.loads((self.root / 'status.json').read_bytes())
        self.wide_640 = (status.get('wide_640') is True and status.get('engine_ready') is True
                         and -.05 <= now - status['updated'] < 2.)
      except (AttributeError, KeyError, OSError, ValueError, TypeError):
        self.wide_640 = False
    return self.wide_640

  def accept_road(self, road, now_ns, arrival):
    if not isinstance(road, dict):
      return False
    stamp = road.get('capture_ns')
    if (type(stamp) is not int or not self.last_road_ns < stamp <= now_ns or now_ns - stamp >= 200_000_000
        or type(road.get('frame')) is not int or not 0 < road['frame'] < 2**32 or not camera_size(road, 'road')
        or not isinstance(road.get('jpeg'), str) or not 0 < len(road['jpeg']) <= 27308):
      self.road_stats['invalid_or_repeat'] += 1
      return False
    # The driving model can finish one exposure after the JPEG. Retain
    # identifiers only, never a second image or an extra detector request.
    header = {k: road.get(k) for k in ('frame', 'capture_ns', 'width', 'height', 'source_width', 'source_height')}
    self.road_headers = (header, *self.road_headers[:1])
    self.latest_road = road
    self.record_road(stamp, arrival)
    self.road_stats['stream'] += 1
    return True

  def record_road(self, stamp, arrival):
    if self.road_at is not None:
      gap = (arrival - self.road_at) * 1000
      self.road_stats['max_gap_ms'] = max(self.road_stats['max_gap_ms'], round(gap, 1))
      if gap >= 350:
        self.road_stats['gaps_350ms'] += 1
    self.road_stats['frames'] += 1
    self.road_at, self.last_road_ns = arrival, stamp

  def observer_input(self, packet):
    sample = detector_packet(packet)
    if (packet.get('road_stream') is True and packet.get('dual_camera') is False and packet.get('road_view') is True
        and packet.get('n16_ready') is True and packet.get('preview_only') is False and not packet.get('view_paused')):
      # The one-in-four JPEG budget is for inference. Match every live
      # native model output without copying image bytes into input.packet.
      headers = [h for h in self.road_headers if h['capture_ns'] > packet.get('road_floor', 0)
                 and 0 <= packet['sent'] - h['capture_ns'] * 1e-9 < .150]
      return dict(sample, native_road_headers=headers)
    road = self.latest_road
    if (packet.get('road_stream') is True and road and self.last_road_ns > max(self.offered_ns, packet.get('road_floor', 0))
        and not (sample.get('cameras') or {}).get('road')
        and (not self.offered_frame or road['frame'] >= self.offered_frame + 4 or road['frame'] < self.offered_frame)
        and 0 <= packet['sent'] - self.last_road_ns * 1e-9 < .150):
      self.offered_ns = self.last_road_ns
      self.offered_frame = road['frame']
      return dict(sample, display_road=road)
    return sample

  def publish_video(self, packet, now_ns, arrival):
    # One writer on the private receiver. The detector can be parked, waiting
    # on a model or stopped. A camera never authorizes an observation.
    cameras = packet.get('cameras')
    frame = cameras.get('wide') if isinstance(cameras, dict) else None
    if not isinstance(frame, dict) or camera_size(frame, 'wide') is None:
      self.wide_stats['missing'] += 1
      return
    capture, index = frame.get('capture_ns'), frame.get('frame')
    if (type(capture) is not int or not self.last_video_ns < capture <= now_ns or now_ns - capture >= 200_000_000
        or type(index) is not int or index < 0 or not isinstance(frame.get('jpeg'), str) or not 0 < len(frame['jpeg']) <= 27308):
      self.wide_stats['invalid_or_repeat'] += 1
      return
    video = {'frame': frame, 'received': arrival, 'session': self.session, 'camera': 'wide'}
    # Retain the sender clock only on the existing local video mailbox.
    if type(packet.get('sent')) in (int, float):
      video.update(sent=packet['sent'], reply_ns=now_ns)
    link = packet.get('cutin_link') or {}
    rtt = link.get('roundtrip_ms')
    if (packet.get('n16_ready') is True and packet.get('preview_only') is False and packet.get('dual_camera') is True
        and packet.get('road_stream') is True and link.get('session') == self.session and link.get('now_ns') == now_ns
        and link.get('received') == arrival and type(rtt) in (int, float) and 0 <= rtt < IO_TIMEOUT * 1000):
      video.update(source_age=(now_ns - capture)*1e-9 + rtt*.001, driving_model=link['model'])
      crop = packet.get('center_v1')
      if valid_center(crop, frame):
        video['center_v1'] = {'frame': index, 'capture_ns': capture, 'jpeg': crop['jpeg']}
    separate = 'road_preview' in cameras
    road = cameras.get('road_preview') if separate else cameras.get('road')
    active = packet.get('road_view') is True
    paused = packet.get('view_paused') is True
    if packet.get('road_stream') is True:
      pass  # Published from its own cursor, including when wide is absent.
    elif not active and not paused:
      self.road_at = None
    elif packet.get('road_omitted') is True:
      self.road_stats['oversize'] += 1
    elif not road:
      self.road_stats['paused' if paused else 'missing'] += 1
    elif ((independent_road(frame, road) if separate else active and paired(frame, road))
        and camera_size(road, 'road') and road['capture_ns'] > self.last_road_ns
        and 0 <= now_ns - road['capture_ns'] < 200_000_000 and isinstance(road.get('jpeg'), str)
        and 0 < len(road['jpeg']) <= 27308):
      video['road_video'] = {'frame': road['frame'], 'jpeg': road['jpeg'], 'capture_ns': road['capture_ns']}
      if separate:
        video['road_video']['independent'] = True
    else:
      self.road_stats['invalid_or_repeat'] += 1
    try:
      atomic(self.root / 'video.json', dumps(video))
    except OSError:
      self.wide_stats['write_failed'] += 1
      return  # A display write must not break the existing authenticated input stream.
    if self.video_at is not None:
      gap = (arrival - self.video_at) * 1000
      self.wide_stats['max_gap_ms'] = max(self.wide_stats['max_gap_ms'], round(gap, 1))
      self.wide_stats['max_capture_gap_ms'] = max(self.wide_stats['max_capture_gap_ms'], round((capture - self.last_video_ns) * 1e-6, 1))
      if gap >= 90:
        self.wide_stats['gaps_90ms'] += 1
    self.wide_stats['frames'] += 1
    self.last_video_ns = capture
    if 'road_video' in video:
      self.record_road(road['capture_ns'], arrival)
      if separate:
        self.road_stats['drained' if paused else 'independent'] += 1
    self.video_at = arrival
    self.video_frames += 1

  def detail_mailbox(self, detail, packet, now_ns, arrival, elapsed):
    if not (isinstance(detail, dict) and packet.get('dual_camera') is True and packet.get('preview_only') is False
            and packet.get('n16_ready') is True and self.road_stream and supported(self.model)):
      return
    cams = packet['cameras']
    for name in ('road', 'wide'):
      if (cams[name]['frame'] != detail['frame'] or cams[name]['capture_ns'] != detail[name][0]
          or not 0 <= detail[name][0] - detail['scan'] < 100_000_000):
        return
    age = (now_ns - min(detail['road'][0], detail['wide'][0])) * 1e-9 + elapsed
    if not 0 <= age < .15:
      return
    focus = {k: detail[k] for k in ('frame', 'track', 'scan', 'distance', 'speed', 'road', 'wide')}
    focus.update(session=self.session, model=self.model, received=arrival, source_age=age)
    atomic(self.root / 'detail-focus.json', dumps(focus))
    sample = detail.get('sample')
    if (isinstance(sample, dict) and sample.get('camera') in ('road', 'wide') and sample.get('frame') == focus['frame']
        and sample.get('capture_ns') == focus[sample['camera']][0] and isinstance(sample.get('jpeg'), str)
        and 0 < len(sample['jpeg']) <= 16384):
      atomic(self.root / 'detail-crop.json', dumps(dict(focus, camera=sample['camera'], jpeg=sample['jpeg'])))

  def new_approach(self):
    # Piggyback a display event on the next regular request. It cannot
    # replace a measurement or trigger an extra camera poll.
    if self.session is None or self.failures:
      return None
    path = self.root / 'approach.json'
    try:
      # Atomic replacements may share a timestamp on tmpfs.
      info = path.stat()
      tag = (info.st_ino, info.st_mtime_ns)
      if tag == self.approach_tag:
        return None
      self.approach_tag = tag
      with path.open('rb') as f:
        value = json.loads(f.read(256))
      if isinstance(value, dict) and value.get('session') == self.session:
        stamp, frame = value.get('source_ns'), value.get('frame')
        if type(stamp) is int and stamp > self.discard_through_ns and type(frame) is int:
          return {'source_ns': stamp, 'frame': frame}
    except (OSError, ValueError, TypeError, RecursionError):
      pass
    return None

  def read_result(self):
    if self.session is None or self.failures:
      return None, None
    path = self.root / 'outbound.json'
    tag = None
    try:
      info = path.stat()
      if (info.st_ino, info.st_mtime_ns, info.st_ctime_ns) == self.sent_result:
        return None, None
      with path.open('rb') as f:
        info = os.fstat(f.fileno())
        tag = info.st_ino, info.st_mtime_ns, info.st_ctime_ns
        raw = f.read(MAX_RESULT + 1)
      if len(raw) <= MAX_RESULT:
        value = json.loads(raw)
        stamp = value.get('source_ns') if isinstance(value, dict) else None
        if isinstance(value, dict) and value.get('session') == self.session and (
          (stamp is None and value.get('available') is False) or (type(stamp) is int and stamp > self.discard_through_ns)
        ):
          return tag, value
    except (OSError, ValueError, TypeError, RecursionError):
      pass
    return tag, None

  def exchange(self, want_snapshot=True):
    started = self.clock()
    if self.usb and (started >= self.next_auth_check or self.key is None):
      secret = usb_session.jetson_session()
      if secret != self.key:
        if self.returns:
          self.returns.reset()
        self.close()
        self.session = None
        self.snapshot_seq = None
        self.control_start_ns = 0
        self.sent_result = None
        self.root.joinpath('input.packet').unlink(missing_ok=True)
        self.key = secret
      if self.key is None:
        self.failure_stage = 'session_wait'
        raise OSError('Waiting for a direct Jetlink USB session')
      self.next_auth_check = started + .25
    if started >= self.view_check:
      self.view_check = started + .3
      try:
        stamp = float((self.root / 'view.lease').read_bytes())
        self.view_until = stamp + 1.5 if 0 <= started - stamp < 1.5 else 0.
      except (OSError, ValueError):
        self.view_until = 0.
    if want_snapshot:
      self.late_road = None
      self.camera_due = 0.0
    request_id = secrets.token_hex(16)
    result = None
    result_tag = None
    setting = None
    interrupted = None
    try:
      value = json.loads((self.root / 'settings.json').read_bytes())
      # A lost acknowledgement may already have reached the comma. Ask for
      # its actual state on reconnect, never replay an unconfirmed enable.
      if (isinstance(value, dict) and value.get('enabled') is True
          and (not self.session or self.failures or type(value.get('sample_ns')) is not int or value['sample_ns'] < self.control_start_ns)):
        interrupted = value.get('id')
      elif isinstance(value, dict) and value.get('id') != getattr(self, 'settings_done', None):
        setting = value
    except (OSError, ValueError, TypeError):
      pass
    if self.returns is None or self.returns.grant is None:
      result_tag, result = self.read_result()
    request = {'request_id': request_id, 'result': result, 'snapshot': want_snapshot, 'settings': setting,
               'session': self.session, 'snapshot_since': self.snapshot_seq, 'dual_capable': True, 'pair_entry': True,
               'wide_640': self.high_resolution(started), 'road_view': started < self.view_until, 'road_video': True,
               'road_stream': True, 'road_after': self.last_road_ns, 'binary_v1': True}
    offer = self.returns.offer() if self.returns and want_snapshot and self.session else None
    if offer:
      request['return_offer'] = offer
    if want_snapshot and self.session and not self.failures and not setting and self.snapshot_seq is not None:
      request['timing_v1'] = True
      if result is None and self.state == 'receiving':
        request['wait_v1'] = True
    approach = self.new_approach()
    # Negotiate only on a live viewer lease. On a tight budget discard
    # this request before any notice, binary image or control data.
    extras = dict(request, approach=approach) if approach else request
    # Ask once on an already scheduled result acknowledgment. The next
    # camera deadline, the driving packet and its receipt stay unchanged.
    late = self.late_road
    follow = (not want_snapshot and late is not None and result is not None and not setting
              and self.road_stream and not self.failures and started < min(self.view_until, self.camera_due - .006)
              and result.get('frame') == late['frame'] and result.get('source_ns') == late['capture_ns'])
    if want_snapshot and self.session and request['wide_640'] and not self.failures and not setting:
      extras = dict(extras, center_v1=True)
    if follow:
      self.late_road = None
      body = dumps(dict(extras, late_road_v1=True))
      if len(body) > MAX_RESULT:
        follow = False
        body = dumps(extras)
    elif want_snapshot and started < self.view_until:
      body = dumps(dict(extras, detail_v1=True))
      if len(body) > MAX_RESULT:
        body = dumps(extras)
    else:
      body = dumps(extras)
    if len(body) > MAX_RESULT and offer:
      request.pop('return_offer', None)
      offer = None
      body = dumps(request)
    if len(body) > MAX_RESULT and 'center_v1' in extras:
      body = dumps(dict(request, approach=approach) if approach else request)
    if len(body) > MAX_RESULT and 'timing_v1' in request:
      request.pop('timing_v1')
      request.pop('wait_v1', None)
      body = dumps(dict(request, approach=approach) if approach else request)
    if approach and len(body) > MAX_RESULT:
      body = dumps(request)
    if len(body) > MAX_RESULT:
      request.pop('binary_v1')
      body = dumps(request)
    value, raw, arrival, direct = self.request(body, request_id, started)
    self.transfer_counts['replies'] += 1
    if arrival - started >= .035:
      self.transfer_counts['slow_replies'] += 1
    same_session = self.session == value['session']
    if same_session and self.model is not None and self.model != value['model']:
      raise ValueError('Model changed within session')
    self.failure_stage = 'camera_packet'
    self.model = value['model']
    if not same_session or self.failures:
      self.control_start_ns = value['now_ns']
    if not same_session:
      if self.returns:
        self.returns.reset()
      self.root.joinpath('outbound.json').unlink(missing_ok=True)
      self.sent_result = None
      self.feedback.reset(value['session'])
      self.video_at = None
      self.last_video_ns = 0
      self.video_frames = 0
      self.wide_stats.clear()
      self.road_at = None
      self.last_road_ns = 0
      self.road_stream = False
      self.latest_road = None
      self.road_headers = ()
      self.offered_ns = 0
      self.offered_frame = 0
      self.road_stats.clear()
      try:
        self.root.joinpath('road-video.json').unlink(missing_ok=True)
        self.root.joinpath('video.json').unlink(missing_ok=True)
      except OSError:
        pass
      self.snapshot_seq = None
      self.discard_through_ns = 0
    elif result is not None:
      self.sent_result = result_tag
      self.feedback.detection(result, arrival)
    if result_tag is not None and result is None:
      self.sent_result = result_tag
    self.session = value['session']
    self.last_comma_ns = value['now_ns']
    self.feedback.observe(value.get('application', {}), arrival)
    packet = value.get('snapshot')
    if want_snapshot:
      self.road_stream = value.get('road_stream') is True or (packet or {}).get('road_stream') is True
    new_road = False
    if self.road_stream and want_snapshot:
      road = display_frame((packet or {}).get('cameras', {}).get('road')) or value.get('road_frame')
      new_road = self.accept_road(road, value['now_ns'], arrival)
    elif (follow and same_session and packet is None and value.get('snapshot_seq') == self.snapshot_seq
          and value.get('road_stream') is True and paired(late, value.get('road_frame'))):
      road = value['road_frame']
      new_road = self.accept_road(road, value['now_ns'], arrival)
    if packet:
      # Local diagnostics only. Sequence numbers never replace frame IDs or source clocks.
      if packet.get('n16_ready') is True and packet.get('driving_model', self.model) != self.model:
        raise ValueError('Wrong model for camera packet')
      if same_session and type(self.snapshot_seq) is int and type(value.get('snapshot_seq')) is int:
        missing = value['snapshot_seq'] - self.snapshot_seq - 1
        if missing > 0:
          self.transfer_counts['one_skipped' if missing == 1 else 'multi_skipped'] += 1
      packet['cutin_link'] = {'session': self.session, 'model': self.model, 'received': arrival, 'now_ns': value['now_ns'],
                              'snapshot_seq': value.get('snapshot_seq'), 'mailbox_seq': self.received + 1,
                              'roundtrip_ms': (arrival - started) * 1000, 'strength': value.get('strength', 0)}
      timing = value.get('timing_v1')
      if (same_session and not self.failures and want_snapshot and not setting and isinstance(timing, dict)
          and type(self.snapshot_seq) is int and timing.get('seq') == self.snapshot_seq + 1
          and value.get('snapshot_seq') == self.snapshot_seq + 2):
        packet['cutin_link']['timing_v1'] = timing
        self.transfer_counts['timing_attached'] += 1
      sample = self.observer_input(packet)
      if direct and packet.get('n16_ready') is True and packet.get('preview_only') is False:
        # One atomic publication on /run (tmpfs). Keep the existing expiry,
        # replacement, invalidation and wake-up semantics. Never queue a frame.
        payload = encode_snapshot({'snapshot': sample}, binary=True)
        if not payload.startswith(BINARY_V1):
          # Local link metadata can put a valid USB packet over the wire limit.
          payload = dumps(json.loads(payload)['snapshot'])
        atomic(self.root / 'input.packet', HEADER.pack(arrival) + payload)
        self.transfer_counts['native_inputs' if payload.startswith(BINARY_V1) else 'json_inputs'] += 1
        if 'cameras' in packet:
          packet = dict(packet, cameras={k: display_frame(v) for k, v in packet['cameras'].items()})
      else:
        atomic(self.root / 'input.packet', HEADER.pack(arrival) + dumps(sample))
      self.received += 1
      previous_video = self.video_frames
      self.publish_video(packet, value['now_ns'], arrival)
      if want_snapshot and same_session and not self.failures and self.video_frames > previous_video:
        self.camera_due = started + camera_poll_delay(packet, value['now_ns'])
        wide = packet['cameras']['wide']
        if (self.road_stream and not new_road and self.latest_road and started < self.view_until
            and packet.get('dual_camera') is True and packet.get('road_view') is True and not packet.get('view_paused')
            and not packet['cameras'].get('road') and not packet.get('road_omitted')
            and wide['frame'] == self.latest_road['frame'] + 1 and 0 < wide['capture_ns'] - self.last_road_ns <= 90_000_000):
          self.late_road = {'frame': wide['frame'], 'capture_ns': wide['capture_ns']}
      self.state = 'receiving'
      self.snapshot_seq = value.get('snapshot_seq')
    elif want_snapshot and value.get('camera_unchanged') is not True:
      self.root.joinpath('input.packet').unlink(missing_ok=True)
      self.state = 'camera_waiting'
      self.snapshot_seq = value.get('snapshot_seq')
    if new_road:
      self.publish_road(road, value['now_ns'], started, arrival)
    if self.returns and want_snapshot:
      self.returns.update(offer, value)
    if packet and 'detail_v1' in value:
      try:
        self.detail_mailbox(value['detail_v1'], packet, value['now_ns'], arrival, arrival - started)
      except (OSError, KeyError, IndexError, TypeError, ValueError, ArithmeticError):
        self.road_stats['detail_unavailable'] += 1
    hardware = value.get('hardware', {})
    sampled = hardware.get('sampled_ns') if isinstance(hardware, dict) else None
    if type(sampled) is int and 0 <= value['now_ns'] - sampled < 7_000_000_000:
      hardware = dict(hardware, age_ms=(value['now_ns'] - sampled) * 1e-6 + (arrival - started) * 1000)
    else:
      hardware = {}
    public = {
      'connected': True,
      'updated': arrival,
      'state': self.state,
      'roundtrip_ms': (arrival - started) * 1000,
      'binary_v1': raw.startswith(BINARY_V1) or value.get('binary_v1') is True,
      'binary_response': raw.startswith(BINARY_V1),
      'response_bytes': len(raw),
      'session': self.session,
      'received': self.received,
      'peer_ns': value['now_ns'],
      'driving_model': value.get('driving_model'),
      'checkpoint_id': value.get('checkpoint_id'),
      'video_frames': self.video_frames,
      'video_at': self.video_at,
      'wide_video': dict(self.wide_stats),
      'road_video': dict(self.road_stats),
      'road_at': self.road_at,
      'road_stream': self.road_stream,
      'reconnects': self.reconnects,
      'transfer_counts': dict(self.transfer_counts),
      'hardware': hardware,
      'application': value.get('application', {}),
      'control_enabled': value.get('control_enabled') is True,
      'control_sample_ns': value['now_ns'] if value.get('live_control') is True and type(value.get('control_enabled')) is bool else None,
      'strength_limits': value.get('strength_limits') is True,
      'live_settings': value.get('live_settings') is True,
      'dual_supported': type(value.get('dual_camera')) is bool,
      'pair_entry_supported': value.get('pair_entry_supported') is True,
      'dual_camera': value.get('dual_camera') is True,
      'parked': value.get('parked') is True,
      'settings_ack': value.get('settings_ack', {}),
      'strength': value.get('strength', 0),
      'feedback': self.feedback.status(),
      'receipt': value.get('receipt', {}),
    }
    if self.returns:
      public['result_channel'] = self.returns.status()
    permit = value.get('parallax_park_v1')
    if isinstance(permit, dict) and permit.get('mode') in ('park', 'offroad'):
      public['parallax_park_v1'] = {'mode': permit['mode'], 'target': permit.get('target')}
    if interrupted and public['settings_ack'].get('id') != interrupted:
      public['settings_ack'] = {'id': interrupted, 'ok': False, 'error': '연결이 끊겼습니다. 설정을 다시 확인해 주세요.'}
    self.settings_done = public['settings_ack'].get('id')
    atomic(self.root / 'link.json', dumps(public))
    return public

  def publish_road(self, road, now_ns, started, arrival):
    # Preserve the original clock even on a road-only poll. No writes to
    # input.packet, no fake wide frame and no control receipt for video.
    try:
      # Charge the entire USB round trip against the screen-only CPU budget.
      age = (now_ns - road['capture_ns']) * 1e-9 + arrival - started
      atomic(self.root / 'road-video.json', dumps({'session': self.session, 'received': arrival, 'source_age': age,
                                                  'reply_ns': now_ns,
                                                  'road_size': [road.get('source_width'), road.get('source_height')],
                                                  'road_video': {k: road[k] for k in ('frame', 'capture_ns', 'jpeg')}}))
    except OSError:
      self.road_stats['write_failed'] += 1

  def pending(self):
    try:
      if self.returns is None or self.returns.grant is None:
        info = self.root.joinpath('outbound.json').stat()
        if (info.st_ino, info.st_mtime_ns, info.st_ctime_ns) != self.sent_result:
          return True
    except FileNotFoundError:
      pass
    try:
      setting = json.loads((self.root / 'settings.json').read_bytes())
      return isinstance(setting, dict) and setting.get('id') != getattr(self, 'settings_done', None)
    except (OSError, ValueError, TypeError):
      return False

  def step(self):
    if self.returns:
      self.returns.drain()
    start = self.clock()
    poll = start >= self.next_poll
    try:
      if poll or self.pending():
        self.failure_stage = 'exchange'
        self.io_stage = 'open'
        reply = self.exchange(poll)
        self.last_reply = self.clock()
        self.failures = 0
        idle = reply['parked'] and reply['state'] == 'camera_waiting'
        interval = max(IDLE_POLL, self.poll_interval) if idle else self.poll_interval
        # Outbound results and settings always interrupt a quiet interval.
        # A write-only acknowledgment cannot postpone the next camera poll.
        due = max(start + interval, self.camera_due)
        self.next_poll = due if poll else min(self.next_poll, due)
    except (OSError, ValueError, http.client.HTTPException) as error:
      if self.returns:
        self.returns.reset()
      self.close()
      self.root.joinpath('input.packet').unlink(missing_ok=True)
      # Keep the authenticated sequence so a reconnect cannot refresh the last frame.
      # Also reject an inference still running on that frame when the socket failed.
      self.discard_through_ns = self.last_comma_ns
      self.feedback.observe({}, self.clock())
      self.state = 'camera_waiting'
      delay = RETRY_DELAYS[min(self.failures, len(RETRY_DELAYS) - 1)]
      self.failures += 1
      self.reconnects += 1
      self.late_road = None
      self.next_poll = 0.0
      self.camera_due = 0.0
      stage = self.failure_stage
      if isinstance(error, TimeoutError):
        stage = 'timeout'
      elif isinstance(error, ConnectionRefusedError):
        stage = 'service_refused'
      self.transfer_counts['timeout_' + self.io_stage if stage == 'timeout' else stage] += 1
      atomic(self.root / 'link.json', dumps({
        'connected': False, 'updated': self.clock(), 'state': 'connecting', 'session': None,
        'failure_stage': stage, 'last_reply': self.last_reply, 'transfer_counts': dict(self.transfer_counts),
        'reconnects': self.reconnects, 'failures': self.failures, 'error': type(error).__name__, 'retry_ms': round(delay * 1000),
      }))
      return delay
    # The loop checks unsent results as well as the next camera poll.
    # A fixed 2 ms sleep after a long USB response can miss an already
    # due poll. Keep the same minimum poll interval and retry backoff.
    if self.state == 'receiving' and self.road_stream and self.poll_interval == .005:
      return min(.002, max(.0005, self.next_poll - self.clock()))
    return .002

  def start_returns(self):
    self.returns = ResultChannel(self)

  def run(self, *, separate=True):
    if separate:
      self.start_returns()
    wake = MailboxWake(self.root / 'outbound.json')
    try:
      while True:
        delay = self.step()
        if self.failures or self.state != 'receiving':
          time.sleep(delay)  # Never interrupt retry backoff or a parked wait.
        else:
          wake.wait(delay)
    finally:
      wake.close()
      if self.returns:
        self.returns.stop()
      self.close()


class ResultChannel(HttpPeer):
  """One socket owner. Never queue results or repeat an ambiguous write."""

  def __init__(self, receiver):
    self.rx = receiver
    super().__init__(receiver.key, receiver.host, receiver.port, receiver.clock)
    self.usb = receiver.usb
    self.lock = threading.Lock()
    self.stopping = threading.Event()
    self.thread = threading.Thread(target=self.run, name='cutin-return', daemon=True)
    self.owner = secrets.token_hex(16)
    self.grant = self.completed = None
    self.negotiated = False
    self.failed = False
    self.retry_at = self.last_use = 0.
    self.sequence = self.replies = self.errors = 0
    self.last_ms = None

  def reset(self):
    with self.lock:
      self.grant = self.completed = None
      self.negotiated = False
      self.owner = secrets.token_hex(16)

  def offer(self):
    with self.lock:
      if self.failed or self.clock() < self.retry_at or (self.thread.ident is not None and not self.thread.is_alive()):
        return None
      return self.owner

  def update(self, offer, value):
    # Ownership changes only after an authenticated camera response. A
    # failed secondary socket is fenced by withdrawing the offer before
    # the primary is allowed to resume sending the next fresh result.
    rx = self.rx
    with self.lock:
      if self.failed and offer:
        return
      if self.failed:
        self.owner = secrets.token_hex(16)
        self.retry_at = self.clock() + 1.
        self.failed = False
      self.negotiated = bool(offer and value.get('return_v1') == offer == self.owner)
      if self.negotiated and value.get('parked') is False and rx.state == 'receiving':
        if self.thread.ident is None:
          self.thread.start()
        self.grant = (self.owner, rx.key, rx.session, rx.model)
      else:
        self.grant = None
      self.view = (rx.snapshot_seq, rx.late_road, rx.last_road_ns, min(rx.view_until, rx.camera_due - .006))

  def status(self):
    with self.lock:
      return dict(supported=self.negotiated, active=self.grant is not None and not self.failed,
                  replies=self.replies, errors=self.errors, roundtrip_ms=self.last_ms)

  def drain(self):
    # Only the camera loop writes viewer mailboxes and feedback.
    with self.lock:
      completed, self.completed = self.completed, None
    if not completed:
      return
    grant, result, started, arrival, late, value = completed
    rx = self.rx
    if grant != self.grant or grant[2] != rx.session:
      return
    rx.feedback.detection(result, arrival)
    road = value.get('road_frame')
    if (late and value.get('road_stream') is True and value.get('snapshot_seq') == rx.snapshot_seq
        and paired(late, road) and rx.accept_road(road, value['now_ns'], arrival)):
      rx.publish_road(road, value['now_ns'], started, arrival)

  def send_latest(self):
    rx = self.rx
    now = self.clock()
    # The HTTP server closes a connection after 350ms of inactivity.
    if self.connection is not None and now - self.last_use >= .20:
      self.close()
    with self.lock:
      grant = self.grant
      if not grant or self.failed:
        return
      token, key, session, model = grant
      if (rx.session, rx.key) != (session, key):
        return
      tag, result = rx.read_result()
      if tag is None:
        return
      # Claim before sending. A timeout may mean the peer already received it.
      rx.sent_result = tag
      if not result or result.get('model') != model or result.get('schema') != SCHEMA:
        return
      self.sequence += 1
      seq, late, road_after, view_until = self.view
    if self.key != key:
      self.close()
      self.key = key
    started = self.clock()
    request_id = secrets.token_hex(16)
    request = dict(request_id=request_id, session=session, snapshot=False, result=result, pair_entry=True,
                   binary_v1=True, return_v1=token, return_seq=self.sequence)
    if (late and started < view_until and result.get('frame') == late['frame']
        and result.get('source_ns') == late['capture_ns']):
      body = dumps(dict(request, late_road_v1=True, road_view=True, road_after=road_after, snapshot_since=seq))
    else:
      late = None
      body = dumps(request)
    if len(body) > MAX_RESULT and late:
      late = None
      body = dumps(request)
    if len(body) > MAX_RESULT:
      raise ValueError('Oversized result')
    with self.lock:
      if self.grant != grant or self.stopping.is_set() or self.failed:
        return
    value, _, arrival, _ = self.request(body, request_id, started)
    if (value['session'] != session or value['model'] != model or value.get('return_v1') != token
        or value.get('return_seq') != self.sequence or value.get('snapshot') is not None):
      raise ValueError('Invalid result acknowledgement')
    self.last_use = arrival
    with self.lock:
      if self.grant == grant:
        self.completed = grant, result, started, arrival, late, value
        self.replies += 1
        self.last_ms = round((arrival - started)*1000, 3)

  def run(self):
    wake = MailboxWake(self.rx.root / 'outbound.json')
    try:
      while not self.stopping.is_set():
        try:
          self.send_latest()
        except (ValueError, TypeError, OSError, RecursionError, http.client.HTTPException):
          self.close()
          with self.lock:
            self.errors += 1
            self.failed = True
        wake.wait(.005 if self.grant else .04)
    finally:
      self.close()
      wake.close()

  def stop(self):
    self.stopping.set()
    self.reset()
    if self.thread.ident is not None:
      self.thread.join(timeout=1.)


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--key', type=Path)
  parser.add_argument('--inline-results', action='store_true', help='Send results on the camera connection')
  parser.add_argument('--legacy-input', action='store_true', help='Use the JSON observer mailbox for A/B tests')
  parser.add_argument('--poll-ms', type=int, choices=(5, 10, 20, 50), default=5)
  args = parser.parse_args()
  os.umask(0o077)
  legacy = DATA / 'link.key'
  path = args.key or (legacy if legacy.is_file() else None)
  Receiver(read_key(path) if path else None, poll_ms=args.poll_ms, direct=not args.legacy_input).run(separate=not args.inline_results)


if __name__ == '__main__':
  main()
