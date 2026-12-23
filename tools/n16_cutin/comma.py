"""Camera and measurement relay, outside modeld, over the existing private USB network."""

from __future__ import annotations

import errno
import json
import math
import os
import shutil
from pathlib import Path
import secrets
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .display_tracks import DisplayLeads, detail_focus
from .radar import RadarRelay
from . import usb_session  # noqa: TID251  Standalone Jetson package.
from .wire import LOCAL_MODELS, host_model, supported, valid_center
from .wire import BINARY_V1, encode_snapshot, AGE_NS, HOLD_REASONS, SCHEMA, N16, MAX_RESULT, MAX_SNAPSHOT, Receipt, atomic, dumps, finite, mac, paired, read_key, verify, source_clock_ns

ROOT = Path('/data/n16-cutin')
OBSERVATION = Path('/dev/shm/n16-cutin-observations.json')
HUD = Path('/dev/shm/n16-cutin-hud.json')
CAPTURE = Path('/dev/shm/n16-cutin-capture.json')
SERVICES = (
  'carState',
  'modelV2',
  'selfdriveState',
  'controlsState',
  'carControl',
  'carOutput',
  'longitudinalPlan',
  'livePose',
  'cameraOdometry',
  'liveCalibration',
  'roadCameraState',
  'wideRoadCameraState',
  'deviceState',
)


def braking_plan(application, now):
  # This is the local application_value, never a request from the detector.
  plan = application.get('selected_plan_ns')
  source = application.get('sourceTimestampNs')
  before, after = application.get('beforeAcceleration'), application.get('afterAcceleration')
  command = application.get('commanded_acceleration')
  if (application.get('applied') is True and application.get('long_active') is True
      and application.get('controller_confirmed') is True
      and type(plan) is int and type(source) is int and 0 < source <= plan <= now
      and now - plan < AGE_NS and finite(before) and finite(after) and after < min(before, -0.01)
      and finite(command) and command < -0.01):
    return plan
  return 0


def timing_record(packet):
  """Keep one real model output, without images, settings, radar or camera grants."""
  if not (packet and packet.get('n16_ready') is True and packet.get('preview_only') is False):
    return None
  required = ('modelV2', 'livePose', 'cameraOdometry', 'selfdriveState')
  try:
    record = {key: {name: packet[key][name] for name in required} for key in ('events', 'valid', 'alive', 'mono')}
    if not all(record['valid'][k] is True and record['alive'][k] is True for k in required):
      return None
    return dict(record, sent=packet['sent'], driving_model=packet['driving_model'])
  except (KeyError, TypeError):
    return None


class Relay:
  def __init__(self, key, clock_ns=source_clock_ns, target=OBSERVATION, control_path=None, parked=lambda: False, hud_path=None):
    self.key, self.clock_ns, self.target = key, clock_ns, Path(target)
    self.inbox = None
    self.active_usb = None
    self.session = secrets.token_hex(16)
    self.receipt = Receipt(self.session, clock_ns)
    self.active_model = None
    self.snapshot = None
    self.snapshot_seq = 0
    self.previous_timing = None
    self.lock = threading.Lock()
    self.published = threading.Condition(self.lock)
    self.application = {}
    self.hud_path = hud_path
    self.approach_ns = 0
    self.last_hud = None
    self.metrics = {}
    self.last_request = ''
    self.return_owner, self.return_seq = None, 0
    self.last_result = None
    self.last_receipt = {}
    self.control_path = Path(control_path) if control_path is not None else None
    self.parked = parked
    self.host_permit = None
    self.enable_floor = 0
    self.camera_floor = 0
    self.settings_ack = {}
    self.dual_capable = False
    self.wide_640 = False
    self.display_until = 0
    self.detail = None
    self.detail_stream = False
    self.center_stream = False
    self.smooth = False
    self.road_stream = False
    self.road_source = None
    self.checkpoint_id = None
    self.dual_camera = False
    if self.control_path is not None:
      try:
        self.dual_camera = self.control_path.with_name('dual-camera').read_bytes() == b'1'
      except OSError:
        pass  # Missing or unreadable option is wide-only.

  @property
  def dual(self):
    return self.dual_camera and self.dual_capable

  def enabled(self):
    return self.control_path is None or self.control_path.is_file() and self.control_path.read_bytes() == b'1'

  def strength(self):
    level = self.control_path.with_name('strength') if self.control_path else None
    return int(level.read_bytes()) if level and level.is_file() else 0

  def configure(self, value):
    if self.control_path is None:
      raise ValueError('Control configuration unavailable')
    if not isinstance(value, dict) or set(value) not in (
      {'id', 'enabled', 'session', 'expected', 'sample_ns'},
      {'id', 'strength', 'session', 'expected'}, {'id', 'dual_camera', 'session', 'expected'}
    ):
      raise ValueError('Invalid control setting')
    setting_id = value['id']
    if not isinstance(setting_id, str) or len(setting_id) != 32:
      raise ValueError('Invalid control setting identity')
    if 'dual_camera' in value:
      dual = value['dual_camera']
      if (type(dual) is not bool or not self.dual_capable or
          value['session'] != self.session or value['expected'] is not self.dual_camera):
        raise ValueError('Stale or invalid camera setting')
      atomic(self.control_path.with_name('dual-camera'), b'1' if dual else b'0')
      self.dual_camera = dual
      self.receipt.issued.clear()
      self.receipt.radar.clear()
      self.receipt.pairs.clear()
      self.camera_floor = self.enable_floor = self.clock_ns()
      self.target.unlink(missing_ok=True)
      self.snapshot = self.previous_timing = None
      self.snapshot_seq += 1
    elif 'enabled' in value:
      enabled = value['enabled']
      sample = value['sample_ns']
      # A queued settings file can outlive the USB connection. Bind requests
      # to our own recent timestamp, session and last confirmed switch state.
      if (type(enabled) is not bool or value['session'] != self.session or value['expected'] is not self.enabled()
          or type(sample) is not int or sample <= 0 or sample < self.enable_floor or not 0 <= self.clock_ns() - sample < 1_000_000_000):
        raise ValueError('Stale or invalid cut-in switch request')
      self.target.unlink(missing_ok=True)
      atomic(self.control_path, b'1' if enabled else b'0')
      self.receipt.issued.clear()
      self.receipt.radar.clear()
      self.receipt.pairs.clear()
      self.enable_floor = self.clock_ns()
    else:
      strength = value['strength']
      if (type(strength) is not int or strength not in (-1, 0, 1) or value['session'] != self.session
          or type(value['expected']) is not int or value['expected'] != self.strength()):
        raise ValueError('Stale or invalid strength setting')
      atomic(self.control_path.with_name('strength'), str(strength).encode())
    self.settings_ack = {'id': setting_id, 'ok': True}

  def publish(self, packet, metrics, application, detail=None):
    with self.lock:
      active = None
      if packet and packet.get('n16_ready') is True and packet.get('preview_only') is not True:
        active = packet.get('driving_model', N16)
        if not supported(active):
          raise ValueError('Invalid active driving model')
      if active != self.active_model:
        # A dropped model, fallback or new owner invalidates outstanding
        # grants, queued messages, lane tracks and previously accepted input.
        if self.active_model is not None or active != self.receipt.model:
          self.reset_session(self.clock_ns(), active or N16)
        self.active_model = active
      if packet is not None or self.snapshot is not None:
        self.snapshot_seq += 1
      # The capture thread can finish a packet after the switch. Do not
      # publish cached pairs or reissue a capture from the previous mode.
      if packet and self.camera_floor:
        cameras = packet.get('cameras', {})
        if cameras.get('wide', {}).get('capture_ns', 0) <= self.camera_floor:
          # A switch retires both images, not new N16 timing. Without this
          # clock the road-only observer would wait forever for wide.
          if packet.get('road_stream') is True and packet.get('mono', {}).get('modelV2', 0) > self.camera_floor:
            packet = dict(packet, cameras={}, dual_camera=self.dual)
          else:
            packet = None
        elif ('road_preview' in cameras and cameras['road_preview'].get('capture_ns', 0) > self.camera_floor
              and (packet.get('road_view') or packet.get('view_paused'))):
          packet = dict(packet, cameras={'wide': cameras['wide'], 'road_preview': cameras['road_preview']}, dual_camera=self.dual)
        elif (not self.dual and not packet.get('road_view')) or cameras.get('road', {}).get('capture_ns', 0) <= self.camera_floor:
          packet = dict(packet, cameras={'wide': cameras['wide']}, dual_camera=self.dual)
        elif not self.dual:
          packet = dict(packet, dual_camera=False)
        if packet and packet.get('road_stream') is True:
          packet = dict(packet, road_floor=self.camera_floor)
      # Only an observer which missed exactly one publication may ask for
      # its health events. Do not retain an extra JPEG or replay its result.
      self.previous_timing = timing_record(self.snapshot) if packet and active else None
      self.snapshot = packet
      self.published.notify_all()
      self.detail = detail
      self.metrics, self.application = metrics, application
      if self.hud_path is None:
        return
      # Braking is a live state. Only the approach notice can outlast a sample.
      if packet and packet.get('n16_ready') is True and packet.get('preview_only') is False:
        events = (self.approach_ns, braking_plan(application, self.clock_ns()))
      else:
        self.approach_ns = 0
        events = (0, 0)
    # Only the camera thread writes this file, outside the exchange lock.
    # The UI ages the original event stamps even if this process stops.
    if events != self.last_hud:
      try:
        if any(events):
          atomic(self.hud_path, dumps({'approach': events[0], 'braking': events[1]}))
        else:
          self.hud_path.unlink(missing_ok=True)
        self.last_hud = events
      except (OSError, ValueError):
        pass

  def reset_session(self, arrived, model):
    self.session = secrets.token_hex(16)
    self.receipt = Receipt(self.session, self.clock_ns, model)
    self.last_request = ''
    self.return_owner, self.return_seq = None, 0
    self.last_result = None
    self.last_receipt = {}
    self.settings_ack = {}
    self.snapshot = self.previous_timing = None
    self.snapshot_seq += 1
    self.approach_ns = 0
    self.display_until = 0
    self.enable_floor = self.camera_floor = arrived
    self.target.unlink(missing_ok=True)
    if self.hud_path is not None:
      self.hud_path.unlink(missing_ok=True)

  def wait_for_publication(self, value, since, arrived):
    # A read-only poll can wait for the next real publication instead of
    # exchanging identical responses. Never wait on a result, notice, setting,
    # independent road JPEG or a parked, stale or transitional session.
    previous = self.snapshot
    if (not previous or not self.active_model or value.get('session') != self.session or self.parked()
        or since != self.snapshot_seq or previous.get('preview_only') is not False
        or not 0.015 <= arrived*1e-9 - previous['sent'] < .065
        or any(value.get(k) is not None for k in ('result', 'settings', 'approach'))):
      return
    if self.road_stream and self.road_source is not None:
      latest = self.road_source.latest_road
      after = value.get('road_after')
      if type(after) is not int or (latest and latest.get('capture_ns', 0) > after):
        return
    # Release the relay lock while asleep. Charge all of this time against
    # the original socket and image deadlines. The publisher never waits.
    # For a paired live stream, stop charging early empty-poll time to
    # the next picture near its expected arrival. The receiver still
    # spaces requests and can send a measurement at any time.
    age = arrived * 1e-9 - previous['sent']
    near = self.road_stream and previous.get('dual_camera') is True and .040 <= age < .060
    self.published.wait(.002 if near else .004)

  def exchange(self, raw, signature, usb=False):
    arrived = self.clock_ns()
    secret = self.key
    if usb:
      secret = self.inbox.current() if self.inbox is not None else None
    if secret is None or len(raw) > MAX_RESULT or not verify(secret, raw, signature):
      raise ValueError('Authentication failed')
    value = json.loads(raw)
    if not isinstance(value, dict):
      raise ValueError('Invalid request container')
    poll = value.get('snapshot', True)
    if type(poll) is not bool:
      raise ValueError('Invalid snapshot request')
    since = value.get('snapshot_since')
    if since is not None and (type(since) is not int or since < 0):
      raise ValueError('Invalid snapshot sequence')
    request_id = value.get('request_id')
    if not isinstance(request_id, str) or len(request_id) != 32:
      raise ValueError('Invalid exchange identity')
    with self.lock:
      if poll and value.get('wait_v1') is True and self.active_usb == (secret if usb else None):
        self.wait_for_publication(value, since, arrived)
      if usb and self.inbox.current() != secret:
        raise ValueError('Expired USB attachment')
      identity = secret if usb else None
      # The camera connection exclusively owns the session, settings and
      # stream negotiation. A second connection may only return a measurement.
      returning = 'return_v1' in value
      if returning:
        number = value.get('return_seq')
        result = value.get('result')
        if (poll or not self.return_owner or value['return_v1'] != self.return_owner
            or self.active_usb != identity or value.get('session') != self.session
            or type(number) is not int or not self.return_seq < number < 2**63
            or not isinstance(result, dict) or result.get('session') != self.session
            or result.get('model') != self.receipt.model or value.get('settings') is not None
            or value.get('approach') is not None):
          raise ValueError('Stale or invalid result channel')
        self.return_seq = number
      if self.active_usb != identity:
        # Invalidate all issued camera grants and queued settings across a cable change.
        self.active_usb = identity
        self.reset_session(arrived, self.receipt.model)
      if request_id == self.last_request:
        raise ValueError('Repeated request')
      self.last_request = request_id
      if poll:
        token = value.get('return_offer')
        if not (isinstance(token, str) and len(token) == 32 and value.get('session') == self.session):
          token = None
        if token != self.return_owner:
          self.return_owner, self.return_seq = token, 0
      if not returning:
        self.dual_capable = value.get('dual_capable') is True
        self.wide_640 = value.get('wide_640') is True and value.get('session') == self.session
      peer = self.dual_capable and value.get('pair_entry') is True and value.get('session') == self.session
      if not returning:
        self.smooth = peer and value.get('road_video') is True
        self.road_stream = self.smooth and value.get('road_stream') is True
      if poll:
        self.center_stream = self.wide_640 and self.road_stream and value.get('center_v1') is True
      if not returning and peer and value.get('road_view') is True:
        if poll:
          self.detail_stream = value.get('detail_v1') is True
        self.display_until = arrived + 1_500_000_000
      setting = value.get('settings')
      if setting is not None and not isinstance(setting, dict):
        raise ValueError('Invalid setting container')
      if setting is not None and setting.get('id') != self.settings_ack.get('id'):
        try:
          self.configure(setting)
        except (OSError, ValueError, TypeError):
          self.settings_ack = {'id': setting.get('id'), 'ok': False, 'error': '콤마 연결과 최신 설정을 확인해 주세요.'}
      parked = bool(self.parked())
      # An authenticated display hint names a previously issued wide frame.
      # Do not consume the receipt or add anything to the planner's input.
      hint = value.get('approach')
      if not parked and isinstance(hint, dict) and value.get('session') == self.session:
        stamp, frame = hint.get('source_ns'), hint.get('frame')
        if (type(stamp) is int and type(frame) is int and self.approach_ns < stamp <= arrived
            and arrived - stamp < AGE_NS and self.receipt.issued.get(stamp) == (frame, 'wide')):
          self.approach_ns = stamp
      enabled = self.enabled()
      can_pair = peer and self.dual and enabled and not parked
      if not can_pair:
        self.receipt.pairs.clear()
      result = value.get('result')
      if result is not None and self.last_result != dumps(result):
        stamp = result.get('source_ns') if isinstance(result, dict) else None
        timed = type(stamp) is int and 0 < stamp <= arrived
        receipt = {
          'source_ns': stamp if timed else None,
          'accepted': False,
          'preview_only': isinstance(result, dict) and result.get('preview_only') is True,
          'ingress_age_ms': (arrived - stamp) * 1e-6 if timed else None,
          'reason': 'invalid_receipt',
        }
        try:
          accepted = self.receipt.accept(result)
          admitted = accepted is not None and enabled and accepted['source_ns'] > self.enable_floor
          hold = result.get('hold')
          if (accepted is None and enabled and not parked and not receipt['preview_only']
              and isinstance(hold, str) and hold in HOLD_REASONS):
            # Atomically revoke any previous measurement. This marker carries
            # neither a source timestamp nor contacts, even for legacy readers.
            try:
              atomic(self.target, dumps({'hold': hold, 'checked_ns': arrived}))
            except OSError:
              self.target.unlink(missing_ok=True)
          elif not admitted:
            self.target.unlink(missing_ok=True)
          else:
            atomic(self.target, dumps(accepted))
          receipt.update(
            accepted=admitted,
            reason='receiving'
            if admitted
            else 'preview_only'
            if receipt['preview_only']
            else 'session_not_armed'
            if not enabled
            else 'observation_unavailable',
          )
          self.last_result = dumps(result)
        except (ValueError, TypeError, KeyError):
          self.target.unlink(missing_ok=True)
        checked = self.clock_ns()
        receipt.update(checked_ns=checked, check_age_ms=(checked - stamp) * 1e-6 if timed else None)
        self.last_receipt = receipt
      now = self.clock_ns()
      packet = self.snapshot if poll else None
      if packet is not None:
        # Never renew the capture timestamp or send a cached camera after a stop.
        if not 0 <= now * 1e-9 - packet['sent'] < 0.2:
          packet = None
      unchanged = packet is not None and value.get('session') == self.session and since == self.snapshot_seq
      if unchanged:
        packet = None
      if packet and packet.get('n16_ready') is True and packet.get('preview_only') is not True:
        # A wide capture remains independently usable if its peer drops out.
        camera = packet.get('cameras', {}).get('wide')
        if camera:
          self.receipt.issue(camera['frame'], camera.get('capture_ns', round(camera['capture_time'] * 1e9)), 'wide')
      if (can_pair and packet and packet.get('n16_ready') is True and packet.get('dual_camera') is True
          and packet.get('preview_only') is False):
        cams = packet.get('cameras', {})
        if paired(cams.get('wide'), cams.get('road')):
          packet = dict(packet, pair_entry=True)
      application = dict(self.application)
      if type(application.get('sampled_ns')) is int and type(application.get('age_ms')) in (int, float):
        application['age_ms'] += max(0, now - application['sampled_ns']) * 1e-6
      reply = {
        'schema': SCHEMA,
        'request_id': request_id,
        'session': self.session,
        'model': self.receipt.model,
        'driving_model': self.active_model,
        'now_ns': now,
        'snapshot': packet,
        'camera_polled': poll,
        'camera_unchanged': unchanged,
        'snapshot_seq': self.snapshot_seq,
        'control_enabled': enabled,
        'live_control': True,
        'strength_limits': True,
        'dual_camera': self.dual_camera,
        'pair_entry_supported': peer,
        'parked': parked,
        'checkpoint_id': None if usb else self.checkpoint_id,
        'settings_ack': self.settings_ack,
        'strength': self.strength(),
        'live_settings': True,
        'hardware': self.metrics,
        'application': application,
        'receipt': dict(self.last_receipt, age_ms=(now - self.last_receipt['checked_ns']) * 1e-6) if self.last_receipt else {},
      }
      if (returning or poll) and self.return_owner:
        reply['return_v1'] = self.return_owner
        if returning:
          reply['return_seq'] = self.return_seq
      # Independent cursor on the existing authenticated poll. Never issue a
      # measurement receipt for this field or wake the observer for video.
      source = self.road_source
      late = None
      if (peer and not poll and value.get('late_road_v1') is True and value.get('road_view') is True
          and value.get('settings') is None and isinstance(result, dict) and since == self.snapshot_seq
          and self.snapshot and self.snapshot.get('dual_camera') is True and self.snapshot.get('road_view') is True
          and self.snapshot.get('road_stream') is True and not self.snapshot.get('view_paused')
          and not self.snapshot.get('cameras', {}).get('road')):
        wide = self.snapshot['cameras'].get('wide')
        if (wide and result.get('session') == self.session and result.get('frame') == wide['frame']
            and result.get('source_ns') == wide['capture_ns'] and 0 <= now * 1e-9 - self.snapshot['sent'] < .035):
          late = wide
      if self.road_stream and (poll or late) and source is not None:
        reply['road_stream'] = True
        after = value.get('road_after', 0)
        paired_road = (packet or {}).get('cameras', {}).get('road')
        if not paired_road and type(after) is int and after >= 0:
          road = source.latest_road
          if (isinstance(road, dict) and type(road.get('capture_ns')) is int
              and max(after, self.camera_floor) < road['capture_ns'] <= now
              and now - road['capture_ns'] < AGE_NS and (poll or paired(late, road))):
            reply['road_frame'] = road
      # The independent display sample cannot authorize an observation or
      # displace either image, the radar scan or model telemetry.
      if (peer and packet and self.detail and value.get('detail_v1') is True and self.road_stream
          and packet.get('dual_camera') and packet.get('cameras', {}).get('road', {}).get('frame') == self.detail['frame']):
        reply['detail_v1'] = self.detail
      if packet and 'center_v1' in packet and not (peer and self.center_stream and not parked
          and packet.get('dual_camera') is True and packet.get('n16_ready') is True and packet.get('preview_only') is False
          and valid_center(packet['center_v1'], packet.get('cameras', {}).get('wide'))):
        packet = packet.copy()
        packet.pop('center_v1')
        reply['snapshot'] = packet
      binary = value.get('binary_v1') is True
      if binary and packet is None and 'road_frame' not in reply:
        # Announce capability while parked without reducing the camera budget.
        reply['binary_v1'] = True
      if (packet and peer and binary and value.get('timing_v1') is True and self.previous_timing
          and since == self.snapshot_seq - 2 and setting is None and packet.get('n16_ready') is True
          and packet.get('preview_only') is False and self.previous_timing['driving_model'] == self.active_model):
        reply['timing_v1'] = dict(self.previous_timing, seq=since + 1)
      # Only a fresh local reading may grant a host update. Never forward
      # a command, path or version supplied by the HTTP client.
      permit = self.host_permit
      if permit and 0 <= now - permit[0] < 160_000_000 and parked == (permit[1] == 'offroad'):
        reply['parallax_park_v1'] = {'mode': permit[1], 'target': permit[2]}
      body = encode_snapshot(reply, binary)
      if len(body) > MAX_SNAPSHOT and packet and 'center_v1' in packet:
        # The native crop is optional, including when a timing record is present.
        packet = packet.copy()
        packet.pop('center_v1')
        reply['snapshot'] = packet
        body = encode_snapshot(reply, binary)
      if len(body) > MAX_SNAPSHOT and 'parallax_park_v1' in reply:
        reply.pop('parallax_park_v1')
        body = encode_snapshot(reply, binary)
      if len(body) > MAX_SNAPSHOT and 'timing_v1' in reply:
        reply.pop('timing_v1')
        body = encode_snapshot(reply, binary)
      if len(body) > MAX_SNAPSHOT and 'detail_v1' in reply:
        reply.pop('detail_v1')
        body = encode_snapshot(reply, binary)
      if len(body) > MAX_SNAPSHOT and packet and 'front_radar_v1' in packet:
        packet = packet.copy()
        packet.pop('front_radar_v1')
        reply['snapshot'] = packet
        body = encode_snapshot(reply, binary)
      if len(body) > MAX_SNAPSHOT and 'road_frame' in reply:
        reply.pop('road_frame')
        body = encode_snapshot(reply, binary)
      if len(body) > MAX_SNAPSHOT and 'road_stream' in reply:
        reply.pop('road_stream')
        body = encode_snapshot(reply, binary)
      if len(body) > MAX_SNAPSHOT and packet and (packet.get('dual_camera') is True or packet.get('road_view') is True
                                                  or packet.get('view_paused') is True):
        # Secondary video must never displace a valid primary in a large snapshot.
        wide = packet.get('cameras', {}).get('wide')
        if wide:
          reply['snapshot'] = dict(packet, cameras={'wide': wide}, pair_entry=False, road_omitted=True)
          body = encode_snapshot(reply, binary)
          if len(body) > MAX_SNAPSHOT:
            # Even the diagnostic marker yields to the original wide budget.
            reply['snapshot'].pop('road_omitted')
            body = encode_snapshot(reply, binary)
      if len(body) > MAX_SNAPSHOT:
        raise ValueError('Camera packet exceeds budget')
      sent = reply['snapshot']
      if sent and 'front_radar_v1' in sent:
        self.receipt.issue_radar(sent.get('cameras', {}).get('wide'), sent['front_radar_v1'])
      if can_pair and sent and sent.get('pair_entry') is True:
        self.receipt.issue_pair(sent['cameras']['wide'], sent['cameras']['road'])
      return body, mac(secret, body)


def application_value(sm):
  now = source_clock_ns()
  if not sm.alive['longitudinalPlan'] or not sm.valid['longitudinalPlan']:
    return {}
  value = sm['longitudinalPlan']
  try:
    a = value.n16Cutin.to_dict()
  except AttributeError:
    return {'supported': False}
  plan_ns = sm.logMonoTime['longitudinalPlan']
  control_fresh = sm.alive['carControl'] and sm.valid['carControl'] and 0 <= now - sm.logMonoTime['carControl'] < 120_000_000
  output_fresh = sm.alive['carOutput'] and sm.valid['carOutput'] and 0 <= now - sm.logMonoTime['carOutput'] < 120_000_000
  selected = (
    sm.alive['controlsState']
    and sm.valid['controlsState']
    and sm['controlsState'].longitudinalPlanMonoTime == plan_ns
    and sm.logMonoTime['carControl'] >= plan_ns
    and sm.logMonoTime['carOutput'] >= plan_ns
  )
  confirmed = control_fresh and output_fresh and selected
  speed = float(sm['carState'].vEgo) * 3.6
  a.update(
    supported=True,
    age_ms=(now - sm.logMonoTime['longitudinalPlan']) * 1e-6,
    sampled_ns=now,
    long_active=control_fresh and sm['carControl'].longActive,
    requested_acceleration=float(sm['carControl'].actuators.accel) if control_fresh else None,
    commanded_acceleration=float(sm['carOutput'].actuatorsOutput.accel) if confirmed else None,
    controller_confirmed=confirmed,
    controller_output_ns=sm.logMonoTime['carOutput'],
    selected_plan_ns=plan_ns,
    plan_source=str(getattr(value, 'longitudinalPlanSource', 'unknown'))[:32],
    vehicle={
      'fresh': sm.alive['carState'] and sm.valid['carState'],
      'age_ms': (now - sm.logMonoTime['carState']) * 1e-6,
      'gear': str(sm['carState'].gearShifter),
      'speed_kph': round(speed, 1) if math.isfinite(speed) else None,
      'steeringAngleDeg': float(sm['carState'].steeringAngleDeg),
      'aEgo': float(sm['carState'].aEgo),
      'gas_pressed': getattr(sm['carState'], 'gasPressed', None),
      'brake_pressed': getattr(sm['carState'], 'brakePressed', None),
    },
  )
  return a


def performance(sm):
  now = source_clock_ns() * 1e-9
  if not sm.alive['deviceState'] or not sm.valid['deviceState'] or not 0 <= now - sm.logMonoTime['deviceState'] * 1e-9 < 5:
    return {}
  value = sm['deviceState']
  cpu = list(value.cpuUsagePercent)
  temperatures = list(value.cpuTempC) + list(value.gpuTempC)
  disk = shutil.disk_usage('/data')
  return {
    'cpu_percent': sum(cpu) / len(cpu) if cpu else None,
    'gpu_percent': value.gpuUsagePercent,
    'ram_percent': value.memoryUsagePercent,
    'temperature_c': max(temperatures, default=None),
    'disk_free_percent': value.freeSpacePercent,
    'disk_total_bytes': disk.total,
    'disk_used_bytes': disk.used,
    'disk_free_bytes': disk.free,
    'sampled_ns': sm.logMonoTime['deviceState'],
  }


def native_ready(link, model, now, expected=N16):
  if not supported(expected) or not isinstance(link, dict):
    return False
  try:
    if not (link.get('state') == 'ready' and link.get('sha256') == host_model(expected)
            and 0 <= now - link['updated'] < 2.0):
      return False
    # The local-only boot never starts JoiningModel. Its completed cereal
    # output, not stale Jetlink model status, identifies the active worker.
    if expected in LOCAL_MODELS:
      peer = link.get('peer')
      return (link.get('transport') == 'usb' and isinstance(peer, dict)
              and peer.get('carrot_host') == 'jetson' and peer.get('backend') == 'trt')
    return (isinstance(model, dict) and model.get('active') is True
            and model.get('sha256') == expected and 0 <= now - model['updated'] < 2.0)
  except (KeyError, TypeError):
    return False


def active_model(now, frame):
  try:
    sha = frame.meta.cutinModelSha256
    if not supported(sha):
      return None
    link = json.loads(Path('/dev/shm/carrot-jetlink.json').read_bytes())
    model = None if sha in LOCAL_MODELS else json.loads(Path('/dev/shm/carrot-jetlink-model.json').read_bytes())
    return sha if native_ready(link, model, now, sha) else None
  except (AttributeError, OSError, ValueError, TypeError):
    return None


def preview_phase(until, now, path=Path('/dev/shm/n16-cutin-preview-phase.json')):
  # Offroad diagnostic only. It aligns camera-only tests with a non-publishing
  # N16 benchmark; preview frames still receive no observation authority.
  try:
    with path.open('rb') as f:
      raw = f.read(1025)
  except FileNotFoundError:
    return None
  except OSError:
    return 0
  try:
    value = json.loads(raw)
    if (
      len(raw) <= 1024
      and value['preview_until'] == until
      and type(value['sequence']) is int
      and value['sequence'] > 0
      and 0 <= now - value['finished_ns'] * 1e-9 < 0.020
    ):
      return value['sequence']
  except (OSError, ValueError, TypeError, KeyError):
    pass
  return 0


def screen_cameras(frames, dual, display, video):
  """Keep only authorized streams. Never put an asynchronous JPEG into a pair."""
  if not video and 'road_preview' in frames:
    frames = {k: v for k, v in frames.items() if k != 'road_preview'}
  if not dual and not display and 'road' in frames:
    # The mode command gates the NEXT capture. This JPEG was already
    # encoded under the preceding grant. Retire it to the screen only.
    frames = dict(frames)
    road = frames.pop('road')
    if video:
      frames['road_preview'] = road
  return frames


class ParkedImages:
  """Avoid parsing the same two JPEGs on each of the parked 5 ms checks."""

  def __init__(self):
    self.tag = self.frames = None
    self.start = 0.

  def read(self, camera):
    try:
      path = camera.path
      st = path.stat()
    except (AttributeError, OSError):
      self.tag = self.frames = None
      return camera.latest
    tag = (path, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    # The publisher replaces the whole file atomically. Its wide capture
    # starts before the file's 'updated' time. Recheck the original reader
    # well before its 300 ms expiry and never advance either timestamp.
    if tag == self.tag and self.frames and 0 <= time.monotonic() - self.start < .075:
      return {name: dict(image) for name, image in self.frames.items()}
    self.tag = self.frames = None
    frames = camera.latest
    start = frames.get('wide', {}).get('time')
    if type(start) in (int, float) and 0 <= time.monotonic() - start < .075:
      self.tag, self.start = tag, start
      self.frames = {name: dict(image) for name, image in frames.items()}
    return frames


def parallax_target():
  """Only the signed Parallax profile frozen for this comma boot, never a pending selection."""
  try:
    from openpilot.common.big_model_catalog import parallax_profile
    from openpilot.selfdrive.modeld.jetlink.startup import RELEASE, selected_release
    profile = parallax_profile()
    if (isinstance(profile, dict) and profile.get('signature') and 'delivery' not in profile
        and profile == selected_release(RELEASE, required=True)):
      return profile['source_commit']
  except Exception:
    pass  # An unavailable optional profile must not prevent camera startup.
  return None


def park_mode(sm, params, onroad, now):
  def fresh(name, limit):
    return sm.valid[name] and sm.alive[name] and 0 <= now - sm.logMonoTime[name] < limit

  if onroad and (not fresh('carState', 150_000_000) or str(sm['carState'].gearShifter) != 'park'):
    return None
  if (not fresh('deviceState', 1_500_000_000) or not fresh('pandaStates', 400_000_000) or not len(sm['pandaStates'])
      or params.get('IsEngaged') is not False or params.get('IsOnroad') is not onroad
      or params.get('IsOffroad') is not (not onroad) or sm['deviceState'].started != onroad
      or params.get('UpdateAvailable') is not False):
    return None
  ignition = any(p.ignitionLine or p.ignitionCan for p in sm['pandaStates'])
  if not onroad:
    return 'offroad' if not ignition and params.get('UpdaterState') == 'idle' else None
  if not ignition or not fresh('selfdriveState', 150_000_000) or not fresh('carControl', 150_000_000):
    return None
  car, drive, control = sm['carState'], sm['selfdriveState'], sm['carControl']
  if (car.canValid and not car.canTimeout and car.standstill and abs(car.vEgo) < .01
      and not drive.enabled and not drive.active and not control.enabled and not control.latActive and not control.longActive):
    return 'park'
  return None


class ParallaxParking:
  """Measure continuous parking locally, including during USB re-enumeration."""
  def __init__(self, target):
    self.target, self.mode, self.start, self.last = target, None, 0, 0

  def sample(self, sm, params, onroad, preview, now):
    if not self.target:
      return None
    try:
      mode = None if preview else park_mode(sm, params, onroad, now)
    except Exception:
      mode = None  # This optional signal must never stop the camera worker.
    if mode != self.mode or not 0 < now - self.last < 250_000_000:
      self.start = now
    self.last, self.mode = now, mode
    if mode and now - self.start >= 5_000_000_000:
      return now, mode, self.target
    return None


def capture_loop(relay, stop):
  from openpilot.cereal import log, messaging
  from openpilot.common.params import Params
  from tools.jetlink.hud_camera import CameraPublisher  # noqa: TID251  Standalone, shared camera worker.

  params = Params()
  # Optional radar must never join the camera health or scheduling gates.
  radar = RadarRelay()
  display_leads = DisplayLeads()
  parking = ParallaxParking(parallax_target())
  sm = messaging.SubMaster([*SERVICES, 'liveTracks', 'radarState', 'pandaStates'], poll='modelV2', ignore_avg_freq=['liveCalibration'])
  camera = None
  camera_dual = False
  detail_mode = center_mode = False
  wide_640 = False
  cache = {}
  last_frame, last_phase = None, None
  next_checkpoint = 0.
  device_snapshot = None
  metrics = {}
  previews = None
  try:
    while not stop.is_set():
      start = time.monotonic()
      sm.update(5)
      start = time.monotonic()
      onroad = params.get_bool('IsOnroad')
      if start >= next_checkpoint:
        from .checkpoint import pinned
        relay.checkpoint_id = (pinned(ROOT) or {}).get('id')
        next_checkpoint = start + 2.
      try:
        until = float(Path('/dev/shm/n16-cutin-preview-until').read_bytes())
        preview_only = not onroad and params.get_bool('IsOffroad') and 0 < until - start <= 60
      except (OSError, ValueError):
        preview_only = False
      relay.host_permit = parking.sample(sm, params, onroad, preview_only, source_clock_ns())
      if not preview_only:
        previews = None
      attached = relay.key is not None or (relay.inbox is not None and relay.inbox.current() is not None)
      if (onroad or preview_only) and attached:
        if camera is not None and camera.process.poll() is not None:
          raise RuntimeError('Independent camera worker stopped')
        requested = relay.dual
        # A screen request is never a pair_entry grant. Keep the actual
        # dual setting and the planner's eligibility checks independent.
        viewing = source_clock_ns() < relay.display_until
        driving = active_model(start, sm['modelV2']) if onroad and sm.alive['modelV2'] and sm.valid['modelV2'] else None
        ready = driving is not None
        if ready:
          radar.update(sm, params, relay.session)
        else:
          radar.clear()
        if ready and requested and viewing:
          display_leads.update(sm)
        else:
          display_leads.clear()
        stream = relay.road_stream and (ready or viewing or requested)
        display = viewing
        video = viewing and relay.smooth
        healthy = False
        if (display or stream) and onroad and not requested:
          model = sm['modelV2']
          healthy = (sm.valid['modelV2'] and sm.alive['modelV2'] and model.frameAge == 0 and
                     0 < model.modelExecutionTime < .050 and model.frameDropPerc < 1.)
          video = video and healthy
          healthy = healthy and model.modelExecutionTime < .045
          display = viewing and healthy
        mode = 'dual' if requested else ('smooth' if relay.smooth else 'display') if display else 'wide'
        if stream:
          # No viewer lease is needed for the one-in-four road sample.
          # Under pressure reduce visible video first and pause background
          # encoding. A real dual-camera request keeps its original cadence.
          if requested:
            mode = 'stream_dual'
          elif display:
            mode = 'stream_live'
          elif viewing or healthy:
            mode = 'stream_low'
        if camera is None:
          camera = CameraPublisher(only_wide=not requested, dual=requested, switchable=True)
          camera_dual = 'dual' if requested else 'wide'
          wide_640 = False
        want_detail = bool(requested and stream and display and onroad and ready and relay.detail_stream)
        want_center = bool(requested and stream and onroad and ready and relay.center_stream)
        if (mode != camera_dual or wide_640 != relay.wide_640 or want_detail != detail_mode or want_center != center_mode):
          detail_mode, center_mode = want_detail, want_center
          wide_640 = relay.wide_640
          if mode.startswith('stream_'):
            camera.set_stream(dual=requested, viewing=mode == 'stream_live', wide_640=wide_640, detail=detail_mode, center=center_mode)
          elif mode in ('display', 'smooth'):
            camera.set_display(wide_640=wide_640, smooth=mode == 'smooth')
          else:
            camera.set_dual(requested, wide_640=wide_640)
          camera_dual = mode
        relay.road_source = camera if mode.startswith('stream_') else None
        # Polling modelV2 every 5 ms must not reread and parse both JPEGs
        # between model completions. Keep the same model-paced publication.
        if ready and onroad and not sm.updated['modelV2']:
          continue
        if preview_only:
          if previews is None:
            previews = ParkedImages()
          images = previews.read(camera)
        else:
          images = camera.latest
        frames = screen_cameras(images, requested, display, video and not stream)
        if stream and not requested and 'road' in frames:
          frames = {k: v for k, v in frames.items() if k == 'wide'}
        wide = frames.get('wide', {})
        if wide and wide.get('width') != (640 if wide_640 else 384):
          if not stream:
            continue
          frames, wide = {}, {}
        frame_tag = (wide.get('frame'), wide.get('capture_ns'))
        if ready and onroad:
          fresh = True
        elif preview_only:
          phase = preview_phase(until, start)
          fresh = frame_tag != last_frame if phase is None else phase > 0 and phase != last_phase
          last_phase = phase
        else:
          fresh = frame_tag != last_frame or relay.active_model is not None
        if not fresh:
          continue
        last_frame = frame_tag
        for name in SERVICES:
          if sm.seen[name] and name != 'deviceState':
            # 20 Hz camera publications frequently share slow services
            # (notably calibration). Reuse only the very same cereal event.
            identity = sm.logMonoTime[name], sm.valid[name]
            if name in cache and cache[name][0] == identity:
              continue
            event = log.Event.new_message(logMonoTime=sm.logMonoTime[name], valid=sm.valid[name])
            setattr(event, name, sm[name])
            cache[name] = identity, event.to_bytes()
        # Capture identity is retained. Views and detections have separate expiry.
        packet = {
          'version': 1,
          'sent': source_clock_ns() * 1e-9,
          'events': {name: value for name, (_, value) in cache.items()},
          'alive': {k: v for k, v in sm.alive.items() if k != 'radarState'},
          'valid': {k: v for k, v in sm.valid.items() if k != 'radarState'},
          'mono': {k: v for k, v in sm.logMonoTime.items() if k != 'radarState'},
          'cameras': frames,
          'dual_camera': requested,
          'road_view': display,
          'road_stream': stream,
          'view_paused': viewing and not display,
          'n16_ready': ready,  # Retained wire name for the timing gate.
          'driving_model': driving,
          'preview_only': preview_only,
        }
        if ready and wide and not preview_only:
          packet['front_radar_v1'] = radar.packet(wide.get('capture_ns'))
          if want_center and (crop := camera.latest_center(wide)):
            packet['center_v1'] = crop
        detail = None
        if want_detail and 'front_radar_v1' in packet:
          try:
            detail = detail_focus(sm, packet['front_radar_v1'], frames, camera, display_leads)
          except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError):
            pass
        # Read disk statistics once per deviceState, not on every model
        # completion. The receiver still ages the original sample stamp.
        device = sm.logMonoTime.get('deviceState'), sm.alive.get('deviceState'), sm.valid.get('deviceState')
        if device != device_snapshot:
          metrics = performance(sm)
          device_snapshot = device
        relay.publish(packet, metrics, application_value(sm), detail)
      else:
        previews = None
        relay.road_source = None
        if camera:
          camera.close()
          camera = None
        radar = RadarRelay()
        cache.clear()
        last_frame, last_phase = None, None
        relay.publish(None, performance(sm), application_value(sm))
        relay.target.unlink(missing_ok=True)
        stop.wait(max(0.01, start + 0.05 - time.monotonic()))
  finally:
    relay.road_source = None
    if camera:
      camera.close()
    relay.target.unlink(missing_ok=True)


def serve(relay, stop, port=7018):
  class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    # Headers and the small result acknowledgement are separate writes.
    # Waiting for a delayed ACK here needlessly blocks the next camera poll.
    disable_nagle_algorithm = True
    # Coalesce the HTTP headers and body, including empty acknowledgements.
    # BaseHTTPRequestHandler flushes once at the end of each request.
    wbufsize = MAX_SNAPSHOT + 2048

    def log_message(self, *_):
      pass

    def do_POST(self):
      self.connection.settimeout(0.35)
      restoring = self.path == '/n16-cutin/checkpoint'
      if self.path != '/n16-cutin/exchange' and not restoring:
        self.send_error(404)
        return
      usb = self.headers.get('X-N16-USB') == '1'
      if (usb and (not usb_session.cable_peer(self.connection) or self.headers.get('Origin'))
          or restoring and (usb or relay.key is None)):
        self.send_error(403)
        return
      if restoring and (self.connection.getsockname()[0] != '192.168.60.1' or
                        not self.client_address[0].startswith('192.168.60.') or self.headers.get('Origin')):
        self.send_error(403)
        return
      try:
        size = int(self.headers.get('Content-Length', '-1'))
        if not 0 < size <= MAX_RESULT or self.headers.get('Transfer-Encoding'):
          raise ValueError('Invalid body size')
        body = self.rfile.read(size)
        if len(body) != size:
          raise ValueError('Truncated request')
        if restoring:
          from . import checkpoint
          result, signature = checkpoint.handle(relay, body, self.headers.get('X-N16-MAC'))
        else:
          result, signature = relay.exchange(body, self.headers.get('X-N16-MAC'), usb=usb)
        self.send_response(200)
        self.send_header('Content-Type', 'application/octet-stream' if result.startswith(BINARY_V1) else 'application/json')
        self.send_header('Content-Length', str(len(result)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-N16-MAC', signature)
        self.end_headers()
        self.wfile.write(result)
      except (OSError, ValueError, TypeError, KeyError):
        self.close_connection = True
        self.send_error(400)

  class Server(ThreadingHTTPServer):
    slots = threading.BoundedSemaphore(2)

    def process_request(self, request, address):
      if not self.slots.acquire(blocking=False):
        request.close()
        return
      try:
        super().process_request(request, address)
      except Exception:
        self.slots.release()
        raise

    def process_request_thread(self, request, address):
      try:
        super().process_request_thread(request, address)
      finally:
        self.slots.release()

  address = '0.0.0.0' if relay.key is not None else usb_session.HOST
  while True:
    try:
      server = Server((address, port), Handler)
      break
    except OSError as exc:
      if exc.errno != errno.EADDRNOTAVAIL:
        raise
      if stop.wait(.25):
        return  # The manager can start us before NCM finishes enumerating.
  server.daemon_threads = True
  server.timeout = 0.2
  try:
    while not stop.is_set():
      if relay.inbox is not None:
        relay.inbox.poll()
      server.handle_request()
  finally:
    server.server_close()


def main():
  import argparse

  parser = argparse.ArgumentParser()
  parser.add_argument('--request-preview-seconds', type=int)
  args = parser.parse_args()
  os.umask(0o077)
  os.nice(10)
  os.sched_setaffinity(0, {0, 1, 2, 3})
  from openpilot.common.params import Params

  params = Params()
  if args.request_preview_seconds is not None:
    if not params.get_bool('IsOffroad') or params.get_bool('IsOnroad') or not 1 <= args.request_preview_seconds <= 60:
      raise ValueError('Preview requires a parked vehicle and a duration up to 60 seconds')
    atomic(Path('/dev/shm/n16-cutin-preview-until'), str(time.monotonic() + args.request_preview_seconds).encode())
    return
  ROOT.mkdir(mode=0o700, exist_ok=True)
  legacy = ROOT / 'link.key'
  relay = Relay(read_key(legacy) if legacy.is_file() else None, control_path=ROOT / 'enabled', hud_path=HUD,
                parked=lambda: params.get_bool('IsOffroad') and not params.get_bool('IsOnroad'))
  relay.inbox = usb_session.Inbox()
  stop = threading.Event()
  for signum in (signal.SIGINT, signal.SIGTERM):
    signal.signal(signum, lambda *_: stop.set())

  def http_worker():
    try:
      serve(relay, stop)
    finally:
      stop.set()

  worker = threading.Thread(target=http_worker, name='n16-cutin-http', daemon=True)
  worker.start()
  try:
    capture_loop(relay, stop)
  finally:
    stop.set()
    worker.join(timeout=1)
    relay.inbox.close()


if __name__ == '__main__':
  main()
