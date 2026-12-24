"""Map the preserved viewer's controls to the authenticated measurement connection."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import secrets
import time

from . import network
from .snapshot import screen_timing
from .wire import MODEL_NAMES, atomic, dumps, supported


def connection_diagnostic(link):
  """Describe a failed exchange without exporting names, addresses or credentials."""
  if link.get('connected') is True:
    return {}
  now = time.monotonic()
  ncm = 'unknown'
  try:
    with network.STATUS.open('rb') as stream:
      status = json.loads(stream.read(2048))
    if isinstance(status, dict) and 0 <= now - status['updated'] < 2 and status['state'] in ('configured', 'waiting'):
      ncm = status['state']
  except (OSError, ValueError, KeyError, TypeError, RecursionError):
    pass
  stage = link.get('failure_stage')
  if stage not in ('session_wait', 'timeout', 'service_refused', 'response_rejected', 'response_format', 'camera_packet', 'exchange'):
    stage = 'exchange' if link.get('state') == 'connecting' else 'receiver_wait'
  last = link.get('last_reply')
  age = round(now - last, 1) if type(last) in (int, float) and 0 <= last <= now else None
  count = link.get('failures')
  return {'usb_network': ncm, 'stage': stage, 'last_success_s_ago': age,
          'consecutive_failures': count if type(count) is int and count >= 0 else None}


def settings_editable(link):
  return (link.get('connected') is True and link.get('live_settings') is True
          and isinstance(link.get('session'), str) and len(link['session']) == 32
          and 0 <= time.monotonic() - link.get('updated', -10.) < 0.3)


def control_editable(link):
  return (settings_editable(link) and type(link.get('control_sample_ns')) is int
          and link['control_sample_ns'] > 0 and type(link.get('control_enabled')) is bool)


def radar_status(observer, link):
  """Summarize the observer and authenticated planner separately, for display only."""
  session, model = link.get('session'), link.get('driving_model')
  history = observer.get('radar_history')
  now = time.monotonic()
  if (not session or link.get('connected') is not True or not supported(model) or link.get('parked') is True
      or not isinstance(history, dict) or history.get('session') != session or history.get('model') != model):
    return {}
  try:
    updated = link['updated']
    elapsed = now - history['updated']
    if not 0 <= now - updated < .35 or not 0 <= elapsed < 2.:
      return {}
    counts = history['counts']
    sample = history['sample']
    accepted = ('ok', 'no_tracks', 'no_points')
    corrections = ('refined', 'moving_out')
    matched = (*corrections, 'matched', 'agrees')
    stage = 'waiting'
    if (elapsed < .35 and history['state'] in accepted and type(sample['scan_ns']) is int and sample['scan_ns'] > 0
        and 0 <= sample['age_ms'] <= 90):
      # The journal bounds the sample to three rows. Prefer the complete
      # result for this same scan when more vehicles are visible.
      current = observer.get('current') or {}
      radar = current.get('radar') or {}
      if current.get('frame') == history['frame'] and radar.get('scan_ns') == sample['scan_ns']:
        sample = radar
      decisions = {m['decision'] for m in sample['matches']}
      stage = ('corrected' if decisions.intersection(corrections) else
               'matched' if decisions.intersection(matched) else 'receiving')
    result = dict(stage=stage, state=history['state'], age_ms=round(elapsed * 1000),
                  received_frames=sum(counts.get(k, 0) for k in accepted),
                  matches=sum(counts.get(k, 0) for k in matched),
                  corrections=sum(counts.get(k, 0) for k in corrections))
    feedback = link.get('feedback') or {}
    if feedback.get('session') != session:
      return result
    # A match (or even a correction sent to the comma) is not proof of use.
    # A camera-only fallback can have the exact same frame and exposure.
    contacts = {(e['frame'], e['source_ns']) for e in history['recent'] if e['state'] == 'ok'}
    for plan in reversed(feedback.get('plans', ())):
      if ((plan['frame'], plan['source_ns']) not in contacts or plan.get('reason') not in (
          'radar_gap_brake', 'radar_gap_hold', 'radar_moving_out', 'radar_confirmed_cutin',
          'radar_adequate_gap', 'radar_native_stronger')):
        continue
      age = (link['peer_ns'] - plan['source_ns']) * 1e-6 + (now - updated) * 1000
      if 0 <= age < 1500:
        result['recent_plan'] = dict(frame=plan['frame'], reason=plan['reason'], age_ms=round(age),
                                     applied=plan.get('applied') is True, controller_confirmed=plan.get('controller_confirmed') is True)
      break
    return result
  except (AttributeError, TypeError, KeyError, ValueError, OverflowError):
    return {}


class Bridge:
  cutin_managed = True

  def __init__(self, legacy, read, root):
    self.legacy, self.read, self.root = legacy, read, Path(root)
    self.setting_lock = asyncio.Lock()

  def __getattr__(self, name):
    return getattr(self.legacy, name)

  def link(self):
    value = self.read('link.json')
    if not 0 <= time.monotonic() - value.get('updated', -10.0) < 2.0:
      return {}
    return value

  def input_diagnostics(self):
    # The retired camera collector cannot describe the new USB stream.
    link = self.link()
    status = self.read('status.json')
    age = time.monotonic() - status.get('updated', -10.)
    stamp = link.get('video_at')
    age_ms = (time.monotonic() - stamp) * 1000 if type(stamp) in (float, int) else None
    samples = link.get('video_frames', 0)
    model = link.get('driving_model') if link.get('connected') is True else None
    # Receiver counters include background time. Report actual page draws
    # separately, only from a recent, validated sample of this session.
    draws = {}
    page = self.read('screen-timing.json') or {}
    if (isinstance(page, dict) and link.get('connected') is True and page.get('session') == link.get('session')
        and type(page.get('updated')) in (int, float) and 0 <= time.monotonic() - page['updated'] < 2):
      sample = screen_timing(page.get('values'), link.get('session'))
      if sample and 'road' in sample and sample['sample_ms'] - sample['road'][1] < 2000:
        _, _, count, gaps, peak = sample['road']
        draws = dict(images=count, exact=sample['road_exact'][2] if 'road_exact' in sample else 0,
                     gaps_100ms=gaps, max_gap_ms=peak)
    health = status.get('health_holds', {})
    holds = {}
    if (supported(model) and 0 <= age < 2 and isinstance(health, dict) and health.get('model') == model
        and isinstance(health.get('samples'), dict)
        and link.get('session') and health.get('session') == link['session']):
      now = time.monotonic()
      for kind in ('odometry', 'pose', 'timing', 'location_alert', 'location_alert_enabled', 'camera_stale', 'decode_late'):
        sample = health['samples'].get(kind)
        if (isinstance(sample, dict) and type(sample.get('at')) in (int, float) and 0 <= now - sample['at'] < 300
            and all(v is None or type(v) in (bool, int, float) for v in sample.values())):
          item = dict(sample)
          item['age_ms'] = round((now - item.pop('at')) * 1000, 1)
          holds[kind] = item
    return {
      'schema': 1, 'samples': samples,
      'camera_cadence': {'samples': samples, 'age_ms': age_ms},
      'n16': {'connected': link.get('connected') is True, 'receiver': link.get('state'),
              'connection': connection_diagnostic(link),
              'model_name': MODEL_NAMES[model] if supported(model) else None, 'recent_health_holds': holds,
              'packets': link.get('received'), 'reconnects': link.get('reconnects'),
              'wide_video': link.get('wide_video', {}),
              'road_video': link.get('road_video', {}),
              'road_draws': draws,
              'radar': radar_status(status, link),
              'road_stream': link.get('road_stream') is True,
              'engine_ready': 0 <= age < 2 and status.get('engine_ready') is True,
              'observer': status.get('state') if 0 <= age < 2 else 'stopped',
              'counts': status.get('counts', {}) if 0 <= age < 2 else {}},
    }

  def status(self):
    value = self.legacy.status()
    link = self.link()
    live = link.get('connected') is True
    native = link.get('application', {})
    age = native.get('age_ms', 10000.0)
    if type(age) not in (int, float):
      age = 10000.0
    age += (time.monotonic() - link.get('updated', time.monotonic())) * 1000 + link.get('roundtrip_ms', 0.0)
    before, after = native.get('beforeAcceleration'), native.get('afterAcceleration')
    numbers = all(type(v) in (int, float) and math.isfinite(v) for v in (before, after))
    available = live and 0 <= age < 200.0 and native.get('supported') is True and numbers
    source = native.get('sourceTimestampNs')
    applied = (
      available and native.get('applied') is True and native.get('long_active') is True and after < before
      and type(source) is int and source > 0
    )
    levels = {'steering': 0, 'curve': 0, 'cutin': link.get('strength', 0), 'entry': True, 'sensitivity': 0, 'side_percent': 25}
    strength = {
      'available': live,
      'binding': link.get('session'),
      'levels': levels,
      'saved': levels,
      'session': levels,
      'editable': settings_editable(link),
      'editable_axes': ['cutin'],
      'entry_supported': True,
    }
    value.update(
      supported=True,
      connected=live,
      paired=live,
      armed=live and link.get('control_enabled') is True,
      session_id=link.get('session'),
      manual_session=True,
      automatic={'enabled': link.get('control_enabled') is True, 'editable': control_editable(link),
                 'phase': 'active' if live else 'waiting_connection', 'error': ''},
      strength=strength,
      control_request=applied,
      lateral_request=False,
      longitudinal_request=applied,
      error='',
    )
    feedback = link.get('feedback', {})
    receipt = link.get('receipt', {})
    receipt_age = receipt.get('age_ms', 10000)
    if type(receipt_age) not in (int, float):
      receipt_age = 10000
    receipt_age += (time.monotonic() - link.get('updated', time.monotonic())) * 1000 + link.get('roundtrip_ms', 0.0)
    input_value = dict(
      receipt,
      fresh=live and 0 <= receipt_age < 200,
      age_ms=receipt_age,
      source_age_ms=receipt.get('check_age_ms'),
      accepted=None if receipt.get('preview_only') else receipt.get('accepted'),
      transport='http',
      round_trip_ms=link.get('roundtrip_ms'),
    )
    sample = {
      'formatVersion': 1,
      'valid': available,
      'scope': 'longitudinal_target',
      'nativeValue': before,
      'finalValue': after,
      'deltaValue': after - before if numbers else None,
      'applied': bool(applied),
      'requested': bool(applied),
      'reason': 'applied_to_control_target' if applied else 'native_control_inactive' if native.get('long_active') is not True else 'no_request',
      'sessionId': link.get('session'),
      'summarySessionId': feedback.get('session'),
      'observedSeconds': feedback.get('observed_seconds'),
      'appliedSeconds': feedback.get('applied_seconds'),
      'peakAbsDelta': feedback.get('peak_delta'),
    }
    value['application'] = {
      'schema': 'sidevision-control-application-v1',
      'available': available,
      'armed': value['armed'],
      'session_id': link.get('session'),
      'n16_cutin': native,
      'longitudinal': {'fresh': available, 'age_ms': age, 'sample': sample},
      'input': input_value,
      'vehicle': native.get('vehicle', {}),
    }
    command = native.get('commanded_acceleration')
    if applied and after < -0.01 and type(command) in (int, float) and math.isfinite(command) and command < -0.01:
      value['application']['notice'] = {'session_id': link.get('session'), 'label': '끼어들기 감속', 'age_ms': age}
    return value

  async def set_dual_camera(self, value):
    if (not isinstance(value, dict) or set(value) != {'enabled', 'expected', 'binding'}
        or type(value['enabled']) is not bool or type(value['expected']) is not bool):
      raise ValueError('카메라 설정값을 확인해 주세요.')
    link = self.link()
    if not (settings_editable(link) and link.get('dual_supported') is True
            and value['binding'] == link['session'] and value['expected'] is link.get('dual_camera')):
      raise ValueError('콤마 연결과 현재 설정을 확인해 주세요.')
    await self.send_setting({'dual_camera': value['enabled'], 'session': value['binding'], 'expected': value['expected']})
    saved = self.link()
    if saved.get('session') != value['binding'] or saved.get('dual_camera') is not value['enabled']:
      raise ValueError('카메라 설정을 다시 확인해 주세요.')

  async def send_setting(self, setting):
    if self.setting_lock.locked():
      raise ValueError('앞선 설정을 저장한 뒤 다시 시도해 주세요.')
    async with self.setting_lock:
      return await self._send_setting(setting)

  async def _send_setting(self, setting):
    command = dict(id=secrets.token_hex(16), **setting)
    atomic(self.root / 'settings.json', dumps(command))
    for _ in range(45):
      await asyncio.sleep(0.08)
      ack = self.link().get('settings_ack', {})
      if ack.get('id') == command['id']:
        if not ack.get('ok'):
          raise ValueError(ack.get('error', '설정 반영 실패'))
        return self.status()
    raise ValueError('콤마가 설정을 확인하지 못했습니다')

  async def command(self, action):
    if action == 'pair':
      if not self.link().get('connected'):
        raise ValueError('콤마 연결 대기 중입니다')
      return self.status()
    if action in ('arm', 'disarm'):
      return await self.set_automatic(action == 'arm')
    raise ValueError('지원하지 않는 요청입니다')

  async def set_automatic(self, enabled):
    link = self.link()
    if type(enabled) is not bool or not control_editable(link):
      raise ValueError('콤마 연결과 최신 설정을 확인해 주세요.')
    if enabled is link['control_enabled']:
      return self.status()
    saved = await self.send_setting({'enabled': enabled, 'session': link['session'],
                                     'expected': link['control_enabled'], 'sample_ns': link['control_sample_ns']})
    if saved.get('session_id') != link['session'] or not saved.get('connected') or saved.get('armed') is not enabled:
      raise ValueError('끼어들기 감속 설정을 다시 확인해 주세요.')
    return saved

  async def set_strength(self, binding, expected, levels):
    current = self.status().get('strength') or {}
    if (not current.get('editable') or binding != current.get('binding') or expected != current.get('levels')
        or not isinstance(levels, dict) or set(levels) != set(current['levels'])):
      raise ValueError('최신 설정을 다시 읽어 주세요')
    level = levels.get('cutin')
    if type(level) is not int or level not in (-1, 0, 1):
      raise ValueError('잘못된 끼어들기 감속 강도입니다')
    if any(levels.get(k) != current['levels'].get(k) for k in ('steering', 'curve', 'entry', 'sensitivity', 'side_percent')):
      raise ValueError('이 구성에서는 끼어들기 감속 강도를 조절합니다. 조향과 커브 판단은 주행 모델이 처리합니다.')
    return await self.send_setting({'strength': level, 'session': binding, 'expected': current['levels']['cutin']})
