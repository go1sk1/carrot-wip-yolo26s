"""Read-only accounting of target changes at the real control consumers.

These are controller/planner targets, not counterfactual tire forces or braking.
No IO, subscriptions or control decisions run on the control threads here.
"""

import math
import re
from collections import deque
from types import SimpleNamespace

from .notice import FRESH_NS, target_notice
from .runtime import MAX_AGE_NS, driver_override, finite, turn_block_reason

SCHEMA = 'sidevision-control-application-v1'


class ApplicationMetrics:
  def __init__(self, axis):
    self.axis = axis
    self.summary_session = ''
    self.observed = self.active_time = self.peak = 0.0
    self.count = self.active_count = 0
    self.value = {}

  def capture(self, model, cs, now_ns, *, before, after, requested_active, requested_value, active, healthy, dt,
              unavailable_reason='native_control_inactive', brake_lateral=False):
    track = model.sidevisionTrack
    request_reason = (str(track.lateralReason) if self.axis == 'lateral' else '') or str(track.reason)
    session = str(track.sessionId)
    if session and session != self.summary_session:
      self.summary_session = session
      self.observed = self.active_time = self.peak = 0.0
      self.count = self.active_count = 0
      self.value = {}
    previous = self.value
    if previous and previous['sessionId'] and previous['sessionId'] == self.summary_session:
      elapsed = (now_ns - previous['sampleMonoTime']) * 1e-9
      if previous['valid'] and 0 < elapsed <= 0.1:
        self.observed += elapsed
        if previous['applied']:
          self.active_time += elapsed
    valid = all(finite(float(v)) for v in (before, after, requested_value, cs.vEgo)) and 0 < dt <= 0.1
    before, after, speed, request = (float(v) if finite(float(v)) else 0.0 for v in (before, after, cs.vEgo, requested_value))
    delta = after - before
    equivalent = delta * speed * speed if self.axis == 'lateral' else 0.0
    valid = valid and math.isfinite(delta) and math.isfinite(equivalent)
    if not valid:
      delta, equivalent = 0.0, 0.0
    applied = valid and session != '' and abs(delta) > 1e-15
    turn_reason = ''
    if requested_active and not applied and (self.axis == 'lateral' or track.curveSpeedActive):
      curvature = before if self.axis == 'lateral' else model.action.desiredCurvature
      turn_reason = turn_block_reason(model, cs, now_ns, curvature, steering=self.axis == 'lateral')
    if not valid:
      reason = 'invalid_target_sample'
    elif applied:
      reason = 'applied_to_control_target'
    elif not session:
      reason = 'session_not_armed'
    elif not active:
      reason = unavailable_reason
    elif not healthy:
      reason = 'source_checks_failed'
    elif driver_override(cs, steering=self.axis == 'lateral', brake_lateral=brake_lateral):
      reason = 'driver_override'
    elif not requested_active:
      reason = request_reason or 'no_request'
    elif turn_reason:
      reason = turn_reason
    elif not (
      track.sourceTimestampNs <= model.timestampEof <= now_ns
      and 0 <= now_ns - track.sourceTimestampNs < MAX_AGE_NS
      and 0 <= now_ns - track.decisionMonoTime < MAX_AGE_NS
      and now_ns < track.validUntilNs
    ):
      reason = 'stale_request'
    else:
      reason = 'native_limits_or_no_increment'
    if valid and session:
      self.count += 1
      if applied:
        self.active_count += 1
        self.peak = max(self.peak, abs(delta))
    # Capture at the actual consumer rate: a single changed target is shorter
    # than the HUD frame interval and the viewer's USB status polling interval.
    history = previous if session and session == previous.get('sessionId') else {}
    changed = applied and requested_active and active and healthy
    kind = history.get('lastAppliedKind', '')
    turn = history.get('lastAppliedTurnDirection', 0)
    cutin = self.axis == 'longitudinal' and request_reason == 'confirmed_cutin'
    if changed:
      if self.axis == 'lateral':
        kind = 'steer'
        # Save with the post-limit pulse. A later request may describe a new turn.
        turn = getattr(track, 'displayTurnDirection', 0)
      elif delta > 0:
        kind = 'accelerate' if after > 0 else 'ease_brake'
      elif after >= 0:
        # Retain the cause with the applied sample. A subsequent poll may
        # already carry a different request or an independent lane entry.
        if request_reason in ('cutin_approach', 'confirmed_cutin'):
          kind = 'cutin_ease_accel'
        elif request_reason == 'curve_speed':
          kind = 'curve_ease_accel'
        else:
          kind = 'ease_accel'
      else:
        kind = 'cutin_brake' if cutin else 'brake'
    detected = (cutin and session and requested_active and valid and healthy and
                0 < track.sourceTimestampNs <= track.decisionMonoTime < track.validUntilNs and track.decisionMonoTime <= now_ns)
    self.value = {
      'formatVersion': 1,
      'scope': 'lateral_target_after_curvature_limit' if self.axis == 'lateral' else 'longitudinal_target',
      'sessionId': session,
      'summarySessionId': self.summary_session,
      'sampleMonoTime': now_ns,
      'modelFrameId': int(model.frameId),
      'modelTimestampNs': int(model.timestampEof),
      'sourceFrameId': int(track.sourceFrameId),
      'sourceTimestampNs': int(track.sourceTimestampNs),
      'decisionMonoTime': int(track.decisionMonoTime),
      'requested': bool(requested_active),
      'requestedValue': request,
      'valid': bool(valid),
      'nativeValue': before,
      'finalValue': after,
      'deltaValue': delta,
      'applied': bool(applied),
      'reason': reason,
      'requestReason': request_reason,
      'speedMps': speed,
      'lateralAccelerationDelta': equivalent,
      'sampleCount': self.count,
      'appliedSampleCount': self.active_count,
      'observedSeconds': self.observed,
      'appliedSeconds': self.active_time,
      'peakAbsDelta': self.peak,
      'nativeControlActive': bool(active),
      'sourceHealthy': bool(healthy),
      'lastAppliedMonoTime': now_ns if changed else history.get('lastAppliedMonoTime', 0),
      'lastAppliedSourceNs': int(track.sourceTimestampNs) if changed else history.get('lastAppliedSourceNs', 0),
      'lastAppliedKind': kind,
      'lastAppliedTurnDirection': turn,
      'lastCutinMonoTime': int(track.decisionMonoTime) if detected else history.get('lastCutinMonoTime', 0),
    }


class ApplicationCache:
  """Latest published samples; totals were accumulated on the control threads."""

  def __init__(self):
    self.samples = {}
    self.vehicle = None
    self.handoffs = deque(maxlen=8)
    self.pose_faults = deque(maxlen=8)
    self.can_faults = deque(maxlen=8)
    self._can_state = {}
    self._can_healthy = {}
    self._models = deque(maxlen=8)
    self.lane_changes = deque(maxlen=12)
    self._last_lane_ns = 0
    self._pending_odometry = None
    self.event_faults = deque(maxlen=12)
    self._previous_state = None
    self.health = {}

  def observe_lane(self, mono, valid, meta):
    # Use publication time, not camera exposure time or diagnostic poll time.
    if mono <= self._last_lane_ns:
      return
    gap = mono-self._last_lane_ns > 250_000_000
    self._last_lane_ns = mono
    phase = str(meta.laneChangeState) if valid else 'unknown'
    if phase not in ('preLaneChange', 'laneChangeStarting', 'laneChangeFinishing'):
      phase = 'off' if phase == 'off' else 'unknown'
      if not self.lane_changes or self.lane_changes[-1]['phase'] in ('off', 'unknown'):
        return
      direction, atc = 'none', False
    else:
      direction = str(meta.laneChangeDirection)
      if direction not in ('left', 'right'):
        direction = 'none'
      atc = phase != 'preLaneChange' and bool(meta.atcLaneChange)
    if self.lane_changes and not gap:
      last = self.lane_changes[-1]
      if (last['phase'], last['direction'], last['atc']) == (phase, direction, atc):
        last['mono_ns'] = mono
        return
    self.lane_changes.append({'start_ns': mono, 'mono_ns': mono, 'phase': phase, 'direction': direction, 'atc': atc})

  def observe_model(self, value, valid):
    """Keep scalar timing only. A subscriber gap is not proof of a camera drop."""
    key = int(value.frameId), int(value.timestampEof)
    duration, drop = float(value.modelExecutionTime), float(value.frameDropPerc)
    if key[1] <= 0 or not (0 < duration <= 5 and 0 <= drop <= 100):
      return
    if self._models and key[1] <= self._models[-1][0][1]:
      return
    data = {'model_ms': round(duration * 1000, 2), 'model_valid': bool(valid),
            'model_drop_percent': round(drop, 4), 'model_frame_age': int(value.frameAge)}
    if self._models:
      (fid, eof), previous = self._models[-1]
      if fid < key[0] and key[1] - eof <= 500_000_000:
        data.update(previous_model_frame_id=fid, previous_model_ms=previous['model_ms'],
                    model_eof_interval_ms=round((key[1] - eof) / 1e6, 2))
    self._models.append((key, data))
    if self._pending_odometry and self._pending_odometry[0] == key:
      self._pending_odometry[1].update(data)
      self._pending_odometry = None

  def _observe_can(self, source, mono, valid, *, radar=None, **flags):
    if mono <= 0:
      return
    previous = self._can_state.get(source)
    if previous and mono <= previous[0]:
      return
    self._can_state[source] = (mono, flags)
    fault = flags.get('timeout') or flags.get('can_valid') is False or flags.get('radar_can_error')
    if valid and not fault:
      self._can_healthy[source] = mono
    if fault and (not previous or previous[1] != flags or mono - previous[0] > 500_000_000):
      # Subscriber intervals only, not CAN bus timing. Never infer a fault
      # from a gap, or use a future sample from another service.
      event = dict(source=source, mono_ns=int(mono), valid=bool(valid), **flags)
      other = 'radarState' if source == 'carState' else 'carState'
      samples = (('previous_sample_ms', previous[0] if previous else None),
                 ('last_healthy_ms', self._can_healthy.get(source)), ('peer_healthy_ms', self._can_healthy.get(other)))
      for name, at in samples:
        if at and 0 <= mono - at <= 10_000_000_000:
          event[name] = round((mono - at)/1e6, 2)
      # These are the inputs radard reports using. They can differ from
      # the web subscriber's last healthy sample, especially under load.
      if radar is not None:
        for name, field in (('radar_car_age_ms', 'carStateMonoTime'), ('radar_model_age_ms', 'mdMonoTime')):
          stamp = getattr(radar, field, 0)
          if type(stamp) is int and stamp > 0 and 0 <= mono - stamp <= 10_000_000_000:
            event[name] = round((mono-stamp)/1e6, 2)
      self.can_faults.append(event)

  def observe_car(self, mono, valid, can_valid, timeout):
    can_valid, timeout = bool(can_valid), bool(timeout)
    self.health['can'] = {'mono_ns': int(mono), 'valid': bool(valid),
                          'can_valid': can_valid, 'timeout': timeout}
    self._observe_can('carState', mono, valid, can_valid=can_valid, timeout=timeout)

  def observe_health(self, service, mono, valid, value):
    """Optional telemetry only, never used for eligibility or control decisions."""
    if service == 'selfdriveState':
      self.observe_selfdrive(mono, valid, value)
    elif service == 'carState':
      self.observe_car(mono, valid, value.canValid, value.canTimeout)
    elif service == 'radarState':
      self._observe_can('radarState', mono, valid, radar=value, radar_can_error=bool(value.radarErrors.canError))
    elif service in ('cameraOdometry', 'livePose'):
      # A bad estimate can recover before the next status poll. Keep the
      # observed flags, without attributing missing subscriber frames to a camera.
      name = 'odometry' if service == 'cameraOdometry' else 'pose'
      previous = self.health.get(name)
      if not mono or (previous and mono <= previous['mono_ns']):
        return
      sample = {'mono_ns': int(mono), 'valid': bool(valid)}
      if name == 'odometry':
        sample.update(frame_id=int(value.frameId))
      else:
        sample.update(inputs_ok=bool(value.inputsOK), sensors_ok=bool(value.sensorsOK),
                      posenet_ok=bool(value.posenetOK))
      self.health[name] = sample
      flags = ('valid', 'inputs_ok', 'sensors_ok', 'posenet_ok')
      if not all(sample.get(k, True) for k in flags) and (
          not previous or any(previous.get(k) != sample.get(k) for k in flags) or mono - previous['mono_ns'] > 500_000_000):
        fault = dict(source=name, **sample)
        self.pose_faults.append(fault)
        if name == 'odometry':
          # modelV2 and cameraOdometry arrive on separate sockets in either
          # order. Neither a nearby frame nor a reused frame ID is a match.
          key = sample['frame_id'], int(value.timestampEof)
          self._pending_odometry = None
          for identity, data in reversed(self._models):
            if identity == key:
              fault.update(data)
              break
          else:
            if key[1] > 0:
              self._pending_odometry = (key, fault)
    elif service == 'onroadEvents':
      # Only schema enum names, never raw vehicle identifiers or HUD text.
      codes = []
      for item in value:
        for flag in ('immediateDisable', 'softDisable', 'userDisable', 'noEntry', 'warning', 'permanent'):
          if getattr(item, flag):
            codes.append(f'{item.name}/{flag}')
            break
        if len(codes) >= 8:
          break
      # Several events can coincide while the display shows only one alert.
      previous = self.health.get('events')
      if previous and mono <= previous['mono_ns']:
        return
      self.health['events'] = {'mono_ns': int(mono), 'valid': bool(valid), 'codes': codes}
      faults = [c for c in codes if c.endswith(('/immediateDisable', '/softDisable', '/userDisable'))
                or c.startswith(('driverDistracted', 'driverUnresponsive'))]
      if valid and faults and (not previous or not previous['valid'] or previous['codes'] != codes):
        self.event_faults.append({'mono_ns': int(mono), 'codes': faults[:4]})

  def observe_selfdrive(self, mono, valid, state):
    """Keep the actual alert code, independently of optional camera receipts."""
    if not valid or not mono:
      self._previous_state = None
      self.health.pop('selfdrive', None)
      return
    enabled = bool(state.enabled)
    status = str(state.alertStatus)
    critical = status == 'critical'
    soft = str(state.state) == 'softDisabling'
    code = str(state.alertType)
    # Never export free-form HUD text, which can contain private information.
    if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}/[A-Za-z]{1,32}', code):
      code = ''
    previous = self._previous_state
    if previous and mono <= previous[0]:
      return
    self._previous_state = (mono, enabled, critical, soft, code)
    self.health['selfdrive'] = {'mono_ns': int(mono), 'valid': True, 'enabled': enabled, 'active': bool(state.active),
                                'state': str(state.state), 'alert_status': status, 'alert_type': code}
    continuous = previous is not None and mono - previous[0] <= 500_000_000
    disabled = continuous and previous[1] and not enabled
    # A brief fault can recover before this subscriber sees softDisabling.
    # Keep the displayed prompt once, without inventing a state transition.
    prompt = status == 'userPrompt' and code.endswith('/softDisable')
    new_prompt = prompt and (not continuous or previous[4] != code)
    new_handoff = (critical or soft) and (not continuous or previous[2:] != (critical, soft, code))
    if not (disabled or new_prompt or new_handoff):
      return
    self.handoffs.append({'mono_ns': int(mono), 'enabled': enabled, 'disabled': disabled,
                          'critical': critical, 'soft_disabling': soft, 'alert_type': code})

  def add(self, axis, mono, valid, value):
    self.samples[axis] = (int(mono), bool(valid), value)

  def health_snapshot(self, now_ns):
    result = {}
    for key, item in self.health.items():
      elapsed = now_ns - item['mono_ns']
      if 0 <= elapsed <= 10_000_000_000:
        limit = 2_500_000_000 if key == 'events' else FRESH_NS
        result[key] = dict(item, age_ms=round(elapsed/1e6, 1), fresh=item['valid'] and elapsed <= limit)
    lanes = [dict(item, age_ms=round((now_ns-item['mono_ns'])/1e6, 1)) for item in self.lane_changes
             if 0 <= now_ns-item['mono_ns'] <= 600_000_000_000]
    if lanes:
      result['recent_lane_changes'] = lanes
    history = [dict(item, age_ms=(now_ns-item['mono_ns'])/1e6) for item in self.handoffs
               if 0 <= now_ns-item['mono_ns'] <= 600_000_000_000]
    if history:
      result['recent_handoffs'] = history
    faults = [dict(item, age_ms=round((now_ns-item['mono_ns'])/1e6, 1)) for item in self.pose_faults
              if 0 <= now_ns-item['mono_ns'] <= 600_000_000_000]
    if faults:
      result['recent_pose_faults'] = faults
    can_faults = [dict(item, age_ms=round((now_ns-item['mono_ns'])/1e6, 1)) for item in self.can_faults
                  if 0 <= now_ns-item['mono_ns'] <= 600_000_000_000]
    if can_faults:
      result['recent_can_faults'] = can_faults
    events = [dict(item, age_ms=round((now_ns-item['mono_ns'])/1e6, 1)) for item in self.event_faults
              if 0 <= now_ns-item['mono_ns'] <= 600_000_000_000]
    if events:
      result['recent_events'] = events
    return result

  def snapshot(self, now_ns):
    result = {'schema': SCHEMA, 'scope': 'control_targets', 'physical_effect_attributed': False}
    for axis in ('lateral', 'longitudinal'):
      mono, valid, value = self.samples.get(axis, (0, False, {}))
      # The collector and status_data share a single loop. Serialize only
      # the newest immutable cereal reader at poll time, not every control tick.
      if not isinstance(value, dict):
        value = value.to_dict()
      stamp = value.get('sampleMonoTime', 0)
      fresh = valid and value.get('formatVersion') == 1 and value.get('valid') is True and 0 < stamp <= mono <= now_ns and now_ns - stamp <= FRESH_NS
      result[axis] = {
        'fresh': fresh,
        'age_ms': (now_ns - stamp) / 1e6 if stamp else None,
        'published_mono_ns': mono,
        'sample': value if value.get('formatVersion') == 1 else None,
      }
    result['notice'] = target_notice(now_ns, *(SimpleNamespace(**result[k]['sample']) if result[k]['fresh'] else None
                                              for k in ('lateral', 'longitudinal')), for_viewer=True)
    result['vehicle'] = self.vehicle
    if self.vehicle:
      result['vehicle'] = {
        **self.vehicle,
        'fresh': self.vehicle['valid'] and 0 <= now_ns - self.vehicle['mono_ns'] <= FRESH_NS,
        'age_ms': (now_ns - self.vehicle['mono_ns']) / 1e6,
      }
    return result
