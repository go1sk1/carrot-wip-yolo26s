"""Read-only accounting of target changes at the real control consumers.

These are controller/planner targets, not counterfactual tire forces or braking.
No IO, subscriptions or control decisions run on the control threads here.
"""

import math
from types import SimpleNamespace

from .notice import FRESH_NS, target_notice
from .runtime import MAX_AGE_NS, finite, turn_block_reason

SCHEMA = 'sidevision-control-application-v1'


class ApplicationMetrics:
  def __init__(self, axis):
    self.axis = axis
    self.summary_session = ''
    self.observed = self.active_time = self.peak = 0.0
    self.count = self.active_count = 0
    self.value = {}

  def capture(self, model, cs, now_ns, *, before, after, requested_active, requested_value, active, healthy, dt, unavailable_reason='native_control_inactive'):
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
    elif cs.gasPressed or cs.brakePressed or cs.steeringPressed:
      reason = 'driver_override'
    elif not requested_active:
      reason = request_reason or 'no_request'
    elif turn_reason:
      reason = turn_reason
    elif not (
      track.sourceTimestampNs <= model.timestampEof <= now_ns
      and 0 <= now_ns - track.sourceTimestampNs <= MAX_AGE_NS
      and 0 <= now_ns - track.decisionMonoTime <= MAX_AGE_NS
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
    cutin = self.axis == 'longitudinal' and request_reason == 'confirmed_cutin'
    if changed:
      if self.axis == 'lateral':
        kind = 'steer'
      elif delta > 0:
        kind = 'accelerate' if after > 0 else 'ease_brake'
      elif after >= 0:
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
      'lastCutinMonoTime': int(track.decisionMonoTime) if detected else history.get('lastCutinMonoTime', 0),
    }


class ApplicationCache:
  """Latest published samples; totals were accumulated on the control threads."""

  def __init__(self):
    self.samples = {}
    self.vehicle = None

  def add(self, axis, mono, valid, value):
    self.samples[axis] = (int(mono), bool(valid), value)

  def snapshot(self, now_ns):
    result = {'schema': SCHEMA, 'scope': 'control_targets', 'physical_effect_attributed': False}
    for axis in ('lateral', 'longitudinal'):
      mono, valid, value = self.samples.get(axis, (0, False, {}))
      stamp = value.get('sampleMonoTime', 0)
      fresh = valid and value.get('formatVersion') == 1 and value.get('valid') is True and 0 < stamp <= mono <= now_ns and now_ns - stamp <= FRESH_NS
      result[axis] = {
        'fresh': fresh,
        'age_ms': (now_ns - stamp) / 1e6 if stamp else None,
        'published_mono_ns': mono,
        'sample': value if value.get('formatVersion') == 1 else None,
      }
    result['notice'] = target_notice(now_ns, *(SimpleNamespace(**result[k]['sample']) if result[k]['fresh'] else None
                                              for k in ('lateral', 'longitudinal')))
    result['vehicle'] = self.vehicle
    if self.vehicle:
      result['vehicle'] = {
        **self.vehicle,
        'fresh': self.vehicle['valid'] and 0 <= now_ns - self.vehicle['mono_ns'] <= FRESH_NS,
        'age_ms': (now_ns - self.vehicle['mono_ns']) / 1e6,
      }
    return result
