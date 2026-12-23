"""Viewer-only history of authenticated planner confirmations, never control input."""

from collections import deque
import math


def number(value):
  return type(value) in (float, int) and math.isfinite(value)


class Feedback:
  def __init__(self):
    self.reset(None)

  def reset(self, session):
    self.session = session
    self.previous = None
    self.observed = self.applied = self.peak = 0.0
    self.events = deque(maxlen=8)
    self.detected_ids = set()
    self.plans = deque(maxlen=16)
    self.last_change = None
    self.change_count = 0

  def detection(self, result, at):
    ids = {e['trackId'] for e in result.get('entries', [])} if result and result.get('available') is True else set()
    if ids - self.detected_ids:
      self.events.append({'kind': 'detected', 'at': at, 'frame': result.get('frame')})
    self.detected_ids = ids

  def observe(self, value, at):
    stamp, age = value.get('sampled_ns'), value.get('age_ms')
    before, after = value.get('beforeAcceleration'), value.get('afterAcceleration')
    valid = type(stamp) is int and number(age) and 0 <= age < 200 and value.get('supported') is True and number(before) and number(after)
    if not valid:
      self.previous = None
      return
    using = value.get('applied') is True and value.get('long_active') is True and after < before
    braking = using and number(value.get('commanded_acceleration')) and value['commanded_acceleration'] < -0.01 and after < -0.01
    # The SSD samples at 2 Hz. Keep a short controller-confirmed change,
    # even if the following poll has already selected a different plan.
    selected, output = value.get('selected_plan_ns'), value.get('controller_output_ns')
    if (using and value.get('controller_confirmed') is True and number(value.get('commanded_acceleration'))
        and type(selected) is int and type(output) is int and 0 < selected <= output <= stamp
        and stamp - selected < 200_000_000 and (not self.last_change or selected > self.last_change['plan_ns'])):
      self.change_count += 1
      self.last_change = {'at': at, 'plan_ns': selected, 'output_ns': output, 'before': before, 'after': after,
                          'command': value['commanded_acceleration'], 'session_count': self.change_count,
                          'frame': value.get('frameId'), 'source_ns': value.get('sourceTimestampNs'),
                          'plan_source': value.get('plan_source'), 'reason': value.get('reason')}
    # A recent plan can be correlated to an observer contact only by
    # both its frame and its original exposure, within this session.
    frame, source = value.get('frameId'), value.get('sourceTimestampNs')
    if (type(frame) is int and frame > 0 and type(source) is int and 0 < source <= stamp
        and stamp-source < 400_000_000 and (using or value.get('reason') in (
          'radar_moving_out', 'radar_gap_hold', 'radar_adequate_gap', 'radar_native_stronger',
          'adequate_gap', 'native_stronger', 'expired_at_apply', 'driver_override'))):
      confirmed = value.get('controller_confirmed') is True and number(value.get('commanded_acceleration'))
      record = dict(frame=frame, source_ns=source, applied=using, before=before, after=after, reason=value.get('reason'),
                    plan_ns=value.get('selected_plan_ns'), controller_confirmed=confirmed,
                    output_ns=value.get('controller_output_ns') if confirmed else None,
                    command=value.get('commanded_acceleration') if confirmed else None)
      if self.plans and (frame, source) == (self.plans[-1]['frame'], self.plans[-1]['source_ns']):
        if (using, confirmed) > (self.plans[-1]['applied'], self.plans[-1]['controller_confirmed']):
          self.plans[-1] = record
      else:
        self.plans.append(record)
    if self.previous and stamp > self.previous['stamp']:
      elapsed = (stamp - self.previous['stamp']) * 1e-9
      # Count only adjacent, fresh confirmations; never fill a network gap.
      if elapsed <= 0.12:
        self.observed += elapsed
        if self.previous['using']:
          self.applied += elapsed
    if using:
      self.peak = max(self.peak, before - after)
    if braking and (not self.previous or not self.previous['braking']):
      self.events.append({'kind': 'braking', 'at': at, 'frame': value.get('frameId'), 'acceleration': after})
    if not self.previous or stamp > self.previous['stamp']:
      self.previous = {'stamp': stamp, 'using': using, 'braking': braking}

  def status(self):
    return {
      'session': self.session,
      'scope': 'adjacent authenticated planner confirmations',
      'observed_seconds': self.observed,
      'applied_seconds': self.applied,
      'peak_delta': self.peak,
      'events': list(self.events),
      'plans': list(self.plans),
      **({'last_change': self.last_change} if self.last_change else {}),
    }
