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
    }
