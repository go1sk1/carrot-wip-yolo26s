"""Shared cut-in response for the native planner and observation replay.

Pure calculation only. This module cannot publish to the vehicle.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

MAX_AGE_NS = 200_000_000


def changing_course(left, right, state, yaw, steering):
  """The observer and the current planner tick must both grant straight-ahead travel."""
  return (left is not False or right is not False or state != 'off'
          or not abs(yaw) < .14 or not abs(steering) < 20.)


@dataclass(frozen=True)
class CutinProfile:
  rate: float  # Acceleration reduction per second (m/s³).
  limit: float  # Most negative target requested by this feature (m/s²).


PROFILES = {
  -1: CutinProfile(rate=0.4, limit=-0.4),
  0: CutinProfile(rate=0.5, limit=-0.5),
  1: CutinProfile(rate=0.6, limit=-0.6),
}


def finite(value):
  return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class Motion:
  speed: float
  accel: float
  native: float | None
  follow: float | None
  active: bool
  override: bool
  gear: str
  healthy: bool
  comfort_brake: float = 2.5
  stop_distance: float = 6.0
  native_speed: float | None = None
  native_jerk: float | None = None


def target_limit(entry, car, profile=PROFILES[0]):
  # Same gap equation as longitudinal_mpc_lib/long_mpc.desired_follow_distance.
  # The stopped-lead equivalence term uses the stock COMFORT_BRAKE constant.
  v, b, f, d = car.speed, car.comfort_brake, car.follow, car.stop_distance
  distance, closing = entry['distance'], entry['closingSpeed']
  if not (
    all(finite(x) for x in (v, b, f, d, distance, closing))
    and v > 0
    and 0.5 <= b <= 6
    and 0 < f <= 5
    and 0 <= d <= 20
    and 0.4 <= closing <= v
    and 3 <= distance < min(45.0, max(8.0, v * 2.5))
  ):
    return None
  gap = v * v / (2 * b) + f * v + d - (v - closing) ** 2 / 5.0
  if distance >= gap:
    return None
  return profile.limit / 2 if entry['clipped'] else profile.limit


def cutin_target(native, car, entries, previous, dt, strength):
  profile = PROFILES[strength] if type(strength) is int and strength in PROFILES else PROFILES[0]
  limits = [v for entry in entries if (v := target_limit(entry, car, profile)) is not None]
  if not limits:
    return None
  start = previous if previous is not None else car.accel
  # Only bound the auxiliary request. Never weaken a stronger native plan.
  return min(native, max(min(limits), start - profile.rate * dt))


class DecelPlan:
  def __init__(self):
    self.reset()

  def reset(self):
    self.previous = None
    self.override_ns = 0
    self.last_source = 0

  def step(self, car, observations, source_ns, model_ns, now_ns, dt, strength=0):
    native = car.native
    speed = car.native_speed if finite(car.native_speed) else None
    jerk = car.native_jerk if finite(car.native_jerk) else None
    result = {
      'native_a': native if finite(native) else None,
      'planned_a': native if finite(native) else None,
      'target_speed': speed,
      'target_jerk': jerk,
      'delta_jerk': None,
      'would_decelerate': False,
      'reason': 'no_crossing',
    }

    def decline(why):
      self.previous = native if finite(native) else None
      result['reason'] = why
      return result

    if car.override:
      self.override_ns = max(now_ns, self.override_ns)
      return decline('driver_override')
    if not (car.active and car.healthy and car.gear in ('drive', 'low', 'sport', 'eco')):
      return decline('inactive')
    if not (
      0 < source_ns <= model_ns <= now_ns
      and now_ns - source_ns < MAX_AGE_NS
      and max(self.last_source, self.override_ns) < source_ns
      and finite(dt)
      and 0 < dt <= 0.1
    ):
      return decline('stale_or_repeat')
    self.last_source = source_ns
    if not all(finite(x) for x in (native, car.accel, car.speed)):
      return decline('invalid_motion')
    entries = [o['entry'] for o in observations if o.get('state') == 'confirmed' and o.get('entry') is not None]
    candidate = cutin_target(native, car, entries, self.previous, dt, strength)
    if candidate is None:
      return decline('adequate_gap' if entries else 'no_crossing')
    self.previous = candidate
    if candidate >= native:
      return decline('native_stronger')
    speed_cap = max(0.0, car.speed + candidate * dt)
    jerk_cap = (candidate - native) / dt
    result.update(
      planned_a=candidate,
      target_speed=min(speed_cap, speed) if speed is not None else speed_cap,
      target_jerk=min(jerk_cap, jerk) if jerk is not None else jerk_cap,
      delta_jerk=jerk_cap,
      would_decelerate=True,
      reason='confirmed_cutin',
    )
    return result
