"""Re-evaluate the 20387709 visual entry response against the observed native plan.

Pure calculation only. This module cannot publish to the vehicle.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

MAX_AGE_NS = 200_000_000
MAX_DECEL = 0.5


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


def target_limit(entry, car):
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
  return -MAX_DECEL / 2 if entry['clipped'] else -MAX_DECEL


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
    limits = [v for x in entries if (v := target_limit(x, car)) is not None]
    if not limits:
      return decline('adequate_gap' if entries else 'no_crossing')
    previous = self.previous if self.previous is not None else car.accel
    scale = {-1: 0.90, 1: 1.10}.get(strength, 1.0) if type(strength) is int else 1.0
    candidate = min(native, max(min(limits), previous - 0.5 * dt * scale))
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
