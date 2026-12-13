"""Final planner/controller consumers, before the existing vehicle/Panda limits."""
from .application import ApplicationMetrics
from .runtime import MAX_AGE_NS, MAX_DECEL, curvature_delta_limit, curve_acceleration_limit, driver_override, finite, turn_block_reason, turn_steering_speed_ok
from .strength import response_scale


def allowed(model, cs, now_ns, *, steering, active, healthy):
  track = model.sidevisionTrack
  return (active and healthy and track.active and not driver_override(cs, steering=steering)
          and str(cs.gearShifter) in ('drive', 'low', 'sport', 'eco') and finite(cs.vEgo) and cs.vEgo >= 0.
          and track.sourceTimestampNs <= model.timestampEof <= now_ns
          and 0 <= now_ns-track.sourceTimestampNs <= MAX_AGE_NS
          and 0 <= now_ns-track.decisionMonoTime <= MAX_AGE_NS and now_ns < track.validUntilNs)


class LateralAssist:
  def __init__(self):
    self.delta = 0.
    self.application = ApplicationMetrics('lateral')

  def apply(self, native, model, cs, now_ns, *, active, healthy, dt):
    track = model.sidevisionTrack
    if (not allowed(model, cs, now_ns, steering=True, active=active, healthy=healthy) or not track.lateralActive
        or not finite(native) or not finite(model.action.desiredCurvature) or not finite(track.curvatureDelta)
        or turn_block_reason(model, cs, now_ns, native, steering=True)
        or not 0 < dt <= .1 or native * model.action.desiredCurvature <= 0):
      self.delta = 0.
      return native
    speed = max(2.5, cs.vEgo)
    limit = min(curvature_delta_limit(speed, model.action.desiredCurvature), .25*abs(native))
    target = max(-limit, min(limit, track.curvatureDelta))
    step = .3 * dt / speed / speed
    # Never slow the withdrawal of a correction or change how a reversal is handled.
    if target * self.delta >= 0 and abs(target) > abs(self.delta):
      step *= response_scale(getattr(track, 'steeringStrength', 0))
    self.delta = max(-limit, min(limit, max(self.delta-step, min(self.delta+step, target))))
    return native+self.delta


class LongitudinalAssist:
  def __init__(self):
    self.previous = None
    self.last_gas_ns = 0
    self.application = ApplicationMetrics('longitudinal')

  def apply(self, native, model, cs, now_ns, *, active, healthy, dt):
    track = model.sidevisionTrack
    if cs.gasPressed:
      self.last_gas_ns = now_ns
    # A brief pedal press may fit between model cycles. Never resume braking from the old frame.
    using = (allowed(model, cs, now_ns, steering=False, active=active, healthy=healthy)
             and track.longitudinalActive and track.sourceTimestampNs > self.last_gas_ns
             and finite(native) and finite(cs.aEgo) and finite(track.accelerationLimit)
             and -MAX_DECEL <= track.accelerationLimit <= 0 and 0 < dt <= .1)
    limit = track.accelerationLimit
    if using and track.curveSpeedActive:
      # Speed may have changed after inference. Apply the same curvature
      # envelope to the speed calculation without increasing the request.
      curvature = model.action.desiredCurvature
      if track.lateralActive and (not track.steeringSpeedLimited or turn_steering_speed_ok(cs.vEgo)):
        bound = curvature_delta_limit(cs.vEgo, curvature)
        curvature += max(-bound, min(bound, track.curvatureDelta))
      current = curve_acceleration_limit(cs.vEgo, curvature)
      using = (current is not None and finite(track.curvatureDelta)
               and not turn_block_reason(model, cs, now_ns, curvature, steering=False))
      if using:
        limit = max(limit, current)
    result = native
    if using:
      previous = cs.aEgo if self.previous is None else self.previous
      # Never add acceleration or weaken stronger native braking. Bound the
      # added reduction per cycle relative to the actual previous final target.
      # A projected approach may only trim acceleration at the original rate.
      level = 0
      if track.curveSpeedActive:
        level = getattr(track, 'curveStrength', 0)
      elif getattr(track, 'reason', '') == 'confirmed_cutin' and limit < 0:
        level = getattr(track, 'cutinStrength', 0)
      result = min(native, max(limit, previous-.5*dt*response_scale(level)))
    self.previous = result if finite(result) else None
    return result, using and result < native
