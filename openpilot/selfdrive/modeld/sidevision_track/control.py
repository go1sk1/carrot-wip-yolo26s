"""Final planner/controller consumers, before the existing vehicle/Panda limits."""
from .application import ApplicationMetrics
from .runtime import MAX_AGE_NS, MAX_DECEL, MAX_LAT_ACCEL, finite


def allowed(model, cs, now_ns, *, active, healthy):
  track = model.sidevisionTrack
  return (active and healthy and track.active and not cs.gasPressed and not cs.brakePressed and not cs.steeringPressed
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
    if (not allowed(model, cs, now_ns, active=active, healthy=healthy) or not track.lateralActive
        or (track.guidanceExpiryNs and now_ns >= track.guidanceExpiryNs)
        or str(model.meta.laneChangeState) != 'off'
        or not finite(native) or not finite(model.action.desiredCurvature) or not finite(track.curvatureDelta)
        or (cs.leftBlinker and native >= 0) or (cs.rightBlinker and native <= 0)
        or not 0 < dt <= .1 or native * model.action.desiredCurvature <= 0):
      self.delta = 0.
      return native
    speed = max(2.5, cs.vEgo)
    limit = min(.002, MAX_LAT_ACCEL/speed/speed, .25*abs(native), .25*abs(model.action.desiredCurvature))
    target = max(-limit, min(limit, track.curvatureDelta))
    step = .3 * dt / speed / speed
    self.delta = max(-limit, min(limit, max(self.delta-step, min(self.delta+step, target))))
    return native+self.delta


class LongitudinalAssist:
  def __init__(self):
    self.previous = None
    self.application = ApplicationMetrics('longitudinal')

  def apply(self, native, model, cs, now_ns, *, active, healthy, dt):
    track = model.sidevisionTrack
    using = (allowed(model, cs, now_ns, active=active, healthy=healthy) and track.longitudinalActive
             and finite(native) and finite(cs.aEgo) and finite(track.accelerationLimit)
             and -MAX_DECEL <= track.accelerationLimit <= 0 and 0 < dt <= .1)
    result = native
    if using:
      previous = cs.aEgo if self.previous is None else self.previous
      # Never add acceleration or weaken stronger native braking. Bound the
      # added reduction per cycle relative to the actual previous final target.
      result = min(native, max(track.accelerationLimit, previous-.5*dt))
    self.previous = result if finite(result) else None
    return result, using and result < native
