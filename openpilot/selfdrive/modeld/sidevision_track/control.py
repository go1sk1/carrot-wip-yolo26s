"""Final planner/controller consumers, before the existing vehicle/Panda limits."""
from types import SimpleNamespace

from .application import ApplicationMetrics
from .runtime import (MAX_AGE_NS, MAX_DECEL, SteeringSample, brake_steering_available, curvature_delta_limit,
                      curve_acceleration_limit, driver_override, finite, standalone_lateral_allowed, turn_block_reason, turn_steering_speed_ok)
from .strength import response_scale


def allowed(model, cs, now_ns, *, steering, active, healthy, brake_lateral=False):
  track = model.sidevisionTrack
  return (active and healthy and track.active and not driver_override(cs, steering=steering, brake_lateral=brake_lateral)
          and str(cs.gearShifter) in ('drive', 'low', 'sport', 'eco') and finite(cs.vEgo) and cs.vEgo >= 0.
          and current_request(model, now_ns))


def current_request(model, now_ns):
  track = model.sidevisionTrack
  return (0 < track.sourceTimestampNs <= model.timestampEof <= now_ns
          and 0 <= now_ns-track.sourceTimestampNs < MAX_AGE_NS
          and 0 <= now_ns-track.decisionMonoTime < MAX_AGE_NS and now_ns < track.validUntilNs)


class LateralAssist:
  def finish(self, model, started, now):
    track = model.sidevisionTrack
    if started <= now and current_request(model, now) and (not track.guidanceExpiryNs or now < track.guidanceExpiryNs):
      return True
    self.delta = 0.
    self.previous_steering = None
    return False

  def __init__(self):
    self.delta = 0.
    self.application = ApplicationMetrics('lateral')
    self.standalone_veto_ns = 0
    self.driver_turn_veto_ns = 0
    self.previous_steering = None

  def standalone_active(self, sm, cs, cc, model, now_ns, *, enabled, healthy):
    # Reject an old request even if a short override ends between model cycles.
    if not (enabled and healthy and standalone_lateral_allowed(sm, cs, cc, now_ns)):
      self.standalone_veto_ns = now_ns
      return False
    return model.sidevisionTrack.sourceTimestampNs > self.standalone_veto_ns

  def brake_continuation(self, sm, cs, model, now_ns):
    # Called only while the vehicle's independent lateral controller remains active.
    last = self.previous_steering
    track = model.sidevisionTrack
    if not (last and brake_steering_available(cs) and last.current(track.sessionId, now_ns, model.action.desiredCurvature)
            and last.delta * track.curvatureDelta > 0. and sm.all_checks(['onroadEvents'])):
      return False
    pedal = False
    for event in sm['onroadEvents']:
      if event.immediateDisable or event.softDisable or event.overrideLateral:
        return False
      if str(event.name) == 'pedalPressed':
        pedal = event.userDisable
      elif event.userDisable or event.noEntry:
        return False
    return pedal or sm['selfdriveState'].active

  def remember_target(self, model, now_ns, before, after):
    # Only actual post-limit changes may continue. No readback from diagnostics.
    self.previous_steering = None
    delta = after - before
    track = model.sidevisionTrack
    if (not track.standaloneLateral and not getattr(track, 'driverTurnDirection', 0)
        and self.delta * delta > 0. and abs(delta) > 1e-15 and track.sessionId):
      expiry = min(track.validUntilNs, track.guidanceExpiryNs or track.validUntilNs)
      self.previous_steering = SteeringSample(track.sessionId, now_ns, expiry, before, delta)

  def apply(self, native, model, cs, now_ns, *, active, healthy, dt, brake_lateral=False):
    track = model.sidevisionTrack
    driver_turn = getattr(track, 'driverTurnDirection', 0)
    if (not allowed(model, cs, now_ns, steering=True, active=active, healthy=healthy, brake_lateral=brake_lateral) or not track.lateralActive
        or not finite(native) or not finite(model.action.desiredCurvature) or not finite(track.curvatureDelta)
        or turn_block_reason(model, cs, now_ns, native, steering=True)
        or not 0 < dt <= .1 or native * model.action.desiredCurvature <= 0):
      if driver_turn:
        # Even a brief intervention between model updates revokes this frame.
        self.driver_turn_veto_ns = max(self.driver_turn_veto_ns, now_ns)
      self.delta = 0.
      return native
    if driver_turn and track.sourceTimestampNs <= self.driver_turn_veto_ns:
      self.delta = 0.
      return native
    speed = max(2.5, cs.vEgo)
    limit = min(curvature_delta_limit(speed, model.action.desiredCurvature), .25*abs(native))
    if cs.brakePressed:
      last = self.previous_steering
      if not (last and last.current(track.sessionId, now_ns, native) and last.delta * track.curvatureDelta > 0.):
        self.delta = 0.
        return native
      limit = min(limit, abs(last.delta))
    target = max(-limit, min(limit, track.curvatureDelta))
    step = .3 * dt / speed / speed
    # Never slow the withdrawal of a correction or change how a reversal is handled.
    if target * self.delta >= 0 and abs(target) > abs(self.delta):
      step *= response_scale(getattr(track, 'steeringStrength', 0))
    self.delta = max(-limit, min(limit, max(self.delta-step, min(self.delta+step, target))))
    return native+self.delta


def visual_cutin_model(model, cs, now_ns, follow, comfort_brake, stop_distance, gap_for_speed):
  """Evaluate camera contacts against the native following rule before lead selection.

  Do not read leadOne, radar, or a displayed target distance belonging to
  another vehicle. Leave the shared model message and lateral request intact.
  """
  track = model.sidevisionTrack
  if (not track.sessionId or track.standaloneLateral or not current_request(model, now_ns)
      or driver_override(cs, steering=False) or not all(finite(v) for v in (cs.vEgo, follow, comfort_brake, stop_distance))
      or not (0. < cs.vEgo and 0. < follow <= 5. and .5 <= comfort_brake <= 6. and 0. <= stop_distance <= 20.)):
    return model
  bound = None
  for item in track.visualEntries:
    distance, closing = item.distance, item.closingSpeed
    if (not finite(distance) or not finite(closing) or not .4 <= closing <= cs.vEgo
        or not 3. <= distance < min(45., max(8., cs.vEgo*2.5))):
      continue
    desired = gap_for_speed(cs.vEgo, cs.vEgo-closing, comfort_brake, stop_distance, follow)
    if finite(desired) and distance < desired:
      bound = min(bound or 0., -MAX_DECEL/2 if item.clipped else -MAX_DECEL)
  if bound is None or (track.longitudinalActive and track.accelerationLimit <= bound):
    return model
  # Only the planner sees this copy. Reuse the existing authority, rate,
  # age, override, final-target and application logging checks unchanged.
  effective = track.as_builder() if hasattr(track, 'as_builder') else track.copy()
  effective.active = effective.longitudinalActive = True
  effective.curveSpeedActive = False
  effective.reason, effective.accelerationLimit = 'confirmed_cutin', bound
  return SimpleNamespace(sidevisionTrack=effective, timestampEof=model.timestampEof, frameId=model.frameId, action=model.action)


class LongitudinalAssist:
  def finish(self, native, model, started, now):
    track = model.sidevisionTrack
    if (started <= now and current_request(model, now)
        and (not track.curveSpeedActive or not track.guidanceExpiryNs or now < track.guidanceExpiryNs)):
      return True
    self.previous = native if finite(native) else None
    return False

  def __init__(self):
    self.previous = None
    self.last_override_ns = 0
    self.application = ApplicationMetrics('longitudinal')

  def apply(self, native, model, cs, now_ns, *, active, healthy, dt):
    track = model.sidevisionTrack
    if driver_override(cs, steering=False):
      self.last_override_ns = now_ns
    # Never resume a speed correction from a pre-intervention frame.
    using = (allowed(model, cs, now_ns, steering=False, active=active, healthy=healthy)
             and track.longitudinalActive and track.sourceTimestampNs > self.last_override_ns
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
