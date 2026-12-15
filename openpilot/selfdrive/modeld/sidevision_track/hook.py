"""modeld-local consumer. No network, GPU work, engagements or CAN writes."""
from pathlib import Path

from .guidance import resolve_guidance
from .policy import Decision, TrackPolicy
from .runtime import (CONFIG, MAX_AGE_NS, RUNTIME, SteeringSample, armed, brake_steering_available, clock_ns, configuration, driver_override,
                      driver_turn_enabled, read_json, read_observation, standalone_lateral_allowed)
from .strength import DEFAULTS, levels


class TrackHook:
  def __init__(self, config_path=CONFIG, runtime=RUNTIME, boot_id=None):
    self.config_path, self.runtime = Path(config_path), Path(runtime)
    try:
      self.boot_id = boot_id or Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    except OSError:
      self.boot_id = ''
    self.policy = TrackPolicy()
    self.standalone = False
    self.driver_turn_on = None
    self.previous_steering = None
    self.config, self.next_refresh = None, 0
    self.observation = None
    self.atc_lane_veto_ns = 0

  def update(self, model, sm, model_valid, now_ns=None, *, runner=None, inputs=None, map_input=None, atc_active=False, always_lateral=False):
    live_clock = now_ns is None
    now_ns = clock_ns() if live_clock else now_ns
    decision, expiry, session_id = Decision(reason='not_configured'), 0, ''
    guidance_expiry = display_direction = 0
    driver_direction = driver_press = 0
    standalone = False
    strength = DEFAULTS
    missing_reason = 'not_configured'
    try:
      if now_ns >= self.next_refresh:
        self.next_refresh = now_ns+1_000_000_000
        self.config = None
        self.config = configuration(self.config_path)
      if self.config is None:
        raise ValueError('not_configured')
      missing_reason = 'session_not_armed'
      arm = read_json(self.runtime/'arm.json', 4096)
      if not armed(self.config, arm, now_ns, self.boot_id):
        raise ValueError('session_not_armed')
      strength = levels(arm.get('strength', DEFAULTS))
      session_id = arm['epoch']
      # Both axes already reject lane changes. Avoid mailbox IO, mask
      # decoding and navigation lookup before publishing cameraOdometry.
      # Use the latched initiator, not the route, a lamp or a driver tap.
      if model.meta.atcLaneChange and str(model.meta.laneChangeState) in ('laneChangeStarting', 'laneChangeFinishing'):
        self.atc_lane_veto_ns = now_ns
        raise ValueError('atc_lane_change')
      missing_reason = 'observation_unavailable'
      self.observation = read_observation(self.runtime, arm, self.observation)
      packet, commit = self.observation
      if self.atc_lane_veto_ns and packet['timestamp_ns'] <= self.atc_lane_veto_ns:
        raise ValueError('pre_lane_change_observation')
      expiry = packet['timestamp_ns'] + MAX_AGE_NS
      if arm['expires_ns'] is not None:
        expiry = min(arm['expires_ns'], expiry)
      services = ('carState', 'carControl', 'selfdriveState', 'liveCalibration')
      healthy = (model_valid and str(sm['liveCalibration'].calStatus) == 'calibrated'
                 and all(sm.valid[k] and sm.alive[k] and 0 <= now_ns-sm.logMonoTime[k] < 300_000_000 for k in services))
      cs, cc = sm['carState'], sm['carControl']
      guidance = resolve_guidance(sm, model.meta, now_ns, runner=runner, inputs=inputs, map_input=map_input, atc_active=atc_active)
      if guidance.mode == 'driver':
        enabled = driver_turn_enabled(self.config_path)
        if enabled != self.driver_turn_on:
          # Do not transfer a disabled run's visual streak to an enabled request.
          self.policy.steering.reset()
          self.driver_turn_on = enabled
      standalone = (always_lateral and healthy and not sm['selfdriveState'].active and not cs.brakePressed
                    and 0 < sm.logMonoTime['carControl'] <= now_ns < sm.logMonoTime['carControl']+100_000_000
                    and standalone_lateral_allowed(sm, cs, cc, now_ns))
      if standalone != self.standalone:
        # Never borrow visual confirmation or a cut-in hold across control modes.
        self.policy.reset()
        self.previous_steering = None
      # The brake cannot start an assist or borrow another session's steering.
      previous = self.previous_steering
      brake_lateral = (always_lateral and cc.latActive and brake_steering_available(cs)
                       and previous is not None and previous.current(session_id, now_ns, model.action.desiredCurvature))
      decision = self.policy.update(packet, {'valid': healthy, 'engaged': sm['selfdriveState'].active or brake_lateral or standalone,
        'guidance': guidance, 'position': model.position,
        'cutin_enabled': strength.get('entry', True), 'side_percent': strength.get('side_percent'),
        'override': driver_override(cs, steering=True, brake_lateral=brake_lateral), 'speed': cs.vEgo, 'gear': str(cs.gearShifter),
        'lateral_active': cc.latActive, 'curvature': model.action.desiredCurvature,
        # carControl can lag the pedal. Drop cut-in history and curve speed without losing the visual path.
        'longitudinal_active': sm['selfdriveState'].active and cc.longActive and not driver_override(cs, steering=False),
        'lane_change': str(model.meta.laneChangeState) != 'off', 'model_timestamp_ns': model.timestampEof}, now_ns)
      if brake_lateral and decision.curvature_delta:
        if decision.curvature_delta * previous.delta <= 0.:
          decision = Decision(reason='driver_override')
        elif abs(decision.curvature_delta) > abs(previous.delta):
          decision.curvature_delta = previous.delta
      guidance_expiry = guidance.expires_ns or 0
      # The correction itself can *reduce* the turn. Its sign is not the maneuver.
      display_direction = guidance.direction
      if guidance.mode == 'driver':
        driver_direction, driver_press = guidance.direction, guidance.driver_press
      # A confirmation is state too. Discard it on replacement or revocation,
      # even on a tick that would not itself request a correction.
      if expiry > now_ns:
        if (read_json(self.runtime/'arm.json', 4096) != arm
            or read_json(self.runtime/'commit.json', 512) != commit):
          raise ValueError('observation_changed')
        if driver_direction and decision.curvature_delta and self.driver_turn_on and not driver_turn_enabled(self.config_path):
          self.driver_turn_on = False
          self.policy.steering.reset()
        finished = clock_ns() if live_clock else now_ns
        if not now_ns <= finished < expiry or (guidance_expiry and finished >= guidance_expiry):
          raise ValueError('stale_or_future_observation')
    except (OSError, ValueError, TypeError, KeyError, OverflowError, RecursionError) as exc:
      self.observation = None
      self.policy.reset()
      decision = Decision(reason=missing_reason if isinstance(exc, FileNotFoundError) else str(exc)[:100])
    # This diagnostic never enters either controller. Preserve an independent
    # cut-in decision and leave native, ATC and navigation guidance untouched.
    driver_candidate = decision.curvature_delta if driver_direction else 0.
    candidate_reason = decision.lateral_reason if driver_candidate else ''
    suppressed = bool(driver_candidate) and not self.driver_turn_on
    if suppressed:
      decision.curvature_delta = 0.
      decision.lateral_reason = 'driver_turn_disabled'
      if decision.acceleration_limit is None:
        decision.reason = decision.lateral_reason
    self.standalone = standalone
    self.previous_steering = None
    if decision.curvature_delta and not standalone and not driver_direction:
      self.previous_steering = SteeringSample(session_id, now_ns, min(expiry, guidance_expiry or expiry),
                                              model.action.desiredCurvature, decision.curvature_delta)
    track = model.sidevisionTrack
    track.sessionId = session_id
    track.standaloneLateral = standalone
    track.steeringStrength, track.curveStrength, track.cutinStrength = strength['steering'], strength['curve'], strength['cutin']
    track.active = decision.acceleration_limit is not None or decision.curvature_delta != 0.
    track.lateralActive = decision.curvature_delta != 0.
    track.longitudinalActive = decision.acceleration_limit is not None
    track.curvatureDelta = decision.curvature_delta
    track.accelerationLimit = decision.acceleration_limit if decision.acceleration_limit is not None else 0.
    track.sourceFrameId, track.sourceTimestampNs = decision.source_frame_id, decision.source_timestamp_ns
    track.decisionMonoTime, track.validUntilNs = now_ns, expiry
    track.reason = decision.reason
    if decision.visual_entries or getattr(track, 'visualEntries', ()):
      track.visualEntries = list(decision.visual_entries)
    track.lateralReason = decision.lateral_reason
    track.guidanceExpiryNs = guidance_expiry
    track.driverTurnCandidateDelta = driver_candidate
    track.driverTurnCandidateReason = candidate_reason
    track.driverTurnSuppressed = suppressed
    track.displayTurnDirection = display_direction if track.lateralActive else 0
    track.driverTurnDirection = driver_direction if track.lateralActive else 0
    track.driverTurnPress = driver_press if track.lateralActive else 0
    track.steeringSpeedLimited = decision.steering_speed_limited
    track.curveSpeedActive = decision.curve_speed_active
