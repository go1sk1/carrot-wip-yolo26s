"""Final longitudinal consumer. Recheck contacts with the current native follow settings."""

from __future__ import annotations

import json
from pathlib import Path

from .longitudinal import PROFILES, Motion, changing_course, cutin_target, finite
from .wire import AGE_NS, EMPTY_REASONS, HOLD_REASONS, MODEL_SECONDS, PAIR_SCHEMA, SCHEMA, entries, pair_times, radar_context, source_clock_ns, supported

OBSERVATION = Path('/dev/shm/n16-cutin-observations.json')
ACTIVATION = Path('/data/n16-cutin/enabled')


class Unavailable(ValueError):
  """Known non-authorizing reason for this planner tick."""


class Consumer:
  def __init__(self, path=OBSERVATION, enabled=ACTIVATION):
    self.path, self.enabled_path = Path(path), Path(enabled)
    self.previous = None
    self.override_ns = 0
    self.last_source = 0
    self.session = None
    self.strength = 0
    self.strength_path = self.enabled_path.with_name('strength')
    self.last_tick = None
    self.faults = 0
    self.value = {'applied': False, 'reason': 'initializing'}

  def read(self, now_ns):
    with self.path.open('rb') as f:
      raw = f.read(8193)
    if len(raw) > 8192:
      raise ValueError('invalid_size')
    packet = json.loads(raw)
    if not isinstance(packet, dict):
      raise ValueError('invalid_packet')
    if 'hold' in packet:
      checked, reason = packet.get('checked_ns'), packet['hold']
      if (set(packet) == {'hold', 'checked_ns'} and type(checked) is int and 0 < checked <= now_ns
          and now_ns - checked < AGE_NS and isinstance(reason, str) and reason in HOLD_REASONS):
        raise Unavailable(reason)
      raise Unavailable('input_missing')
    stamp = packet.get('source_ns')
    if type(stamp) is int and 0 < stamp <= now_ns - AGE_NS:
      raise Unavailable('input_expired')
    if (
      packet.get('schema') not in (SCHEMA, PAIR_SCHEMA)
      or not supported(packet.get('model'))
      or type(packet.get('frame')) is not int
      or not 0 <= packet['frame'] <= 0xffffffff
      or type(stamp) is not int
      or not 0 < stamp <= now_ns
      or now_ns - stamp >= AGE_NS
      or packet.get('expires_ns') != stamp + AGE_NS
      or type(packet.get('received_ns')) is not int
      or not stamp <= packet['received_ns'] <= now_ns
      or not isinstance(packet.get('session'), str)
      or len(packet['session']) != 32
    ):
      raise ValueError('expired_or_invalid')
    packet['entries'] = entries(packet.get('entries'))
    radar_context(packet, packet['entries'])
    if packet['schema'] == PAIR_SCHEMA:
      if (self.enabled_path.with_name('dual-camera').read_bytes() != b'1'
          or max(pair_times(packet, packet.get('camera_entries', packet['entries']))) > packet['received_ns']):
        raise ValueError('disabled_or_invalid_pair')
    elif packet.get('camera') != 'wide':
      raise ValueError('unpaired_camera')
    # Only a fresh observation needs a settings read. Honor a switch change
    # on the next planner tick, even within the same second.
    if self.enabled_path.read_bytes() != b'1':
      raise Unavailable('disabled')
    try:
      level = int(self.strength_path.read_bytes())
    except FileNotFoundError:
      level = 0
    if level not in PROFILES:
      raise ValueError('Invalid response setting')
    self.strength = level
    return packet

  def step(self, native, car, packet, model_ns, now_ns, dt, *, allowed=True, reason='inactive'):
    self.value = {'applied': False, 'reason': reason, 'at_ns': now_ns, 'before': native, 'after': native}
    if car.override:
      self.override_ns = max(self.override_ns, now_ns)
      allowed, reason = False, 'driver_override'
    stamp = packet.get('source_ns', 0) if packet else 0
    if packet and packet.get('session') != self.session:
      self.session = packet['session']
      self.previous = None
      self.last_source = 0
    latest = max(packet['wide_ns'], packet['road_ns']) if packet and packet.get('schema') == PAIR_SCHEMA else stamp
    valid = (
      allowed
      and car.active
      and car.healthy
      and car.gear in ('drive', 'low', 'sport', 'eco')
      and type(stamp) is int
      and 0 < stamp
      and self.override_ns < stamp
      and self.last_source <= stamp <= latest <= model_ns <= now_ns
      and 0 <= now_ns - stamp < AGE_NS
      and 0 < dt <= 0.1
      and finite(native)
      and finite(car.accel)
    )
    # Repeated planner ticks use the same fresh capture without renewing its expiry.
    contacts = packet['entries'] if valid else []
    if valid and 'radar_ns' in packet:
      if now_ns - packet['radar_ns'] >= AGE_NS or packet['radar_ns'] <= self.override_ns:
        contacts = packet['camera_entries']
      else:
        self.value['radar_ns'] = packet['radar_ns']
    candidate = cutin_target(native, car, contacts, self.previous, dt, self.strength) if valid else None
    output = native
    if candidate is not None:
      output = candidate
      self.last_source = stamp
      reason = 'confirmed_cutin' if output < native else 'native_stronger'
    elif valid:
      empty = packet.get('empty_reason')
      if contacts:
        reason = 'adequate_gap'
      else:
        reason = empty if isinstance(empty, str) and empty in EMPTY_REASONS else 'no_crossing'
    elif packet and allowed and not car.override:
      if not car.active:
        reason = 'inactive'
      elif not car.healthy:
        reason = 'unhealthy'
      elif car.gear not in ('drive', 'low', 'sport', 'eco'):
        reason = 'gear'
      elif stamp <= self.override_ns:
        reason = 'before_override'
      elif latest > model_ns and 0 <= now_ns - stamp < AGE_NS:
        reason = 'awaiting_model'
      else:
        reason = 'stale_or_unaligned'
    if 'radar_ns' in self.value and reason != 'radar_moving_out':
      # Compare at this planner tick with the same follow settings and history.
      camera = cutin_target(native, car, packet['camera_entries'], self.previous, dt, self.strength)
      if output < native and (camera is None or camera >= native):
        reason = 'radar_gap_brake'
      elif output == native and camera is not None and camera < native:
        reason = 'radar_gap_hold'
      else:
        reason = 'radar_' + reason
    self.previous = output if finite(output) else None
    self.value.update(
      applied=output < native,
      reason=reason,
      before=native,
      after=output,
      source_ns=stamp,
      frame=packet.get('frame') if packet else None,
      session=packet.get('session') if packet else None,
    )
    return output, output < native

  def apply(self, planner, sm, reset_state, carrot, clock_ns=source_clock_ns):
    fields = ('output_a_target', 'a_desired', 'output_v_target_now', 'output_j_target_now', 'coasting_target')
    original = {name: getattr(planner, name) for name in fields if hasattr(planner, name)}
    coasting = getattr(planner, 'coasting', None)
    saved_coasting = coasting.__dict__.copy() if coasting is not None else None
    try:
      return self._apply(planner, sm, reset_state, carrot, clock_ns)
    except Exception as exc:
      # An auxiliary implementation/device fault cannot terminate plannerd or
      # leave a partly applied target. Stock planner faults remain stock faults.
      for name, value in original.items():
        setattr(planner, name, value)
      if saved_coasting is not None:
        coasting.__dict__.clear()
        coasting.__dict__.update(saved_coasting)
      self.previous = None
      self.faults += 1
      self.value = {
        'applied': False,
        'reason': 'auxiliary_fault',
        'before': original['output_a_target'],
        'after': original['output_a_target'],
        'fault_type': type(exc).__name__,
        'fault_count': self.faults,
      }
      return self.value

  def _apply(self, planner, sm, reset_state, carrot, clock_ns):
    native = planner.output_a_target
    now = clock_ns()
    dt = min(planner.dt, (now - self.last_tick) * 1e-9) if self.last_tick is not None else planner.dt
    self.last_tick = now
    reason = 'inactive'
    try:
      packet = self.read(now)
    except Unavailable as exc:
      packet, reason = None, str(exc)
    except FileNotFoundError:
      packet, reason = None, 'input_missing'
    except (OSError, ValueError, TypeError, KeyError):
      packet, reason = None, 'invalid_input'
    # Recheck the actual output consumed by this planner tick. A same-frame
    # Jetlink fallback can precede the status files and observer invalidation.
    if packet is not None and packet['model'] != sm['modelV2'].meta.cutinModelSha256:
      packet, reason = None, 'model_mismatch'
    cs, sd, control = sm['carState'], sm['selfdriveState'], sm['carControl']
    services = ['modelV2', 'carState', 'carControl', 'selfdriveState', 'controlsState', 'livePose', 'cameraOdometry']
    healthy = (
      sm.all_checks(services)
      and sm['livePose'].inputsOK
      and sm['livePose'].posenetOK
      and sm['livePose'].sensorsOK
      and sd.alertStatus == 'normal'
      and not sm['controlsState'].forceDecel
      and sm['modelV2'].frameAge == 0
      and 0 <= sm['modelV2'].frameDropPerc < 1.0
      and 0 < sm['modelV2'].modelExecutionTime < MODEL_SECONDS
    )
    active = not reset_state and planner.CP.openpilotLongitudinalControl and sd.active and sd.enabled and control.longActive
    car = Motion(
      cs.vEgo,
      cs.aEgo,
      native,
      planner.mpc.t_follow,
      active,
      cs.gasPressed or cs.brakePressed or cs.steeringPressed,
      str(cs.gearShifter),
      healthy,
      carrot.comfort_brake,
      carrot.stop_distance,
    )
    # The driver can signal or turn after exposure, before this planner
    # tick. Retire even a fresh contact so it cannot resume after the turn.
    turning = changing_course(cs.leftBlinker, cs.rightBlinker, str(sm['modelV2'].meta.laneChangeState),
                              cs.yawRate, cs.steeringAngleDeg)
    if turning:
      self.override_ns = max(self.override_ns, now)
      if packet is not None:
        reason = 'ego_change'
    candidate, using = self.step(native, car, packet, sm['modelV2'].timestampEof, now, dt,
                                 allowed=packet is not None and not turning, reason=reason)
    # Confirm the deadline again after file parsing, planning and Python scheduling.
    final = clock_ns()
    if using and (final < now or final - self.value.get('radar_ns', packet['source_ns']) >= AGE_NS):
      candidate, using = native, False
      self.previous = native
      self.value.update(applied=False, after=native, reason='expired_at_apply')
    if using:
      planner.coasting_target = 0.0
      planner.coasting.reset()
      planner.output_a_target = candidate
      planner.a_desired = min(planner.a_desired, candidate)
      planner.output_v_target_now = min(planner.output_v_target_now, max(0.0, cs.vEgo + candidate * planner.dt))
      planner.output_j_target_now = min(planner.output_j_target_now, (candidate - native) / planner.dt)
    return self.value
