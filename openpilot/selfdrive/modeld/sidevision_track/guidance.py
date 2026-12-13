"""Resolve local turn intent after inference. The Jetson packet has no navigation authority."""
from dataclasses import dataclass, field
import math
import time

from openpilot.selfdrive.navigation.context import INSTRUCTION_MAX_AGE, ROUTE_MAX_AGE, instruction_matches_route
from openpilot.selfdrive.navigation.helpers import VALHALLA_COMMAND_COUNT, valhalla_type

from .runtime import driver_turn_angle, driver_turn_press

# The model's device frame is forward, right, down. Positive y and curvature turn right.
ATC_TURNS = {'turn left': -1, 'turn right': 1}
DESIRES = {'turnLeft': -1, 'turnRight': 1}
NAV_TURNS = {10: 1, 11: 1, 14: -1, 15: -1}
NEAR_TURN_M = 20.


@dataclass(frozen=True, slots=True)
class Guidance:
  mode: str = 'native'
  direction: int = 0
  route_id: int = 0
  blocked: str = ''
  # A refreshed heartbeat on the same route must not restart visual confirmation.
  expires_ns: int | None = field(default=None, compare=False)
  driver_press: int | None = None


def _navigation(sm, runner, inputs, map_input, now_ns):
  """Use only the input submitted to the current model. Never revive an expired command from raw TBT."""
  views = getattr(runner, 'views', {})
  if 'navigation' not in views or 'nav_map' not in views:
    return Guidance()
  if not getattr(runner, 'active', True) or not inputs or 'navigation' not in inputs or 'nav_map' not in inputs:
    # A temporarily lost map or a fallback during inference cannot be
    # reclassified as an unguided turn on the very same active route.
    if 'navRoute' in sm.valid and sm['navRoute'].carrotRouteId:
      return Guidance(blocked='noo_input_unavailable')
    return Guidance()

  now = time.monotonic()
  if not instruction_matches_route(sm, now):
    return Guidance(blocked='noo_route_expired')
  route_id = sm['navRoute'].carrotRouteId
  if (map_input.route_time != route_id or inputs['nav_map'] is not map_input.image
      or not 0 <= now - map_input.image_time < .5):
    return Guidance(blocked='noo_map_expired')
  ttl = min(.5 - (now - map_input.image_time),
            INSTRUCTION_MAX_AGE - (now - sm.recv_time['navInstructionCarrot']),
            ROUTE_MAX_AGE - (now - sm.recv_time['navRoute']))
  expiry = now_ns + int(ttl * 1e9)
  vector = inputs['navigation']
  if len(vector) != VALHALLA_COMMAND_COUNT + 1:
    return Guidance(blocked='noo_command_invalid')
  commands = [i for i, value in enumerate(vector[:-1]) if value != 0]
  remaining = float(vector[-1]) * 100.
  if not commands and remaining == 0.:
    return Guidance(mode='noo', route_id=route_id, expires_ns=expiry)
  if len(commands) != 1 or vector[commands[0]] != 1 or not math.isfinite(remaining) or remaining < 0:
    return Guidance(blocked='noo_command_invalid')
  if remaining > NEAR_TURN_M + 1e-5:
    return Guidance(mode='noo', route_id=route_id, expires_ns=expiry)
  command = commands[0]
  maneuvers = sm['navInstructionCarrot'].allManeuvers
  # The encoder may already have advanced to a different maneuver. Never infer
  # a turn from a fork, ramp, U-turn or a later instruction in this case.
  if (not maneuvers or command != valhalla_type(maneuvers[0].type, maneuvers[0].modifier)
      or not math.isfinite(maneuvers[0].distance) or maneuvers[0].distance < 0):
    return Guidance(blocked='noo_command_mismatch')
  if command not in NAV_TURNS and command != 8:
    return Guidance(blocked='noo_other_maneuver')
  return Guidance('noo' if command != 8 else 'noo_straight', NAV_TURNS.get(command, 0), route_id, expires_ns=expiry)


def _driver_turn(sm, meta, direction, now_ns, atc_active):
  # BlinkerLatchedTurn controls *classification* in DesireHelper. Never create
  # a desire here, even if the stalk is latched and the road looks curved.
  atc = sm['carrotMan'] if 'carrotMan' in sm.valid else None
  if (atc_active or atc is None or atc.atcType != 'none' or atc.xTurnInfo not in (-1, 0)
      or str(meta.laneChangeState) != 'off' or str(meta.laneChangeBlinkerHold) != 'none'
      or str(meta.autoTurnSignal) != 'none' or str(meta.autoTurnSignalDirection) != 'none'
      or meta.autoTurnSignalRequestId or meta.assistantLaneSignalId or meta.indicatorIsolationMask):
    return Guidance(blocked='other_maneuver')
  deadlines = []
  for service, limit in (('carState', 100_000_000), ('livePose', 200_000_000), ('carrotMan', 350_000_000)):
    stamp = sm.logMonoTime[service]
    if not (sm.valid[service] and sm.alive[service] and 0 < stamp <= now_ns < stamp + limit):
      return Guidance(blocked='driver_turn_stale')
    deadlines.append(stamp + limit)
  press = driver_turn_press(sm['carState'], direction)
  if press is None:
    return Guidance(blocked='driver_turn_unconfirmed')
  pose = sm['livePose']
  yaw = pose.angularVelocityDevice
  if not (pose.inputsOK and pose.sensorsOK and pose.posenetOK and yaw.valid and math.isfinite(yaw.z)
          and yaw.z * direction >= math.radians(3) and driver_turn_angle(sm['carState'], direction)):
    return Guidance(blocked='driver_turn_motion_unconfirmed')
  return Guidance('driver', direction, expires_ns=min(deadlines), driver_press=press)


def resolve_guidance(sm, meta, now_ns, *, runner=None, inputs=None, map_input=None, atc_active=False):
  """Invalid guidance suppresses lateral refinements without disturbing cut-in tracking."""
  try:
    nav = _navigation(sm, runner, inputs, map_input, now_ns)
    if nav.blocked:
      return nav
    cs = sm['carState']
    desired = DESIRES.get(str(meta.desire), 0)
    atc = sm['carrotMan'] if 'carrotMan' in sm.valid else None
    kind = str(atc.atcType) if atc is not None else ''
    if (meta.atcLaneChange or meta.autoTurnSignalLaneChange or str(meta.desire) in ('laneChangeLeft', 'laneChangeRight')
        or kind in ('atc left', 'atc right', 'fork left', 'fork right') or kind.endswith(' canceled')):
      return Guidance(blocked='other_maneuver')
    turn = ATC_TURNS.get(kind, 0)
    if turn:
      deadline = sm.logMonoTime['carrotMan'] + 350_000_000
      if not (sm.valid['carrotMan'] and sm.alive['carrotMan'] and 0 < deadline - now_ns <= 350_000_000):
        return Guidance(blocked='atc_stale')
      if not (atc_active and desired == turn and 0 <= atc.xDistToTurn <= NEAR_TURN_M
              and atc.xTurnInfo == (1 if turn < 0 else 2)):
        return Guidance(blocked='atc_turn_waiting')
      if nav.mode == 'noo_straight' or (nav.direction and nav.direction != turn):
        return Guidance(blocked='turn_direction_conflict')
      if nav.expires_ns is not None:
        deadline = min(deadline, nav.expires_ns)
      nav = Guidance('atc_noo' if nav.direction else 'atc', turn, nav.route_id, expires_ns=deadline)
    elif desired and nav.mode == 'native':
      return _driver_turn(sm, meta, desired, now_ns, atc_active)
    if ((nav.mode == 'noo_straight' and desired) or (desired and nav.direction and desired != nav.direction) or
        (cs.leftBlinker and nav.direction >= 0) or (cs.rightBlinker and nav.direction <= 0)):
      return Guidance(blocked='turn_direction_conflict')
    return nav
  except (KeyError, AttributeError, IndexError, TypeError, ValueError, OverflowError):
    return Guidance(blocked='invalid_guidance')
