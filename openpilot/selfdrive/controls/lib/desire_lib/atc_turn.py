"""Qualify the end of an already selected low-speed ATC turn."""
import math
import time

from openpilot.common.realtime import DT_MDL

TURN_SIDE = {'turn left': 1, 'turn right': 2}
EXIT_HOLD = round(10. / DT_MDL)
EXIT_CONFIRM = 3
NEXT_TURN_SECONDS = .35  # carrotMan freshness window in modeld


class AtcTurnExit:
  def __init__(self):
    self.direction = self.owner = 0
    self.dips = 0
    self.next_since = self.last_time = self.last_angle = None
    self.next_confirmed = False
    self.winding = False

  @staticmethod
  def _signal_ok(cs, side, signal_id):
    lamps = int(cs.leftBlinker) + 2*int(cs.rightBlinker)
    if getattr(cs, 'turnSignalDriverDirection', 0):
      return False
    if not lamps:
      return True
    # Automatic ownership can outlive its acknowledgement during cancellation.
    return (lamps == side and signal_id > 0 and cs.turnSignalDriverValid and cs.autoTurnSignalDirection == side
            and cs.autoTurnSignalReadyRequestId == signal_id)

  def observe(self, cs, nav, signal_id, valid):
    # Only qualify a live turn. Selection, lane checks and driver priority
    # still belong to DesireHelper. Steering and model yaw have opposite signs.
    now = time.monotonic()
    side = TURN_SIDE.get(nav.atcType, 0)
    distance = getattr(nav, 'xDistToTurn', -1)
    if not (valid and side and getattr(nav, 'xTurnInfo', 0) == side and 0 <= distance <= 20
            and cs.canValid and not cs.steeringPressed and not cs.trailerConnected
            and not (cs.canTimeout or cs.vehicleSensorsInvalid or cs.standstill or cs.brakeHoldActive or cs.parkingBrake)
            and not (cs.steerFaultTemporary or cs.steerFaultPermanent or cs.espActive or cs.stockAeb)
            and str(getattr(cs, 'gearShifter', '')) == 'drive' and 0 < cs.vEgo*3.6 < 35.
            and self._signal_ok(cs, side, signal_id) and not getattr(cs, 'cruiseCancelState', False)
            and math.isfinite(getattr(cs, 'steeringAngleDeg', math.nan)) and math.isfinite(getattr(cs, 'steeringRateDeg', math.nan))):
      side = 0
    self.next_confirmed = False
    if not side or self.direction != side or self.last_time is None or not 0 < now - self.last_time <= 2*DT_MDL:
      self.last_angle = self.next_since = None
      self.dips = 0
    self.last_time = now
    self.direction = side
    if not side:
      self.winding = False
      return
    sign = 1 if side == 1 else -1
    angle = sign * cs.steeringAngleDeg
    self.winding = bool(self.last_angle is not None and angle >= self.last_angle and angle > 80.
                        and sign * cs.steeringRateDeg >= 0.)
    self.last_angle = angle
    # A new opposite turn must outlast one navigation freshness window.
    # A brief direction flip or the same instruction cannot revoke the hold.
    if self.owner and side != self.owner and abs(angle) <= 15. and distance > 0:
      if self.next_since is None:
        self.next_since = now
      self.next_confirmed = now - self.next_since >= NEXT_TURN_SECONDS
    else:
      self.next_since = None

  def remaining(self, count, turning, angle, near, far):
    exit_hint = turning and abs(angle) > 80. and abs(far) < abs(near)
    sign = -1 if self.direction == 1 else 1
    # Filter a transient decrease only while steering is still winding
    # into the requested turn and both predictions keep that direction.
    if exit_hint and count == 0 and self.winding and 0. < sign*far < sign*near:
      self.dips += 1
      if self.dips < EXIT_CONFIRM:
        return 0
    self.dips = 0
    if exit_hint:
      if count == 0:
        self.owner = self.direction if angle*sign < -80. else 0
      elif self.owner != self.direction:
        self.owner = 0
      return EXIT_HOLD
    if count <= 1 or (turning and self.next_confirmed):
      self.owner = 0
      self.next_since = None
      return 0
    return count - 1
