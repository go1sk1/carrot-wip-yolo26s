"""Per-frame Parallax selection. Missing predictions always leave the stock action intact."""
import math
import time

from openpilot.selfdrive.car.parallax_auto import DECEL_ONLY, REQUESTS
from openpilot.selfdrive.modeld.parallax import PARALLAX_SHA

FRAME_BUDGET = .050
MODE2_HISTORY_AGE = .0375  # Three quarters of a camera period.


def prepare(log):
  try:
    from openpilot.common.jetson_model import read_spec
    return read_spec()['sha256'] == PARALLAX_SHA
  except Exception:
    log.exception("Parallax unavailable, retaining standard control")
    return False


def motion_speed(cs):
  # Filter residue is not motion. Never accept reverse or nonzero wheel speed.
  if (-.002 <= cs.vEgo < 0 and getattr(cs, 'standstill', False) and
      getattr(cs, 'vEgoRaw', None) == 0 and str(getattr(cs, 'gearShifter', '')) == 'drive'):
    return 0.
  return cs.vEgo


def valid_input(mode, sm, main, extra, calibrated, now):
  cs = sm['carState']
  if (mode not in (1, 2, 3) or not calibrated or str(getattr(cs, 'gearShifter', '')) != 'drive' or
      not sm.valid['liveCalibration'] or not sm.alive['liveCalibration'] or
      not all(sm.valid[k] and sm.alive[k] and 0 <= now - sm.recv_time[k] < .15 for k in ('carState', 'controlsState')) or
      not 0 <= now - main.timestamp_eof * 1e-9 < .15 or abs(main.timestamp_sof - extra.timestamp_sof) > 10_000_000 or
      not math.isfinite(cs.vEgo) or motion_speed(cs) < 0 or not math.isfinite(sm['controlsState'].curvature)):
    return False
  return True


def selected(cs, mode):
  return getattr(cs, 'parallaxAutoState', 0) in REQUESTS if mode == 3 else cs.carrotCruise > 0


def wire_mode(cs, mode):
  if mode == 3:
    return 1 if cs.parallaxAutoState in DECEL_ONLY else 2
  return mode


def engaged(cs, mode):
  return selected(cs, mode) and not (cs.gasPressed or cs.brakePressed or cs.softHoldActive)


class HistoryBudget:
  """Protect the main camera cadence without replaying an old prediction."""
  def __init__(self):
    self.paused = False
    self.fresh = 0
    self.previous = None
    self.previous_age = 0.
    self.history_only = False

  def allow(self, frame, age, *, selected_mode2=False):
    consecutive = self.previous is not None and frame == self.previous + 1
    if selected_mode2:
      # Skip only the forecast first. Keep feeding the real motion and sensors
      # so a short backlog need not cost another 30 frames of history.
      yielding = consecutive and self.history_only
      if yielding and age >= FRAME_BUDGET and age >= self.previous_age:
        # History itself cannot keep up. Use the existing all-zero reset.
        self.paused = True
      self.history_only = age >= MODE2_HISTORY_AGE or (yielding and age >= FRAME_BUDGET / 2)
    else:
      self.history_only = False
      if age >= FRAME_BUDGET / 2:
        self.paused = True
    # After a reset, require three consecutive frames below a quarter
    # period so one short exposure cannot restart work.
    if self.paused:
      if not consecutive:
        self.fresh = 0
      self.fresh = self.fresh + 1 if age < FRAME_BUDGET / 4 else 0
      if self.fresh >= 3:
        self.paused = False
        self.fresh = 0
    self.previous, self.previous_age = frame, age
    return not self.paused


def eligible(mode, sm, main, extra, calibrated, now):
  return engaged(sm['carState'], mode) and valid_input(mode, sm, main, extra, calibrated, now)


def request(mode, sm, main, extra, calibrated, now, *, history=None):
  if not valid_input(mode, sm, main, extra, calibrated, now):
    return None
  from jetlink.parallax_wire import motion
  cs = sm['carState']
  requested = wire_mode(cs, mode) if engaged(cs, mode) else 0
  is_selected = selected(cs, mode)
  if history is not None and (not is_selected or mode == 2):
    age = (round(now * 1e9) - main.timestamp_eof) / 1e9
    if not history.allow(main.frame_id, age, selected_mode2=is_selected and mode == 2):
      return None
    if history.history_only:
      requested = 0
  return motion(requested, motion_speed(cs), sm['controlsState'].curvature, cs.leftBlinker, cs.rightBlinker, main.frame_id, main.timestamp_eof,
                left_blindspot=cs.leftBlindspot, right_blindspot=cs.rightBlindspot)


def publish(outputs, action, mode, sm, main, extra, calibrated, started):
  result = outputs.pop('_parallax', None)
  now = time.monotonic()
  if (result is None or not 0 <= now - started < FRAME_BUDGET or
      not eligible(mode, sm, main, extra, calibrated, now)):
    return
  actual, accel, curvature, stop = result
  cs = sm['carState']
  if (actual != wire_mode(cs, mode) or not -3.5 <= accel <= 2. or not math.isfinite(curvature) or stop not in (0, 1)
      or (actual == 1 and curvature != 0.)):
    return
  action.parallaxAcceleration = float(accel)
  if mode == 3:
    action.parallaxSection = cs.parallaxAutoState
  action.parallaxShouldStop = bool(stop) and not (mode == 3 and actual == 1)
  if actual == 2:
    action.parallaxCurvature = float(curvature)
  action.parallaxMode = mode
