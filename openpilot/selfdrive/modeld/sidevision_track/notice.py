"""Read-only recent target changes shared by the onroad HUD and USB viewer."""

from .runtime import RUNTIME, read_json

TURN_LABELS = {-1: '좌회전 보정', 1: '우회전 보정'}
HOLD_NS = 3_000_000_000
APPROACH_NS = 550_000_000
FRESH_NS = 750_000_000
LONG_LABELS = {'accelerate': '가속', 'brake': '감속', 'ease_accel': '가속 완화', 'ease_brake': '감속 완화'}


def _live(sample, now, scope):
  return (sample is not None and getattr(sample, 'formatVersion', 0) == 1 and getattr(sample, 'scope', '') == scope
          and sample.valid and sample.sessionId and sample.sessionId == sample.summarySessionId
          and 0 <= now - sample.sampleMonoTime <= FRESH_NS)


def _event(sample, field, now):
  stamp = getattr(sample, field, 0)
  return stamp if 0 < stamp <= sample.sampleMonoTime and now - stamp < HOLD_NS else 0


def target_notice(now, lateral, longitudinal, *, for_viewer=False):
  """Use source identity, never a common display window, to join two axes."""
  lat = lateral if _live(lateral, now, 'lateral_target_after_curvature_limit') else None
  lon = longitudinal if _live(longitudinal, now, 'longitudinal_target') else None
  if lat is None and lon is None:
    return None
  if lat is not None and lon is not None and lat.sessionId != lon.sessionId:
    return None
  session = lat.sessionId if lat is not None else lon.sessionId
  steer = _event(lat, 'lastAppliedMonoTime', now) if getattr(lat, 'lastAppliedKind', '') == 'steer' else 0
  kind = getattr(lon, 'lastAppliedKind', '')
  easing = kind in ('cutin_ease_accel', 'curve_ease_accel')
  speed = _event(lon, 'lastAppliedMonoTime', now) if easing or kind in LONG_LABELS or kind == 'cutin_brake' else 0
  detection = _event(lon, 'lastCutinMonoTime', now) if lon is not None else 0
  stamp = max(steer, speed)
  together = (steer and speed and lat.lastAppliedSourceNs == lon.lastAppliedSourceNs
              and 0 < lat.lastAppliedSourceNs <= min(steer, speed))
  legacy = None
  if speed and kind in ('cutin_brake', 'cutin_ease_accel'):
    # A newer steering adjustment cannot demote an applied reduction to a
    # detection, or extend the reduction badge past the speed event's expiry.
    label, stamp = '끼어들기 감속', speed
    legacy = '끼어들기 감속 반영' if kind == 'cutin_brake' else ('YOLO 조향·가속 완화 반영' if together else 'YOLO 가속 완화 반영')
  elif easing and (together or speed > steer):
    legacy = 'YOLO 조향·가속 완화 반영' if together else 'YOLO 가속 완화 반영'
    label = 'YOLO 조향·커브 가속 완화' if together else '커브 가속 완화'
  elif detection and not stamp:
    label, stamp = '끼어들기 감지', detection
  elif together:
    label = 'YOLO 조향·' + LONG_LABELS[kind] + ' 반영'
  elif steer and steer >= speed:
    label = 'YOLO 조향 반영'
  elif speed:
    label = 'YOLO ' + LONG_LABELS[kind] + ' 반영'
  else:
    return None
  notice = {'session_id': session, 'label': label, 'age_ms': (now - stamp) / 1e6}
  # Independent lifetimes: steering can keep changing throughout a cut-in.
  # Never turn a simultaneous detection into evidence of applied braking.
  if detection and label not in ('끼어들기 감지', '끼어들기 감속'):
    notice['cutin_age_ms'] = (now - detection) / 1e6
  turn = TURN_LABELS.get(getattr(lat, 'lastAppliedTurnDirection', 0)) if steer else None
  if turn:
    # Each badge ages from its own applied event. Preserve the old combined
    # label over USB for viewers that predate directional turn notices.
    if for_viewer:
      notice.update(turn_label=turn, turn_age_ms=(now - steer) / 1e6)
    else:
      notice.update(label=turn, age_ms=(now - steer) / 1e6)
    if speed:
      if kind in ('cutin_brake', 'cutin_ease_accel'):
        speed_label = '끼어들기 감속'
      elif kind == 'curve_ease_accel':
        speed_label = '커브 가속 완화'
      else:
        speed_label = 'YOLO ' + LONG_LABELS[kind] + ' 반영'
      notice.update(speed_label=speed_label, speed_age_ms=(now - speed) / 1e6)
  # Older USB viewers whitelist the original labels and ignore extra fields.
  if for_viewer and legacy:
    notice.update(label=legacy, display_label=label)
  return notice


class CutinDisplay:
  """Bounded UI polling for the optional independent Jetson observation."""

  def __init__(self, path=RUNTIME/'display-cutin.json'):
    self.path, self.next_read, self.stamp = path, 0, 0
    self.next_approach, self.approach_stamp = 0, 0

  def approaching(self, now):
    if now >= self.next_approach:
      self.next_approach = now + 100_000_000
      try:
        self.approach_stamp = read_json(self.path.with_name('display-approach.json'), 32)
      except (ValueError, OSError):
        self.approach_stamp = 0
    stamp = self.approach_stamp
    return type(stamp) is int and 0 < stamp <= now < stamp + APPROACH_NS

  def detected(self, now):
    if now >= self.next_read:
      self.next_read = now + 100_000_000
      try:
        self.stamp = read_json(self.path, 32)
      except (ValueError, OSError):
        self.stamp = 0
    return type(self.stamp) is int and 0 < self.stamp <= now < self.stamp + HOLD_NS


def hud_notice(sm, now):
  def sample(name):
    if sm.valid[name] and sm.alive[name] and 0 <= now - sm.logMonoTime[name] <= FRESH_NS:
      return sm[name].sidevisionApplication
    return None

  return target_notice(now, sample('controlsState'), sample('longitudinalPlan'))
