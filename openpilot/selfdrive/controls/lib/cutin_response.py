"""Live K5 cut-in decisions. Consume radar outputs without modifying lead selection."""

from __future__ import annotations

from collections import deque
import math
from typing import Any

from openpilot.selfdrive.controls.lib.cutin_alert import (
  CutinAlertCandidate, CutinAlertTracker, promoted_cutin_candidates,
)
from openpilot.selfdrive.controls.lib.cutin_predecel import CUTIN_PREDECEL_MAX_ACCEL_LIMIT, CUTIN_PREDECEL_MIN_SCORE

# Both producers normally publish at 20 Hz. Consecutive planner calls, a
# repeated sensor scan or a missed publication cannot confirm a cut-in.
_MIN_NS = 20_000_000
_MAX_NS = 80_000_000
_RECENT_LEAD_NS = 500_000_000
_REARM_NS = 400_000_000


def supports_early_cutin(cp: Any, params: Any) -> bool:
  return (cp.carFingerprint == 'KIA_K5_DL3_24' and not cp.radarUnavailable and cp.radarDelay == 0.
          and params.get_int('EnableRadarTracks') > 0 and not params.get_bool('RadarTrackFlip'))


def _point(lead: Any) -> CutinAlertCandidate:
  return CutinAlertCandidate(int(lead.radarTrackId), float(lead.dRel), float(lead.yRel), float(lead.vRel))


def _clear(errors: Any) -> bool:
  return not (errors.canError or errors.radarFault or errors.wrongConfig or errors.radarUnavailableTemporary)


def _continuous(p: CutinAlertCandidate, q: CutinAlertCandidate, dt_ns: int) -> bool:
  # A recycled ID, a switch to the other side or a jump is a new object.
  return (p.track_id >= 0 and p.track_id == q.track_id and p.y_rel * q.y_rel >= 0.
          and abs(p.d_rel - q.d_rel - q.v_rel * dt_ns * 1e-9) < 1.5
          and abs(p.y_rel - q.y_rel) < .75 and abs(p.v_rel - q.v_rel) < 2.5)


def _joint(radar: Any) -> CutinAlertCandidate | None:
  risk = radar.leadCutInRisk
  if not (risk.status and risk.radar and risk.radarTrackId >= 0):
    return None
  hits = [lead for lead in radar.leadsCutIn if lead.status and lead.radarTrackId == risk.radarTrackId]
  if len(hits) != 1 or not hits[0].radar or not promoted_cutin_candidates((_point(hits[0]),), _point(risk)):
    return None
  return _point(risk)


def _measured(tracks: Any, p: CutinAlertCandidate) -> bool:
  if not _clear(tracks.errors) or len(tracks.points) > 128:
    return False
  matches = [x for x in tracks.points if x.trackId == p.track_id]
  if len(matches) != 1 or not matches[0].measured:
    return False
  x = matches[0]
  return (str(x.radarSource) == 'frontRadar' and abs(x.dRel - p.d_rel) <= .35 and abs(x.yRel - p.y_rel) <= .35
          and abs(x.vRel - p.v_rel) <= .35 and x.vRel < 0. and 0. < abs(x.yvRel) < 20. and x.yvRel * p.y_rel < 0.)


class CutinConfirmation:
  """Observe once per radar publication, using only measurements available at that time."""

  def __init__(self) -> None:
    self.recent: deque[tuple[int, int]] = deque(maxlen=32)
    self.blocked_ns = 0
    self.reset()

  def reset(self) -> None:
    # A brief signal, override or invalid packet breaks confirmation, but
    # cannot make a just-selected lead look like a new merging vehicle.
    self.last_ns = 0
    self.scans: deque[tuple[int, Any]] = deque(maxlen=3)
    self.waiting = False
    self.prior: tuple[int, int, int, CutinAlertCandidate] | None = None
    self.confirmed: CutinAlertCandidate | None = None

  def observe(self, sm: Any, now: int, enabled: bool) -> CutinAlertCandidate | None:
    radar = sm['radarState']
    t, s = sm.logMonoTime['radarState'], sm.logMonoTime['liveTracks']
    main = radar.leadOne
    if sm.valid['radarState'] and sm.alive['radarState'] and 0 < t <= now and now - t < _MAX_NS:
      while self.recent and t - self.recent[0][0] > _RECENT_LEAD_NS:
        self.recent.popleft()
      if main.status and main.radarTrackId >= 0 and (not self.recent or t > self.recent[-1][0]):
        self.recent.append((t, main.radarTrackId))
    if not enabled:
      self.blocked_ns = max(self.blocked_ns, now)
      self.reset()
      return None
    if not (sm.valid['radarState'] and sm.alive['radarState']
            and sm.valid['liveTracks'] and sm.alive['liveTracks'] and _clear(radar.radarErrors) and _clear(sm['liveTracks'].errors)
            and 0 < t <= now and 0 < s <= now):
      self.reset()
      return None

    # The planner can wake on a later raw scan; the alert loop may see the
    # two streams in either order. Never validate a state from a future scan.
    if t < self.last_ns or (self.scans and s < self.scans[-1][0]):
      self.reset()
      return None
    if not self.scans or s != self.scans[-1][0]:
      self.scans.append((s, sm['liveTracks']))
    if t != self.last_ns:
      if self.waiting:
        self.prior = None  # the preceding publication had no matching scan
      self.last_ns, self.waiting, self.confirmed = t, True, None
    if not self.waiting:
      return self.confirmed if self.prior and now - min(self.prior[1], self.prior[2]) < _MAX_NS else None

    source = next((q for q in reversed(self.scans) if q[0] <= t), None)
    md = radar.mdMonoTime
    if not (source and self.blocked_ns < source[0] and now - source[0] < _MAX_NS
            and 0 < md <= t and now - md < _MAX_NS and abs(md - source[0]) < 40_000_000):
      return None
    self.waiting = False
    prior, self.prior = self.prior, None

    if not (main.status and main.radar and main.radarTrackId >= 0):
      return None
    p = _joint(radar)
    if p is None or any(p.track_id == tid for _, tid in self.recent):
      return None
    if not (2. < p.d_rel <= 45. and -75. < p.v_rel <= -.1
            and 0. < abs(p.y_rel) < 7. and CUTIN_PREDECEL_MIN_SCORE <= radar.leadCutInRisk.score <= 1.
            and _measured(source[1], p)):
      return None
    self.prior = t, source[0], md, p
    if prior is not None:
      t0, s0, md0, q = prior
      if (all(_MIN_NS <= delta <= _MAX_NS for delta in (t - t0, source[0] - s0, md - md0))
          and _continuous(p, q, t - t0)):
        self.confirmed = p
    return self.confirmed


def _same_encounter(item: CutinAlertCandidate, other: CutinAlertCandidate, delta: int, visible: set[int]) -> bool:
  if not 0 <= delta <= _REARM_NS:
    return False
  same_id = item.track_id == other.track_id
  if not same_id and (delta > 2*_MAX_NS or other.track_id in visible or item.y_rel * other.y_rel < 0.):
    return False
  # Compare at the same time, including when a car passes the lane centre.
  predicted = CutinAlertCandidate(other.track_id, other.d_rel + other.v_rel * delta * 1e-9, other.y_rel, other.v_rel)
  return CutinAlertTracker._same_object(item, predicted)


class LiveCutinAlerts:
  """Merge both ways of requesting the existing radarCutin event per physical encounter."""

  def __init__(self, early: bool):
    self.legacy = CutinAlertTracker()
    self.early = CutinConfirmation() if early else None
    self.seen: dict[int, tuple[int, CutinAlertCandidate]] = {}
    self.last_ns = 0

  def update(self, sm: Any, now: int, enabled: bool, signaling: bool) -> bool:
    radar = sm['radarState']
    engaged = enabled
    enabled = enabled and sm.valid['radarState']
    candidates = tuple(_point(x) for x in radar.leadsCutIn) if enabled else ()
    second = _point(radar.leadTwo) if enabled and radar.leadTwo.status else None
    promoted = promoted_cutin_candidates(candidates, second)
    if self.early is None:
      return self.legacy.update(promoted, enabled)

    t = sm.logMonoTime['radarState']
    if not enabled or t <= 0 or t > now or not sm.alive['radarState']:
      self.early.observe(sm, now, False)
      if not engaged:
        self.seen.clear()
      return False
    waiting = self.early.waiting
    p = self.early.observe(sm, now, not signaling)
    if now - t >= _MAX_NS or t < self.last_ns or (t == self.last_ns and not (waiting and p is not None)):
      return False
    self.last_ns = t
    self.seen = {tid: entry for tid, entry in self.seen.items() if t - entry[0] <= _REARM_NS}
    current = promoted
    if p is not None and not any(x.track_id == p.track_id for x in current):
      current += (p,)
    visible = {item.track_id for item in candidates}
    if radar.leadOne.status:
      visible.add(radar.leadOne.radarTrackId)
    if radar.leadCutInRisk.status:
      visible.add(radar.leadCutInRisk.radarTrackId)
    alert = False
    for item in current:
      matches = [tid for tid, (prev, other) in self.seen.items() if _same_encounter(item, other, t - prev, visible)]
      if item.track_id not in matches:
        if len(matches) == 1:
          # Transfer identity instead of leaving a ghost that could mute
          # the next, independently visible car.
          del self.seen[matches[0]]
        else:
          alert = True
      self.seen[item.track_id] = t, item
    return alert


class EarlyCutinLimit:
  """Gate only the weakest, unselected two-list request. Never add a second deceleration."""

  def __init__(self):
    self.evidence = CutinConfirmation()
    self.pending: tuple[int, CutinAlertCandidate] | None = None

  def limit(self, sm: Any, now: int, native: float | None, active: bool, gap: float, a_desired: float) -> float | None:
    cs, state, radar = sm['carState'], sm['selfdriveState'], sm['radarState']
    if not active or sm['controlsState'].forceDecel:
      self.evidence.observe(sm, now, False)
      self.pending = None
      return native
    allowed = (state.enabled and state.active and sm['carControl'].longActive and cs.canValid
               and not (cs.gasPressed or cs.brakePressed or cs.steeringPressed or cs.leftBlinker or cs.rightBlinker)
               and sm.all_checks(['carState', 'selfdriveState', 'carControl', 'controlsState'])
               and str(cs.gearShifter) == 'drive' and not cs.standstill)
    confirmed = self.evidence.observe(sm, now, allowed)
    # No new source of negative acceleration. Preserve more urgent limits,
    # already selected leads and the independent radar-only safety path.
    pending, self.pending = self.pending, None
    if native != CUTIN_PREDECEL_MAX_ACCEL_LIMIT:
      return native
    p = _point(radar.leadCutInRisk)
    if not (2. < p.d_rel <= 45. and -75. < p.v_rel <= -.1 and 0. < abs(p.y_rel) < 7.):
      return native
    if any(lead.status and lead.radarTrackId == p.track_id for lead in (radar.leadOne, radar.leadTwo)):
      return native
    t = sm.logMonoTime['radarState']
    # Losing just the candidate list while the same risk remains must not
    # turn a held first sample into an independent radar-only request.
    held = pending and 0 <= t - pending[0] <= _MAX_NS and _continuous(p, pending[1], t - pending[0])
    if not held and _joint(radar) != p:
      return native
    self.pending = (t, p)
    if confirmed == p and math.isfinite(gap) and p.d_rel < gap:
      return native
    # Do not ask for acceleration into a potential merge. Preserve ongoing
    # deceleration up to the native ceiling. No second additive brake term.
    return max(native, min(0., a_desired))
