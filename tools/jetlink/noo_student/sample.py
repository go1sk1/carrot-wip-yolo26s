"""Only coherent, fresh measurements from one navigation session can form a sample."""
from __future__ import annotations

from .features import encode, Reject

# Carrot guidance codes seen in the training or held-out data. Unknowns fail closed.
CODES = {12: ('turn', 'left'), 13: ('turn', 'right'), 43: ('fork', 'right'),
         124: ('fork', 'right'), 131: ('rotary', 'slight right'), 132: ('rotary', 'slight right')}


def sample(now, cs, imu, history, pos, session, points):
  def fresh(stamp, max_age):
    return stamp > 0 and 0 <= now - stamp <= int(max_age * 1e9)

  if not cs[1] or not cs[4] or not fresh(cs[0], .15):
    raise Reject('car')
  if not imu[1] or not history[1] or not fresh(imu[0], .16) or not fresh(history[0], .60) or now - history[0] < 350_000_000:
    raise Reject('yaw history')
  if not pos[1] or not pos[6] or pos[7] != 'external_navi' or not fresh(pos[0], .30) or not fresh(pos[5], 2.):
    raise Reject('fix')
  if not session[1] or not session[7] or not fresh(session[0], 1.2) or not fresh(session[3], 6.) or not fresh(session[4], 2.) or not fresh(session[8], 2.):
    raise Reject('guidance')
  if session[5] not in CODES:
    raise Reject('unsupported cue')
  kind, modifier = CODES[session[5]]
  return encode(cs[2], cs[3], imu[2], history[2], pos[2], pos[3], pos[4], points, kind, modifier, session[6], *cs[5:8])
