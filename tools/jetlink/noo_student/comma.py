"""A read-only source on comma. One request over an authenticated SSH session per snapshot."""
from __future__ import annotations

from collections import deque
import json
import re
import select
import sys
import time
import numpy as np


def snapshot(sm, history, now):
  current = sm['modelV2']
  backend = str(getattr(current.meta, 'nooBackend', 'unknown'))
  if backend != 'baseOnly' or not sm.valid['modelV2'] or not sm.alive['modelV2']:
    return {}
  if not (sm.valid['liveCalibration'] and str(sm['liveCalibration'].calStatus) == 'calibrated' and
          0 <= now - sm.logMonoTime['liveCalibration'] < 1_000_000_000):
    return {}
  old = next((p for p in reversed(history) if now-p[0] >= 400_000_000), None)
  if not history or old is None:
    return {}
  c, p, v = sm['carState'], sm['carrotMan'], sm['carrotNavi']
  g = v.guidanceCurrent
  if not (sm.valid['carrotNavi'] and v.connected and v.sessionId and v.navigationStatus.guidanceActive
          and not v.navigationStatus.offRoute and v.route.meta.present and g.meta.present
          and v.navigationStatus.meta.present and 2 <= len(v.route.polyline) <= 4096):
    return {}
  return {
    'backend':backend, 'frame':current.frameId, 'now':now, 'camera_ns':current.timestampEof, 'valid':True,
    'cs':[sm.logMonoTime['carState'], bool(sm.valid['carState']), c.vEgo, c.aEgo, str(c.gearShifter)=='drive',
          c.steeringAngleDeg, c.steeringRateDeg, int(c.rightBlinker)-int(c.leftBlinker)],
    'imu':history[-1], 'history':old,
    'pos':[sm.logMonoTime['carrotMan'], bool(sm.valid['carrotMan']), p.xPosLon, p.xPosLat, p.xPosAngle,
           p.positionFixMonoTime, p.positionHeadingValid, p.positionSource],
    'session':[sm.logMonoTime['carrotNavi'], True, '', v.route.meta.receivedMonoTimeNanos,
               g.meta.receivedMonoTimeNanos, g.turnType, g.distanceM, True, v.navigationStatus.meta.receivedMonoTimeNanos],
    'points':np.asarray([(q.longitude, q.latitude) for q in v.route.polyline], np.float32).tolist(),
  }


def main():
  import openpilot.cereal.messaging as messaging
  sm = messaging.SubMaster(['modelV2','carState','livePose','carrotMan','carrotNavi','liveCalibration'], poll='livePose')
  history = deque(maxlen=32)
  while True:
    sm.update(60)
    if sm.updated['livePose']:
      pose = sm['livePose'].angularVelocityDevice
      history.append([sm.logMonoTime['livePose'], bool(sm.valid['livePose'] and pose.valid), pose.z])
    if not select.select([sys.stdin], [], [], 0)[0]:
      continue
    req = sys.stdin.readline(40)
    if not re.fullmatch('[a-f0-9]{32}\\n', req):
      return
    try:
      result = snapshot(sm, history, time.monotonic_ns())
      line = json.dumps([req.strip(), result], separators=(',', ':'), allow_nan=False)
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
      line = json.dumps([req.strip(), {}])
    print(line, flush=True)


if __name__ == '__main__':
  main()
