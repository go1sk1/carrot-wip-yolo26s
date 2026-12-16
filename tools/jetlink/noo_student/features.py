"""Causal, car- and model-independent input contract. Coordinates are forward/right in metres."""
from __future__ import annotations

import math
import numpy as np

SAMPLES = (10, 14, 18, 21)
HORIZON = np.array(SAMPLES, np.float32) ** 2 * (10. / 1024)
MAX_POINTS = 4096
FEATURE_COUNT = 35
MOTION_COUNT = 7
# Horizontal reflection. No geographic coordinates or absolute bearings enter the network.
ODD = tuple(range(2, 23))


class Reject(ValueError):
  """A sample lacks the information required for a prediction."""


def _nearest(points, lon, lat, bearing):
  route = np.asarray(points, dtype=np.float64)
  if route.ndim != 2 or route.shape[1] != 2 or not 2 <= len(route) <= MAX_POINTS:
    raise Reject('geometry')
  if not np.isfinite(route).all() or (np.abs(route) > [180, 85.05]).any():
    raise Reject('coordinates')
  en = (route - [lon, lat]) * [111320 * math.cos(math.radians(lat)), 110540]
  h = math.radians(bearing)
  xy = en @ np.array([[math.sin(h), math.cos(h)], [math.cos(h), -math.sin(h)]])
  ab = np.diff(xy, axis=0)
  lens = np.linalg.norm(ab, axis=1)
  if lens.max() > 2000:
    raise Reject('discontinuous route')
  along = np.clip(-(xy[:-1] * ab).sum(axis=1) / np.maximum(lens**2, 1e-9), 0, 1)
  closest = xy[:-1] + along[:, None] * ab
  distance = np.linalg.norm(closest, axis=1)
  possible = (lens > .1) & (distance < 20) & (ab[:, 0] > -.25 * lens)
  if not possible.any():
    raise Reject('off route or reversed')
  score = np.where(possible, distance + 4 * (1 - ab[:, 0] / np.maximum(lens, .1)), np.inf)
  i = int(score.argmin())
  s = np.r_[0., np.cumsum(lens)]
  s -= s[i] + along[i] * lens[i]
  if np.any(possible & (score < score[i] + 2.) & (np.abs(s[:-1] + along * lens) > 50)):
    raise Reject('ambiguous route')
  return xy - closest[i], s


def motion(speed, accel, yaw, prev_yaw, steering, rate, blinker):
  if not (.8 <= speed <= 40 and abs(accel) <= 8 and abs(yaw) < 1.1 and abs(prev_yaw) < 1.1
          and abs(steering) < 800 and abs(rate) < 1300 and blinker in (-1, 0, 1)):
    raise Reject('motion')
  return [speed / 15, accel / 3, yaw * 5, prev_yaw * 5, -steering / 90, -rate / 100, blinker]


def encode(speed, accel, yaw, prev_yaw, lon, lat, bearing, points, kind, modifier, metres, steering, rate, blinker):
  if not all(math.isfinite(v) for v in (speed, accel, yaw, prev_yaw, lon, lat, bearing, metres)):
    raise Reject('nonfinite')
  state = motion(speed, accel, yaw, prev_yaw, steering, rate, blinker)
  if not (abs(lon) <= 180 and abs(lat) <= 85.05 and 0 <= bearing <= 360 and 0 < metres < 100000):
    raise Reject('position or distance')
  if kind not in ('turn', 'fork', 'rotary') or modifier not in ('left', 'right', 'slight left', 'slight right', 'sharp left', 'sharp right'):
    raise Reject('untrained instruction')
  q, s = _nearest(points, lon, lat, bearing)
  if s[-1] < max(18., 2.5 * speed):
    raise Reject('short route')
  sign = 1. if 'right' in modifier else -1.
  ds = np.array([5, 10, 20, 30, 45, 70, 100, 130])
  dynamic = np.maximum(3., HORIZON * speed)
  d = np.r_[ds, dynamic]
  xx = np.interp(d, s, q[:, 0])
  yy = np.interp(d, s, q[:, 1])
  # Change of route tangent is invariant to heading bias.
  chord = math.atan2(yy[0], xx[0])
  rel = (yy * math.cos(chord) - xx * math.sin(chord)) / d
  near = math.exp(-metres / 40.)
  soon = math.exp(-metres / max(8., 4. * speed))
  x = np.r_[state, sign * near, sign * soon,
            sign * near * (kind == 'turn'), sign * near * (kind == 'fork'),
            yy[:4] / ds[:4], rel[:4], rel[8:],
            np.abs(rel[4:8]), near, soon, (kind == 'turn') * near, (kind == 'fork') * near,
            xx[8:] / dynamic].astype(np.float32)
  if x.shape != (FEATURE_COUNT,) or not np.isfinite(x).all():
    raise Reject('encoding')
  return x


def baseline(x):
  """Constant-yaw-rate and constant-speed reference. Only for estimating teacher residuals."""
  v = x[..., 0:1] * 15
  yaw = x[..., 2:3] / 5
  a = yaw * HORIZON
  dist = v * HORIZON
  return np.concatenate((dist * np.sinc(a / np.pi), dist * .5 * a * np.sinc(.5 * a / np.pi)**2,
                         v + np.zeros_like(a)), axis=-1).astype(np.float32)
