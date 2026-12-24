"""Lane-relative, time-based side entry detection. Coordinates are fractions of full camera FOV."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace
from functools import cached_property
import math

from .camera_entry import Contact, append_contact, partial_body_motion, straddling_car, visual_entry

CLASSES = {2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}
MAX_GAP = 0.27
# Coordinates are signed lane widths from the centre of our own lane.
# At the outer boundary the centre may already belong to the next lane.
ADJACENT_LIMIT = 1.5


@dataclass(frozen=True)
class Box:
  x1: float
  y1: float
  x2: float
  y2: float
  score: float
  cls: int
  bottom_clipped: bool = False

  @property
  def mid(self):
    return 0.5 * (self.x1 + self.x2)

  def valid(self, *, virtual_wide=False):
    return .25 <= self.score <= 1 and self.geometry(virtual_wide=virtual_wide)

  def geometry(self, *, virtual_wide=False):
    return (
      self.cls in CLASSES
      and 0 <= self.x1 < self.x2 <= 1
      and 0 <= self.y1 < self.y2 <= 1
      and self.x2 - self.x1 > 0.012
      # At 30 m a typical sedan spans ~10 rows on a 640x400 wide
      # preview. Only the calibrated virtual tracker uses those boxes.
      and (self.y2 - self.y1 > .035 or (virtual_wide and self.y2 - self.y1 >= .0225 and self.score >= .60))
    )

  def overlap(self, b):
    area = max(0.0, min(self.x2, b.x2) - max(self.x1, b.x1)) * max(0.0, min(self.y2, b.y2) - max(self.y1, b.y1))
    total = (self.x2 - self.x1) * (self.y2 - self.y1) + (b.x2 - b.x1) * (b.y2 - b.y1)
    return area / max(1e-8, total - area)


@dataclass(frozen=True)
class Lane:
  # Each polyline stores (image row, image column, forward range). Closest point first.
  left: tuple
  right: tuple
  path: tuple
  focal: float = 0.0
  virtual_width: float = 0.0

  @staticmethod
  def at(points, y):
    for (y0, x0, d0), (y1, x1, d1) in zip(points, points[1:], strict=False):
      if y0 >= y >= y1 and y0 - y1 > 1e-5:
        t = (y0 - y) / (y0 - y1)
        return x0 + (x1 - x0) * t, d0 + (d1 - d0) * t
    return None

  def measure(self, box):
    if box.bottom_clipped or box.y2 >= 0.985:
      return None
    left, right, path = (self.at(points, box.y2) for points in (self.left, self.right, self.path))
    if left is None or right is None or path is None:
      return None
    w = right[0] - left[0]
    d = (left[1] + right[1]) / 2
    if self.virtual_width:
      # The wide camera spans just ~20 pixels per 3.2 m at 30 m. Only a
      # calibrated, bounded path can use this smaller angular separation.
      if not (0 < self.focal and 2.5 <= d <= VIRTUAL_MAX and 0 < w <= 2.5
              and abs(w * d / self.focal - self.virtual_width) <= .15 * self.virtual_width):
        return None
    elif not (0.055 <= w <= 2.5 and 2.5 <= d < 55):
      return None
    if not abs(left[1] - right[1]) < max(1.0, 0.25 * d):
      return None
    center = (left[0] + right[0]) / 2
    if abs(path[0] - center) > 0.38 * w:
      return None
    width_m = w * d / self.focal if self.focal > 0.0 else None
    return (box.mid - center) / w, (box.x2 - box.x1) / (2 * w), d, (path[0] - center) / w, width_m


def _rotation(angles):
  roll, pitch, yaw = angles
  cr, cp, cy = map(math.cos, (roll, pitch, yaw))
  sr, sp, sy = map(math.sin, (roll, pitch, yaw))

  def rotate(x, y, z):
    a, b = cr * y - sr * z, sr * y + cr * z
    ahead, down = cp * x + sp * b, -sp * x + cp * b
    return cy * ahead - sy * a, sy * ahead + cy * a, down

  return rotate


def _camera(calibration, sensor, shape, wide):
  configs = {'ox03c10': (1928, 1208, 2648.0), 'ar0231': (1928, 1208, 2648.0), 'os04c10': (1344, 760, 1141.5)}
  if sensor not in configs or tuple(shape) != configs[sensor][:2] or calibration.get('calStatus') != 'calibrated':
    return None
  w, h, f = configs[sensor]
  if len(calibration.get('rpyCalib', ())) != 3:
    return None
  roll, pitch, yaw = calibration['rpyCalib']
  if not (abs(roll) < 0.25 and abs(pitch) < 0.25 and abs(yaw) < 0.3):
    return None
  device = _rotation((roll, pitch, yaw))
  if wide:
    # Same order as the onroad projection. The wide pinhole approximation
    # is unsuitable for feeding a vehicle controller near the fisheye edges.
    angles = calibration.get('wideFromDeviceEuler', [])
    if len(angles) != 3 or not all(abs(a) < 0.25 for a in angles):
      return None
    wide_from_device = _rotation(angles)
    f = 425.25 if sensor == 'os04c10' else 567.0

  def pixels(line, ground=None, minimum=4):
    points = []
    xs, ys = line['x'], line['y']
    zs = line['z'] if ground is None else ground
    if len(xs) != len(ys) or len(xs) != len(zs) or not minimum <= len(xs) <= 33:
      return ()
    for x, y, z in zip(xs, ys, zs, strict=False):
      if not all(math.isfinite(v) for v in (x, y, z)):
        return ()
      if x < 1.5 or x > 65:
        continue
      point = device(x, y, z)
      forward, lateral, down = wide_from_device(*point) if wide else point
      if forward <= 1:
        return ()
      row = 0.5 + f * down / (h * forward)
      col = 0.5 + f * lateral / (w * forward)
      if points and (row >= points[-1][0] or x <= points[-1][2]):
        break
      points.append((row, col, x))
    return tuple(points)

  return pixels, f / w


def project(model, calibration, sensor, shape, wide=False):
  """Rotate modelV2's calibrated device-frame points into the selected full camera.

  The road lines already include camera height in z. Position uses their mean ground
  height at the same forward distance. Never substitute a fixed pixel lane.
  """
  lines = model['laneLines']
  if len(lines) != 4 or len(model['laneLineProbs']) != 4 or not all(0.35 <= p <= 1 for p in model['laneLineProbs'][1:3]):
    return None

  camera = _camera(calibration, sensor, shape, wide)
  if camera is None:
    return None
  pixels, focal = camera
  left, right = pixels(lines[1]), pixels(lines[2])
  if min(len(left), len(right)) < 3:
    return None
  ground = []
  for x in model['position']['x']:
    if x < 1.5 or x > 65:
      ground.append(0.0)
      continue
    heights = []
    for line in lines[1:3]:
      # Lane line x values are not necessarily sampled on the path's time grid.
      for i, (x0, x1) in enumerate(zip(line['x'], line['x'][1:], strict=False)):
        if x0 <= x <= x1 and x1 > x0:
          heights.append(line['z'][i] + (line['z'][i + 1] - line['z'][i]) * (x - x0) / (x1 - x0))
          break
    if len(heights) != 2:
      break
    ground.append(sum(heights) / 2)
  pos = {axis: model['position'][axis][: len(ground)] for axis in ('x', 'y')}
  path = pixels(pos, ground)
  return Lane(left, right, path, focal) if len(path) >= 3 else None


VIRTUAL_MAX = 30
DEFAULT_WIDTH = 3.2  # lane_planner_2 default, in metres


def _lane_width(model):
  lines, probs = model['laneLines'], model['laneLineProbs']
  if len(lines) != 4 or len(probs) != 4 or not all(.60 <= p <= 1 for p in probs[1:3]):
    return None
  left, right = lines[1:3]
  widths = []
  for x, xr, l, r in zip(left['x'], right['x'], left['y'], right['y'], strict=False):
    if 4 <= x <= 16 and abs(x - xr) < .1:
      if not 2.7 <= r - l <= 4.2 or not l < 0 < r:
        return None
      widths.append(r - l)
  if len(widths) >= 3 and max(widths) - min(widths) <= .4:
    return sum(widths) / len(widths)
  return None


def _stations(position, height):
  """Sample only the continuous, time- and uncertainty-bounded part of the plan."""
  xs, ys, zs, times, std = (position.get(k, ()) for k in ('x', 'y', 'z', 't', 'yStd'))
  if not (4 <= len(xs) <= 33 and all(len(a) == len(xs) for a in (ys, zs, times, std))
          and 0 <= times[0] <= .1 and abs(xs[0]) <= .5 and abs(ys[0]) <= .3 and abs(zs[0]) <= .3):
    return ()
  samples = []
  x = 2
  for i in range(1, len(xs)):
    a, b = xs[i - 1], xs[i]
    if not (math.isfinite(a) and math.isfinite(b) and a < b and times[i - 1] < times[i]
            and 0 < std[i - 1] <= .30 and 0 < std[i] <= .30
            and abs(ys[i] - ys[i - 1]) <= .35 * (b - a) and abs(zs[i] - zs[i - 1]) <= .25 * (b - a)):
      break
    while x <= b and x <= VIRTUAL_MAX:
      t = (x - a) / (b - a)
      y, z, seconds = (v[i - 1] + t * (v[i] - v[i - 1]) for v in (ys, zs, times))
      if not (0 < seconds <= 3.0 and .4 <= z + height <= 3.0):
        return tuple(samples)
      samples.append((x, y, z + height))
      x += 2
    if x > VIRTUAL_MAX:
      break
  return tuple(samples)


@dataclass(frozen=True)
class Corridor:
  points: tuple
  width: float

  def project(self, calibration, sensor, shape, wide=False):
    camera = _camera(calibration, sensor, shape, wide)
    if camera is None:
      return None
    pixels, focal = camera
    xs, ys, zs = zip(*self.points, strict=True)

    def line(offset):
      return pixels({'x': xs, 'y': [y + offset for y in ys], 'z': zs}, minimum=3)

    left, right, path = line(-self.width / 2), line(self.width / 2), line(0)
    n = min(len(left), len(right), len(path))
    return Lane(left[:n], right[:n], path[:n], focal, self.width) if n >= 3 else None


@dataclass
class _Prediction:
  position: dict
  height: float

  @cached_property
  def points(self):
    return _stations(self.position, self.height)


class VirtualPath:
  """One causal width estimate and one three-model stability window per stream."""
  def __init__(self):
    self.previous = self.measured_at = None
    self.width = DEFAULT_WIDTH
    self.history = deque(maxlen=3)

  def update(self, model, calibration, stream, changing, *, needed=True):
    frame, stamp = model['frameId'], model['timestampEof']
    if self.previous:
      key, last, ts = self.previous
      if stream != key or frame <= last or stamp <= ts or stamp - ts > 500_000_000:
        self.width, self.measured_at = DEFAULT_WIDTH, None
        self.history.clear()
      elif frame != last + 1 or stamp - ts >= 75_000_000:
        self.history.clear()
    self.previous = stream, frame, stamp
    heights = calibration.get('height', ())
    if changing or calibration.get('calStatus') != 'calibrated' or len(heights) != 1 or not .7 <= heights[0] <= 2.5:
      self.history.clear()
      return None
    width = _lane_width(model)
    if width is not None:
      if self.measured_at is None and not self.history:
        self.width = width
      self.measured_at = stamp
    elif self.measured_at is None or stamp - self.measured_at > 2_000_000_000:
      width = DEFAULT_WIDTH
    if width is not None:
      # A lane-width change must not look like a suddenly moving car.
      self.width += max(-.01, min(.01, .15 * (width - self.width)))
    # Keep the last three raw predictions even while paint is visible. Sample
    # them lazily, so a loss of paint does not incur a three-frame blind spot.
    self.history.append(_Prediction(model['position'], heights[0]))
    return self.corridor() if needed else None

  def corridor(self):
    if len(self.history) < 3:
      return None
    stable = []
    for group in zip(*(frame.points for frame in self.history), strict=False):
      _, ys, zs = zip(*group, strict=True)
      if max(ys) - min(ys) > .15 or max(zs) - min(zs) > .10:
        break
      stable.append(group[-1])
    return Corridor(tuple(stable), self.width) if len(stable) >= 3 else None


def virtual_view(lane, width, height):
  if lane is None or not lane.virtual_width:
    return None
  return {'width_m': round(lane.virtual_width, 3), 'range_m': lane.path[-1][2],
          'lines': [[[round(x * width, 2), round(y * height, 2)] for y, x, _ in p] for p in (lane.left, lane.right)]}


@dataclass
class _Track:
  key: int
  side: int
  box: Box
  last: float
  state: str = 'adjacent'
  outside: bool = False
  entered: float | None = None
  count: int = 0
  best: float = 0.0
  history: deque = field(default_factory=deque)
  contacts: tuple = ()
  identity_at: float | None = None
  body_history: tuple = ()
  car_hits: int = 0
  # Time and image bounds from real YOLO hits only. Lane history, contacts
  # and warning evidence have separate lifetimes and cannot read this trail.
  images: tuple = ()

  def sample(self, box, measure, now, *, real_lane=False):
    center, half_width, distance, path, width_m = measure
    pos = self.side * center
    # Positive clearance = outside. Negative = near corner over the lane boundary.
    gap = pos - half_width - 0.5
    relative = self.side * (center - path)
    clipped = box.x1 <= 0.004 or box.x2 >= 0.996
    self.last, self.box = now, box
    self.best = max(box.score, self.best)
    history = self.history
    while history and now - history[0][0] > 1.1:
      history.popleft()
    if history and (abs(pos - history[-1][1]) > 0.34 or abs(gap - history[-1][2]) > 0.40):
      self.outside = False
      history.clear()
      self.contacts = self.body_history = ()
      self.identity_at = None
      self.images = ()
      self.state, self.entered, self.count = 'unknown', None, 0
    self.images = tuple(p for p in self.images[-21:] if now - p[0] <= 1.1) + ((now, box),)
    history.append((now, pos, gap, relative, distance))
    # A new, unambiguous detection after a pause can refresh the image
    # identity even while lane/contact accumulation starts again at one.
    if len(self.images) >= 2 and box.score >= .45:
      self.identity_at = now
    previous = self.state
    entry = None
    if width_m is not None and 2.5 <= width_m <= 4.8:
      inner = box.x1 if self.side > 0 else box.x2
      point = Contact(
        round(now * 1e9),
        box.cls,
        clipped,
        self.side,
        distance,
        pos * width_m,
        abs(relative) * width_m,
        gap * width_m,
        -self.side * inner,
        -self.side * (inner if clipped else box.mid),
        box.y2 - box.y1,
      )
      # Class changes can reach this point on an existing track only
      # after the one-to-one geometric association below.
      self.contacts = append_contact(self.contacts, point, same_vehicle=True)
      if box.cls in (5, 7) and gap < 0 and not clipped:
        self.body_history = append_contact(self.body_history[-3:], point, same_vehicle=True)
      else:
        self.body_history = ()
      if gap < 0 and box.score >= 0.35:
        entry = visual_entry(self.key, self.contacts, width_m)
    else:
      self.contacts = self.body_history = ()
    if gap >= 0.015 and pos > 0.57:
      self.outside = True
    past = [p for p in history if now - p[0] >= 0.14]
    approaching = False
    velocity = 0.0
    if past and len(history) >= 3:
      origin = max(past, key=lambda p: p[2])
      dt = now - origin[0]
      velocity = (origin[2] - gap) / dt
      approaching = (
        velocity >= 0.10 and origin[2] - gap >= 0.055 and origin[1] - pos >= 0.045 and origin[3] - relative >= 0.025 and gap - history[-2][2] <= 0.025
      )
    if self.state == 'confirmed':
      if gap > 0.07 or pos < -0.5:
        self.state, self.outside = 'cleared', False
    elif self.outside and approaching and self.best >= 0.35 and pos >= -0.1:
      if gap <= -0.015:
        if self.entered is None:
          self.entered = now
        self.count += 1
        self.state = 'entering'
        if self.count >= 2 and now - self.entered >= 0.07 and gap <= -0.05 and not clipped and box.score >= 0.35 and pos <= 0.82:
          self.state = 'confirmed'
      else:
        self.state, self.entered, self.count = 'approach', None, 0
    elif self.state in ('approach', 'entering'):
      self.entered, self.count = None, 0
      self.state = 'canceled'
    elif self.state in ('cleared', 'unknown', 'canceled'):
      self.state = 'adjacent'
    if entry is not None and self.outside and pos >= -0.1:
      self.state = 'confirmed'
      if self.entered is None:
        self.entered = now
    partial = (not self.outside and entry is None and box.cls in (5, 7) and box.score >= .45
               and width_m is not None and partial_body_motion(self.body_history, width_m))
    self.car_hits = (min(5, self.car_hits+1) if real_lane and box.cls == 2 and box.score >= .50
                     and not clipped and not box.bottom_clipped and gap < 0 else 0)
    car = (self.car_hits == 5 and entry is None and not self.outside and box.score >= .60
           and straddling_car(self.contacts, width_m))
    return {
      **({'partial_body': partial} if partial else {}),
      **({'partial_car': True} if car else {}),
      'id': self.key,
      'entry': entry,
      'side': 'left' if self.side < 0 else 'right',
      'kind': CLASSES[box.cls],
      'confidence': round(box.score, 4),
      'image_hits': len(self.images),
      'box': [round(v, 5) for v in (box.x1, box.y1, box.x2, box.y2)],
      'clipped': clipped,
      'state': self.state,
      'changed': self.state != previous,
      'gap': round(gap, 4),
      'inward': round(velocity, 4),
      'range_estimate': round(distance, 2),
      'lateral_lane_widths': round(center, 4),
      'entered_at': self.entered,
    }


def _same_vehicle(previous, box):
  # A changed label needs stronger geometric evidence than an ordinary
  # same-class match. An occlusion or a different silhouette starts afresh.
  return (previous.cls in (2, 5, 7) and box.cls in (2, 5, 7)
          and previous.overlap(box) >= .60
          and .8 <= (box.x2 - box.x1) / (previous.x2 - previous.x1) <= 1.25
          and .8 <= (box.y2 - box.y1) / (previous.y2 - previous.y1) <= 1.25)


def _compatible_boundary(previous, box, current, side):
  # Compare the SAME current box in both projections. A boundary moving
  # through the car must never supply the missing evidence of a crossing.
  old = previous.measure(box)
  if old is None:
    return False
  a, b = (side * m[0] - m[1] - .5 for m in (old, current))
  return ((a < 0) == (b < 0) and abs(a - b) <= .02
          and abs(old[0] - current[0]) <= .04
          and abs(old[3] - current[3]) <= .04
          and abs(old[2] - current[2]) <= max(.25, .025 * current[2])
          and old[4] is not None and current[4] is not None and abs(old[4] - current[4]) <= .15)


@dataclass(frozen=True)
class _Identity:
  # Never store lane crossing, measurement contacts, confirmation or decel.
  frame: int
  last: float
  virtual: bool
  side: int
  box: Box
  pos: float
  distance: float
  established: float
  body: tuple
  images: tuple
  interrupted: bool = False


def moving_identity(prior, box, frame, stamp, visible):
  """Use a short measured trajectory only to identify a fresh, uniquely placed hit."""
  old = prior.box
  dt = stamp - prior.last
  if (prior.virtual or len(prior.images) < 3 or not 2 <= frame - prior.frame <= 3 or not .075 <= dt <= .155
      or box.cls != old.cls or box.cls not in (2, 5, 7) or box.score < .55 or old.overlap(box) < .35):
    return False
  (ta, a), (tb, b), (tc, c) = prior.images[-3:]
  width, height = old.x2-old.x1, old.y2-old.y1
  if (tc != prior.last or not .035 <= tb-ta <= .065 or not .035 <= tc-tb <= .065
      or any(q.cls != box.cls or q.score < .50 or q.bottom_clipped or not .004 < q.x1 < q.x2 < .996
             or not .86 <= (q.x2-q.x1)/width <= 1.16 or not .86 <= (q.y2-q.y1)/height <= 1.16
             for q in (a, b, c, box))):
    return False
  u, v = (b.mid-a.mid)/(tb-ta), (c.mid-b.mid)/(tc-tb)
  if u*v <= 0 or abs(u-v) > .30 * max(abs(u), abs(v)):
    return False
  dx = (c.mid-a.mid) * dt/(tc-ta)
  dy = (c.y2-a.y2) * dt/(tc-ta)
  if abs(dx) > .48*width or abs(dy) > .18*height:
    return False
  expected = replace(old, x1=old.x1+dx, x2=old.x2+dx, y1=old.y1+dy, y2=old.y2+dy)
  return (expected.overlap(box) >= .80
          and all(q is box or (expected.overlap(q) < .15 and box.overlap(q) < .15) for q in visible))


class Tracker:
  def __init__(self):
    self.next_key = 1
    self.clear()

  def clear(self):
    self.last_time = self.last_frame = self.last_lane = None
    self.tracks = {}
    self.identities = {}

  def _remember(self, used=()):
    lane = self.last_lane
    if lane is None:
      return
    for tid, tr in self.tracks.items():
      if tid in used or tr.box.cls == 3 or tr.box.bottom_clipped:
        continue
      # A new object can miss its second exposure or be sampled on
      # alternate ticks. Permit one strong second match after a single
      # miss. The first sample grants no warning history.
      first = tr.identity_at is None and len(tr.images) == 1 and tr.box.score >= .35
      if first or tr.identity_at is not None:
        _, pos, _, _, distance = tr.history[-1]
        self.identities[tid] = _Identity(self.last_frame, tr.last, bool(lane.virtual_width), tr.side, tr.box, pos, distance,
                                         tr.last if first else tr.identity_at, () if first else tr.body_history, tr.images)

  def pause(self):
    """Retain only a short visual identity and the separate warning history."""
    self._remember()
    self.tracks = {}

  def interrupt(self):
    """Keep only the measured silhouette across a short timing or projection hold."""
    self.pause()
    self.identities = {k: replace(v, body=(), interrupted=True) for k, v in self.identities.items()}

  def _recover(self, frame, stamp, lane, probes, visible, blocked):
    recovered, pending = {}, {}
    for key, prior in self.identities.items():
      old = prior.box
      # Several consecutive busy road slots can outlast motion matching.
      # Recover only an ID. An interrupted stream or an established image
      # sequence with recent strong detections is required across this gap.
      stable = (len(prior.images) >= 6 and prior.last - prior.established <= .155
                and sum(1 for at, b in prior.images[-6:] if prior.last-at <= .31 and b.overlap(old) >= .70) >= 5)
      extended = stable or (prior.interrupted and len(prior.images) >= 3)
      frames, window = (5, .255) if extended else (3, .155)
      # At an interruption, test the strength of the measured history
      # at its last exposure. A later strong match must re-establish it.
      expired = stamp - prior.established > .5
      if (prior.virtual != bool(lane.virtual_width)
          or (expired and (not extended or prior.last - prior.established > .5))
          or not 0 < frame - prior.frame <= frames or not 0 < stamp - prior.last <= window):
        continue
      # A car without a valid lane measurement can still occlude this one.
      seen = [b for b in visible if old.overlap(b) >= .20]
      if not seen:
        pending[key] = prior
        continue
      if len(seen) != 1:
        continue
      i = next((j for j, (b, _) in enumerate(probes) if b is seen[0]), None)
      if i is None or i in blocked:
        continue
      box, m = probes[i]
      if (box.bottom_clipped
          or abs(prior.side*m[0] - prior.pos) > .20 or abs(m[2] - prior.distance) > min(4., .22 * prior.distance)
          or not .004 < box.x1 < box.x2 < .996 or not .004 < old.x1 < old.x2 < .996):
        continue
      if not _same_vehicle(old, box):
        if not expired and moving_identity(prior, box, frame, stamp, visible):
          # A displacement fit cannot supply past positions, radar evidence,
          # lane contacts or an alert. Start over using only the real box.
          recovered[i] = (key, stamp, (), ()) if i not in recovered else None
        continue
      if (len(prior.images) == 1 and (frame - prior.frame > 2 or stamp - prior.last > .105
          or old.overlap(box) < .80 or box.score < .45 or max(old.score, box.score) < .55
          or (old.cls != box.cls and {old.cls, box.cls} != {5, 7}))):
        continue
      if expired and (old.overlap(box) < .80 or box.score < .45):
        continue
      body = prior.body
      if frame - prior.frame > 3 or stamp - prior.last > .155:
        # Even a valid, lower confidence YOLO measurement can preserve
        # the number if an established outline agrees almost exactly.
        exact = stable and old.cls == box.cls and old.overlap(box) >= .82 and frame - prior.frame == 4
        if not exact and (old.overlap(box) < .70 or box.score < .40):
          continue
        body = ()
      recovered[i] = (key, prior.established, body, prior.images) if i not in recovered else None
    self.identities = pending
    return recovered

  def observe(self, frame, stamp, boxes, lane, ego_change=False):
    if not math.isfinite(stamp) or lane is None or ego_change:
      self.clear()
      return []
    if self.last_time is not None:
      if frame <= self.last_frame or stamp <= self.last_time:
        return []
      if stamp - self.last_time > MAX_GAP or frame - self.last_frame > 6:
        self.clear()
    previous = self.last_lane
    switched = previous is not None and bool(previous.virtual_width) != bool(lane.virtual_width)
    probes, matches = [], []
    # A single YOLO query can carry both car and truck scores. Nearly identical
    # geometry must not compete with itself in the one-to-one assignment.
    unique = []
    virtual_wide = bool(lane.virtual_width and 0 < lane.focal < .5)
    for box in sorted(boxes, key=lambda b: -b.score):
      if not box.valid(virtual_wide=virtual_wide) or any(box.overlap(old) > 0.97 for old in unique):
        continue
      unique.append(box)
      measure = lane.measure(box)
      # Keep the raw detection for display and ambiguity checks. Never
      # carry approach/contact history through a second neighbouring lane,
      # including for an already matched truck or a virtual boundary.
      if not measure or not abs(measure[0]) < ADJACENT_LIMIT:
        continue
      for key, tr in self.tracks.items():
        if stamp - tr.last > MAX_GAP or (tr.box.cls == 3) != (box.cls == 3):
          continue
        score = box.overlap(tr.box)
        if score >= 0.20 and abs(tr.box.mid - box.mid) <= 0.16:
          matches.append((score, key, len(probes)))
      probes.append((box, measure))
    assigned, used, ambiguous = {}, set(), set()
    for score, key, i in sorted(matches, reverse=True):
      if i in assigned or key in used or i in ambiguous:
        continue
      if any((other_i == i) != (other_key == key) and abs(score - s) <= 0.08 for s, other_key, other_i in matches):
        ambiguous.add(i)
        continue
      assigned[i] = key
      used.add(key)
    self._remember(used)
    recovered = self._recover(frame, stamp, lane, probes, unique, ambiguous | assigned.keys())
    self.last_frame, self.last_time, self.last_lane = frame, stamp, lane
    current = {}
    observations = []
    for i, (box, m) in enumerate(probes):
      if i in ambiguous:
        continue
      motion_restored = False
      tr = self.tracks.get(assigned.get(i))
      if tr is not None and tr.box.cls != box.cls and not _same_vehicle(tr.box, box):
        tr = None
      if tr is None:
        if abs(m[0]) < 0.5:
          continue
        key, established, body, images = recovered.get(i) or (self.next_key, None, (), ())
        motion_restored = established is not None and not images
        if established is None:
          self.next_key += 1
        tr = _Track(key, -1 if m[0] < 0 else 1, box, stamp, identity_at=established, body_history=body, images=images)
      elif switched and (not _compatible_boundary(previous, box, m, tr.side)
                         or (lane.virtual_width and any(c.distance > VIRTUAL_MAX for c in tr.contacts))):
        # Physical identity is continuous. Crossing evidence is not comparable.
        tr = _Track(tr.key, tr.side, box, stamp, images=tr.images)
      current[tr.key] = tr
      observation = tr.sample(box, m, stamp, real_lane=not lane.virtual_width)
      if motion_restored:
        observation['motion_id_restored'] = True
      observation['basis'] = 'virtual' if lane.virtual_width else 'real'
      observations.append(observation)
    # A lost target must be reacquired from outside. No coasted confirmations.
    self.tracks = current
    return observations


# Use a narrow swept part of the vehicle itself. This is not a lane-width
# estimate. Nothing from this tracker supplies geometry to the lane tracker.
BODY_HALF = .85


def _offset(x, y, curvature):
  """Signed normal distance to the ego arc, right positive, including k=0."""
  k = curvature
  return (2*y - k*(x*x + y*y)) / (1 + math.hypot(1 - k*y, k*x))


@dataclass(frozen=True)
class EgoPath:
  stream: tuple
  axes: tuple
  height: float
  focal: float
  aspect: float
  speed: float
  yaw: float
  steering: float
  lead: tuple | None
  width: float = DEFAULT_WIDTH

  @classmethod
  def create(cls, stream, calibration, car, pose, model, width=DEFAULT_WIDTH):
    _, _, sensor, shape, *_ = stream
    camera = _camera(calibration, sensor, shape, True)
    heights = calibration.get('height', ())
    yaw, speed = pose.get('yaw'), car['vEgo']
    # Device frame y is right. The K5 CAN yaw rate is positive left.
    if (not camera or len(heights) != 1 or not .7 <= heights[0] <= 2.5
        or yaw is None or not 3. <= speed <= 40. or not abs(yaw) <= .12
        or not abs(yaw + car['yawRate']) < .025 or not abs(yaw / speed) <= .018):
      return None
    device = _rotation(calibration['rpyCalib'])
    wide = _rotation(calibration['wideFromDeviceEuler'])
    # Columns of the forward rotation. Dot with each to invert a camera ray.
    axes = tuple(wide(*device(*axis)) for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1)))
    return cls(stream, axes, heights[0], camera[1], shape[1]/shape[0], speed, yaw,
               car['steeringAngleDeg'], model.get('current_lead'), width)

  @property
  def curvature(self):
    return self.yaw / self.speed

  def ground(self, u, v):
    ray = (1., (u - .5) / self.focal, (v - .5) * self.aspect / self.focal)
    x, y, down = (sum(a*b for a, b in zip(axis, ray, strict=True)) for axis in self.axes)
    if down <= 0:
      return None
    x, y = x*self.height/down, y*self.height/down
    if not (4. <= x <= min(22., self.speed*2.5) and abs(y) <= 6. and abs(y) < .60*x):
      return None
    return x, y

  def matches_lead(self, x, y):
    if self.lead is None:
      return False
    lx, ly, v, sx, sy, sv = self.lead
    return (0 < sx <= min(5., .35*lx) and 0 < sy <= .90 and 0 < sv <= 3.
            and abs(x - lx) <= max(1., .18*x) and abs(y - ly) <= .65
            and 1. <= v <= self.speed - .4)

  def point(self, box, stamp):
    if not (box.valid() and box.score >= .55 and not box.bottom_clipped
            and .04 <= box.x1 and box.x2 <= .96 and .125 < box.y1 and box.y2 < .595):
      return None
    center = self.ground(box.mid, box.y2)
    if center is None:
      return None
    x, y = center
    offset = _offset(x, y, self.curvature)
    side = 1 if offset > 0 else -1
    edge = box.x1 if side > 0 else box.x2
    corner = self.ground(edge, box.y2)
    if corner is None:
      return None
    inner = side * _offset(*corner, self.curvature)
    # A turning side profile, a partial box or a suddenly wider detection
    # cannot reach into the ego footprint on width alone.
    half = abs(offset) - inner
    if not (.24 <= half <= 1.45 and abs(offset) <= 4.6 and abs(offset) < ADJACENT_LIMIT * self.width):
      return None
    gap = max(inner, abs(offset) - 1.0) - BODY_HALF
    contact = Contact(stamp, box.cls, False, side, x, abs(offset), abs(offset), gap,
                      -side * edge, -side * box.mid, box.y2 - box.y1)
    return _PathPoint(self, box, x, y, contact)


@dataclass(frozen=True)
class _PathPoint:
  path: EgoPath
  box: Box
  x: float
  y: float
  contact: Contact
  boundary_allows_entry: bool = True

  def compatible(self, previous):
    elapsed = self.contact.stamp - previous.contact.stamp
    return (self.path.stream == previous.path.stream and 0 < elapsed <= 75_000_000
            and self.contact.side == previous.contact.side and self.box.cls == previous.box.cls
            and abs(self.x - previous.x) <= min(1.2, .12*previous.x)
            and abs(self.y - previous.y) < .40
            and abs(self.path.steering - previous.path.steering) <= 2.
            and abs(self.path.yaw - previous.path.yaw) <= .018
            and abs(self.path.speed - previous.path.speed) <= .45
            and self.path.height == previous.path.height and self.path.axes == previous.path.axes)


def _entry_motion(history):
  """Express the earliest measurement in the current ego frame."""
  first, last = history[0], history[-1]
  x, y = first.x, first.y
  k = last.path.curvature
  for p, q in zip(history, history[1:], strict=False):
    dt = (q.contact.stamp - p.contact.stamp) * 1e-9
    theta = .5*(p.path.yaw + q.path.yaw)*dt
    travel = .5*(p.path.speed + q.path.speed)*dt
    # Midpoint integration of translation and inverse ego rotation.
    x, y = (math.cos(theta)*x + math.sin(theta)*y - travel*math.cos(theta/2),
            -math.sin(theta)*x + math.cos(theta)*y + travel*math.sin(theta/2))
  duration = (last.contact.stamp - first.contact.stamp) * 1e-9
  # Resolve a finite displacement along the tangent at its midpoint.
  angle = math.atan2(k*(last.x + x), 2 - k*(last.y + y))
  forward = ((last.x - x)*math.cos(angle) + (last.y - y)*math.sin(angle)) / duration
  inward = last.contact.side * (_offset(x, y, k) - _offset(last.x, last.y, k)) / duration
  return forward, inward


def _path_approach(history):
  """An observation only. Require actual inward motion after ego compensation."""
  if len(history) < 5:
    return False
  recent = history[-5:]
  a, _, m, p, q = recent
  if (q.contact.stamp - a.contact.stamp < 160_000_000 or a.contact.clearance < .10
      or q.contact.offset < .12 or q.contact.clearance > .95
      or q.contact.offset >= p.contact.offset or q.x > a.x + .15
      or max(abs(s.path.curvature - q.path.curvature) * s.x**2 for s in recent) > .28):
    return False
  if any(b.contact.offset - c.contact.offset < .045 or b.contact.clearance - c.contact.clearance < .04
         for b, c in ((a, m), (m, q))):
    return False
  forward, inward = _entry_motion(recent)
  return 1. <= forward <= q.path.speed + 1. and .35 <= inward <= min(2.8, .45*forward)


def _path_entry(key, history):
  if len(history) < 7 or history[-1].contact.stamp - history[0].contact.stamp < 300_000_000:
    return None
  p, q = history[-2:]
  # Current-model agreement on consecutive exposures. Never use a
  # forecast, a clipped box, or an extrapolated display track.
  if not all(s.boundary_allows_entry and s.path.matches_lead(s.x, s.y) for s in (p, q)):
    return None
  if (q.path.lead[0] > p.path.lead[0] + .25 or abs(q.path.lead[2] - p.path.lead[2]) > 1.5
      or max(p.contact.clearance, q.contact.clearance) > -.08
      or q.contact.offset >= p.contact.offset or q.contact.offset < .12
      or max(abs(s.path.curvature - q.path.curvature)*s.x**2 for s in history) > .28):
    return None
  entry = visual_entry(key, [s.contact for s in history], 2*BODY_HALF)
  if not entry:
    return None
  forward, inward = _entry_motion(history)
  lx, _, speed, *_ = q.path.lead
  # Reject crossing/oncoming traffic, movement caused by steering alone
  # and a target already turning out of the footprint.
  if not (1. <= forward <= q.path.speed - .25 and .35 <= inward <= min(2.8, .45*forward)
          and abs(forward - speed) <= max(1.5, .20*speed)
          and q.contact.offset - .6*inward > -BODY_HALF):
    return None
  entry['distance'] = max(entry['distance'], lx)
  entry['closingSpeed'] = min(entry['closingSpeed'], q.path.speed - speed, q.path.speed - forward)
  if not .4 <= entry['closingSpeed'] <= q.path.speed:
    return None
  return entry


class PathTracker:
  """Continuous, unambiguous wide measurements only, independent of lane IDs."""
  def __init__(self):
    self.next_key = 0x20000000
    self.clear()

  def clear(self):
    self.last_frame = None
    self.tracks = {}

  def observe(self, frame, stamp, boxes, path, *, lane=None, allow_entry=False):
    if self.last_frame is None or frame != self.last_frame + 1:
      self.clear()
    self.last_frame = frame
    current, observations = {}, []
    candidates = [b for b in boxes if b.valid()]
    for box in candidates:
      if sum(b.overlap(box) >= .25 for b in candidates) != 1:
        continue
      point = path.point(box, stamp)
      if point is None:
        continue
      # A measured second lane must also veto the metric track. Keep all
      # boxes above for the independent occlusion and unique-lead checks.
      measure = lane.measure(box) if lane is not None else None
      if measure is not None and not 0 < point.contact.side * measure[0] < ADJACENT_LIMIT:
        continue
      if lane is not None:
        # A visible line can veto a motion entry. A shallow overlap or
        # an unmeasurable boundary is insufficient for control in this mode.
        inside = measure is not None and abs(measure[0]) - measure[1] <= .45
        point = replace(point, boundary_allows_entry=inside)
      matches = [key for key, (hist, _, _) in self.tracks.items() if hist[-1].box.overlap(box) >= .40]
      if len(matches) > 1:
        continue
      history, entered, previous = (), None, 'adjacent'
      if matches:
        key = matches[0]
        past, at, old_state = self.tracks[key]
        old = past[-1]
        if (point.compatible(old) and sum(old.box.overlap(b) >= .40 for b in candidates) == 1
            and len(append_contact((old.contact,), point.contact)) == 2):
          history, entered, previous = past, at, old_state
      if not history:
        outside = abs(measure[0]) >= .5 if measure is not None else point.contact.offset >= .5 * path.width
        if not outside or point.contact.clearance < .10:
          continue
        key = self.next_key
        self.next_key += 1
      history = history[-15:] + (point,)
      entry = _path_entry(key, history) if allow_entry else None
      if entry and any(other is not box and (pos := path.ground(other.mid, other.y2))
                       and path.matches_lead(*pos) for other in candidates):
        entry = None
      entered = (entered or stamp * 1e-9) if entry else None
      state = 'confirmed' if entry else 'approach' if _path_approach(history) else 'adjacent'
      current[key] = history, entered, state
      observations.append(dict(id=key, basis='ego_path', side='left' if point.contact.side < 0 else 'right',
                               kind=CLASSES[box.cls], box=[round(v, 5) for v in (box.x1, box.y1, box.x2, box.y2)],
                               confidence=round(box.score, 4), clipped=False, changed=state != previous,
                               state=state, entered_at=entered, entry=entry,
                               range_estimate=round(point.x, 2), clearance_m=round(point.contact.clearance, 3),
                               lateral_m=round(point.contact.offset, 3), observations=len(history)))
    self.tracks = current
    return observations
