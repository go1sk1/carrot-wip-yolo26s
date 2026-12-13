"""Calibrated image/ground projection and compact YOLOP masks; device independent."""
import base64
import bisect
import math
from typing import NamedTuple

from .runtime import MIN_GROUND_DISTANCE_M, finite

# Same road-camera intrinsics as common.transformations.camera.DEVICE_CAMERAS.
# No device/vehicle allowlist. Reject unknown intrinsics instead of guessing them.
CAMERAS = {'ar0231': (1928, 1208, 2648.), 'ox03c10': (1928, 1208, 2648.),
           'os04c10': (1344, 760, 1141.5)}


def rotation(rpy):
  r, p, y = rpy
  cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
  return ((cy*cp, cy*sp*sr-sy*cr, cy*sp*cr+sy*sr),
          (sy*cp, sy*sp*sr+cy*cr, sy*sp*cr-cy*sr), (-sp, cp*sr, cp*cr))


def interpolate(path, distance):
  xs = path['x']
  if not xs[0] <= distance <= xs[-1]:
    raise ValueError('outside_model_path')
  i = min(max(1, bisect.bisect_left(xs, distance)), len(xs) - 1)
  weight = (distance - xs[i-1]) / (xs[i] - xs[i-1])
  return tuple(path[k][i-1] + weight * (path[k][i] - path[k][i-1]) for k in ('y', 'z'))


class Geometry:
  def __init__(self, calibration, width, height):
    if calibration['sensor'] not in CAMERAS:
      raise ValueError('unknown_camera_intrinsics')
    self.sw, self.sh, self.focal = CAMERAS[calibration['sensor']]
    if (type(width) is not int or type(height) is not int or not 160 <= width <= 2688 or not 96 <= height <= 1520
        or abs(width / height - self.sw / self.sh) > .02):
      raise ValueError('cropped_or_invalid_image')
    self.width, self.height, self.rotation, self.camera_height = width, height, rotation(calibration['rpy']), calibration['height']

  def project(self, x, y, z):
    forward, right, down = (sum(a*b for a, b in zip(row, (x, y, z), strict=True)) for row in self.rotation)
    down += self.camera_height
    if forward <= .1:
      raise ValueError('behind_camera')
    return ((self.focal * right / forward + self.sw / 2) * self.width / self.sw,
            (self.focal * down / forward + self.sh / 2) * self.height / self.sh)

  def cross_section(self, x, y, z, normal):
    # Rotate the origin and transverse unit vector once per slice.
    r = self.rotation
    fx, fy, fz = (row[0]*x + row[1]*y + row[2]*z for row in r)
    fz += self.camera_height
    dx, dy, dz = (row[0]*normal[0] + row[1]*normal[1] + row[2]*normal[2] for row in r)
    if fx-2.8*abs(dx) <= .1:
      raise ValueError('behind_camera')
    sx, sy = self.focal*self.width/self.sw, self.focal*self.height/self.sh
    cx, cy = self.width/2, self.height/2
    return [(d, (cx + sx*(fy+dy*d)/(fx+dx*d), cy + sy*(fz+dz*d)/(fx+dx*d))) for d in SECTION_OFFSETS]

  def ground(self, u, v, path):
    ray = (1., (u * self.sw / self.width - self.sw / 2) / self.focal,
           (v * self.sh / self.height - self.sh / 2) / self.focal)
    r = self.rotation
    direction = tuple(sum(r[j][i] * ray[j] for j in range(3)) for i in range(3))
    origin = tuple(-self.camera_height * r[2][i] for i in range(3))
    if direction[2] <= .015:
      raise ValueError('near_horizon')
    z = 0.
    for _ in range(3):
      scale = (z - origin[2]) / direction[2]
      x, y = (origin[i] + scale * direction[i] for i in range(2))
      if not MIN_GROUND_DISTANCE_M <= x <= 45 or abs(y) > 8:
        raise ValueError('unreliable_ground_intersection')
      _, z = interpolate(path, x)
    return x, y


class Masks:
  def __init__(self, value):
    self.width, self.height = value['width'], value['height']
    if type(self.width) is not int or type(self.height) is not int or not 80 <= self.width <= 320 or not 48 <= self.height <= 200:
      raise ValueError('invalid_mask_size')
    self.road, self.lane = (base64.b64decode(value[k], validate=True) for k in ('road', 'lane'))
    if any(len(data) != (self.width * self.height + 7) // 8 for data in (self.road, self.lane)):
      raise ValueError('invalid_mask_length')

  def at(self, layer, u, v, geometry):
    # Projected floats are already checked for NaN and infinities by the
    # ordered bounds below. Keep the strict numeric check for other callers.
    if (type(u) is not float or type(v) is not float) and not (finite(u) and finite(v)):
      return False
    if not (0 <= u < geometry.width and 0 <= v < geometry.height):
      return False
    x, y = int(u * self.width / geometry.width), int(v * self.height / geometry.height)
    data = self.road if layer == 'road' else self.lane
    bit = y*self.width+x
    # Most horizontal neighborhoods fit in one byte. Never count a bit on
    # the adjacent row, even when the mask width is not byte aligned.
    shift = bit % 8
    if 0 < shift < 7 and 0 < x < self.width - 1:
      return bool(data[bit//8] & (7 << (shift-1)))
    for i in range(bit-(x > 0), bit+1+(x+1 < self.width)):
      if data[i//8] & (1 << (i % 8)):
        return True
    return False


SECTION_OFFSETS = tuple(i*.1 for i in range(-28, 29))


class Section(NamedTuple):
  # Signed offsets from the native path. Positive is right.
  left: float | None
  right: float | None
  unmarked: bool = False

  @property
  def open_pavement(self):
    return self.left is None and self.right is None


def road_section(geometry, masks, path, distance, *, allow_unmarked):
  """Resolve visible paint first. Never treat an ambiguous marking as a road edge."""
  y, z = interpolate(path, distance)
  # Constant-x slices artificially widen a concentric lane through a bend.
  # Measure signed gaps on the local normal to the stamped native trajectory.
  span = min(1.5, distance-path['x'][0], path['x'][-1]-distance)
  if span < .5:
    return None
  y0, z0 = interpolate(path, distance-span)
  y1, z1 = interpolate(path, distance+span)
  heading = math.atan2(y1-y0, 2*span)
  nx, ny = -math.sin(heading), math.cos(heading)
  if 2.8*abs(nx) > min(distance-path['x'][0], path['x'][-1]-distance):
    return None
  samples = geometry.cross_section(distance, y, z, (nx, ny, nx*(z1-z0)/(2*span)))
  if not masks.at('road', *samples[len(samples)//2][1], geometry):
    return None
  paint = [d for d, pixel in samples if masks.at('lane', *pixel, geometry)]
  if not paint:
    if not allow_unmarked:
      return None
    # Only a road-to-non-road transition can supply an edge. Neither the
    # image border nor the last sample in the search window is an edge.
    visible = [(d, masks.at('road', u, v, geometry)) for d, (u, v) in samples
               if 0 <= u < geometry.width and 0 <= v < geometry.height]
    road = [i for i, (_, inside) in enumerate(visible) if inside]
    # A gap in dashed paint on fully visible pavement is different from a
    # missing surface or ambiguous marking. It supplies no boundary or offset.
    if (visible and len(road) == len(visible) and visible[-1][0]-visible[0][0] > 4.5
        and visible[0][0] <= -1.05 and visible[-1][0] >= 1.05):
      return Section(None, None)
    if not road or len(road) != road[-1]-road[0]+1:
      return None
    a, b = visible[road[0]][0], visible[road[-1]][0]
    if not (a <= -1.15 and b >= 1.15 and 2.7 <= b-a <= 4.5):
      return None
    left_visible, right_visible = road[0] >= 3, road[-1] < len(visible)-3
    if left_visible and right_visible:
      return Section(a, b, True)
    # With just one transition, the opposite side must be continuously
    # drivable through the full search window. Never infer a road center.
    if left_visible and b == SECTION_OFFSETS[-1]:
      return Section(a, None, True)
    if right_visible and a == SECTION_OFFSETS[0]:
      return Section(None, b, True)
    return None

  if any(abs(d) <= .85 for d in paint):
    return None
  sides = ([d for d in paint if d < 0], [d for d in paint if d > 0])
  # Reject extra stripes, crosswalk bars and truncated/blended paint clusters.
  for points in sides:
    if not points:
      continue
    if points[-1]-points[0] > .7 or any(b-a > .15 for a, b in zip(points, points[1:], strict=False)):
      return None
    outer = points[0] if points[0] < 0 else points[-1]
    u, v = samples[SECTION_OFFSETS.index(outer)][1]
    if min(u, geometry.width-u) < geometry.width/masks.width or min(v, geometry.height-v) < geometry.height/masks.height:
      return None
  left, right = ((side[0]+side[-1])/2 if side else None for side in sides)
  if left is not None and right is not None and not 2.5 <= right-left <= 4.5:
    return None
  if any(p is not None and not 1.05 <= abs(p) <= 2.45 for p in (left, right)):
    return None
  # Check the actual path and the space up to the observed stripe(s). The
  # other side needs drivable surface, never a fabricated second boundary.
  start = left+.25 if left is not None else -.95
  end = right-.25 if right is not None else .95
  interior = [pixel for d, pixel in samples if start <= d <= end]
  if not interior or sum(masks.at('road', *pixel, geometry) for pixel in interior) / len(interior) < .9:
    return None
  return Section(left, right)
