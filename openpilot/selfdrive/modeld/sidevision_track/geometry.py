"""Calibrated image/ground projection and compact YOLOP masks; device independent."""
import base64
import bisect
import math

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
    if not finite(u) or not finite(v) or not 0 <= u < geometry.width or not 0 <= v < geometry.height:
      return False
    x, y = int(u * self.width / geometry.width), int(v * self.height / geometry.height)
    # A three-pixel horizontal neighborhood retains thin lane paint after sampling.
    data = self.road if layer == 'road' else self.lane
    return any(data[(y*self.width+i)//8] & (1 << ((y*self.width+i) % 8))
               for i in range(max(0, x-1), min(self.width, x+2)))


def lane_center(geometry, masks, path, distance):
  y, z = interpolate(path, distance)
  # Work on the component surrounding the native path; never choose another branch.
  samples = [(i * .1, geometry.project(distance, y+i*.1, z)) for i in range(-25, 26)]
  if not masks.at('road', *geometry.project(distance, y, z), geometry):
    return None
  left = [d for d, pixel in samples if d < -.6 and masks.at('lane', *pixel, geometry)]
  right = [d for d, pixel in samples if d > .6 and masks.at('lane', *pixel, geometry)]
  if not left or not right:
    return None
  a, b = max(left), min(right)
  if not 2.5 <= b-a <= 4.5:
    return None
  interior = [pixel for d, pixel in samples if a+.25 <= d <= b-.25]
  if not interior or sum(masks.at('road', *pixel, geometry) for pixel in interior) / len(interior) < .9:
    return None
  # A third line inside this corridor makes its lane identity ambiguous.
  if any(masks.at('lane', *pixel, geometry) for d, pixel in samples if a+.4 < d < b-.4):
    return None
  return (a+b) / 2
