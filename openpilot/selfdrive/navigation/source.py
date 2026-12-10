"""Bounded route ownership shared by the external navigation bridges.

An external TBT session owns navigation even when it has no geometry. Mixing
its instruction with a saved Mapbox route would give the model contradictory
inputs. Mapbox geometry is retained separately for resumption after disconnect.
"""
import math

MAX_ROUTE_POINTS = 4096


def coordinates(points):
  result = []
  for point in points:
    lat = float(point['latitude'] if isinstance(point, dict) else point.latitude)
    lon = float(point['longitude'] if isinstance(point, dict) else point.longitude)
    if not math.isfinite(lat) or not math.isfinite(lon) or abs(lat) > 85.05112878 or abs(lon) > 180:
      return ()
    result.append((lat, lon))
    if len(result) > MAX_ROUTE_POINTS:
      return ()
  return tuple(result)


class RouteSource:
  def __init__(self):
    self.mapbox = ()
    self.legacy = ()
    self.selected = None
    self.external_was_active = False
    self.session_id = ''
    self.window = None
    self.identity = None
    self.model_guidance_allowed = True

  def select(self, external_active, v2=None, vehicle_navi_active=False):
    self.session_id = getattr(v2, 'session_id', '')
    self.window = None
    self.model_guidance_allowed = True
    if v2 is not None:
      stopped = getattr(v2, 'navigation_status_present', False) and not v2.guidance_active
      route = v2.route.polyline if v2.route.present and not v2.off_route and not stopped else ()
      self.window = getattr(v2.route, 'window', None) if route else None
      self.model_guidance_allowed = bool(route) and getattr(v2, 'noo_snapshot_coherent', True)
      choice = ('carrot_navi', tuple(route))
    elif external_active:
      choice = ('external', self.legacy)
    else:
      # A disconnected sender must provide its route again on reconnect.
      if self.external_was_active:
        self.legacy = ()
      if self.mapbox:
        choice = ('mapbox', self.mapbox)
      elif vehicle_navi_active:
        choice = ('vehicle_navi', ())
      else:
        choice = ('mapbox', ())
    self.external_was_active = external_active or v2 is not None
    # A reconnect or a different original window must not inherit a previous
    # map/turn hold, even when its coordinates happen to be identical.
    identity = (self.session_id, self.window[:2] if self.window else None)
    if choice == self.selected and identity == self.identity:
      return None
    self.selected = choice
    self.identity = identity
    return [{'latitude': lat, 'longitude': lon} for lat, lon in choice[1]]
