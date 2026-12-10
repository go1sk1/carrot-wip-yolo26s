"""Bind route, instruction and model map to the same navigation selection."""

INSTRUCTION_MAX_AGE = 2.
ROUTE_MAX_AGE = 6.  # CarrotMan republishes its selected route every two seconds.


def instruction_matches_route(sm, now):
  if not (sm.valid['navRoute'] and sm.valid['navInstructionCarrot']):
    return False
  route_id = sm['navRoute'].carrotRouteId
  return (route_id != 0 and getattr(sm['navInstructionCarrot'], 'carrotRouteId', 0) == route_id and
          0 <= now - sm.recv_time['navInstructionCarrot'] < INSTRUCTION_MAX_AGE and
          0 <= now - sm.recv_time['navRoute'] < ROUTE_MAX_AGE)


def map_frame_route_id(route_id, valid):
  # A fresh black error frame is not a valid map. VisionIPC has no validity
  # bit, so reserve its existing route token 0 for every rejected render.
  return route_id if valid else 0
