from bisect import bisect_left

import numpy as np
from openpilot.selfdrive.modeld.constants import ModelConstants


def _bracket(t):
  i = bisect_left(ModelConstants.T_IDXS, t)
  return t, i, ModelConstants.T_IDXS[i-1:i+1]


_NEAR = _bracket(1.)
_FAR = _bracket(2.)


def _at(values, bracket):
  # A Cap'n Proto list otherwise gets converted in full on every lookup.
  # Keep NumPy interpolation and its length check for malformed input.
  t, i, times = bracket
  if len(values) != len(ModelConstants.T_IDXS):
    return np.interp(t, ModelConstants.T_IDXS, values)
  return np.interp(t, times, (values[i-1], values[i]))


def calculate_lane_width(lane, lane_prob, current_lane, road_edge):
  current_lane_y = _at(current_lane.y, _NEAR)
  lane_y = _at(lane.y, _NEAR)
  distance_to_lane = abs(current_lane_y - lane_y)

  road_edge_y = _at(road_edge.y, _NEAR)
  distance_to_road_edge = abs(current_lane_y - road_edge_y)
  distance_to_road_edge_far = abs(current_lane_y - _at(road_edge.y, _FAR))

  lane_valid = lane_prob > 0.5
  return min(distance_to_lane, distance_to_road_edge), distance_to_road_edge, distance_to_road_edge_far, lane_valid
