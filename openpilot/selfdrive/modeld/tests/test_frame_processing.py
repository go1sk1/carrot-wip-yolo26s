"""Regression checks for the fixed model grid and camera gap propagation."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.controls.lib.desire_lib.lane_math import calculate_lane_width
from openpilot.selfdrive.modeld.constants import ModelConstants as C, Plan
from openpilot.selfdrive.modeld.fill_model_msg import PublishState, fill_model_msg, fill_pose_msg, fill_xyz_poly
from openpilot.selfdrive.modeld.parse_model_outputs import Parser


def test_lane_width_uses_identical_samples():
  model = log.ModelDataV2.new_message()
  lanes = model.init('laneLines', 3)
  rng = np.random.default_rng(156)
  for _ in range(40):
    for line in lanes:
      line.y = rng.normal(size=C.IDX_N).tolist()
    a, b, edge = [np.interp(1., C.T_IDXS, line.y) for line in lanes]
    near = abs(b - edge)
    far = abs(b - np.interp(2., C.T_IDXS, lanes[2].y))
    for prob in (.5, .51):
      assert calculate_lane_width(lanes[0], prob, lanes[1], lanes[2]) == (min(abs(b - a), near), near, far, prob > .5)
  lanes[0].y = [0.] * (C.IDX_N - 1)
  with pytest.raises(ValueError):
    calculate_lane_width(lanes[0], .8, lanes[1], lanes[2])


@pytest.mark.parametrize('degree', [C.POLY_PATH_DEGREE, 3])
def test_path_preserves_polyfit_output(degree):
  target = SimpleNamespace()
  rng = np.random.default_rng(132)
  for xyz in (np.zeros((33, 3)), *rng.normal(size=(32, 33, 3))):
    fill_xyz_poly(target, degree, *xyz.T)
    expected = np.polynomial.polynomial.polyfit(C.T_IDXS, xyz, deg=degree)
    assert np.array([target.xCoefficients, target.yCoefficients, target.zCoefficients]).T.tobytes() == expected.tobytes()


def test_time_grid_keeps_first_crossing_even_on_reversals():
  spec = json.loads((Path(__file__).parents[1] / 'model_catalog' / 'n16.json').read_text())
  data = Parser().parse_outputs({k: np.zeros((1, b-a), np.float32) for k, (a, b) in spec['output_slices'].items()})
  for x in (np.zeros(33), np.linspace(0, 215, 33), np.array([0, 5, 5, 3, 12, 9] + list(range(21, 210, 7)))):
    data['plan'][0, :, Plan.POSITION.start] = x
    msg = log.Event.new_message()
    msg.init('modelV2')
    fill_model_msg(msg, data, log.ModelDataV2.Action.new_message(), PublishState(), 9709, 9709, 9709, 0., 123, .044, True)
    position = list(msg.modelV2.position.x)
    expected = [0.]
    for target in C.X_IDXS[1:]:
      i = next((j for j in range(1, C.IDX_N) if position[j] >= target), None)
      if i is None:
        expected.append(C.T_IDXS[-1])
      else:
        expected.append(np.interp(target, position[i-1:i+1], C.T_IDXS[i-1:i+1]))
    for line in [*msg.modelV2.laneLines, *msg.modelV2.roadEdges]:
      np.testing.assert_array_equal(list(line.t), np.array(expected, np.float32))


@pytest.mark.parametrize(('gap', 'calibrated', 'valid'), [(1, True, False), (2, True, False), (0, False, False), (0, True, True)])
def test_real_camera_gaps_still_invalidate_odometry(gap, calibrated, valid):
  data = {name: np.zeros((1, width)) for k, width in [('pose', 6), ('wide_from_device_euler', 3), ('road_transform', 6)]
          for name in (k, k + '_stds')}
  msg = log.Event.new_message()
  msg.init('cameraOdometry')
  fill_pose_msg(msg, data, 9709, gap, 638869000000, calibrated)
  assert msg.valid is valid
  assert msg.cameraOdometry.frameId == 9709 and msg.cameraOdometry.timestampEof == 638869000000
