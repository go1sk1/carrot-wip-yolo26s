"""Native cereal/process integration tests. No publishers, CAN or vehicle outputs."""

from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest  # noqa: TID251  Native stock-Python harness.
from unittest.mock import patch  # noqa: TID251  No processes are started.

from openpilot.cereal import log
from openpilot.system.manager.process_config import managed_processes
from .consumer import Consumer
from .test_links import packet
from .wire import dumps


class NativeTest(unittest.TestCase):
  def test_only_auxiliary_process_is_optional_and_restartable(self):
    dead = NS(pid=123, exitcode=1, is_alive=lambda: False)
    auxiliary = managed_processes['n16cutind']
    planner = managed_processes['plannerd']
    self.assertTrue(auxiliary.restart_if_crash)
    with patch.object(auxiliary, 'proc', dead), patch.object(auxiliary, 'shutting_down', False):
      state = auxiliary.get_process_state_msg()
      self.assertFalse(state.running)
      self.assertFalse(state.shouldBeRunning)
    with patch.object(planner, 'proc', dead), patch.object(planner, 'shutting_down', False):
      self.assertTrue(planner.get_process_state_msg().shouldBeRunning)

  def test_real_cereal_cruise_and_steering_only_outputs(self):
    class SM(dict):
      def all_checks(self, names):
        return all(name in self for name in names)

    sm = SM()
    for name in ('carState', 'selfdriveState', 'carControl', 'controlsState', 'modelV2', 'livePose', 'cameraOdometry'):
      event = log.Event.new_message()
      event.init(name)
      sm[name] = getattr(event, name)
    sm['carState'].vEgo = 18.0
    sm['carState'].gearShifter = 'drive'
    sm['selfdriveState'].active = True
    sm['selfdriveState'].enabled = True
    sm['modelV2'].timestampEof = 1_050_000_000
    sm['modelV2'].modelExecutionTime = 0.025
    for name in ('inputsOK', 'posenetOK', 'sensorsOK'):
      setattr(sm['livePose'], name, True)
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      enabled, observation = root / 'enabled', root / 'observation'
      enabled.write_bytes(b'1')
      observation.write_bytes(dumps(packet()))
      for cruise, elapsed in ((False, 0.04), (True, 0.04), (True, 0.0499), (True, 0.05), (True, 0.06)):
        sm['carControl'].longActive = cruise
        sm['modelV2'].modelExecutionTime = elapsed
        c = Consumer(observation, enabled)
        planner = NS(
          output_a_target=0.1,
          CP=NS(openpilotLongitudinalControl=True),
          mpc=NS(t_follow=1.2),
          dt=0.05,
          a_desired=0.1,
          output_v_target_now=18.0,
          output_j_target_now=0.0,
          coasting_target=0.0,
          coasting=NS(reset=lambda: None),
        )
        value = c.apply(planner, sm, False, NS(comfort_brake=2.5, stop_distance=6.0), lambda: 1_060_000_000)
        allowed = cruise and elapsed < 0.05
        self.assertEqual(value['applied'], allowed)
        self.assertEqual(c.faults, 0)
        self.assertEqual(planner.output_a_target < 0.1, allowed)

  def test_n16_default_and_noo_inputs(self):
    from openpilot.common import big_model_catalog as models

    self.assertEqual(models.DEFAULT, 'n16')
    self.assertTrue(models.noo('n16'))


if __name__ == '__main__':
  unittest.main()
