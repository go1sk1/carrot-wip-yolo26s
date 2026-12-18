"""Replay timing faults without driving publishers, actuators or a GPU."""
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest  # noqa: TID251
from unittest.mock import patch  # noqa: TID251

from . import observe
from .dual import DualCamera
from .snapshot import Hold


def events(frame, ms=39, drop=0., age=0, pose=True, eof=None):
  values = {
    'livePose': dict(inputsOK=pose, posenetOK=True, sensorsOK=True),
    'cameraOdometry': {},
    'selfdriveState': dict(alertStatus='normal'),
    'modelV2': dict(frameId=frame, timestampEof=frame * 50_000_000 if eof is None else eof,
                    modelExecutionTime=ms / 1000, frameDropPerc=drop, frameAge=age),
  }
  return values


class PriorityTest(unittest.TestCase):
  def test_early_optional_input_waits_at_most_one_poll_then_rechecks(self):
    now = [10.]
    sample = NS(age=lambda at: at - 9.92)
    path = NS(stat=lambda: NS(st_mtime_ns=23))
    def sleep(d):
      self.assertLessEqual(d, .005)
      now[0] += d
    def slot(due, start=9.998, file=path):
      return observe.inference_slot(due, start, sample, file, 23, lambda: now[0], sleep)
    self.assertAlmostEqual(slot(10.004), 10.044)
    self.assertAlmostEqual(now[0], 10.004)
    self.assertAlmostEqual(slot(10.000), 10.044)
    for due, start in ((10.011, 10.), (11., 10.), (10.008, 9.989)):
      with self.assertRaisesRegex(Hold, 'cooldown'):
        slot(due, start)
    self.assertAlmostEqual(now[0], 10.004)
    with self.assertRaisesRegex(Hold, 'cooldown'):
      slot(10.007, file=NS(stat=lambda: NS(st_mtime_ns=24)))
    self.assertAlmostEqual(now[0], 10.007)

  def test_jitter_does_not_accept_expiry_disconnect_or_scheduler_stall(self):
    sample = NS(age=lambda at: at - 9.852)
    path = NS(stat=lambda: NS(st_mtime_ns=23))
    with self.assertRaisesRegex(Hold, 'cooldown'):
      observe.inference_slot(10.004, 10., sample, path, 23, lambda: 10., self.fail)
    def missing():
      raise FileNotFoundError
    for f, wake, reason in ((NS(stat=missing), 10.001, 'no_hud'),
                            (path, 10.0001, 'cooldown'), (path, 10.003, 'camera_stale'), (path, 10.025, 'late_input')):
      clock = iter((10., wake))
      with self.assertRaisesRegex(Hold, reason):
        observe.inference_slot(10.001, 10., sample, f, 23, lambda: next(clock), lambda d: None)

  def setUp(self):
    self.guard = observe.ModelPriority()
    self.resume(1)

  def resume(self, start, session='usb'):
    for i in (start, start + 1):
      with self.assertRaisesRegex(Hold, 'n16_recovery'):
        self.guard.check(events(i), session)
    self.guard.check(events(start + 2), session)

  def test_slow_invalid_and_dropped_inputs_restart_the_streak(self):
    for frame, kwargs in enumerate((dict(ms=50), dict(ms=59.572), dict(ms=float('nan')),
                                    dict(age=1), dict(drop=1), dict(pose=False)), start=1):
      n = frame * 4
      with self.assertRaisesRegex(Hold, 'n16_timing|pose_unhealthy'):
        self.guard.check(events(n, **kwargs), 'usb')
      self.resume(n + 1)

  def test_gap_duplicate_clock_drop_and_session_never_seed_an_immediate_result(self):
    for i, bad in ((5, events(5)), (8, events(8)), (12, events(12, eof=630_000_000)),
                   (16, events(16, drop=.48))):
      with self.assertRaisesRegex(Hold, 'n16_gap'):
        self.guard.check(bad, 'usb')
      self.resume(i + 1)
    self.resume(20, 'reconnected')

  def test_no_old_streak_after_invalid_odometry_or_new_fault_during_recovery(self):
    def get(name):
      if name == 'cameraOdometry':
        raise Hold('cameraOdometry_invalid')
      return events(4)[name]

    with self.assertRaisesRegex(Hold, 'cameraOdometry_invalid'):
      self.guard.check(NS(get=get), 'usb')
    with self.assertRaisesRegex(Hold, 'n16_recovery'):
      self.guard.check(events(5), 'usb')
    with self.assertRaisesRegex(Hold, 'n16_timing'):
      self.guard.check(events(6, 51), 'usb')
    self.resume(7)

  def test_secondary_view_yields_before_starting_a_worker(self):
    worker = DualCamera(None, None)
    self.assertIsNone(worker.begin({'dual_camera': True}, 1., NS(model_ms=45.)))
    self.assertEqual(worker.reason, 'n16_priority')
    self.assertIsNone(worker.pool)

  def test_recovery_checks_live_model_before_optional_gpu_work(self):
    with tempfile.TemporaryDirectory() as folder:
      path = Path(folder) / 'input.packet'
      path.touch()
      pacer = observe.RecoveryPacer(path, object())
      with patch.object(observe, 'wait_for_packet'), patch.object(observe, 'resources'), \
          patch.object(observe, 'read_packet', return_value=(observe.time.monotonic(), {'n16_ready': True})), \
          patch.object(observe, 'Events', return_value=events(8, 56)):
        with self.assertRaisesRegex(Hold, 'n16_timing'):
          pacer.slot()
