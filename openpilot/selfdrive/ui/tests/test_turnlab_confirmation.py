"""Exercise the same local enrollment path on both renderers without a display."""
import importlib.util
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from openpilot.selfdrive.turnlab import pairing, profile_inbox, runtime


def load_ui():
  path = Path(__file__).resolve().parents[1] / 'turnlab_confirmation.py'
  spec = importlib.util.spec_from_file_location('test_local_confirmation', path)
  module = importlib.util.module_from_spec(spec)
  with patch.dict(sys.modules, {'pyray': Mock(), 'openpilot.system.ui.lib.application': Mock(),
                                'openpilot.system.ui.widgets.label': Mock()}):
    spec.loader.exec_module(module)
  return module


class Signals(dict):
  def __init__(self):
    super().__init__(deviceState=NS(started=True),
                     pandaStates=[NS(pandaType='redPanda', ignitionLine=True, ignitionCan=False, controlsAllowed=False)],
                     carState=NS(canValid=True, canTimeout=False, gearShifter='park', standstill=True, vEgo=0, vEgoRaw=0),
                     carControl=NS(enabled=False, latActive=False, longActive=False),
                     selfdriveState=NS(enabled=False, active=False, state='disabled', alertSize='none', alertStatus='normal'))
    self.services = list(self)
    self.valid = dict.fromkeys(self, True)
    self.logMonoTime = dict.fromkeys(self, time.monotonic_ns())


@unittest.skipUnless(os.name == 'posix' and Path('/proc/sys/kernel/random/boot_id').exists(), 'Linux device storage')
class ConfirmationTest(unittest.TestCase):
  def setUp(self):
    self.ui = load_ui()
    self.tmp = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.file = self.ui.CHALLENGE = Path(self.tmp.name).resolve() / 'confirm-model.json'
    self.now = time.clock_gettime_ns(time.CLOCK_BOOTTIME)
    self.info = dict(boot=runtime.boot_id(), display='park', pair='cGhvbmU=', code='000042', ticket='1'*32,
                     target=self.ui.pairing_id('cGhvbmU='), ms=1700000000000, expires=self.now + 59_000_000_000)
    runtime.replace(self.file, self.info)
    self.sm = Signals()
    self.state = NS(sm=self.sm, started=True, ignition=True)
    self.view = self.ui.TurnLabConfirmation()
    self.native = Mock()

  def test_delete_challenge_is_distinct_and_never_uses_the_enrollment_overlay(self):
    data = dict(self.info, operation='delete', revision='b'*64)
    del data['pair'], data['display']
    runtime.replace(self.file, data)
    self.assertEqual(self.ui.read_challenge(self.now).display, 'delete')
    self.view.update(self.state, False, self.native)
    self.native.pairing.assert_not_called()
    self.state.started = self.state.ignition = False
    self.view._draw = Mock()
    self.view.update(self.state, True)
    self.assertEqual(self.view._draw.call_args.args[0].display, 'delete')
    runtime.replace(self.file, dict(data, on_reboot=True))
    self.assertIsNone(self.ui.read_challenge(self.now))

  def test_native_then_immediate_exit_without_waiting_for_file_poll(self):
    self.view.update(self.state, False, self.native)
    fingerprint, code, ttl = self.native.pairing.call_args.args
    self.assertEqual((fingerprint, code), (int(self.info['target'][:8], 16), 42))
    self.assertTrue(0 < ttl <= 59000)
    self.sm['carState'].gearShifter = 'drive'
    self.view.update(self.state, False, self.native)
    self.native.pairing.assert_called_with(0, 0, 0)
    self.assertFalse(self.file.exists())

  def test_python_priority_and_recording(self):
    self.view._draw = Mock()
    self.view.update(self.state, True, impact=True)
    self.sm['selfdriveState'].alertStatus = 'critical'
    self.view.update(self.state, True)
    self.view._draw.assert_not_called()
    self.sm['selfdriveState'].alertStatus = 'normal'
    self.view.update(self.state, True)
    self.view._draw.assert_called_once()
    self.assertIs(self.ui.gui_app.private_frame, True)

  def test_offroad_and_model_confirmation_do_not_grant_onroad_permission(self):
    self.info.pop('pair')
    runtime.replace(self.file, self.info)
    self.assertIsNone(self.view._visible(self.state, self.now))
    self.assertTrue(self.file.exists())
    self.state.started = self.state.ignition = False
    self.assertEqual(self.view._visible(self.state, self.now).display, 'model')
    self.sm['deviceState'].started = self.sm['pandaStates'][0].ignitionLine = False
    runtime.replace(self.file, dict(self.info, pair='cGhvbmU=', display='offroad'))
    self.assertEqual(self.view._visible(self.state, self.now+300_000_000).display, 'offroad')

  def test_malformed_expired_or_public_challenge_is_never_drawn(self):
    for changes in (dict(code='0'), dict(boot='another'), dict(expires=self.now), dict(ticket='bad'),
                    dict(target='0'*64), dict(on_reboot=True), dict(revision='a'*64), dict(display='drive')):
      runtime.replace(self.file, dict(self.info, **changes))
      self.assertIsNone(self.ui.read_challenge(self.now))
    runtime.replace(self.file, self.info)
    self.file.chmod(0o644)
    self.assertIsNone(self.ui.read_challenge(self.now))

  def test_revoke_retries_a_busy_lock_but_cannot_remove_a_replacement(self):
    self.view.update(self.state, False, self.native)
    self.sm['carControl'].latActive = True
    with profile_inbox.exclusive(self.file.parent):
      self.view.update(self.state, False, self.native)
      self.native.pairing.assert_called_with(0, 0, 0)
      self.assertEqual(self.view.revoking, self.info['ticket'])
      runtime.replace(self.file, dict(self.info, ticket='2'*32))
    self.view._revoke(self.now)
    self.assertEqual(self.ui.read_challenge(self.now).ticket, '2'*32)

  def test_invalid_stale_future_or_unsafe_state_refuses_enrollment(self):
    for key in self.sm:
      sm = Signals()
      now = time.monotonic_ns()
      sm.valid[key] = False
      self.assertRaises(pairing.Refused, pairing.mode, sm, now)
      sm.valid[key] = True
      for stamp in (0, now+1, now-1_500_000_000):
        sm.logMonoTime[key] = stamp
        self.assertRaises(pairing.Refused, pairing.mode, sm, now)
    for key, changes in [('carState', dict(gearShifter='neutral', canValid=False, canTimeout=True, standstill=False,
                                           vEgo=-.02, vEgoRaw=float('nan'))),
                         ('carControl', dict(enabled=True, latActive=True, longActive=True)),
                         ('selfdriveState', dict(active=True, enabled=True, state='preEnabled')),
                         ('pandaStates', dict(controlsAllowed=True, ignitionLine=False, pandaType='unknown'))]:
      for field, bad in changes.items():
        sm = Signals()
        setattr(sm[key][0] if key == 'pandaStates' else sm[key], field, bad)
        self.assertRaises(pairing.Refused, pairing.mode, sm, time.monotonic_ns())
