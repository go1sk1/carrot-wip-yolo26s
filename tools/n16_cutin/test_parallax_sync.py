"""Parked Parallax synchronization, with no device or vehicle operations."""

import hashlib
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest  # noqa: TID251
from unittest.mock import patch  # noqa: TID251

from . import comma, test_transport_timing, update
from .wire import PARALLAX, dumps


class Messages(dict):
  def __init__(self, onroad):
    super().__init__(
      deviceState=NS(started=onroad),
      pandaStates=[NS(ignitionLine=onroad, ignitionCan=False)],
      carState=NS(gearShifter='park', vEgo=0.0, standstill=True, canValid=True, canTimeout=False),
      selfdriveState=NS(enabled=False, active=False),
      carControl=NS(enabled=False, longActive=False, latActive=False),
    )
    self.valid, self.alive = dict.fromkeys(self, True), dict.fromkeys(self, True)
    self.logMonoTime = dict.fromkeys(self, 0)


class ParkingTest(unittest.TestCase):
  def normal(self, onroad=False):
    self.sm = Messages(onroad)
    self.params = {'IsOffroad': not onroad, 'IsOnroad': onroad, 'IsEngaged': False, 'UpdaterState': 'idle', 'UpdateAvailable': False}
    self.parking = comma.ParallaxParking('b' * 40)
    self.now = 1_000_000_000
    self.onroad = onroad

  def sample(self, preview=False):
    self.now += 50_000_000
    self.sm.logMonoTime = dict.fromkeys(self.sm, self.now)
    return self.parking.sample(self.sm, self.params, self.onroad, preview, self.now)

  def test_stable_ignition_off_and_confirmed_park(self):
    for onroad in (True, False):
      self.normal(onroad)
      for _ in range(100):
        self.assertIsNone(self.sample())
      self.assertEqual(self.sample(), (self.now, 'park' if onroad else 'offroad', 'b' * 40))
      self.assertIsNone(self.sample(preview=True))
      self.assertIsNone(self.sample())
      self.now += 5_000_000_000
      self.assertIsNone(self.sample())
      self.params['IsEngaged'] = True
      self.assertIsNone(self.sample())

  def test_moving_enabled_gear_ignition_and_stale_samples(self):
    for onroad, name, field, value in [
      (True, 'carState', 'gearShifter', 'drive'),
      (True, 'carState', 'gearShifter', 'neutral'),
      (True, 'carState', 'vEgo', 0.2),
      (True, 'carState', 'standstill', False),
      (True, 'carState', 'canValid', False),
      (True, 'carState', 'canTimeout', True),
      (True, 'selfdriveState', 'active', True),
      (True, 'selfdriveState', 'enabled', True),
      (True, 'carControl', 'longActive', True),
      (True, 'carControl', 'latActive', True),
      (True, 'carControl', 'enabled', True),
      (False, 'deviceState', 'started', True),
      (True, 'deviceState', 'started', False),
    ]:
      with self.subTest(field=field, value=value):
        self.normal(onroad)
        setattr(self.sm[name], field, value)
        self.assertIsNone(comma.park_mode(self.sm, self.params, onroad, 1))
    for onroad in (False, True):
      for key in ('IsOffroad', 'IsOnroad', 'IsEngaged', 'UpdateAvailable'):
        self.normal(onroad)
        self.params.pop(key)
        self.assertIsNone(comma.park_mode(self.sm, self.params, onroad, 1))
      for name in ('deviceState', 'pandaStates') + (('carControl', 'carState', 'selfdriveState') if onroad else ()):
        self.normal(onroad)
        self.sm.logMonoTime[name] = -2_000_000_000
        self.assertIsNone(comma.park_mode(self.sm, self.params, onroad, 1))
    self.normal()
    self.sm['pandaStates'][0].ignitionCan = True
    self.assertIsNone(comma.park_mode(self.sm, self.params, False, 1))
    self.sm['pandaStates'] = []
    self.assertIsNone(comma.park_mode(self.sm, self.params, False, 1))

  def test_mac_exchange_drops_stale_or_wrong_mode_permission(self):
    pair = test_transport_timing.TestRoadStream()
    pair.setUp()
    self.addCleanup(pair.doCleanups)
    pair.rx.clock = lambda: pair.now * 1e-9
    pair.tx.parked = lambda: True
    pair.tx.host_permit = (pair.now, 'offroad', 'b' * 40)
    pair.rx.step()
    link = pair.root / 'link.json'
    self.assertEqual(json.loads(link.read_bytes())['parallax_park_v1'], {'mode': 'offroad', 'target': 'b' * 40})
    pair.now += 160_000_000
    pair.rx.step()
    self.assertNotIn('parallax_park_v1', json.loads(link.read_bytes()))
    pair.now += 50_000_000
    pair.tx.host_permit = (pair.now, 'park', 'b' * 40)
    pair.rx.step()
    self.assertNotIn('parallax_park_v1', json.loads(link.read_bytes()))


class PackageTest(unittest.TestCase):
  def test_official_stage_and_immediate_reboot_commands(self):
    commit = 'b' * 40
    prefix = f'https://upload.shind0.synology.me/models/jetlink-host-{commit}/'
    item = {'source_commit': commit, 'bundle': {'url': prefix + 'precompiled-runtime.tar.gz'}}
    with patch.object(update.subprocess, 'run') as run:
      update.stage_host(item)
      self.assertEqual(run.call_args.args[0][-3:], ['stage', '--manifest', prefix + 'manifest.json'])
      item['bundle']['url'] = 'https://example.org/not-carrot'
      with self.assertRaises(ValueError):
        update.stage_host(item)
      run.assert_called_once()
      update.reboot_host()
      self.assertEqual(run.call_args.args[0], ['sudo', '-n', '/usr/bin/systemctl', '--no-block', 'reboot'])

  def test_pending_and_download_digests(self):
    with tempfile.TemporaryDirectory() as work:
      host = Path(work)
      commit = 'a' * 40
      sha = hashlib.sha256(b'abc').hexdigest()
      meta = {'sha256': sha, 'size': 3}
      release = {'source_commit': commit, 'model': meta, 'bundle': meta}
      package = host / 'releases' / commit
      for folder in (package, host / 'updates', host / 'cache/models'):
        folder.mkdir(parents=True)
      (package / 'SOURCE_COMMIT').write_text(commit)
      (package / '.bundle-sha256').write_text(sha)
      (host / 'updates' / (commit + '.tar.gz')).write_bytes(b'abc')
      model = host / 'cache/models' / (sha[:16] + '.onnx')
      model.write_bytes(b'abc')
      with patch.object(update, 'HOST', host), patch.object(update, 'signed_updater') as signer:
        signer.return_value.digest.side_effect = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertFalse(update.host_ready_to_switch(release))
        pending = host / 'updates/pending.json'
        pending.write_bytes(dumps(release))
        self.assertTrue(update.host_ready_to_switch(release))
        sync = update.ParallaxSync(host)
        sync.verify_downloads(release)
        sync.verify_downloads(release)
        self.assertEqual(signer.return_value.digest.call_count, 2)
        replacement = model.with_suffix('.replacement')
        replacement.write_bytes(b'bad')
        replacement.replace(model)
        with self.assertRaises(ValueError):
          sync.verify_downloads(release)
        pending.write_bytes(dumps({'other': True}))
        with self.assertRaises(ValueError):
          update.host_ready_to_switch(release)


class HostSyncTest(unittest.TestCase):
  def setUp(self):
    folder = tempfile.TemporaryDirectory()
    self.addCleanup(folder.cleanup)
    self.root = Path(folder.name)
    self.target, self.current = 'b' * 40, 'a' * 40
    self.manifest = {'source_commit': self.target, 'model': {'sha256': PARALLAX}, 'signature': 'test'}
    self.control = self.root / 'control'
    self.ready = self.root / 'ready'
    self.link = self.root / 'link.json'
    (self.root / 'current').mkdir()
    (self.root / 'current/SOURCE_COMMIT').write_text(self.current)
    (self.root / 'boot-update-required').write_text('old')
    self.ready.write_bytes(dumps({'source_commit': self.current, 'boot_id': 'boot'}))
    self.control.write_bytes(dumps({'received': 94.0, 'jetson_release': self.manifest, 'onroad': False}))
    self.session = 's' * 32
    self.sample = 0
    self.mode = 'offroad'
    self.publish()
    self.real = update.host_selection
    self.parked = update.host_parked
    self.real_read = update.read
    self.patch('read', side_effect=lambda path, *a: {'state': 'protected'} if path == Path('/run/carrot-storage.json') else self.real_read(path, *a))
    self.patch('boot_id', return_value='boot')
    self.selection = self.patch('host_selection', side_effect=lambda: self.real(self.root, self.ready, self.control, lambda: 100.0))
    self.position = self.patch('host_parked', side_effect=lambda t, m: self.parked(t, m, self.root, lambda: 100.0))
    self.job = self.patch('status', return_value={'updating': False})
    self.idle = self.patch('recording_idle', return_value=True)
    self.verifier = self.patch('signed_updater')
    self.verifier.return_value.selected_commit.return_value = self.target
    self.pending = self.patch('host_ready_to_switch', return_value=False)
    self.stage = self.patch('stage_host', side_effect=self.prepare)
    self.reboot = self.patch('reboot_host')
    self.patch('HOST_STATE', new='idle')
    self.sync = update.ParallaxSync(self.root, clock=lambda: 100.0, sleep=lambda _: self.publish())
    self.verification = patch.object(self.sync, 'verify_downloads')
    self.digests = self.verification.start()
    self.addCleanup(self.verification.stop)

  def patch(self, key, **kwargs):
    patcher = patch.object(update, key, **kwargs)
    self.addCleanup(patcher.stop)
    return patcher.start()

  def publish(self, **values):
    self.sample += 1
    entry = {
      'connected': True,
      'parked': self.mode == 'offroad',
      'session': self.session,
      'updated': 99.95,
      'peer_ns': self.sample,
      'parallax_park_v1': {'mode': self.mode, 'target': self.target},
    }
    self.link.write_bytes(dumps(dict(entry, **values)))

  def prepare(self, manifest):
    self.pending.return_value = True

  def test_signed_mismatch_then_only_one_reboot_even_after_worker_restart(self):
    self.sync.poll()
    self.stage.assert_called_once_with(self.manifest)
    self.reboot.assert_called_once()
    self.assertEqual(update.HOST_STATE, 'rebooting')
    update.ParallaxSync(self.root).poll()
    self.reboot.assert_called_once()
    self.ready.write_bytes(dumps({'source_commit': self.target, 'boot_id': 'boot'}))
    self.sync.poll()
    self.assertEqual(update.HOST_STATE, 'matched')
    self.assertEqual(json.loads(self.sync.attempt.read_bytes()), {'applied': self.target})

  def test_same_version_never_downloads(self):
    self.ready.write_bytes(dumps({'source_commit': self.target, 'boot_id': 'boot'}))
    self.sync.poll()
    self.stage.assert_not_called()
    self.reboot.assert_not_called()
    self.verifier.assert_not_called()

  def test_park_and_stop_in_drive_are_distinct(self):
    self.mode = 'park'
    self.control.write_bytes(dumps({'received': 99.0, 'jetson_release': self.manifest, 'onroad': True}))
    self.publish(application={'vehicle': {'fresh': True, 'gear': 'drive', 'speed_kph': 0}})
    self.sync.poll()
    self.stage.assert_not_called()
    self.publish()
    self.sync.poll()
    self.reboot.assert_called_once()

  def test_gap_during_download_requires_new_permission(self):
    def disconnect(manifest):
      self.prepare(manifest)
      self.publish(connected=False)

    self.stage.side_effect = disconnect
    self.sync.poll()
    self.reboot.assert_not_called()
    self.publish()
    self.sync.poll()
    self.reboot.assert_called_once()
    self.stage.assert_called_once()

  def test_no_activation_after_signal_changes(self):
    for change in [
      {'connected': False},
      {'updated': 99.0},
      {'updated': 101.0},
      {'session': 'x' * 32},
      {'parked': False},
      {'state': 'receiving'},
      {'video_at': 99.9},
      {'parallax_park_v1': None},
      {'parallax_park_v1': {'mode': 'offroad', 'target': 'f' * 40}},
    ]:
      with self.subTest(change=change):
        self.publish()
        self.sync.sleep = lambda _, values=change: self.publish(**values)
        self.sync.poll()
        self.stage.assert_not_called()
        self.reboot.assert_not_called()
    self.publish()
    self.sync.sleep = lambda _: None
    self.sync.poll()
    self.stage.assert_not_called()

  def test_disabled_other_update_restore_recording_and_bad_manifest(self):
    for entry in ({'updating': True}, {'updating': False, 'restore_reservation': 'scheduled'}):
      self.job.return_value = entry
      self.sync.poll()
    self.job.return_value = {'updating': False}
    self.idle.return_value = False
    self.sync.poll()
    self.idle.return_value = True
    with patch.object(update, 'automatic', return_value=False):
      self.sync.poll()
    self.verifier.assert_not_called()
    for change in [
      {'received': 91.0},
      {'received': 102.0},
      {'onroad': None},
      {'onroad': True},
      {'jetson_release': dict(self.manifest, model={'sha256': 'd' * 64})},
      {'jetson_release': dict(self.manifest, delivery='usb')},
      {'jetson_release': dict(self.manifest, signature='')},
    ]:
      self.control.write_bytes(dumps(dict({'received': 99.0, 'jetson_release': self.manifest, 'onroad': False}, **change)))
      self.sync.poll()
    self.stage.assert_not_called()
    self.reboot.assert_not_called()

  def test_signature_failure_and_backoff(self):
    self.verifier.return_value.selected_commit.side_effect = ValueError('signature')
    self.sync.poll()
    self.sync.poll()
    self.assertEqual(update.HOST_STATE, 'retry')
    self.assertEqual(self.sync.next_check, 190.0)
    self.verifier.return_value.selected_commit.assert_called_once()
    self.stage.assert_not_called()
    self.reboot.assert_not_called()

  def test_no_network_or_wrong_staged_release(self):
    self.stage.side_effect = OSError('offline')
    self.sync.poll()
    self.assertEqual(update.HOST_STATE, 'retry')
    self.assertFalse(self.sync.attempt.exists())
    self.reboot.assert_not_called()
    self.sync.next_check = 0
    self.pending.side_effect = ValueError('other release')
    self.sync.poll()
    self.reboot.assert_not_called()

  def test_late_shift_before_reboot_revokes_authority(self):
    original = self.sync.record

    def change(record):
      original(record)
      self.publish(parked=False)

    self.sync.record = change
    self.sync.poll()
    self.stage.assert_called_once()
    self.reboot.assert_not_called()
    self.assertEqual(json.loads(self.sync.attempt.read_bytes()), {})

  def test_previous_unsuccessful_reboot_blocks_loop(self):
    self.sync.record({'target': self.target, 'boot': 'previous'})
    self.sync.poll()
    self.reboot.assert_not_called()
    self.assertEqual(update.HOST_STATE, 'blocked')


if __name__ == '__main__':
  unittest.main()
