from pathlib import Path
import json
import tempfile
import time
import unittest
from unittest.mock import patch

from . import update, viewer
from .test_management import release
from .wire import dumps


class ManualUpdateTest(unittest.TestCase):
  def test_offroad_camera_defers_only_automatic_activation(self):
    ready = {'available': True, 'updating': False, 'native_latest': '2026.12.20.10', 'installed': '2026.12.20.09'}
    link = {'connected': True, 'session': 'usb', 'updated': 9.98, 'parked': True, 'state': 'camera_waiting'}
    position = update.auto_position
    with (tempfile.TemporaryDirectory() as directory, patch.object(update, 'automatic', return_value=True),
          patch.object(update, 'recording_idle', return_value=True), patch.object(update, 'status', return_value=ready),
          patch.object(update, 'job_state') as job, patch.object(update.subprocess, 'run') as run):
      root = Path(directory)

      def check(**kwargs):
        return position(root, lambda: 10., **kwargs)

      def send(**values):
        (root / 'link.json').write_bytes(dumps(dict(link, **values)))

      with patch.object(update, 'auto_position', side_effect=check):
        for frame in ({'state': 'receiving'}, {'video_at': 9.001}, {'road_at': 9.96}, {'road_at': 10.}):
          send(**frame)
          self.assertEqual(check(confirm=True), ('offroad', 'usb'))
          self.assertIs(update.parking_state(root, lambda: 10.), True)
          self.assertFalse(update.launch('auto'))
        for lost in ({'connected': False}, {'session': ''}, {'updated': 9.6}, {'parked': False}):
          send(**lost)
          self.assertFalse(update.launch('auto'))
        run.assert_not_called()
        job.assert_not_called()
        send(video_at=8.5, road_at=9.)
        self.assertTrue(update.launch('auto'))
        self.assertEqual(run.call_args.args[0][-1], 'auto')

  def test_live_park_needs_fresh_stationary_telemetry_and_the_same_camera_session(self):
    link = dict(connected=True, session='usb', updated=9.98, parked=False, peer_ns=9_900_000_000, roundtrip_ms=3.,
                application=dict(sampled_ns=9_880_000_000, age_ms=23., applied=False, long_active=False,
                                 vehicle=dict(gear='park', speed_kph=0., fresh=True, age_ms=5.)))
    with tempfile.TemporaryDirectory() as d, patch.object(update, 'car_in_park', return_value=True) as confirm:
      root = Path(d)
      def check(data):
        (root/'link.json').write_bytes(dumps(data))
        return update.auto_position(root, lambda: 10., confirm=True)
      self.assertEqual(check(link), ('park', 'usb'))
      confirm.assert_called_once_with(root, 'usb', link['peer_ns'])
      # A running ignition must not grant the offroad-only rollback gate.
      self.assertIs(update.parking_state(root, lambda:10.), False)
      confirm.return_value = False
      self.assertIsNone(check(link))
      confirm.return_value = True
      for change in (dict(connected=False), dict(updated=9.5), dict(session=''), dict(peer_ns=10_200_000_000),
                     dict(roundtrip_ms=260.), dict(application={}), dict(parked=None)):
        self.assertIsNone(check(dict(link, **change)))
      for change in (dict(gear='neutral'), dict(gear='drive'), dict(gear='reverse'), dict(gear='unknown'),
                     dict(speed_kph=.1), dict(speed_kph=False), dict(fresh=False), dict(age_ms=258.)):
        app = link['application']
        self.assertIsNone(check(dict(link, application=dict(app, vehicle=dict(app['vehicle'], **change)))))
      for change in (dict(applied=True), dict(long_active=True), dict(age_ms=299.), dict(sampled_ns=None)):
        self.assertIsNone(check(dict(link, application=dict(link['application'], **change))))
      self.assertEqual(check(dict(link, parked=True, application={})), ('offroad', 'usb'))

  def test_park_packet_rejects_motion_unreliable_can_engagement_and_other_session(self):
    packet = dict(preview_only=False, cutin_link=dict(session='usb', now_ns=1_000_000_000))
    with patch.object(update, 'vehicle_schema'), patch('tools.n16_cutin.snapshot.read_packet') as read, \
         patch('tools.n16_cutin.snapshot.Events') as events:
      car = dict(canValid=True, canTimeout=False, gearShifter='park', vEgo=0.)
      drive = dict(active=False, enabled=False)
      def check(c=car, sd=drive, active=False, session='usb'):
        read.return_value = time.monotonic(), packet
        events.return_value.get.side_effect = [c, sd, dict(longActive=active)]
        return update.car_in_park(Path('/unused'), session, 1_000_000_000)
      self.assertTrue(check())
      for change in (dict(canValid=False), dict(canTimeout=True), dict(gearShifter='drive'), dict(vEgo=.2)):
        self.assertFalse(check(c=dict(car, **change)))
      self.assertFalse(check(sd=dict(drive, active=True)))
      self.assertFalse(check(sd=dict(drive, enabled=True)))
      self.assertFalse(check(active=True))
      self.assertFalse(check(session='other'))

  def test_stability_resets_on_shift_disconnect_session_change_or_save(self):
    pos = ('park', 'usb')
    with patch.object(update,'automatic',return_value=True), patch.object(update,'status',return_value={}), \
         patch.object(update,'recording_idle',return_value=True) as idle, patch.object(update.time,'sleep'), \
         patch.object(update,'auto_position') as gate:
      for lost in (None, ('park','other'), ('offroad','usb')):
        gate.side_effect = [pos] * 9 + [lost]
        with self.assertRaises(ValueError):
          update.stable_auto(Path('/unused'),pos)
      gate.side_effect = None
      gate.return_value = pos
      idle.return_value = False
      with self.assertRaises(ValueError):
        update.stable_auto(Path('/unused'),pos)
      idle.return_value = True
      update.stable_auto(Path('/unused'),pos)

  def test_auto_launch_is_separate_and_requires_stable_eligibility(self):
    ready = dict(available=True, updating=False, native_latest='2026.12.20.10', installed='2026.12.20.09')
    with patch.object(update, 'status', return_value=ready) as status, \
        patch.object(update, 'auto_position') as park, patch.object(update, 'recording_idle', return_value=True) as idle, \
        patch.object(update, 'automatic', return_value=True) as enabled, \
        patch.object(update, 'job_state'), patch.object(update.subprocess, 'run') as run:
      park.return_value = None
      self.assertFalse(update.launch('auto'))
      park.return_value = ('park', 'usb')
      idle.return_value = False
      self.assertFalse(update.launch('auto'))
      idle.return_value = True
      enabled.return_value = False
      self.assertFalse(update.launch('auto'))
      enabled.return_value = True
      for reason in ({'restore_reservation': 'scheduled'}, {'updating': True}, {'available': False},
                     {'native_latest': '2026.12.20.08'}, {'native_latest': ready['installed']}):
        status.return_value = dict(ready, **reason)
        self.assertFalse(update.launch('auto'))
      run.assert_not_called()
      status.return_value = ready
      self.assertTrue(update.launch('auto'))
      self.assertEqual(run.call_args.args[0][-1], 'auto')

  def test_auto_applies_verified_cache_in_park_offline_without_reboot(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      (root/'releases').mkdir()
      old, source = release()
      new, changed = release('b'*40)
      new['version'] = '2026.12.17.02'
      def download(url, limit):
        if url == update.CHANNEL:
          return dumps(new)
        if old['source_commit'] in url:
          return source[url.split(old['source_commit']+'/', 1)[1]]
        return changed[url.split(new['source_commit']+'/', 1)[1]]
      previous = update.cache_release(root, old, download)
      (root/'current').symlink_to(previous)
      (root/'install.json').symlink_to('current/manifest.json')
      with patch.object(update, 'ROOT', root), patch.object(update, 'request_reboot') as reboot, \
          patch.object(update, 'stable_auto') as stable, patch.object(update, 'recording_idle', return_value=True), \
          patch.object(update, 'auto_position', return_value=('park', 'usb')) as parked, \
          patch.object(update, 'restart_release') as restart:
        update.prefetch(root, download)
        with self.assertRaises(OSError):
          update.check(root, lambda *_: (_ for _ in ()).throw(OSError('offline')))
        self.assertEqual(update.prepared_release(root)['source_commit'], new['source_commit'])
        stable.side_effect = ValueError('offroad signal lost')
        with self.assertRaisesRegex(ValueError, 'offroad signal lost'):
          update.apply(root, download, background=True)
        self.assertEqual((root/'current').resolve(), previous)
        restart.assert_not_called()
        config = root/'update-config.json'
        stable.side_effect = lambda *_: config.write_bytes(dumps({'enabled': False}))
        with self.assertRaises(ValueError):
          update.apply(root, download, background=True)
        self.assertEqual((root/'current').resolve(), previous)
        restart.assert_not_called()
        config.write_bytes(dumps({'enabled': True}))
        stable.side_effect = None
        # A preview starts after launch but before the release switch.
        parked.side_effect = lambda **kwargs: None if kwargs.get('wait_preview') else ('offroad', 'usb')
        update.apply(root, lambda *_: self.fail('re-downloaded during preview'), background=True)
        self.assertEqual((root/'current').resolve(), previous)
        self.assertEqual(update.read(root/'update-job.json')['state'], 'deferred')
        self.assertFalse(update.status(root)['updating'])
        self.assertTrue(update.automatic(root))
        self.assertEqual(update.prepared_release(root)['source_commit'], new['source_commit'])
        restart.assert_not_called()
        reboot.assert_not_called()
        parked.side_effect = None
        update.apply(root, lambda *_: self.fail('re-downloaded while offline'), background=True)
        restart.assert_called_once_with(root/'releases'/('b'*12), position=('park','usb'))
        self.assertGreaterEqual(parked.call_count, 3)
        self.assertTrue(update.automatic(root))
        self.assertEqual(update.installed(root)['source_commit'], new['source_commit'])
        self.assertEqual(update.read(root/'update-job.json')['state'], 'complete')
        reboot.assert_not_called()

  def test_launch_never_queries_gear_or_engagement(self):
    with patch.object(update, 'parked', side_effect=AssertionError), \
        patch.object(update, 'status', return_value={}), patch.object(update, 'job_state'), \
        patch.object(update.subprocess, 'run') as run:
      update.launch('apply')
      self.assertIn('systemd-run', run.call_args.args[0])

  def test_restore_booking_still_prevents_conflicting_update(self):
    with patch.object(update, 'status', return_value={'restore_reservation': 'scheduled'}), \
        patch.object(update.subprocess, 'run') as run:
      with self.assertRaises(ValueError):
        update.launch('apply')
      run.assert_not_called()

  def test_apply_downloads_and_reboots_without_link_or_live_restart(self):
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      (root / 'releases').mkdir()
      old, contents = release()
      source = root / 'releases' / old['source_commit'][:12]
      for name, data in contents.items():
        p = source / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
      manifest = dict(old, format=1, release=source.name, component_version=old['version'])
      (source / 'manifest.json').write_bytes(dumps(manifest))
      (root / 'current').symlink_to(source)
      (root / 'install.json').symlink_to('current/manifest.json')
      new, payload = release('b'*40)
      def download(url, limit):
        return dumps(new) if url == update.CHANNEL else payload[url.split(new['source_commit']+'/', 1)[1]]
      with patch.object(update, 'ROOT', root), patch.object(update, 'parked', side_effect=AssertionError), \
          patch.object(update, 'stable_parked', side_effect=AssertionError), \
          patch.object(update, 'restart_release', side_effect=AssertionError), patch.object(update, 'request_reboot') as reboot:
        update.apply(root, download)
      reboot.assert_called_once()
      self.assertEqual((root / 'current').resolve().name, 'b'*12)
      self.assertEqual(json.loads((root / 'update-job.json').read_bytes())['state'], 'rebooting')

  def test_finish_requires_a_new_boot_and_ready_detector(self):
    root = Path('/unused')
    job = {'state': 'rebooting', 'source': 'a'*40, 'boot_id': 'old'}
    def read(path, default=None):
      return job if path.name == 'update-job.json' else {'engine_ready': True, 'updated': time.monotonic()}
    with patch.object(update, 'read', side_effect=read), \
        patch.object(update, 'installed', return_value={'source_commit': 'a'*40}), \
        patch.object(update, 'job_state') as state, patch.object(update, 'boot_id', return_value='new'):
      self.assertTrue(update.finish_reboot(root))
      state.assert_called_once_with(root, 'complete', 'update', source='a'*40)
      state.reset_mock()
      with patch.object(update, 'boot_id', return_value='old'):
        self.assertFalse(update.finish_reboot(root))
      state.assert_not_called()

  def test_markup_confirmation_precedes_update_request(self):
    text = "async function updateAction(action){\nconst body={version:updateVersion};\n}"
    changed = viewer.update_markup(text)
    self.assertLess(changed.index('confirm('), changed.index('const body='))
    self.assertIn('젯슨이 재부팅됩니다', changed)
    self.assertIn('reboot_confirmed:true', changed)


if __name__ == '__main__':
  unittest.main()
