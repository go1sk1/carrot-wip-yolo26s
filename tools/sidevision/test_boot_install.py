"""Run real signed releases and disk transactions with synthetic boot identities."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from . import boot, mobile_manager as app, mobile_setup_ui
from . import perception_updates as models


class BootInstall(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name)
        self.home = base = root/'app-updater'
        (base/'releases/v0/sidevision-data').mkdir(parents=True)
        (base/'releases/v0/sidevision-data/a').write_bytes(b'preserved')
        (root/'sessions').mkdir()
        (root/'tools/sidevision').mkdir(parents=True)
        app.durable(base/'releases/v0/release.json', {'version':'v0','local_baseline':True,'hashes':{}})
        app.durable(base/'selection.json', {'baseline':'v0','active':'v0','highest_sequence':0,'completion':{'stage':'complete'}})
        self.updates = Path(__file__).resolve().parents[2]/'updates'
        self.boot = 'first'
        self.guard = Mock()
        self.imports = Mock()
        for name, mock in [('boot_id',lambda:self.boot), ('check_imports',self.imports), ('boot_guard',self.guard),
                           ('restart_check',Mock(side_effect=AssertionError('live restart'))),
                           ('fetch',Mock(side_effect=AssertionError('unexpected download'))),
                           ('comma_update',Mock(side_effect=AssertionError('unexpected Git Pull')))]:
            context=patch.object(app,name,mock)
            context.start()
            self.addCleanup(context.stop)

    def queue(self, manual=False, learned=False):
        version='2026.12.14.'+('42' if learned else '41')
        data=(self.updates/'releases'/(version+'.json.gz')).read_bytes()
        envelope=app.decode_release(data)
        body, files=app.validate_release(envelope)
        app.durable(self.root/'tools/sidevision/requirements-live.txt',files['tools/sidevision/requirements-live.txt'])
        if learned:
            app.durable(self.home/'perception_updates.py',files['tools/sidevision/perception_updates.py'])
            (self.root/'models').mkdir()
            (self.root/'models'/models.ENGINE).write_bytes(b'engine')
            app.durable(self.root/'models/profile.json',{'before':True})
        # A fixed historical signed release remains testable after channel advancement.
        item={'version':version,'sequence':body['sequence'],'bytes':len(data),'sha256':app.digest(data)}
        self.channel_patch=patch.object(app,'channel',side_effect=lambda c:c)
        self.channel_patch.start()
        self.addCleanup(self.channel_patch.stop)
        app.durable(self.home/'channel.json', {'release':item})
        app.durable(self.home/'pending-release.json.gz',data)
        with patch.object(app.shutil,'disk_usage',return_value=Mock(free=5<<30)):
            self.slot=app.queue_update(self.root,version,manual=manual)
        self.assertEqual(app.selected(self.root),'v0')
        self.assertEqual(app.status(self.root)['queued']['installed'],True)
        self.imports.assert_not_called()
        return version

    def test_offline_boot_selects_only_before_services_and_confirms_live_versions(self):
        version=self.queue()
        app.boot_activate(self.root)
        self.guard.assert_not_called()
        self.assertTrue((self.home/'releases/v0/sidevision-data/a').exists())
        self.boot='second'
        self.guard.side_effect=app.UpdateBlocked('running','running')
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),'v0')
        self.guard.side_effect=None
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),version)
        self.assertEqual((app.folder(self.root,version)/'sidevision-data/a').read_bytes(),b'preserved')
        self.assertIsNone(app.pending_install(self.root))
        self.assertEqual(app.status(self.root)['progress']['percent'],99)
        with patch.object(app,'observer_ready',side_effect=[False,True,True]), patch.object(app.time,'monotonic',return_value=1) as clock:
            self.assertEqual(app.finish_update(self.root)['stage'],'verifying_boot')
            self.assertEqual(app.finish_update(self.root)['stage'],'verifying_boot')
            clock.return_value=4
            self.assertEqual(app.finish_update(self.root)['stage'],'complete')
        self.boot='third'
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),version)
        self.assertEqual(app.status(self.root)['progress']['percent'],100)

    def test_paused_auto_and_explicit_manual_reservation(self):
        version=self.queue()
        app.durable(self.root/'sessions/app-auto-policy.json',{'schema':1,'enabled':False})
        self.boot='second'
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),'v0')
        self.assertTrue(app.status(self.root)['queued']['paused'])
        app.queue_update(self.root,version,manual=True)
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),'v0')
        self.boot='third'
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),version)

    def test_tampering_or_failed_import_keeps_current_version(self):
        version=self.queue(True)
        (app.folder(self.root,version)/'LICENSE').write_bytes(b'changed')
        self.boot='second'
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),'v0')
        self.assertEqual(app.status(self.root)['operation']['state'],'failed')
        self.assertIsNone(app.pending_install(self.root))
        self.imports.assert_not_called()

    def test_import_error_preserves_old_data_and_holds_failure(self):
        version=self.queue()
        self.boot='second'
        self.imports.side_effect=RuntimeError('import error')
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),'v0')
        self.assertEqual(app.read_json(self.home/'auto-hold.json')['version'],version)
        self.assertTrue((self.home/'releases/v0/sidevision-data/a').exists())

    def test_unconfirmed_boot_restores_model_and_app_together(self):
        version=self.queue(learned=True)
        profile=self.root/'models/profile.json'
        self.assertTrue(app.read_json(profile)['before'])
        self.boot='second'
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),version)
        self.assertNotIn('before',app.read_json(profile))
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),version)
        self.boot='third'
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),'v0')
        self.assertTrue(app.read_json(profile)['before'])
        self.assertEqual(app.status(self.root)['last_result']['state'],'rolled_back')
        self.assertEqual((self.home/'releases/v0/sidevision-data/a').read_bytes(),b'preserved')

    def test_manager_migration_adopts_pending_without_forcing_power(self):
        value=app.state(self.root)
        app.durable(self.home/'selection.json',{**value,'completion':app.new_completion('v0')})
        with patch.object(app,'verified_folder',return_value=(None,{'activation_policy':app.BOOT_POLICY})):
            app.ensure_completion(self.root,migration=True)
        with patch.object(app.subprocess,'run',side_effect=AssertionError('no power action')):
            self.assertEqual(app.finish_update(self.root)['stage'],'awaiting_boot')
            self.boot='second'
            with patch.object(app,'observer_ready',return_value=True):
                self.assertEqual(app.finish_update(self.root)['stage'],'verifying_boot')

    def test_real_bootstrap_order_and_stable_viewer_id(self):
        identity=mobile_setup_ui.viewer_id(self.root)
        self.assertRegex(identity,'^[0-9a-f]{32}$')
        self.assertEqual(mobile_setup_ui.viewer_id(self.root),identity)
        app.durable(self.root/'install-state.json',{'state':'complete','control_enabled':False})
        with patch.object(boot,'command') as cmd:
            boot.restore(self.root)
            self.assertFalse(any('activate-boot' in c.args for c in cmd.call_args_list))
            cmd.reset_mock()
            boot.restore(self.root,startup=True)
            self.assertIn('activate-boot',cmd.call_args_list[0].args)
