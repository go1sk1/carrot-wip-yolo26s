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

    def park_mocks(self):
        self.now=11.
        self.signal=Mock(return_value='parked_gear')
        self.power=Mock()
        for context in (patch.object(app.time,'monotonic',side_effect=lambda:self.now),
                        patch.object(app.time,'sleep',side_effect=lambda dt:setattr(self,'now',self.now+dt)),
                        patch.object(app,'maintenance_sample',self.signal),
                        patch.object(app.subprocess,'run',self.power)):
            context.start()
            self.addCleanup(context.stop)

    def reserve_phone(self):
        import base64
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        key=Ed25519PrivateKey.generate()
        public=key.public_key().public_bytes_raw().hex()
        verify=app.signed
        context=patch.object(app,'signed',side_effect=lambda obj,*a,**kw:
            verify(obj,public) if obj['body'].get('package') else verify(obj,*a,**kw))
        context.start()
        self.addCleanup(context.stop)
        device=mobile_setup_ui.viewer_id(self.root)
        body={'schema':'carrot-jetson-android-update-v1','package':'kr.carrot.jetsonviewer','version':'0.1.17',
              'versionCode':18,'bytes':45678,'sha256':'a'*64}
        release={'body':body,'signature':base64.b64encode(key.sign(app.canonical(body))).decode()}
        return {'boot_id':self.boot,'viewer_id':device,'installed':17,'paused':False,'release':release}

    def test_no_power_without_an_eligible_install(self):
        self.park_mocks()
        app.park_tick(self.root)
        self.queue()
        app.durable(self.root/'sessions/app-auto-policy.json',{'schema':1,'enabled':False})
        app.park_tick(self.root)
        self.signal.assert_not_called()
        self.power.assert_not_called()

    def test_automatic_park_hold_and_no_second_request_after_worker_restart(self):
        version=self.queue(learned=True)
        self.park_mocks()
        for mode in ('stationary_speed','standalone_usb_disconnected',None):
            self.signal.return_value=mode
            app.park_tick(self.root)
        self.power.assert_not_called()
        self.signal.return_value='parked_gear'
        app.park_tick(self.root)
        self.signal.assert_called_with(connected=True,park_only=True)
        self.assertGreaterEqual(self.now,16)
        self.assertEqual(app.status(self.root)['park_reboot']['phase'],'requested')
        app.park_tick(self.root)
        self.now+=65
        app.park_tick(self.root)
        self.assertEqual(app.status(self.root)['park_reboot']['phase'],'failed')
        self.power.assert_called_once_with(['systemctl','reboot'],check=True,timeout=15,capture_output=True)
        self.assertEqual(app.selected(self.root),'v0')
        self.boot='second'
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),version)
        app.park_tick(self.root)
        self.assertEqual(self.power.call_count,1)

    def test_recheck_after_notice_and_persistent_claim(self):
        self.queue(manual=True)
        self.park_mocks()
        for stage in (3,13,23):
            self.signal.side_effect=['parked_gear']*(stage-1)+[app.UpdateBlocked('lost','lost')]
            app.park_tick(self.root)
            self.assertEqual(app.status(self.root)['park_reboot']['phase'],'waiting')
            self.power.assert_not_called()
        self.signal.side_effect=None
        self.power.side_effect=OSError('test')
        app.park_tick(self.root)
        app.park_tick(self.root)
        self.assertEqual(app.status(self.root)['park_reboot']['phase'],'failed')
        self.assertEqual(self.power.call_count,1)

    def test_tampered_files_never_request_power(self):
        version=self.queue()
        self.park_mocks()
        (app.folder(self.root,version)/'LICENSE').write_text('invalid')
        app.park_tick(self.root)
        self.assertEqual(app.status(self.root)['park_reboot']['phase'],'invalid')
        self.power.assert_not_called()

    def test_backup_and_disabled_auto_during_notice(self):
        from .spool_lock import spool_lock
        self.queue()
        self.park_mocks()
        with spool_lock(self.root/'candidates',exclusive=True,_name='.usb-active.lock') as held:
            self.assertTrue(held)
            app.park_tick(self.root)
            self.assertEqual(app.status(self.root)['park_reboot']['phase'],'usb')
        def signal(**kwargs):
            if self.now>=13:
                app.durable(self.root/'sessions/app-auto-policy.json',{'schema':1,'enabled':False})
            return 'parked_gear'
        self.signal.side_effect=signal
        app.park_tick(self.root)
        self.power.assert_not_called()

    def test_phone_only_validates_signed_package_version_device_boot_and_pause(self):
        self.park_mocks()
        data=self.reserve_phone()
        invalid={**data['release'],'body':{**data['release']['body'],'versionCode':20}}
        for bad in ({'boot_id':'elsewhere'},{'viewer_id':'f'*32},{'installed':18},{'release':invalid},
                    {'release':{}},{'action':'reboot'},{'paused':True}):
            with self.assertRaises(ValueError):
                app.reserve_viewer(self.root,{**data,**bad})
        self.assertIsNone(app.park_target(self.root))
        self.assertTrue(app.reserve_viewer(self.root,data)['accepted'])
        app.reserve_viewer(self.root,{**data,'paused':True})
        app.park_tick(self.root)
        self.power.assert_not_called()
        app.reserve_viewer(self.root,data)
        app.park_tick(self.root)
        app.reserve_viewer(self.root,data)
        app.park_tick(self.root)
        self.power.assert_called_once()
        self.boot='new'
        with self.assertRaises(ValueError):
            app.reserve_viewer(self.root,{**data,'boot_id':'new'})
        self.assertIsNone(app.park_target(self.root))

    def test_phone_and_jetson_share_one_reboot(self):
        self.queue(manual=True)
        self.park_mocks()
        app.reserve_viewer(self.root,self.reserve_phone())
        self.assertTrue(app.status(self.root)['park_reboot']['viewer'])
        app.park_tick(self.root)
        app.park_tick(self.root)
        self.power.assert_called_once()

    def test_fresh_connected_park_only(self):
        import json,io
        from .test_parked_admission import facts,car,NONCE
        with patch.object(app.uuid,'uuid4',return_value=Mock(hex=NONCE)),patch.object(app.urllib.request,'build_opener') as opener:
            def sample(data):
                opener.return_value.open.return_value=io.BytesIO(json.dumps(data).encode())
                app.park_sample()
            def valid():
                b=facts()
                car(b).update(canValid=True,canTimeout=False,gearShifter='park')
                for msg in b['services'].values():msg['subscribed']=True
                return b
            sample(valid())
            for key,value in [('gearShifter','drive'),('gearShifter','neutral'),('gearShifter','reverse'),
                              ('vEgo',None),('vEgo',-.2),('gasPressed',True),('canValid',False),
                              ('canTimeout',True),('standstill',False)]:
                b=valid()
                car(b)[key]=value
                with self.assertRaises(app.UpdateBlocked):sample(b)
            for field in ('enabled','active'):
                b=valid()
                b['services']['selfdriveState']['values'][field]=True
                with self.assertRaises(app.UpdateBlocked):sample(b)
            for key,value in [('subscribed',False),('valid',False),('receive_age_ms',250)]:
                b=valid()
                b['services']['carControl'][key]=value
                with self.assertRaises(app.UpdateBlocked):sample(b)
            b=valid()
            b['device']={'is_offroad':True,'is_onroad':False}
            with self.assertRaises(app.UpdateBlocked):sample(b)

    def test_phone_cancel_during_notice_stops_the_request(self):
        self.park_mocks()
        data=self.reserve_phone()
        app.reserve_viewer(self.root,data)
        def signal(**kwargs):
            if self.now==12.:
                app.reserve_viewer(self.root,{**data,'paused':True})
            return 'parked_gear'
        self.signal.side_effect=signal
        app.park_tick(self.root)
        self.power.assert_not_called()
        self.assertIsNone(app.park_target(self.root))

    def test_manual_legacy_slot_survives_reboot_before_the_first_auto_poll(self):
        version=self.queue(manual=True)
        for k in ('boot_id','request_id','manifest_sha256'):
            self.slot.pop(k)
        app.durable(self.home/'queued-install.json',self.slot)
        self.assertFalse(app.status(self.root)['queued']['installed'])
        self.boot='second'
        self.guard.side_effect=app.UpdateBlocked('services_running','not a boot')
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),'v0')
        self.guard.side_effect=None
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),version)
        self.assertEqual(app.status(self.root)['progress']['percent'],99)
        with patch.object(app,'observer_ready',return_value=True),patch.object(app.time,'monotonic',return_value=1) as clock:
            app.finish_update(self.root)
            clock.return_value=4
            app.finish_update(self.root)
        self.assertEqual(app.status(self.root)['progress']['percent'],100)

    def test_no_boot_adoption_of_download_only_or_tampered_legacy_install(self):
        self.queue(manual=False)
        for k in ('boot_id','request_id','manifest_sha256'):
            self.slot.pop(k)
        app.durable(self.home/'queued-install.json',self.slot)
        self.boot='second'
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),'v0')
        app.durable(self.home/'queued-install.json',dict(self.slot,manual=True))
        (self.home/'pending-release.json.gz').write_bytes(b'corrupt')
        app.boot_activate(self.root)
        self.assertEqual(app.selected(self.root),'v0')
        self.imports.assert_not_called()
        self.assertEqual(app.status(self.root)['operation']['state'],'failed')

    def test_actual_signal_blockers_distinguish_park_from_assistance_and_expire(self):
        import io, json
        from .test_parked_admission import facts, car, NONCE
        self.queue()
        now=[1.]
        with patch.object(app.time,'monotonic',side_effect=lambda:now[0]),patch.object(app.uuid,'uuid4',return_value=Mock(hex=NONCE)), \
                patch.object(app.urllib.request,'build_opener') as opener, patch.object(app.subprocess,'run') as power:
            def check(b,code,text):
                opener.return_value.open.return_value=io.BytesIO(json.dumps(b).encode())
                app.park_tick(self.root)
                park=app.status(self.root)['park_reboot']
                self.assertEqual(park['reason'],code)
                self.assertIn(text,park['message'])
                self.assertFalse(park['manual_available'])
            b=facts()
            for row in b['services'].values():row['subscribed']=True
            car(b).update(canValid=True,canTimeout=False)
            check(b,'park_gear','D단')
            car(b).update(gearShifter='park',standstill=False)
            check(b,'park_standstill','정지 신호')
            car(b).update(standstill=True,canValid=False)
            check(b,'park_can','CAN')
            car(b).update(canValid=True,gasPressed=True)
            check(b,'accelerator_pressed','가속페달')
            car(b)['gasPressed']=False
            b['services']['carControl']['values']['latActive']=True
            check(b,'assistance_engaged','P단 수신 · 조향 제어 작동 중')
            b['services']['carControl']['values']['latActive']=None
            check(b,'assistance_engaged','해제 신호 미확인')
            b['services']['carControl']['event_age_ms']=250
            check(b,'stale_vehicle_state','carControl')
            now[0]+=13
            self.assertNotIn('reason',app.status(self.root)['park_reboot'])
            self.assertFalse((self.home/'park-reboot.json').exists())
            power.assert_not_called()

    def manual_fixture(self):
        from . import mobile_setup
        self.queue(manual=True)
        (self.root/'tools/sidevision/boot.py').write_bytes(Path(boot.__file__).read_bytes())
        self.park_mocks()
        c=patch.object(app,'command')
        self.command=c.start()
        self.addCleanup(c.stop)
        return lambda:mobile_setup.reboot(self.root,app)

    def test_explicit_offroad_reboot_still_rechecks_the_link(self):
        reboot=self.manual_fixture()
        self.signal.return_value='offroad'
        self.power.assert_not_called()
        self.assertTrue(reboot()['reboot_requested'])
        self.assertGreaterEqual(self.now,16)
        self.command.assert_called_once_with('systemctl','reboot')

    def test_disconnected_bench_needs_positive_standalone_checks(self):
        reboot=self.manual_fixture()
        self.signal.side_effect=app.UpdateBlocked('park_link','connection')
        with patch.object(app,'standalone_sample',side_effect=app.UpdateBlocked('comma_link_present','USB')):
            app.park_tick(self.root)
            self.assertFalse(app.status(self.root)['park_reboot']['manual_available'])
            with self.assertRaises(app.UpdateBlocked):reboot()
        with patch.object(app,'standalone_sample',return_value='standalone_usb_disconnected') as sample:
            app.park_tick(self.root)
            self.assertTrue(app.status(self.root)['park_reboot']['manual_available'])
            self.power.assert_not_called()
            self.assertTrue(reboot()['reboot_requested'])
            self.assertGreater(sample.call_count,20)
        self.command.assert_called_once_with('systemctl','reboot')

    def test_explicit_reboot_rejects_movement_stale_hint_backup_and_last_sample_change(self):
        from .spool_lock import spool_lock
        reboot=self.manual_fixture()
        self.signal.return_value='offroad'
        with spool_lock(self.root/'candidates',exclusive=True,_name='.usb-active.lock'):
            with self.assertRaisesRegex(app.UpdateBlocked,'USB'):reboot()
        for code in ('park_gear','vehicle_moving','assistance_engaged','stale_vehicle_state','park_can'):
            self.signal.side_effect=app.UpdateBlocked(code,'stop')
            with self.assertRaises(app.UpdateBlocked):reboot()
        self.signal.side_effect=['offroad']*21+['parked_gear']
        with self.assertRaises(app.UpdateBlocked):reboot()
        self.command.assert_not_called()
        self.power.assert_not_called()


    def test_offroad_jetson_update_without_gear_holds_and_reboots_once(self):
        import io, json
        self.queue()
        now=[10.]
        nonces=set()
        def respond(req,timeout):
            nonce=req.full_url.split('nonce=')[-1]
            self.assertNotIn(nonce,nonces)
            nonces.add(nonce)
            if now[0]==13.:
                view=app.status(self.root)['park_reboot']
                self.assertEqual(view['phase'],'notice')
                self.assertTrue(view['offroad_supported'])
                self.assertIn('오프로드',view['message'])
            body=dict(schema='sidevision-maintenance-v1',nonce=nonce,services={},
                      device=dict(is_offroad=True,is_onroad=False))
            return io.BytesIO(json.dumps(body).encode())
        with patch.object(app.time,'monotonic',side_effect=lambda:now[0]), \
                patch.object(app.time,'sleep',side_effect=lambda dt:now.__setitem__(0,now[0]+dt)), \
                patch.object(app.urllib.request,'build_opener') as opener, patch.object(app.subprocess,'run') as power:
            opener.return_value.open.side_effect=respond
            app.park_tick(self.root)
            self.assertGreaterEqual(len(nonces),23)
            self.assertGreaterEqual(now[0],15)
            self.assertEqual(app.status(self.root)['park_reboot']['phase'],'requested')
            app.park_tick(self.root)
            power.assert_called_once_with(['systemctl','reboot'],check=True,timeout=15,capture_output=True)

    def test_no_offroad_inference_from_contradictory_or_missing_facts(self):
        import io,json
        from .test_parked_admission import NONCE,facts
        off=dict(schema='sidevision-maintenance-v1',nonce=NONCE,services={},device=dict(is_offroad=True,is_onroad=False))
        with patch.object(app.uuid,'uuid4',return_value=Mock(hex=NONCE)),patch.object(app.urllib.request,'build_opener') as opener:
            for edits in [dict(device={}),dict(device=dict(is_offroad=True)),dict(device=dict(is_offroad=1,is_onroad=False)),
                          dict(device=dict(is_offroad=False,is_onroad=False)),dict(device=dict(is_offroad=True,is_onroad=True)),
                          dict(nonce='old'),dict(services=facts()['services']),dict(services=None),dict(schema='old')]:
                opener.return_value.open.return_value=io.BytesIO(json.dumps({**off,**edits}).encode())
                with self.assertRaises(app.UpdateBlocked):app.park_sample(allow_offroad=True)
            opener.return_value.open.side_effect=TimeoutError()
            with patch.object(app,'standalone_sample',side_effect=AssertionError('must require a live comma')):
                with self.assertRaises(app.UpdateBlocked):app.park_sample(allow_offroad=True)

    def test_mode_change_or_link_loss_restarts_the_whole_hold_including_final_probe(self):
        self.queue(manual=True)
        self.park_mocks()
        for end in (2,11,23):
            for initial,changed in [('offroad','parked_gear'),('parked_gear','offroad'),
                                    ('offroad',app.UpdateBlocked('park_link','lost'))]:
                self.signal.side_effect=[initial]*(end-1)+[changed]
                with patch.object(app,'standalone_sample',return_value='standalone_usb_disconnected'):
                    app.park_tick(self.root)
                self.assertEqual(app.status(self.root)['park_reboot']['phase'],'waiting')
                self.power.assert_not_called()
        self.signal.side_effect=None
        self.signal.return_value='offroad'
        start=self.now
        app.park_tick(self.root)
        self.assertGreaterEqual(self.now-start,5.)
        self.power.assert_called_once()

    def test_offroad_requires_eligible_jetson_install_and_idle_backup(self):
        from .spool_lock import spool_lock
        self.park_mocks()
        self.signal.return_value='offroad'
        app.reserve_viewer(self.root,self.reserve_phone())
        app.park_tick(self.root)
        self.power.assert_not_called()
        self.assertTrue(app.status(self.root)['park_reboot']['manual_available'])
        self.queue()
        with spool_lock(self.root/'candidates',exclusive=True,_name='.usb-active.lock') as held:
            self.assertTrue(held)
            app.park_tick(self.root)
            self.assertEqual(app.status(self.root)['park_reboot']['phase'],'usb')
            self.power.assert_not_called()
        app.park_tick(self.root)
        self.power.assert_called_once()
