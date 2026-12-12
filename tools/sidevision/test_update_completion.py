"""Mandatory completion under motion, disconnects, process loss and real boot changes."""
import json
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from . import mobile_manager as app


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root/'app-updater').mkdir()
        self.boot = 'boot-a'
        self.now = 10.
        self.gate = Mock(return_value='offroad')
        self.send = Mock()
        self.power = Mock()
        self.healthy = Mock(return_value=True)
        for context in (
            patch.object(app, 'boot_id', side_effect=lambda:self.boot),
            patch.object(app.time, 'monotonic', side_effect=lambda:self.now),
            patch.object(app, 'MaintenanceGate', side_effect=lambda sample:sample),
            patch.object(app, 'maintenance_sample', self.gate),
            patch.object(app, 'comma_update', self.send),
            patch.object(app.subprocess, 'run', self.power),
            patch.object(app, 'observer_ready', self.healthy),
        ):
            context.start(); self.addCleanup(context.stop)
        self.c = app.new_completion('v1')
        self.job = {'request_id':self.c['request_id'], 'version':'v1', 'sent_at':10.}
        self.send.side_effect = lambda *args, **kw:dict(self.job)
        app.durable(self.root/'app-updater/selection.json', {'active':'v1', 'baseline':'v0', 'previous':'v0',
                    'highest_sequence':1, 'completion':self.c})

    def tick(self, retry=False):
        return app.finish_update(self.root, retry=retry)

    def test_command_only_then_notice_real_boot_and_healthy_viewer(self):
        self.assertEqual(self.tick()['stage'], 'reboot_notice')
        self.power.assert_not_called()
        self.now += 4
        self.assertEqual(self.tick()['stage'], 'reboot_notice')
        self.now += 1
        self.assertEqual(self.tick()['stage'], 'reboot_requested')
        self.power.assert_called_once_with(['systemctl','reboot'], check=True, timeout=15, capture_output=True)
        self.now += 20
        self.assertEqual(self.tick()['stage'], 'reboot_requested')
        self.boot = 'boot-b'; self.healthy.return_value = False
        self.assertEqual(self.tick()['stage'], 'verifying_boot')
        self.healthy.return_value = True
        self.assertEqual(self.tick()['stage'], 'verifying_boot')
        self.now += 2
        self.assertEqual(self.tick()['stage'], 'complete')
        self.assertEqual(app.read_json(self.root/'app-updater/last-result.json')['state'], 'complete')
        self.assertEqual(self.tick()['stage'], 'complete')
        self.assertEqual(self.power.call_count, 1)
        self.send.assert_called_once()

    def test_failed_command_delivery_is_visible_and_rate_limited(self):
        self.send.side_effect = app.UpdateBlocked('comma_unavailable', 'command not delivered')
        first = self.tick()
        self.assertEqual(first['stage'], 'waiting'); self.assertEqual(first['error'], 'comma_unavailable')
        count = self.send.call_count
        self.tick(); self.assertEqual(self.send.call_count, count)
        self.now += 31; self.send.side_effect = lambda *a, **kw:dict(self.job)
        self.assertEqual(self.tick()['stage'], 'reboot_notice')
        self.power.assert_not_called()

    def test_moving_and_unknown_state_defer_both_operations(self):
        for code in ('vehicle_moving','assistance_engaged','vehicle_state_unavailable'):
            self.gate.side_effect = app.UpdateBlocked(code, 'blocked')
            self.assertEqual(self.tick(retry=True)['error'], code)
        self.send.assert_not_called(); self.power.assert_not_called()

    def test_losing_stationary_permission_immediately_before_reboot_defers(self):
        self.tick(); self.now += 6
        self.gate.side_effect = ['offroad','offroad', app.UpdateBlocked('vehicle_moving','moving')]
        self.assertEqual(self.tick()['stage'], 'waiting')
        self.power.assert_not_called()
        self.boot = 'boot-b'; self.gate.side_effect = None
        self.assertNotEqual(self.tick()['stage'], 'complete')

    def test_delivery_persists_without_polling_comma_again(self):
        self.tick(); self.now += 6
        self.send.side_effect = AssertionError('No Git outcome or commit queries after delivery')
        self.assertEqual(self.tick()['stage'], 'reboot_requested')
        self.power.assert_called_once(); self.send.assert_called_once()

    def test_movement_after_delivery_preserves_command_and_retries_only_reboot(self):
        self.gate.side_effect = ['offroad', app.UpdateBlocked('vehicle_moving', 'moving')]
        self.assertEqual(self.tick()['stage'], 'waiting')
        self.assertIsNotNone(app.state(self.root)['completion']['comma_command'])
        self.send.side_effect = AssertionError('Already delivered')
        self.gate.side_effect = None; self.now += 31
        self.assertEqual(self.tick()['stage'], 'reboot_notice')
        self.now += 5; self.tick(); self.power.assert_called_once()
        self.send.assert_called_once()

    def test_reboot_command_failure_does_not_loop(self):
        self.tick(); self.now += 6; self.power.side_effect = OSError('denied')
        self.assertEqual(self.tick()['stage'], 'reboot_failed')
        self.now += 100; self.assertEqual(self.tick()['stage'], 'reboot_failed')
        self.assertEqual(self.power.call_count, 1)
        self.assertEqual(self.tick(retry=True)['stage'], 'reboot_notice')

    def test_accepted_command_without_boot_change_is_not_completion(self):
        self.tick(); self.now += 6; self.tick(); self.now += 61
        self.assertEqual(self.tick()['stage'], 'reboot_failed')
        self.assertEqual(self.power.call_count, 1)

    def test_auto_updates_disabled_cannot_skip_required_completion(self):
        with patch.object(app,'automatic_enabled',return_value=False), patch.object(app,'check_update') as check:
            result = app.auto_tick(self.root)
        self.assertEqual(result['phase'], 'completion_pending'); check.assert_not_called()
        self.assertEqual(app.state(self.root)['completion']['stage'], 'reboot_notice')

    def test_old_worker_success_is_not_exposed_before_completion(self):
        app.durable(self.root/'app-updater/operation.json', {'action':'update','state':'complete'})
        with patch.object(app,'progress_status',return_value={'state':'complete','percent':100}), \
             patch.object(app,'automatic_status',return_value={}), patch.object(app,'updater_running',return_value=False):
            result = app.status(self.root)
        self.assertEqual(result['operation']['state'], 'pending_completion')
        self.assertEqual(result['progress']['percent'], 99)
        self.assertNotEqual(result['last_result']['state'], 'complete')

    def test_natural_boot_before_comma_pull_does_not_complete(self):
        self.boot = 'boot-b'
        self.assertEqual(self.tick()['stage'], 'reboot_notice')
        self.assertEqual(app.state(self.root)['completion']['boot_id'], 'boot-b')
        self.power.assert_not_called()

    def test_connected_gate_never_uses_disconnected_or_legacy_fallback(self):
        # Exercise the actual connected sampler outside the state-machine mock.
        self.gate.side_effect = None
        sampler = self._real_sample
        with patch.object(app.urllib.request, 'build_opener') as opener, patch.object(app,'standalone_sample') as standalone:
            opener.return_value.open.side_effect = OSError('USB absent')
            with self.assertRaises(app.UpdateBlocked):sampler(connected=True)
            standalone.assert_not_called()

    def test_connected_gate_requires_original_fresh_speed_can_and_disengagement(self):
        import copy
        from types import SimpleNamespace
        services = {name:{'seen':True,'valid':True,'alive':True,'receive_age_ms':0,'event_age_ms':0,'values':values}
                    for name,values in {
                        'carState':{'vEgo':0.,'gearShifter':'park','standstill':True,'gasPressed':False,'canValid':True,'canTimeout':False},
                        'selfdriveState':{'enabled':False,'active':False},
                        'carControl':{'enabled':False,'latActive':False,'longActive':False}}.items()}
        body={'schema':'sidevision-maintenance-v1','nonce':'a'*32,'device':{'is_onroad':True,'is_offroad':False},'services':services}
        def sample(value):
            with patch.object(app.uuid,'uuid4',return_value=SimpleNamespace(hex='a'*32)), \
                 patch.object(app.urllib.request,'build_opener') as opener:
                opener.return_value.open.return_value=io.BytesIO(json.dumps(value).encode())
                return self._real_sample(connected=True)
        self.assertEqual(sample(body),'parked_gear')
        for name,field,value in [('carState','vEgo',1.),('carState','vEgo',None),('carState','canValid',False),
                                  ('carState','canTimeout',True),('carControl','longActive',True)]:
            bad=copy.deepcopy(body);bad['services'][name]['values'][field]=value
            with self.assertRaises(app.UpdateBlocked):sample(bad)
        bad=copy.deepcopy(body);bad['services']['carState']['receive_age_ms']=250
        with self.assertRaises(app.UpdateBlocked):sample(bad)

    def test_old_manager_migration_enrolls_selected_signed_release_once(self):
        value=app.state(self.root);value.pop('completion')
        app.durable(self.root/'app-updater/selection.json',value)
        with patch.object(app,'verified_folder',return_value=(None,{'completion_policy':app.COMPLETION_POLICY})):
            app.ensure_completion(self.root)
            first=app.state(self.root)['completion']
            app.ensure_completion(self.root)
            self.assertEqual(app.state(self.root)['completion'],first)

    def test_other_reboot_buttons_cannot_bypass_completion(self):
        from . import mobile_setup, model_switch
        with self.assertRaises(app.UpdateBlocked):mobile_setup.reboot(self.root,app)
        with self.assertRaises(ValueError):model_switch.reboot(self.root,app,{},compatible=Mock())
        self.power.assert_not_called()

    def test_reconnect_health_requires_new_inference_revision_as_well_as_viewer(self):
        app.durable(self.root/'wifi-view.json',{'port':8787})
        app.durable(self.root/'resident-inference.json',{'enabled':True})
        data={'observer_pid':123,'viewer_revision':'v1',
              'resident':{'enabled':True,'running_revision':'v1','restart_required':False,'error':None}}
        def ready():
            with patch.object(app,'command',return_value='123'), patch.object(app,'observer_process',return_value=True), \
                 patch.object(app.urllib.request,'build_opener') as opener:
                opener.return_value.open.return_value=io.BytesIO(json.dumps(data).encode())
                return self._real_ready(self.root,'v1')
        self.assertTrue(ready())
        for field,value in (('running_revision','v0'),('running_revision',None),('enabled',False),('restart_required',True),('error','failed')):
            prior=data['resident'][field];data['resident'][field]=value
            self.assertFalse(ready());data['resident'][field]=prior
        data['resident'].pop('running_revision');data['resident'].pop('restart_required')
        with patch.object(app.os,'readlink',return_value=str(app.folder(self.root,'v1'))):
            self.assertTrue(ready())
        with patch.object(app.os,'readlink',return_value=str(app.folder(self.root,'v0'))):
            self.assertFalse(ready())

    def test_learning_model_completion_requires_loaded_engine_hash(self):
        app.durable(self.root/'wifi-view.json',{'port':8787})
        app.durable(self.root/'resident-inference.json',{'enabled':True})
        (self.root/'models').mkdir()
        app.durable(self.root/'models/perception-version.json',{'engine_sha256':'a'*64,'profile_sha256':'c'*64})
        data={'observer_pid':123,'viewer_revision':'v1','resident':{'enabled':True,
              'running_revision':'v1','restart_required':False,'error':None,'engine_sha256':'b'*64}}
        def ready():
            with patch.object(app,'command',return_value='123'),patch.object(app,'observer_process',return_value=True),\
                 patch.object(app.urllib.request,'build_opener') as opener:
                opener.return_value.open.return_value=io.BytesIO(json.dumps(data).encode())
                return self._real_ready(self.root,'v1')
        self.assertFalse(ready())
        data['resident']['engine_sha256']='a'*64
        self.assertFalse(ready())
        data['resident']['profile_sha256']='d'*64
        self.assertFalse(ready())
        data['resident']['profile_sha256']='c'*64
        self.assertTrue(ready())

    def test_failed_new_boot_attempts_model_restore_after_health_deadline(self):
        self.tick();self.now+=6;self.tick();self.boot='boot-b';self.healthy.return_value=False
        with patch.object(app,'rollback_failed_perception_boot',return_value={'stage':'comma_pending','model_rollback_from':'v1'}) as restore:
            self.tick();self.now+=89;self.tick();restore.assert_not_called()
            self.now+=1
            self.assertEqual(self.tick()['model_rollback_from'],'v1')
            restore.assert_called_once_with(self.root)

    _real_ready = staticmethod(app.observer_ready)

    _real_sample = staticmethod(app.maintenance_sample)


class CommandDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.c = {'request_id':'b'*32, 'version':'v1'}

    def deliver(self, job, ok=True):
        from types import SimpleNamespace
        value = {'protocol':'sidevision-update-v1', 'nonce':'a'*32, 'ok':ok, 'job':job}
        with patch.object(app.uuid,'uuid4',return_value=SimpleNamespace(hex='a'*32)), \
             patch.object(app.urllib.request,'build_opener') as opener:
            opener.return_value.open.return_value=io.BytesIO(json.dumps(value).encode())
            receipt=app.comma_update(self.c)
            opener.return_value.open.assert_called_once()
            request=opener.return_value.open.call_args.args[0]
            self.assertEqual(request.get_method(),'POST')
            self.assertEqual(request.full_url,app.COMMA_UPDATE_URL)
            self.assertEqual(json.loads(request.data),{'nonce':'a'*32,**self.c})
            return receipt

    def test_accepted_command_does_not_require_running_success_or_commit_match(self):
        for state in ('running','complete','failed','unverified','interrupted'):
            receipt=self.deliver({**self.c,'state':state,'verified':False,'head':'old','target':'new'})
            self.assertEqual(receipt['request_id'],self.c['request_id'])
            self.assertNotIn('head',receipt)

    def test_unaccepted_or_unrelated_commands_are_not_delivery(self):
        for bad in ({}, {**self.c,'request_id':'c'*32}, {**self.c,'version':'v2'}):
            with self.assertRaises(app.UpdateBlocked):self.deliver(bad)
        with self.assertRaises(app.UpdateBlocked):self.deliver(self.c,ok=False)


class DeferredInstallTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.home = self.root/'app-updater'
        self.home.mkdir()
        (self.root/'sessions').mkdir()
        app.durable(self.home/'selection.json', {'active':'v1','highest_sequence':1,'completion':{'stage':'complete'}})
        self.channel = {'release':{'sequence':2, 'version':'v2', 'url':'test', 'bytes':3, 'sha256':app.digest(b'new')}}
        self.sample = Mock(side_effect=app.UpdateBlocked('vehicle_moving','moving'))
        self.fetch = Mock(side_effect=lambda url,*a,**kw: b'new' if url == 'test' else app.canonical(self.channel))
        self.apply = Mock(return_value={'active':'v2'})
        self.stage = Mock()
        for context in (
            patch.object(app, 'maintenance_sample', self.sample),
            patch.object(app, 'fetch', self.fetch),
            patch.object(app, 'channel', lambda obj:obj),
            patch.object(app, 'decode_release', return_value={'body':{'version':'v2','sequence':2}}),
            patch.object(app, 'validate_release', side_effect=lambda obj:(obj['body'],{})),
            patch.object(app, 'apply', self.apply),
            patch.object(app, 'stage', self.stage),
            patch.object(app, 'verified_folder'),
        ):
            context.start(); self.addCleanup(context.stop)

    def test_manual_offline_install_survives_restart_and_auto_preference(self):
        app.durable(self.root/'sessions/app-auto-policy.json', {'schema':1,'enabled':False})
        queued = app.queue_update(self.root,'v2',manual=True)
        self.assertEqual((self.home/'pending-release.json.gz').read_bytes(),b'new')
        self.sample.assert_not_called()
        self.stage.assert_called_once()
        self.assertTrue(self.stage.call_args.kwargs['files_only'])
        self.assertEqual(app.status(self.root)['progress']['percent'],85)
        self.fetch.side_effect = AssertionError('No network needed')
        for code in ('vehicle_moving','assistance_engaged','vehicle_state_unavailable','stale_vehicle_state'):
            self.sample.side_effect = app.UpdateBlocked(code,code)
            self.assertEqual(app.auto_tick(self.root)['phase'],'waiting_vehicle')
            self.assertEqual(app.status(self.root)['operation']['state'],'waiting_vehicle')
            self.assertTrue(app.status(self.root)['queued']['manual'])
            self.assertEqual(app.pending_install(self.root),queued)
        self.sample.side_effect = None
        self.sample.return_value = 'stationary_speed'
        self.assertEqual(app.auto_tick(self.root)['phase'],'waiting_vehicle')
        self.apply.assert_not_called()
        self.sample.return_value = 'parked_gear'
        self.assertEqual(app.auto_tick(self.root)['phase'],'completion_pending')
        self.apply.assert_called_once()
        self.assertFalse(self.apply.call_args.kwargs['automatic'])
        self.sample.assert_called_with(connected=True)

    def test_automatic_download_pauses_and_resumes_without_new_download(self):
        self.assertEqual(app.auto_tick(self.root)['phase'],'waiting_vehicle')
        self.stage.assert_not_called()
        self.assertFalse(app.pending_install(self.root)['manual'])
        self.fetch.side_effect = AssertionError('No repeated download')
        self.sample.side_effect = None
        self.sample.return_value = 'offroad'
        app.durable(self.root/'sessions/app-auto-policy.json', {'schema':1,'enabled':False})
        self.assertEqual(app.auto_tick(self.root)['phase'],'disabled')
        self.assertTrue(app.status(self.root)['queued']['paused'])
        self.apply.assert_not_called()
        app.durable(self.root/'sessions/app-auto-policy.json', {'schema':1,'enabled':True})
        self.assertEqual(app.auto_tick(self.root)['phase'],'completion_pending')
        self.assertTrue(self.apply.call_args.kwargs['automatic'])

    def test_never_reserve_or_install_bad_download(self):
        self.channel['release']['sha256'] = app.digest(b'bad')
        with self.assertRaises(ValueError):
            app.queue_update(self.root,'v2',manual=True)
        self.assertIsNone(app.pending_install(self.root))
        self.apply.assert_not_called()

    def test_pinned_cache_detects_tampering_and_wrong_base(self):
        queued = app.queue_update(self.root,'v2',manual=True)
        app.durable(self.home/'channel.json',{'release':{'sequence':3,'version':'v3'}})
        self.assertIsNotNone(app.cached_update(self.root,'v2',pinned=queued['channel']))
        app.durable(self.home/'pending-release.json.gz',b'bad')
        self.assertIsNone(app.cached_update(self.root,'v2',pinned=queued['channel']))
        app.durable(self.home/'selection.json',{'active':'v3','highest_sequence':3})
        self.assertIsNone(app.pending_install(self.root))

    def test_stop_in_drive_does_not_authorize_reboot_or_git(self):
        self.sample.side_effect = None
        self.sample.return_value = 'stationary_speed'
        app.durable(self.home/'selection.json',{'active':'v1','completion':app.new_completion('v1')})
        with patch.object(app,'comma_update') as send, patch.object(app.subprocess,'run') as power:
            self.assertEqual(app.finish_update(self.root)['stage'],'waiting')
            send.assert_not_called()
            power.assert_not_called()


if __name__ == '__main__':
    unittest.main()
