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


if __name__ == '__main__':
    unittest.main()
