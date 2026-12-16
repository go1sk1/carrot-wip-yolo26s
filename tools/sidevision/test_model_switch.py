import asyncio
from contextlib import nullcontext
import io
import json
from pathlib import Path
import unittest
from unittest.mock import ANY, AsyncMock, Mock, patch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from . import mobile_manager, mobile_setup, mobile_setup_ui, model_switch as switch, model_ui, trial_capture

Response = io.BytesIO


def status():
    return dict(springbok_sha256=switch.SPRINGBOK_SHA256,protocol=switch.PROTOCOL,ok=True,mode=switch.MODE,selected='comma-internal',
                effective='comma-internal',read_only=True,local_running=True,
                jetlink={'fresh':True,'auxiliary_only':True},
                sha256='f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5')


class BridgeTests(unittest.TestCase):
    def test_no_proxy_or_redirect_and_echo_validation(self):
        opener=Mock()
        def open_request(req,timeout):
            nonce=req.full_url.split('nonce=')[-1]
            value={**status(),'nonce':nonce}
            return Response(json.dumps(value).encode())
        opener.open.side_effect=open_request
        with patch.object(switch.urllib.request,'build_opener',return_value=opener) as factory:
            self.assertEqual(switch.request()['selected'],'comma-internal')
            self.assertEqual(factory.call_args.args[0].proxies,{})
            self.assertIsNone(factory.call_args.args[1].redirect_request())
            for value in ({**status(),'nonce':'old'}, {**status(),'protocol':'old'}, {'ok':True}, []):
                opener.open.return_value=Response(json.dumps(value).encode());opener.open.side_effect=None
                with self.assertRaises(ValueError):switch.request()
            opener.open.return_value=Response(b'x'*16385)
            with self.assertRaises(ValueError):switch.request()


    def test_pending_choice_keeps_local_status_and_external_requires_a_pin(self):
        def get(**changes):
            opener = Mock()
            opener.open.side_effect = lambda req, timeout:Response(json.dumps({
                **status(), **changes, 'nonce':req.full_url.split('nonce=')[-1]}).encode())
            with patch.object(switch.urllib.request,'build_opener',return_value=opener):
                return switch.request()
        self.assertEqual(get(selected='n16', reboot_required=True)['mode'], switch.MODE)
        for key, (name, sha, _) in switch.MODELS.items():
            value = dict(mode=switch.EXTERNAL_MODE, selected=key, effective=key)
            self.assertEqual(get(**value,sha256=sha)['effective_name'],name)
            with self.assertRaises(ValueError):
                get(**value)

    def test_scarab_needs_capability_exact_hash_and_local_mode(self):
        current = dict(status(), selected='scarab', effective='scarab', sha256=switch.SCARAB_SHA256,
                       scarab_sha256=switch.SCARAB_SHA256)
        def read(**kw):
            with patch.object(switch, '_exchange', side_effect=lambda url: {
                    **current, **kw, 'nonce':url.split('nonce=')[-1]}):
                return switch.request()
        self.assertEqual(read()['effective_name'], switch.SCARAB_NAME)
        self.assertNotIn('scarab', switch.choices(status()))
        self.assertIn('scarab', [m['id'] for m in model_ui.selection(read())['models']])
        self.assertNotIn('scarab', switch.MODELS)
        for bad in (dict(sha256='0'*64), dict(scarab_sha256=None), dict(mode=switch.EXTERNAL_MODE)):
            with self.assertRaises(ValueError):
                read(**bad)
        entry = dict(id='scarab', internal=True, sha256=switch.SCARAB_SHA256)
        lib = dict(current, read_only=False, reboot_required=False, models=[entry])
        switch._check_library(dict(library=lib), current, 'scarab', 'scarab')
        entry['sha256'] = '1'*64
        with self.assertRaises(ValueError):
            switch._check_library(dict(library=lib), current, 'scarab', 'scarab')
        result = trial_capture.selected_model(dict(ok=True, library=current, jetlink=current['jetlink']))
        self.assertEqual(result['id'], 'scarab')

    def test_legacy_control_or_partial_status_cannot_masquerade_as_local(self):
        for change in ({'mode':'old'},{'read_only':False},{'selected':'n16'},{'local_running':1}):
            opener=Mock()
            opener.open.side_effect=lambda req,timeout:Response(json.dumps({
                **status(),**change,'nonce':req.full_url.split('nonce=')[-1]}).encode())
            with patch.object(switch.urllib.request,'build_opener',return_value=opener):
                with self.assertRaises(ValueError):switch.request()

    def test_recording_requires_confirmed_local_output_and_fresh_usb(self):
        value={'ok':True,'library':status(),'jetlink':status()['jetlink']}
        self.assertEqual(trial_capture.selected_model(value)['id'],'comma-internal')
        for key,bad in (('sha256','other'),('local_running',False),('effective','n16')):
            self.assertIsNone(trial_capture.selected_model({**value,'library':{**status(),key:bad}}))
        self.assertIsNone(trial_capture.selected_model({**value,'jetlink':{'fresh':False}}))


class UiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app = web.Application()
        model_ui.add_routes(app,Path('/fixture'))
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.origin = {'Origin': str(self.client.make_url('/')).rstrip('/')}
        self.addAsyncCleanup(self.client.close)

    async def test_old_forms_cannot_switch_reboot_or_trigger_an_rpc(self):
        with patch.object(switch,'request') as call:
            for action in ('select','reboot','recover','force'):
                reply=await self.client.post('/api/driving-model',json={'action':action}, headers=self.origin)
                self.assertEqual(reply.status,409)
            call.assert_not_called()

    async def test_prepared_is_not_running_and_usb_needs_two_peers(self):
        for link,connected in ((True,True),(False,True),(True,False)):
            value=status()
            value['local_running']=False
            value['jetlink']['fresh']=link
            with patch.object(switch,'request',return_value=value), patch.object(model_ui,'vision_status',
                    return_value={'jetson_connected':connected,'jetson_prepared':True}):
                reply=await self.client.get('/api/driving-model')
                data=await reply.json()
                self.assertTrue(data['read_only'])
                self.assertEqual(data['paired'],link and connected)
                self.assertTrue(data['jetson_prepared'])
                self.assertFalse(data['local_running'])

    async def test_header_names_distinguish_saved_choice_from_current_boot_without_frames(self):
        names = {'comma-internal':'콤마 내장', **{k:v[0] for k,v in switch.MODELS.items()}}
        for current, selected in [('comma-internal','comma-internal'), ('comma-internal','n16'),
                                  ('n16','comma-internal'), ('n16','light-speed-2'),
                                  *((k,k) for k in switch.MODELS)]:
            with self.subTest(current=current, selected=selected):
                value={**status(), 'effective':current, 'selected':selected, 'local_running':False,
                       'mode':switch.MODE if current=='comma-internal' else switch.EXTERNAL_MODE,
                       'reboot_required':current!=selected, 'jetlink':{}, 'selected_name':'untrusted'}
                if current in switch.MODELS:
                    value['sha256']=switch.MODELS[current][1]
                opener=Mock()
                opener.open.side_effect=lambda req, timeout:Response(json.dumps({
                    **value, 'nonce':req.full_url.split('nonce=')[-1]}).encode())
                with patch.object(switch.urllib.request,'build_opener',return_value=opener), \
                        patch.object(model_ui,'vision_status',return_value={}):
                    reply=await self.client.get('/api/driving-model')
                    self.assertEqual(reply.status,200)
                    self.assertEqual(reply.headers['Cache-Control'],'no-store')
                    data=await reply.json()
                self.assertFalse(data['paired'])
                self.assertEqual(data['effective_name'],names[current])
                self.assertEqual(data['selected_name'],names[selected])
                self.assertEqual(data['reboot_required'],current!=selected)

    async def test_disconnection_never_reuses_ready_status(self):
        with patch.object(switch,'request',side_effect=ValueError('offline')):
            reply=await self.client.get('/api/driving-model')
            self.assertEqual(reply.status,503)
            self.assertFalse((await reply.json())['ok'])

    async def test_only_direct_same_origin_json_select_is_accepted(self):
        body = dict(action='select', model='n16', expected='a'*64)
        with patch.object(switch, 'request') as call:
            for headers in ({}, {'Origin':'https://other.example'}, {**self.origin, 'Content-Type':'text/plain'}):
                reply = await self.client.post('/api/driving-model', json=body, headers=headers)
                self.assertEqual(reply.status, 403)
            for change in (dict(action='reboot'),dict(action='apply'),dict(eligible=True),dict(model='md-v3'),
                           dict(model=[]),dict(model=''),dict(expected=None),dict(expected='x'*300)):
                reply = await self.client.post('/api/driving-model', json={**body, **change}, headers=self.origin)
                self.assertEqual(reply.status, 409)
            call.assert_not_called()

    async def test_confirmed_selection_revision_survives_worker_revision_and_rejects_stale_state(self):
        current = dict(status(), eligible=True, vehicle_mode='offroad', boot_id='boot-a')
        with patch.object(switch, 'request', return_value=current), patch.object(model_ui, 'vision_status',
                return_value={'revision':'worker-revision'}):
            data = await (await self.client.get('/api/driving-model')).json()
        self.assertFalse(data['read_only'])
        self.assertEqual(data['selection_revision'], switch.revision(current))
        self.assertEqual([m['id'] for m in data['models']], list(switch.choices(current)))
        self.assertNotIn('boot_id', data)
        body = dict(action='select', model='n16', expected=data['selection_revision'])
        for change in (dict(boot_id='boot-b'),dict(selected='flip-flop'),dict(effective='flip-flop'),
                       dict(eligible=False),dict(eligible=1),dict(vehicle_mode='unknown'),dict(boot_id=None)):
            with patch.object(switch, 'request', return_value={**current, **change}), patch.object(switch, '_exchange') as send:
                reply = await self.client.post('/api/driving-model', json=body, headers=self.origin)
                self.assertEqual(reply.status, 409)
                self.assertFalse((await reply.json())['ok'])
                send.assert_not_called()

    async def test_springbok_install_is_explicit_parked_and_never_saves(self):
        current = dict(status(), reboot_required=False, eligible=True, vehicle_mode='offroad', boot_id='a')
        body = dict(action='install', model='springbok', expected=switch.revision(current))
        with patch.object(switch, 'request', return_value=current), patch.object(model_ui, 'execute') as setup, \
             patch.object(switch.springbok, 'ready', return_value=True), patch.object(switch, '_exchange') as write:
            for change in (dict(eligible=False), dict(boot_id='b'), dict(springbok_sha256=None),
                           dict(springbok_sha256='0'*64), dict(reboot_requested=True)):
                with patch.dict(current, change):
                    response = await self.client.post('/api/driving-model', json=body, headers=self.origin)
                    self.assertEqual(response.status, 409)
            for change in (dict(url='https://other.invalid'), dict(model='n16'), dict(expected=None)):
                response = await self.client.post('/api/driving-model', json={**body, **change}, headers=self.origin)
                self.assertEqual(response.status, 409)
            setup.assert_not_called()
            response = await self.client.post('/api/driving-model', json=body, headers=self.origin)
            self.assertEqual(await response.json(), {'ok':True, 'installed':'springbok'})
            setup.assert_awaited_once_with(Path('/fixture'), 'install-springbok', on_progress=ANY)
            write.assert_not_called()

    async def test_install_progress_is_live_bounded_and_cleared_on_failure(self):
        current = dict(status(), eligible=True, vehicle_mode='offroad', boot_id='a')
        body = dict(action='install', model='springbok', expected=switch.revision(current))
        url = '/api/driving-model'
        total = switch.springbok.DOWNLOAD_BYTES

        async def progress():
            response = await self.client.get(url+'?progress=1')
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
            return (await response.json())['install_progress']

        async def helper(root, action, *, on_progress):
            self.assertEqual((await progress())['stage'], 'prepare')
            on_progress('model', total//2)
            for phase, count in [('unknown', total), ('model', -1), ('model', True), ('model', 1), ('model', total+1)]:
                on_progress(phase, count)
            expected = dict(model='springbok', stage='model', received=total//2, total=total)
            self.assertEqual(await progress(), expected)
            read.assert_called_once_with()
            vision.assert_not_called()
            other = await (await self.client.get(url)).json()
            self.assertTrue(other['busy'])
            self.assertEqual(other['install_progress'], expected)
            duplicate = await self.client.post(url, json=body, headers=self.origin)
            self.assertEqual(duplicate.status, 409)
            on_progress('verify', total)
            self.assertEqual((await progress())['stage'], 'verify')
            raise ValueError('SHA-256 mismatch')

        with patch.object(switch, 'request', return_value=current) as read, \
             patch.object(model_ui, 'vision_status', return_value={}) as vision, \
             patch.object(model_ui, 'execute', side_effect=helper) as setup:
            self.assertIsNone(await progress())
            reply = await self.client.post(url, json=body, headers=self.origin)
            self.assertEqual(reply.status, 409)
            self.assertIn('SHA-256', (await reply.json())['error'])
            setup.await_args.kwargs['on_progress']('register', total)
            self.assertIsNone(await progress())
            setup.assert_awaited_once()

    async def test_progress_handles_fragmented_lines_and_preserves_helper_error(self):
        process = Mock(returncode=1, wait=AsyncMock(return_value=1))
        process.stdout.read = AsyncMock(side_effect=[
            b'sudo notice\n{"model_sta', b'ge":"runtime","received":10}\n{"model_stage":"model","received":20}\n',
            b'{"state":"failed","error":"offline"}\n', b''])
        events = []
        with patch.object(mobile_setup_ui, 'fixed_command', return_value=(['fixture'], Path('/fixture'))), \
             patch.object(asyncio, 'create_subprocess_exec', return_value=process), \
             patch.object(mobile_setup_ui, 'public_status', return_value={}):
            with self.assertRaisesRegex(mobile_setup_ui.SetupFailure, 'offline'):
                await mobile_setup_ui.execute(Path('/fixture'), 'install-springbok',
                                              on_progress=lambda *event: events.append(event))
        self.assertEqual(events, [('runtime', 10), ('model', 20)])

    async def test_springbok_missing_assets_do_not_save_or_reboot(self):
        current = dict(status(), eligible=True, vehicle_mode='offroad', boot_id='a')
        with patch.object(switch, 'request', return_value=current), patch.object(switch, '_exchange') as send, \
             patch.object(switch.springbok,'ready',return_value=False):
            with self.assertRaisesRegex(ValueError,'Springbok'):
                switch.save('springbok', switch.revision(current))
            with self.assertRaisesRegex(ValueError,'Springbok'):
                switch.request_pair(mobile_manager,'springbok', switch.revision(current),0)
            send.assert_not_called()
            self.assertNotIn('springbok', switch.choices(dict(current, springbok_sha256=None)))
            self.assertIn('springbok', switch.choices(current))

    async def test_all_choices_share_carrot_web_save_then_require_usb_readback(self):
        current = dict(status(), reboot_required=False, eligible=True, vehicle_mode='stationary_disengaged', boot_id='boot-a')
        models = [{'id':switch.LOCAL, 'internal':True}] + [
            {'id':k, 'jetson_only':True, 'jetson_sha256':v[1]} for k,v in switch.MODELS.items()]
        writes = []
        def respond(req, timeout):
            if req.full_url.startswith(switch.URL + '?nonce='):
                self.assertEqual(req.get_method(), 'GET')
                data = dict(current, nonce=req.full_url.split('nonce=')[1])
            else:
                if req.get_method() == 'POST':
                    self.assertEqual(req.full_url, switch.LIBRARY+'/library')
                    self.assertEqual(req.get_header('Content-type'), 'application/json')
                    body = json.loads(req.data)
                    self.assertEqual(body, dict(action='select', model=key))
                    writes.append(key)
                    current.update(selected=key, reboot_required=key!=current['effective'])
                else:
                    self.assertEqual(req.full_url, switch.LIBRARY)
                data = dict(ok=True, library=dict(current, read_only=False, models=models))
            return Response(json.dumps(data).encode())

        with patch.object(switch.urllib.request, 'build_opener') as factory, patch.object(switch.springbok, 'ready', return_value=True):
            factory.return_value.open.side_effect=respond
            for key in (*switch.MODELS, switch.LOCAL):
                before = switch.revision(current)
                body = dict(action='select', model=key, expected=before)
                reply = await self.client.post('/api/driving-model', json=body, headers=self.origin)
                self.assertEqual(reply.status, 200, await reply.text())
                self.assertEqual(reply.headers['Cache-Control'], 'no-store')
                result = await reply.json()
                self.assertEqual(result['selected'], key)
                self.assertEqual(result['effective'], switch.LOCAL)
                self.assertEqual(result['reboot_required'], key!=switch.LOCAL)
                self.assertNotEqual(result['selection_revision'], before)
                self.assertEqual((await self.client.post('/api/driving-model', json=body, headers=self.origin)).status, 409)
        self.assertEqual(writes, [*switch.MODELS, switch.LOCAL])


    async def test_paired_reboot_requires_fresh_confirmed_choice_and_excludes_other_actions(self):
        current = pending_status()
        body = dict(action='reboot', confirm='both', model='n16', expected=switch.revision(current))
        entered, release = asyncio.Event(), asyncio.Event()
        async def helper(root, action, payload):
            self.assertEqual((root,action), (Path('/fixture'),'model-reboot'))
            self.assertEqual(payload, dict(model='n16',expected=body['expected'],started=payload['started']))
            entered.set()
            await release.wait()

        with patch.object(switch, 'request', return_value=current) as read, patch.object(model_ui, 'execute', side_effect=helper) as run:
            data = await (await self.client.get('/api/driving-model')).json()
            self.assertTrue(data['reboot_supported'])
            self.assertNotIn('reboot_ticket', data)
            self.assertEqual((await self.client.post('/api/driving-model',json=body)).status,403)
            async def post(**changes):
                return await self.client.post('/api/driving-model',json={**body, **changes},headers=self.origin)
            for change in (dict(confirm=True),dict(model='flip-flop'),dict(expected='0'*64),dict(extra='reboot')):
                self.assertEqual((await post(**change)).status,409)
            for change in (dict(eligible=False),dict(reboot_requested=True),dict(reboot_protocol=None),
                           dict(reboot_required=False),dict(reboot_ticket=None),dict(boot_id='b')):
                read.return_value = dict(current,**change)
                self.assertEqual((await post()).status,409)
            run.assert_not_called()
            read.return_value = current
            task = asyncio.create_task(post())
            await asyncio.wait_for(entered.wait(), 2)
            try:
                self.assertEqual((await post()).status,409)
                save = dict(action='select',model='flip-flop',expected=body['expected'])
                self.assertEqual((await self.client.post('/api/driving-model',json=save,headers=self.origin)).status,409)
            finally:
                release.set()
            result = await task
            self.assertEqual(result.status,202)
            self.assertTrue((await result.json())['reboot_requested'])
            run.assert_awaited_once()
            run.side_effect = RuntimeError('backup')
            self.assertEqual((await post()).status,409)


def pending_status():
    return dict(status(), selected='n16', reboot_required=True, eligible=True, vehicle_mode='stationary_disengaged',
                reboot_protocol=switch.REBOOT_PROTOCOL, reboot_ticket='a'*32, reboot_requested=False, boot_id='boot-a')


class RebootTests(unittest.TestCase):
    def setUp(self):
        self.root = Path('/fixture')
        self.current = pending_status()
        self.manager = Mock()
        self.manager.state.return_value = {'active':'v1'}
        self.manager.completion_pending.return_value = False
        self.manager.pending_install.return_value = self.manager.park_target.return_value = None
        self.manager.optional_record.return_value = {}
        self.manager.boot_id.return_value = 'boot-j'
        self.manager.update_lock.side_effect = lambda *args,**kw: nullcontext()
        self.manager.idle_backup.side_effect = lambda *args: nullcontext()
        self.now = 100.
        def sleep(delay):
            self.now += delay
        self.manager.MaintenanceGate.side_effect = lambda sample: mobile_manager.MaintenanceGate(
            sample=sample, clock=lambda:self.now, sleep=sleep)
        self.enterContextPatch(patch.object(switch.time, 'monotonic', side_effect=lambda:self.now))
        self.read = self.enterContextPatch(patch.object(switch, 'request', return_value=self.current))
        self.send = self.enterContextPatch(patch.object(switch, '_exchange', side_effect=self.exchange))
        self.payload = dict(model='n16', expected=switch.revision(self.current), started=self.now)
        self.ack = {}

    def enterContextPatch(self, item):
        self.addCleanup(item.stop)
        return item.start()

    def exchange(self, url, data=None):
        if url == switch.LIBRARY:
            self.assertIsNone(data)
            return {'library': dict(self.current, read_only=False, models=[
                dict(id='n16', jetson_only=True, jetson_sha256=switch.MODELS['n16'][1])])}
        self.assertEqual(url, switch.URL+'/reboot')
        self.assertGreaterEqual(self.now-self.payload['started'], 3)
        self.manager.command.assert_not_called()
        body = json.loads(data)
        self.assertEqual(body, dict(protocol=switch.REBOOT_PROTOCOL, nonce=body['nonce'], model='n16', ticket='a'*32))
        if isinstance(self.ack, Exception):
            raise self.ack
        return dict(dict(protocol=switch.REBOOT_PROTOCOL, nonce=body['nonce'], selected='n16',
                         boot_id='boot-a', reboot_requested=True), **self.ack)

    def run_pair(self):
        return mobile_setup.model_reboot(self.root, self.manager, 'v1', self.payload)

    def test_verified_ack_only_after_three_seconds_and_no_local_retry(self):
        self.assertTrue(self.run_pair()['comma_requested'])
        self.assertGreaterEqual(self.read.call_count, 16)
        self.assertEqual(self.send.call_count, 2)
        self.manager.command.assert_called_once_with('systemctl','reboot')
        self.manager.optional_record.return_value = self.manager.durable.call_args.args[1]
        with self.assertRaises(ValueError):
            self.run_pair()
        self.assertEqual(self.send.call_count, 2)

    def test_no_reboot_after_loss_of_admission_selection_or_connection(self):
        for change in (dict(eligible=False),dict(boot_id='other'),dict(vehicle_mode='offroad'),dict(selected='flip-flop'),
                       dict(reboot_ticket=None),dict(reboot_protocol=None),dict(reboot_requested=True),ValueError('offline')):
            self.payload['started'] = self.now
            fault = change if isinstance(change, Exception) else dict(self.current, **change)
            self.read.side_effect = [self.current]*8+[fault]
            with self.assertRaises(ValueError):
                self.run_pair()
            self.send.assert_called_once_with(switch.LIBRARY)
            self.send.reset_mock()
        self.manager.command.assert_not_called()

    def test_update_backup_expiry_power_and_invalid_arguments_do_not_start_admission(self):
        for field, value in (('model','unknown'),('expected',None),('started',93),('started',101),('force',True)):
            with self.assertRaises(ValueError):
                mobile_setup.model_reboot(self.root,self.manager,'v1',{**self.payload,field:value})
        for method, value in (('state',{'active':'v2'}),('state',{'active':'v1','transaction':True}),
                              ('pending_install',True),('completion_pending',True),('park_target',True),
                              ('optional_record',{'state':'requested','boot_id':'boot-j'})):
            entry = getattr(self.manager,method)
            before,entry.return_value = entry.return_value,value
            with self.assertRaises(ValueError):
                self.run_pair()
            entry.return_value = before
        self.manager.idle_backup.side_effect = BlockingIOError()
        with self.assertRaisesRegex(ValueError, 'USB'):
            self.run_pair()
        self.read.assert_not_called()
        self.manager.command.assert_not_called()

    def test_uncertain_reply_never_retried_and_local_failure_describes_partial_result(self):
        for self.ack in (dict(protocol='old'),dict(boot_id='b'),dict(selected='flip-flop'),dict(nonce='bad'),
                         dict(reboot_requested=1),ValueError('timeout')):
            self.payload['started'] = self.now
            with self.assertRaises(ValueError):
                self.run_pair()
            self.assertEqual(self.send.call_count, 2)
            self.send.reset_mock()
        self.manager.command.assert_not_called()
        self.manager.command.side_effect = OSError()
        self.payload['started'], self.ack = self.now, {}
        with self.assertRaisesRegex(ValueError,'콤마.*수락.*젯슨'):
            self.run_pair()
        self.manager.command.assert_called_once_with('systemctl','reboot')


class SaveTests(unittest.TestCase):
    def setUp(self):
        self.initial = dict(status(), eligible=True, vehicle_mode='offroad', boot_id='boot-a')
        self.token = switch.revision(self.initial)
        self.library = dict(self.initial, read_only=False, reboot_required=False,
                            models=[dict(id='n16', jetson_only=True, jetson_sha256=switch.MODELS['n16'][1])])

    def test_only_matching_verified_catalog_can_be_written(self):
        row = self.library['models'][0]
        for change in (dict(read_only=True),dict(selected='flip-flop'),dict(models=[]),dict(models=[row,row]),
                       dict(models=[dict(row,jetson_only=False)]),dict(models=[dict(row,jetson_sha256='bad')])):
            with patch.object(switch, 'request', return_value=self.initial), patch.object(switch, '_exchange',
                    return_value={'library':{**self.library,**change}}) as send:
                with self.assertRaises(ValueError):
                    switch.save('n16', self.token)
                send.assert_called_once_with(switch.LIBRARY)

    def test_rejection_changed_boot_and_inconsistent_readback_never_report_success_or_retry(self):
        original = dict(library=self.library)
        changed = dict(library=dict(self.library, selected='n16', reboot_required=True))
        for result, readback in ((original, self.initial), (ValueError('정차 필요'), self.initial),
                                 (changed, self.initial), (changed, dict(self.initial, selected='n16', boot_id='other')),
                                 (changed, ValueError('offline'))):
            with patch.object(switch, 'request', side_effect=[self.initial, readback]), \
                    patch.object(switch, '_exchange', side_effect=[original, result]) as send:
                with self.assertRaises(ValueError):
                    switch.save('n16', self.token)
                self.assertEqual(send.call_count, 2)

    def test_concurrent_save_does_not_queue(self):
        with switch._SAVE, patch.object(switch, 'request') as call:
            with self.assertRaises(ValueError):
                switch.save('n16', self.token)
            call.assert_not_called()


class SpringbokInstallationTests(unittest.TestCase):
    def test_two_downloads_count_written_bytes_and_verify_before_registration(self):
        import hashlib
        import tempfile
        sb = switch.springbok
        files = [b'r' * (1 << 20) + b'host', b'model' * 320000]
        archive, model = [dict(size=len(data), sha256=hashlib.sha256(data).hexdigest()) for data in files]
        total, offset = sum(map(len, files)), len(files[0])
        responses = [Response(data) for data in files]
        for response in responses:
            response.status = 200
        events = []
        def compose(source, target):
            target.write_bytes(b'host')
            return {}
        with tempfile.TemporaryDirectory() as d, patch.object(sb, '_owned'), \
             patch.object(sb.shutil, 'disk_usage', return_value=Mock(free=12 << 30)), \
             patch.multiple(sb, ARCHIVE=archive, MODEL=model, DOWNLOAD_BYTES=total), \
             patch.object(sb, 'compose', side_effect=compose), \
             patch.object(sb.urllib.request, 'build_opener') as opener:
            opener.return_value.open.side_effect = responses
            sb.register(Path(d), lambda: None, lambda *event: events.append(event))
            self.assertEqual(events, [
                ('runtime', 0), ('runtime', 1 << 20), ('runtime', offset), ('verify', offset),
                ('compose', offset), ('model', offset), ('model', offset + (1 << 20)),
                ('model', total), ('verify', total), ('register', total)])
            self.assertTrue((Path(d)/'local-releases'/sb.PROFILE/'record.json').is_file())

    def test_corrupt_base_never_opens_tar_and_redirects_stay_on_https(self):
        import tempfile
        import urllib.request
        sb = switch.springbok
        with tempfile.TemporaryDirectory() as d:
            bad = Path(d)/'base.tar.gz'
            bad.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                sb.compose(bad,Path(d)/'candidate')
            self.assertFalse((Path(d)/'candidate').exists())
        for url in ('https://hf.co.bad.invalid/model','http://us.aws.cdn.hf.co/model',
                    'https://user@us.aws.cdn.hf.co/model','file:///tmp/file','https://127.0.0.1/'):
            with self.assertRaises(ValueError):
                sb._Redirects().redirect_request(urllib.request.Request(sb.MODEL_URL),None,302,'',{},url)

    def test_partial_download_or_gate_rejection_preserves_installed_profiles(self):
        import tempfile
        from types import SimpleNamespace
        sb = switch.springbok
        with tempfile.TemporaryDirectory() as d, patch.object(sb,'_owned'), \
             patch.object(sb.shutil,'disk_usage',return_value=SimpleNamespace(free=12 << 30)):
            host = Path(d)
            parent = host/'local-releases'
            keep = parent/'cd210'
            keep.mkdir(parents=True)
            (keep/'record.json').write_text('unchanged')
            def receive(url, item, path, check, progress, stage, offset):
                path.write_bytes(b'partial')
                if item == sb.MODEL:
                    raise OSError('offline')
            with patch.object(sb,'download',side_effect=receive), patch.object(sb,'compose',return_value={}):
                with self.assertRaisesRegex(OSError,'offline'):
                    sb.register(host, lambda:None)
                with self.assertRaisesRegex(RuntimeError,'moving'):
                    sb.register(host, Mock(side_effect=RuntimeError('moving')))
            self.assertEqual(list(parent.iterdir()), [keep])
            self.assertEqual((keep/'record.json').read_text(),'unchanged')
            (parent/sb.PROFILE).symlink_to(keep)
            with self.assertRaises(ValueError), patch.object(sb,'registered',return_value=False):
                sb.register(host, lambda: None)
            self.assertTrue((parent/sb.PROFILE).is_symlink())
