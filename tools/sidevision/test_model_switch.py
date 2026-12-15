import io
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from . import model_switch as switch, model_ui, trial_capture

Response = io.BytesIO


def status():
    return dict(protocol=switch.PROTOCOL,ok=True,mode=switch.MODE,selected='comma-internal',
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
        self.assertEqual([m['id'] for m in data['models']], list(switch.CHOICES))
        self.assertNotIn('boot_id', data)
        body = dict(action='select', model='n16', expected=data['selection_revision'])
        for change in (dict(boot_id='boot-b'),dict(selected='flip-flop'),dict(effective='flip-flop'),
                       dict(eligible=False),dict(eligible=1),dict(vehicle_mode='unknown'),dict(boot_id=None)):
            with patch.object(switch, 'request', return_value={**current, **change}), patch.object(switch, '_exchange') as send:
                reply = await self.client.post('/api/driving-model', json=body, headers=self.origin)
                self.assertEqual(reply.status, 409)
                self.assertFalse((await reply.json())['ok'])
                send.assert_not_called()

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

        with patch.object(switch.urllib.request, 'build_opener') as factory:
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
