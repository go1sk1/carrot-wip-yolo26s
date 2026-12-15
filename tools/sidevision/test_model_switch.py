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
        self.addAsyncCleanup(self.client.close)

    async def test_old_forms_cannot_switch_reboot_or_trigger_an_rpc(self):
        with patch.object(switch,'request') as call:
            for action in ('select','reboot','recover','force'):
                reply=await self.client.post('/api/driving-model',json={'action':action})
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
