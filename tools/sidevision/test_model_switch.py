import asyncio
from contextlib import nullcontext
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from . import model_switch as switch, model_ui, trial_capture
from .driving_models import MODELS, SOURCES


def status():
    return {'protocol':switch.PROTOCOL,'ok':True,'eligible':True,'boot_id':'boot-a','selected':'n16',
            'effective':'cd210-research','vehicle_mode':'stationary_disengaged',
            'models':[{'id':k,'sha256':v[1],'name':v[0],'noo':k=='n16'} for k,v in MODELS.items()]}


class BridgeTests(unittest.TestCase):
    def test_no_proxy_or_redirect_and_echo_validation(self):
        opener=Mock()
        def open_request(req,timeout):
            nonce=req.full_url.split('nonce=')[-1]
            value={**status(),'nonce':nonce}
            return Response(json.dumps(value).encode())
        opener.open.side_effect=open_request
        with patch.object(switch.urllib.request,'build_opener',return_value=opener) as factory:
            self.assertEqual(switch.request()['selected'],'n16')
            self.assertEqual(factory.call_args.args[0].proxies,{})
            self.assertIsNone(factory.call_args.args[1].redirect_request())
            for value in ({**status(),'nonce':'old'}, {**status(),'protocol':'old'}, {'ok':True}, []):
                opener.open.return_value=Response(json.dumps(value).encode());opener.open.side_effect=None
                with self.assertRaises(ValueError):switch.request()
            opener.open.return_value=Response(b'x'*16385)
            with self.assertRaises(ValueError):switch.request()

    def test_root_reboot_requires_continuous_stop_and_expected_selection(self):
        expected={'boot_id':'boot-a','selected':'n16'}
        writes=[];commands=[];calls=[]
        manager=SimpleNamespace(update_lock=lambda root:nullcontext(),state=lambda root:{},boot_id=lambda:'jetson-a',
                                durable=lambda *args:writes.append(args),command=lambda *args:commands.append(args))
        manager.MaintenanceGate=lambda sample:lambda:[sample() for _ in range(3)]
        def send(action=None,*args):
            calls.append(action)
            return status()
        with tempfile.TemporaryDirectory() as temp:
            switch.reboot(Path(temp),manager,expected,send=send,compatible=lambda *a,**kw:None)
            self.assertEqual(calls.count('reboot'),1)
            self.assertEqual(commands,[('systemctl','reboot')])
            self.assertEqual(writes[-1][1]['state'],'comma_reboot_requested')
            for bad in ({**status(),'eligible':False,'reason':'moving'}, {**status(),'selected':'flip-flop'}, {**status(),'boot_id':'boot-b'}):
                commands.clear();calls.clear()
                def unstable(action=None,*args):
                    calls.append(action)
                    return status() if len(calls)<5 else bad
                with self.assertRaises(ValueError):switch.reboot(Path(temp),manager,expected,send=unstable,compatible=lambda *a,**kw:None)
                self.assertNotIn('reboot',calls);self.assertEqual(commands,[])

    def test_comma_final_rejection_prevents_jetson_reboot(self):
        manager=SimpleNamespace(update_lock=lambda root:nullcontext(),state=lambda root:{},boot_id=lambda:'j',
                                durable=Mock(),command=Mock(),MaintenanceGate=lambda sample:sample)
        def send(action=None,*args):
            if action:raise ValueError('disengaged_controls_required')
            return status()
        with self.assertRaises(ValueError):
            switch.reboot(Path('/test'),manager,{'boot_id':'boot-a','selected':'n16'},send=send,compatible=lambda *a,**kw:None)
        manager.command.assert_not_called()

    def test_jetson_failure_is_reported_as_partial_not_success(self):
        manager=SimpleNamespace(update_lock=lambda root:nullcontext(),state=lambda root:{},boot_id=lambda:'j',
                                durable=Mock(),command=Mock(side_effect=OSError('failed')),MaintenanceGate=lambda sample:sample)
        with self.assertRaisesRegex(ValueError,'젯슨 재부팅이 실패'):
            switch.reboot(Path('/test'),manager,{'boot_id':'boot-a','selected':'n16'},send=lambda *args:status(),compatible=lambda *a,**kw:None)
        self.assertEqual(manager.durable.call_args.args[1]['state'],'jetson_reboot_failed')

    def test_reboot_uses_no_disconnected_standalone_admission(self):
        with self.assertRaises(ValueError):switch.require_expected({'eligible':True}, {'boot_id':'boot-a','selected':'n16'})
        with self.assertRaises(ValueError):switch.require_expected(status(), {})

    def test_verified_cooperative_pins_and_cd210_return_profile_required(self):
        from . import cooperative
        with tempfile.TemporaryDirectory() as temp, patch.object(cooperative,'load_config',return_value={'sources':SOURCES}) as config:
            root=Path(temp);runtime=root/'current';profile=root/'local-releases/cd210-fp32-boundaries-v1'
            specpath=runtime/'openpilot/selfdrive/modeld/jetlink/jetson_model.json';specpath.parent.mkdir(parents=True)
            profile.mkdir(parents=True)
            (profile/'record.json').write_text(json.dumps({'selection':{'model':{'sha256':MODELS['cd210-research'][1]}},'source_commit':MODELS['cd210-research'][2]}))
            for name in ('model.onnx','host.tar.gz'):(profile/name).write_bytes(b'preserved')
            for key,(_,sha,commit) in MODELS.items():
                (runtime/'SOURCE_COMMIT').write_text(commit);specpath.write_text(json.dumps({'sha256':sha}))
                self.assertEqual(switch.compatibility(root,root)['runtime_model'],key)
            config.return_value={'sources':{**SOURCES,'tools/jetlink/server.py':'changed'}}
            with self.assertRaises(ValueError):switch.compatibility(root,root)
            config.return_value={'sources':SOURCES};(profile/'model.onnx').unlink()
            with self.assertRaises(ValueError):switch.compatibility(root,root)


class Response:
    def __init__(self,data):self.data=data
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self,n):return self.data[:n]


class UiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.current=status();self.calls=[]
        def send(action=None,expected=None,model=None):
            if action:self.calls.append((action,model))
            if action=='select':self.current['selected']=model
            return copy.deepcopy(self.current)
        self.execute=AsyncMock()
        self.patches=[patch.object(model_ui.bridge,'request',side_effect=send),patch.object(model_ui.bridge,'compatibility',return_value={}),
                      patch.object(model_ui,'worker',new=AsyncMock(return_value={'updating':False})),patch.object(model_ui,'execute',self.execute)]
        for item in self.patches:item.start()
        app=web.Application();model_ui.add_routes(app,Path('/test'))
        self.client=TestClient(TestServer(app));await self.client.start_server()
        self.origin=str(self.client.make_url('/')).rstrip('/')
    async def asyncTearDown(self):
        await self.client.close()
        for item in reversed(self.patches):item.stop()
    async def post(self,action='select',model='flip-flop',**kwargs):
        body={'action':action,'model':model,'boot_id':'boot-a','selected':'n16',**kwargs}
        return await self.client.post('/api/driving-model',json=body,headers={'Origin':self.origin})
    async def test_status_is_read_only_selection_requires_expected_and_eligible(self):
        self.assertEqual((await self.client.get('/api/driving-model')).status,200)
        self.assertEqual(self.calls,[]);self.execute.assert_not_awaited()
        response=await self.post()
        self.assertEqual(response.status,200)
        self.assertEqual(await response.json(),{'ok':True,'boot_id':'boot-a','selected':'flip-flop','effective':'cd210-research'})
        self.assertEqual(self.calls,[('select','flip-flop')])
        self.current['eligible']=False
        self.assertEqual((await self.post()).status,409)
        self.current['eligible']=True
        self.assertEqual((await self.post(boot_id='old')).status,409)
    async def test_browser_cannot_supply_speed_force_or_root_or_cross_site(self):
        for kwargs in ({'force':True},{'speed':0},{'root':'/elsewhere'}):
            self.assertEqual((await self.post(**kwargs)).status,409)
        response=await self.client.post('/api/driving-model',json={'action':'select'},headers={'Origin':'http://elsewhere.invalid'})
        self.assertEqual(response.status,403);self.assertEqual(self.calls,[])
    async def test_explicit_fixed_reboot_only_and_duplicate_excluded(self):
        pending=asyncio.Event()
        async def run(*a,**k):await pending.wait()
        self.execute.side_effect=run
        self.assertEqual((await self.post('reboot',model='n16')).status,202)
        await asyncio.sleep(0)
        self.execute.assert_awaited_once_with(Path('/test'),'model-reboot',payload={'boot_id':'boot-a','selected':'n16'})
        self.assertEqual((await self.post('reboot',model='n16')).status,409)
        pending.set()


class RecordingTests(unittest.IsolatedAsyncioTestCase):
    async def test_model_identity_is_preserved_and_cd210_field_not_reused(self):
        action={'desiredCurvature':.01,'desiredAcceleration':0.,'desiredVelocity':5.}
        packet={'epoch':'e','timestamp_ns':100,'state':{'model':{'action':action}}}
        class Content:
            async def iter_chunked(self,n):yield json.dumps(packet).encode()
        class Context:
            status=200;content=Content()
            async def __aenter__(self):return self
            async def __aexit__(self,*args):pass
        capture=trial_capture.TrialCapture({},'http://test',clock=lambda:10.)
        capture.http=SimpleNamespace(get=lambda *args,**kwargs:Context())
        row={'source_frame_id':1,'route_id':'r','session':'s'}
        with patch.object(trial_capture,'verify',return_value=(0,{'gasPressed':False,'brakePressed':False},action)):
            for key,(_,sha,_) in MODELS.items():
                capture.update_selection({'ok':True,'library':{'effective':key,'models':[{'id':key,'jetson_sha256':sha}]},
                                          'jetlink':{'active':True,'fresh':True,'state':'ready'}})
                result=await capture.evaluate(row)
                self.assertTrue(result['available']);self.assertEqual(result['driving_model']['sha256'],sha)
                self.assertEqual('published_cd210_action' in result,key=='cd210-research')
                self.assertEqual(result['published_driving_model_action'],action)
            capture.update_selection({'ok':True})
            self.assertFalse((await capture.evaluate(row))['available'])


if __name__=='__main__':unittest.main()
