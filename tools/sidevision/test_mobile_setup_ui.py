import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from tools.sidevision import mobile_setup_ui as ui, wifi_view


class UiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.executed=AsyncMock(return_value={'complete':True})
        self.patches=[patch.object(ui,'public_status',return_value={'supported':True,'complete':False}),
            patch.object(ui,'worker',new=AsyncMock(return_value={'updating':False})),
            patch.object(ui,'execute',new=self.executed),patch.object(ui,'fixed_command',return_value=(['fixed'],Path('/fixed')))]
        for p in self.patches:p.start()
        self.client=TestClient(TestServer(wifi_view.application(wifi_view.Preview(),lambda:{'state':'starting','session':None},ui.ROOT)))
        await self.client.start_server()
        self.origin=str(self.client.make_url('/')).rstrip('/')
    async def asyncTearDown(self):
        await self.client.close()
        for p in reversed(self.patches):p.stop()

    async def post(self,data,origin=True):
        return await self.client.post('/api/setup',json=data,headers={'Origin':self.origin if origin else 'http://malicious.invalid','Content-Type':'application/json'})

    async def test_page_and_status_never_auto_install(self):
        for url in ('/','/api/setup','/api/frame'):
            response=await self.client.get(url);self.assertEqual(response.status,200)
            self.assertEqual(response.headers['Cache-Control'],'no-store')
        self.executed.assert_not_awaited()

    async def test_boot_identity_requires_fresh_viewer_request(self):
        with patch.object(ui,'viewer_id',return_value='b'*32):
            for query in ('','?viewer=boot&nonce=bad'):
                self.assertNotIn('viewer_id',await (await self.client.get('/api/setup'+query)).json())
            response=await self.client.get('/api/setup?viewer=boot&nonce='+'a'*32)
            data=await response.json()
            self.assertEqual(response.headers['Cache-Control'],'no-store')
            self.assertEqual((data['viewer_id'],data['nonce']),('b'*32,'a'*32))

    async def test_viewer_ready_routes_only_to_reservation_worker(self):
        url='/api/setup/viewer-ready'
        data={'viewer_id':'a'*32}
        with patch.object(ui,'viewer_id',return_value='a'*32):
            self.assertEqual((await self.client.post(url,json=data)).status,403)
            self.assertEqual((await self.client.post(url,json={},headers={'Origin':self.origin})).status,409)
            self.assertEqual((await self.client.post(url,json={'x':'x'*3000},headers={'Origin':self.origin})).status,400)
            ui.worker.assert_not_awaited()
            result=await self.client.post(url,json=data,headers={'Origin':self.origin})
            self.assertEqual(result.status,200)
            ui.worker.assert_awaited_once_with(ui.ROOT,{'action':'viewer-ready','data':data})
            self.executed.assert_not_awaited()

    async def test_cross_site_and_arbitrary_arguments_rejected(self):
        response=await self.post({'action':'install'},False);self.assertEqual(response.status,403)
        for body in ({'action':'install','command':'rm anything'},{'action':'install','root':'/tmp/other'},{'action':'reboot','force':True},
                     {'action':'shell'},{'action':'check'},[],None):
            response=await self.post(body);self.assertEqual(response.status,400)
        self.executed.assert_not_awaited()

    async def test_install_is_explicit_and_receipt_polled(self):
        response=await self.post({'action':'install'});self.assertEqual(response.status,200)
        await asyncio.sleep(0)
        self.executed.assert_awaited_once_with(ui.ROOT,'install')
        state=await (await self.client.get('/api/setup')).json()
        self.assertEqual(state['operation']['state'],'complete')

    async def test_reboot_button_uses_fixed_action_without_requiring_setup_receipt(self):
        response=await self.post({'action':'reboot'});self.assertEqual(response.status,200)
        await asyncio.sleep(0)
        self.executed.assert_awaited_once_with(ui.ROOT,'reboot')

    async def test_root_worker_progress_is_not_replaced_by_unprivileged_probe(self):
        from tools.sidevision import app_update_ui,mobile_manager
        progress={'state':'running','percent':42}
        with patch.object(app_update_ui,'worker',new=AsyncMock(return_value={'progress_supported':True,'progress':progress})),\
             patch.object(mobile_manager,'progress_status',side_effect=AssertionError('Do not replace root status')):
            response=await self.client.get('/api/update');self.assertEqual(response.status,200)
            self.assertEqual((await response.json())['progress'],progress)

    async def test_existing_transaction_prevents_setup(self):
        ui.worker.return_value={'updating':True}
        response=await self.post({'action':'install'});self.assertEqual(response.status,409)
        self.executed.assert_not_awaited()

    async def test_duplicate_taps_do_not_spawn_two_helpers(self):
        pending=asyncio.Event()
        async def blocked(*_):await pending.wait()
        self.executed.side_effect=blocked
        try:
            responses=await asyncio.gather(self.post({'action':'install'}),self.post({'action':'install'}))
            self.assertEqual(sorted(r.status for r in responses),[200,409])
        finally:pending.set();await asyncio.sleep(0)
        self.executed.assert_awaited_once()

    async def test_sudo_denial_is_reported_without_retry(self):
        self.executed.side_effect=RuntimeError('관리자 실행 거절')
        await self.post({'action':'install'});await asyncio.sleep(0)
        state=await (await self.client.get('/api/setup')).json()
        self.assertEqual(state['operation']['state'],'failed');self.assertIn('거절',state['operation']['error'])
        self.executed.assert_awaited_once()


class CommandTests(unittest.TestCase):
    def test_command_only_fixed_module_under_installed_release(self):
        root=Path('C:/signed-fixture') if sys.platform=='win32' else ui.ROOT
        filename=root/'app-updater/releases/2026.12.04.5/tools/sidevision/mobile_setup_ui.py'
        with patch.object(ui,'ROOT',root),patch.object(ui,'__file__',str(filename)),patch.object(ui,'plain',side_effect=lambda p:p):
            args,cwd=ui.fixed_command(ui.ROOT,'install')
            self.assertEqual(args,['sudo','-n',str(ui.ROOT/'venv/bin/python'),'-B','-m','tools.sidevision.mobile_setup','install'])
            self.assertEqual(cwd,filename.parents[2])
            for action in ('shell','install;reboot','--force'):
                with self.assertRaises(ValueError):ui.fixed_command(ui.ROOT,action)
            with self.assertRaises(ValueError):ui.fixed_command(Path('/other'),'install')


class RequiredManagerTests(unittest.IsolatedAsyncioTestCase):
    async def test_gpu_migration_waits_for_activation_and_retries_busy_setup_before_normal_reboot(self):
        from tools.sidevision import mobile_manager
        for rebooting in (False, True):
            original_sleep = asyncio.sleep
            pauses, notes = [], []
            settled = asyncio.Event()
            async def sleep(seconds):
                if seconds == 2:
                    pauses.append(seconds)
                    await original_sleep(0)
                elif seconds == 30:
                    settled.set()
                    await asyncio.Future()
                else:
                    await original_sleep(seconds)
            completion = {'stage':'reboot_requested' if rebooting else 'comma_pending'}
            busy = {'updating':True}
            idle = {'updating':False,'completion':completion}
            ready = dict(complete=True, manager_update_required=True, gpu_update_required=True)
            start = AsyncMock(side_effect=[ui.SetupFailure('busy','update_in_progress'), {'complete':True}])
            with patch.object(ui,'public_status',return_value=ready), \
                    patch.object(ui,'worker',new=AsyncMock(side_effect=[busy, idle, idle])), \
                    patch.object(ui,'execute',new=start),patch.object(ui.asyncio,'sleep',side_effect=sleep), \
                    patch.object(mobile_manager,'maintenance_sample',return_value='offroad') as gate, \
                    patch.object(mobile_manager,'read_json',side_effect=FileNotFoundError), \
                    patch.object(mobile_manager,'durable',side_effect=lambda path,value:notes.append(value)):
                app=web.Application()
                ui.add_routes(app,ui.ROOT)
                client=TestClient(TestServer(app))
                await client.start_server()
                try:
                    await asyncio.wait_for(settled.wait(),1)
                finally:
                    await client.close()
            self.assertEqual(pauses,[2,2] if rebooting else [2,2,2])
            self.assertEqual(start.await_count,0 if rebooting else 2)
            self.assertEqual(gate.call_count,start.await_count)
            if not rebooting:
                self.assertFalse(any(note['hold'] for note in notes))
                self.assertEqual(notes[-1]['phase'],'complete')
                start.assert_awaited_with(ui.ROOT,'auto-manager')

    async def test_temporary_disconnected_video_state_retries_manager_install(self):
        from tools.sidevision import mobile_manager
        original_sleep=asyncio.sleep; pauses=0; notes=[]; called=asyncio.Event()
        async def sleep(seconds):
            nonlocal pauses
            if seconds in (2,20):return
            if seconds==30:
                pauses+=1
                if pauses==1:return
                await asyncio.Future()
            else:await original_sleep(seconds)
        async def execute(root,action):
            called.set();return {'complete':True}
        with patch.object(ui,'public_status',return_value={'complete':True,'manager_update_required':True}), \
             patch.object(ui,'worker',new=AsyncMock(return_value={'updating':False})), \
             patch.object(ui,'execute',side_effect=execute),patch.object(ui.asyncio,'sleep',side_effect=sleep), \
             patch.object(mobile_manager,'maintenance_sample',side_effect=[
                 mobile_manager.UpdateBlocked('standalone_video_unknown','waiting for video state'),'offroad']) as gate, \
             patch.object(mobile_manager,'read_json',side_effect=FileNotFoundError), \
             patch.object(mobile_manager,'durable',side_effect=lambda path,value:notes.append(value)):
            app=web.Application();ui.add_routes(app,ui.ROOT)
            client=TestClient(TestServer(app));await client.start_server()
            try:await asyncio.wait_for(called.wait(),1)
            finally:await client.close()
        self.assertEqual(gate.call_count,2)
        self.assertEqual(notes[0]['phase'],'waiting_vehicle')
        self.assertFalse(notes[0]['hold'])
        self.assertEqual(notes[0]['error_code'],'standalone_video_unknown')

    async def test_disabled_future_downloads_do_not_disable_required_manager_upgrade(self):
        from tools.sidevision import mobile_manager
        original_sleep=asyncio.sleep
        called=asyncio.Event()
        async def sleep(seconds):
            if seconds in (2,20):return
            if seconds==30:await asyncio.Future()
            else:await original_sleep(seconds)
        async def execute(root,action):
            self.assertEqual(action,'auto-manager');called.set()
            return {'complete':True}
        with patch.object(ui,'public_status',return_value={'complete':True,'manager_update_required':True}), \
             patch.object(ui,'worker',new=AsyncMock(return_value={'updating':False})), \
             patch.object(ui,'execute',side_effect=execute),patch.object(ui.asyncio,'sleep',side_effect=sleep), \
             patch.object(mobile_manager,'automatic_enabled',return_value=False), \
             patch.object(mobile_manager,'maintenance_sample',return_value='offroad'), \
             patch.object(mobile_manager,'read_json',side_effect=FileNotFoundError),patch.object(mobile_manager,'durable'):
            app=web.Application();ui.add_routes(app,ui.ROOT)
            client=TestClient(TestServer(app));await client.start_server()
            try:await asyncio.wait_for(called.wait(),1)
            finally:await client.close()





@unittest.skipIf(sys.platform != 'linux', 'Linux DATA helper migration')
class BootHelperMigrationTests(unittest.TestCase):
    def test_boot_helpers_change_only_under_the_existing_gate_and_restore_on_failure(self):
        import tempfile
        from types import SimpleNamespace
        from . import mobile_setup as setup, mobile_manager as manager
        from contextlib import nullcontext
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'app-updater').mkdir()
            (root/'tools/sidevision').mkdir(parents=True)
            body = {'version':'2026.12.14.9', 'completion_policy':manager.COMPLETION_POLICY}
            current = {'active':body['version']}
            manager.durable(root/'mobile-setup.json', {'state':'complete', 'boot_id':'old-boot'})
            before = {name:b'prior' for name in setup.GPU_HELPERS}
            for name,data in before.items():
                (root/name).write_bytes(data)
            files = {name:b'new' for name in before}
            api = SimpleNamespace(
                automatic_enabled=lambda root:False, COMPLETION_POLICY=manager.COMPLETION_POLICY,
                MaintenanceGate=lambda:Mock(), update_lock=lambda root:nullcontext(),
                state=lambda root:current, protected_state=lambda root:{'mounts':{'/':'ro'}},
                command=Mock(return_value='running'), UNIT=manager.UNIT,
                durable=manager.durable, boot_id=manager.boot_id, ensure_completion=Mock(),
                MANAGER_VERSION=manager.MANAGER_VERSION)
            def install():
                return setup.install(root, root, body, files, api, manager_only=True)
            with patch.object(setup,'plan',return_value=files), patch.object(setup,'worker_status') as status, \
                    patch.object(setup,'GPU_HELPERS',{n:{setup.digest(v)} for n,v in before.items()}):
                self.assertTrue(setup.public_status(root)['gpu_update_required'])
                with patch.object(api,'update_lock',side_effect=BlockingIOError):
                    with self.assertRaises(setup.SetupBusy):
                        install()
                current['completion']={'stage':'reboot_requested','boot_id':manager.boot_id()}
                with self.assertRaises(setup.SetupBusy):
                    install()
                self.assertFalse((root/'installation').exists())
                current.pop('completion')
                current['transaction'] = {'boot_id':'interrupted'}
                with self.assertRaisesRegex(RuntimeError,'changed during setup'):
                    install()
                current.pop('transaction')
                helper = root/next(iter(before))
                helper.write_bytes(b'independent edit')
                with self.assertRaisesRegex(ValueError,'Unrecognized installed GPU helper'):
                    install()
                self.assertEqual(helper.read_bytes(), b'independent edit')
                helper.write_bytes(b'prior')
                status.side_effect = RuntimeError('injected health failure')
                with self.assertRaisesRegex(RuntimeError,'injected health failure'):
                    install()
                self.assertEqual({k:(root/k).read_bytes() for k in files}, before)
                status.side_effect = None
                status.return_value = {'manager_version':manager.MANAGER_VERSION}
                receipt=install()
                self.assertTrue(receipt['reboot_required_at_install'])
                self.assertTrue(setup.public_status(root)['gpu_changed'])
                self.assertFalse(receipt['primary_restarted'] or receipt['observer_restarted'])
                self.assertTrue(all(call.args[1]=='show' for call in api.command.call_args_list))
                self.assertEqual({k:(root/k).read_bytes() for k in files}, files)

    def test_hybrid_boot_helper_from_both_previous_channels_is_migratable(self):
        from . import mobile_setup as setup, mobile_manager as manager
        root = Path(__file__).resolve().parents[2]
        path = 'tools/sidevision/cooperative_host.py'
        for version in ('2026.12.16.3','2026.12.16.4'):
            data = (root/'updates/releases'/(version+'.json.gz')).read_bytes()
            _, files = manager.validate_release(manager.decode_release(data))
            prior = files[path].replace(b'\r\n', b'\n')
            self.assertIn(setup.digest(prior), setup.GPU_HELPERS[path])
            self.assertNotIn(setup.digest(prior+b'# changed'), setup.GPU_HELPERS[path])

    def test_released_predecessors_are_known_and_other_helpers_are_not(self):
        from . import mobile_setup as setup, mobile_manager as manager
        root = Path(__file__).resolve().parents[2]
        for version in ('2026.12.14.7','2026.12.14.8','2026.12.14.9','2026.12.14.10',
                        '2026.12.14.11','2026.12.14.12','2026.12.14.13','2026.12.14.14',
                        '2026.12.14.15','2026.12.14.16','2026.12.14.17','2026.12.14.18',
                        '2026.12.14.19','2026.12.14.20','2026.12.14.21','2026.12.14.22'):
            data = (root/'updates/releases'/(version+'.json.gz')).read_bytes()
            _,files = manager.validate_release(manager.decode_release(data))
            for path,known in setup.GPU_HELPERS.items():
                self.assertIn(setup.digest(files[path].replace(b'\r\n',b'\n')), known)
                self.assertNotIn(setup.digest(files[path]+b'# modified'), known)


if __name__=="__main__":unittest.main()
