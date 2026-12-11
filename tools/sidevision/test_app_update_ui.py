"""Local HTTP contract: viewing needs no code, mutations need exact direct-IP origin."""
import unittest
from unittest.mock import AsyncMock,patch
from aiohttp import web
from aiohttp.test_utils import TestClient,TestServer
from . import app_update_ui as ui


class UiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.backend=AsyncMock(return_value={'installed':'v1','available':True,'version':'v2'})
        self.patcher=patch.object(ui,'worker',self.backend);self.patcher.start()
        self.diagnostic={}
        app=web.Application(client_max_size=4096);ui.add_routes(app,'/unused',diagnostics=lambda:self.diagnostic)
        self.client=TestClient(TestServer(app));await self.client.start_server()
        self.origin=str(self.client.make_url('/')).rstrip('/')

    async def asyncTearDown(self):
        await self.client.close();self.patcher.stop()

    async def test_notification_without_login(self):
        response=await self.client.get('/api/update')
        self.assertEqual(response.status,200);self.assertTrue((await response.json())['available'])

    async def test_selected_latest_does_not_hide_old_running_worker(self):
        self.backend.return_value={'installed':'v2','available':False,'version':'v2'}
        self.diagnostic={'resident':{'restart_required':True,'running_revision':'v1','message':'재부팅 필요'}}
        value=await (await self.client.get('/api/update')).json()
        self.assertTrue(value['restart_required'])
        self.assertEqual(value['automatic']['phase'],'restart_required')
        self.assertEqual(value['resident']['running_revision'],'v1')

    async def test_same_origin_manual_action(self):
        response=await self.client.post('/api/update',headers={'Origin':self.origin},json={'action':'update','version':'v2'})
        self.assertEqual(response.status,200)
        self.backend.assert_awaited_once_with('/unused',{'action':'update','version':'v2'})

    async def test_cross_site_missing_origin_and_rebinding_denied(self):
        for headers in [{},{'Origin':'http://evil.example'},{'Origin':'http://evil.example','Host':'evil.example'}]:
            response=await self.client.post('/api/update',headers=headers,json={'action':'update','version':'v2'})
            self.assertEqual(response.status,403)
        self.backend.assert_not_awaited()

    async def test_rejects_commands_urls_and_arbitrary_actions(self):
        for data in [{'action':'exec'},{'action':'update','url':'https://example.com'},{'action':'rollback','command':'reboot'}]:
            response=await self.client.post('/api/update',headers={'Origin':self.origin},json=data)
            self.assertEqual(response.status,400)
        self.backend.assert_not_awaited()

    async def test_service_unavailable_keeps_viewer_readable(self):
        self.backend.side_effect=FileNotFoundError()
        response=await self.client.get('/api/update')
        self.assertEqual(response.status,200);self.assertTrue((await response.json())['unavailable'])


if __name__=='__main__':unittest.main()
