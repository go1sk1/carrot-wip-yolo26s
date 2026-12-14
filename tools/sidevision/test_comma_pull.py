"""Viewer-to-comma protocol tests. No live pull or git commands."""
from pathlib import Path
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient,TestServer
from . import comma_pull as api


class CommaPullTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        app=web.Application();api.add_routes(app,Path('/unused'))
        self.client=TestClient(TestServer(app));await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.origin={'Origin':str(self.client.make_url('/')).rstrip('/')}
        self.info=dict(ok=True,available=True,state='ok',branch='user/test',remote_branch='user/test',
                       behind=2,ahead=0,head='a'*40,target_head='b'*40)
        self.expected=dict(branch='user/test',behind=2,head='a'*40,target='b'*40)
        self.body=dict(action='pull',expected=self.expected)
        def mock(who,name,**kwargs):
            m=patch.object(who,name,**kwargs)
            self.addCleanup(m.stop);return m.start()
        self.get=mock(api,'_get',return_value=self.info)
        self.mode=mock(api.manager,'parked_sample',return_value='offroad')
        self.busy=mock(api.manager,'updater_running',return_value=False)
        self.state=mock(api.manager,'state',return_value={})
        self.sent=mock(api.manager,'comma_update')

    async def post(self,body):
        return await self.client.post('/api/comma-git',headers=self.origin,json=body)

    async def test_update_check_without_mutation(self):
        response=await self.client.get('/api/comma-git')
        self.assertEqual(await response.json(),self.expected)
        self.get.assert_called_once_with(api.GIT_STATUS,8)
        self.assertEqual(await (await self.post({'action':'check'})).json(),self.expected)
        self.assertTrue(self.get.call_args[0][0].endswith('?force=1'))
        self.sent.assert_not_called()

    async def test_fixed_command_and_receipt(self):
        response=await self.post(self.body);result=await response.json()
        self.assertEqual(result['state'],'running')
        self.sent.assert_called_once_with({'request_id':result['request_id'],'version':api.MANUAL})
        self.assertEqual(self.mode.call_count,2)
        def receipt(url):
            return {'ok':True,'protocol':'sidevision-update-v1','nonce':url.split('nonce=')[1],
                    'job':dict(request_id=result['request_id'],version=api.MANUAL,state='complete',verified=True,
                               branch='user/test',head='b'*40,target='b'*40)}
        self.get.side_effect=receipt
        response=await self.client.get('/api/comma-git?request_id='+result['request_id'])
        self.assertEqual((await response.json())['state'],'verified')
        self.assertEqual((await self.client.get('/api/comma-git?request_id='+'c'*32)).status,409)
        self.get.side_effect=lambda url:{**receipt(url),'nonce':'stale'}
        self.assertEqual((await self.client.get('/api/comma-git?request_id='+result['request_id'])).status,409)

    async def test_wrong_origin_bad_command_and_branch(self):
        self.assertEqual((await self.client.post('/api/comma-git',json=self.body)).status,403)
        self.assertEqual((await self.post({**self.body,'command':'other'})).status,400)
        self.assertEqual((await self.post({'action':'force'})).status,400)
        self.assertEqual((await self.post(dict(action='pull',expected={**self.expected,'branch':'other'}))).status,409)
        self.sent.assert_not_called()

    async def test_reject_stale_ahead_current_unknown_and_untrusted_tracking(self):
        for change in [dict(ahead=1),dict(behind=0,target_head=self.info['head']),dict(available=False),
                       dict(remote_branch='different'),dict(behind=-1),dict(target_head='c'*40)]:
            self.get.return_value={**self.info,**change}
            self.assertEqual((await self.post(self.body)).status,409)
        self.sent.assert_not_called()

    async def test_concurrent_update_or_motion_during_fetch(self):
        self.busy.return_value=True
        self.assertEqual((await self.post(self.body)).status,409)
        self.busy.return_value=False
        self.mode.side_effect=['parked_gear',api.manager.UpdateBlocked('moving','정차 필요')]
        self.assertEqual((await self.post(self.body)).status,409)
        self.sent.assert_not_called()
