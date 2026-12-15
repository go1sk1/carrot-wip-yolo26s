"""Viewer-to-comma protocol tests. No live pull or git commands."""
from contextlib import nullcontext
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
        self.park=mock(api.manager,'park_sample',return_value='parked_gear')
        self.gate=mock(api.manager,'MaintenanceGate',side_effect=lambda sample:sample)
        self.backup=mock(api.manager,'idle_backup',return_value=nullcontext())
        self.exchange=mock(api,'_exchange',return_value={'ok':True})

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

    async def prepared(self):
        rid=(await (await self.post(self.body)).json())['request_id']
        self.job=dict(request_id=rid,version=api.MANUAL,state='complete',verified=True,
                      branch='user/test',head='b'*40,target='b'*40)
        self.get.side_effect=lambda url:dict(ok=True,protocol='sidevision-update-v1',
                                              nonce=url.split('nonce=')[1],job=self.job.copy())
        return dict(action='reboot',confirm='yes',request_id=rid)

    async def test_only_explicit_confirmation_for_own_pull_once(self):
        body=await self.prepared()
        await self.client.get('/api/comma-git?request_id='+body['request_id'])
        for other in ({'action':'reboot','request_id':body['request_id']},{**body,'confirm':'no'},
                      {**body,'confirm':'both'},{**body,'url':'other'},{**body,'request_id':0}):
            self.assertEqual((await self.post(other)).status,400)
        self.assertEqual((await self.client.post('/api/comma-git',json=body)).status,403)
        self.assertEqual((await self.post({**body,'request_id':'e'*32})).status,409)
        self.exchange.assert_not_called()
        self.get.reset_mock()
        self.assertEqual(await (await self.post(body)).json(),{'reboot_requested':True})
        self.assertEqual(self.get.call_count,2)
        self.assertEqual(self.park.call_count,3)
        self.park.assert_called_with(allow_offroad=True)
        self.assertEqual((await self.post(body)).status,409)
        self.exchange.assert_called_once_with('http://192.168.60.1:7000/api/reboot',b'{}')

    async def test_unverified_wrong_commit_or_changed_boot(self):
        for change in (dict(state='running'),dict(verified=False),dict(branch='elsewhere'),
                       dict(head='c'*40,target='c'*40),dict(state='unverified'),dict(version='automatic')):
            self.get.side_effect=None
            body=await self.prepared()
            self.job.update(change)
            self.assertEqual((await self.post(body)).status,409)
        self.exchange.assert_not_called()

    async def test_park_rechecked_and_receipt_can_change_during_hold(self):
        for sample in ['offroad',api.manager.UpdateBlocked('moving','정차 필요')]:
            self.get.side_effect=None
            body=await self.prepared()
            self.park.side_effect=['parked_gear','parked_gear',sample]
            self.assertEqual((await self.post(body)).status,409)
        self.get.side_effect=None
        body=await self.prepared()
        def changed(**kwargs):
            self.job.update(verified=False)
            return 'offroad'
        self.park.side_effect=changed
        self.assertEqual((await self.post(body)).status,409)
        self.exchange.assert_not_called()

    async def test_block_busy_backup_expired_and_lost_response(self):
        body=await self.prepared()
        self.busy.return_value=True
        self.assertEqual((await self.post(body)).status,409)
        self.busy.return_value=False
        self.get.side_effect=None
        body=await self.prepared()
        self.backup.side_effect=BlockingIOError()
        self.assertEqual((await self.post(body)).status,409)
        self.backup.side_effect=None
        self.get.side_effect=None
        body=await self.prepared()
        with patch.object(api,'time') as clock:
            clock.monotonic.return_value=float('inf')
            self.assertEqual((await self.post(body)).status,409)
        self.exchange.assert_not_called()
        self.exchange.side_effect=OSError('disconnected')
        self.park.return_value='offroad'
        self.assertEqual((await self.post(body)).status,503)
        self.assertEqual((await self.post(body)).status,409)
        self.exchange.assert_called_once()
