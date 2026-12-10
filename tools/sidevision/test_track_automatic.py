import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from . import track_bridge as mod
from .test_track_bridge import CONFIG, HASHES


class AutomaticTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.bridge=mod.TrackBridge(self.root,SimpleNamespace(simulation=False))
        b=self.bridge;b.hashes=HASHES;b.config=dict(CONFIG);b.pending_disarm=False
        b.http=SimpleNamespace(close=AsyncMock())
        self.state=dict(configured=True,config_id=mod.configuration_id(CONFIG),armed=False,
                        automatic_admission=dict(pair_ready=True,arm_ready=True,vehicle_epoch='boot:route1'))
        b.remote=dict(self.state);b.remote_at=time.monotonic();b.auto_policy=dict(schema=1,enabled=True,paused_epoch=None)
        async def command(action,**kwargs):
            self.state['armed']=action=='arm'
            return dict(configuration=CONFIG)
        async def status(*args,**kwargs):return dict(self.state)
        b.remote_command=AsyncMock(side_effect=command);b.request=status

    async def asyncTearDown(self):
        self.temp.cleanup()

    async def test_disabled_policy_and_missing_vehicle_facts_never_auto_arm(self):
        b=self.bridge;b.auto_policy['enabled']=False
        await b.automatic_step();b.remote_command.assert_not_awaited()
        b.auto_policy['enabled']=True;b.remote['automatic_admission']['arm_ready']=False
        await b.automatic_step();b.remote_command.assert_not_awaited()

    async def test_verified_automatic_pair_then_arm_are_separate_operations(self):
        b=self.bridge;b.config=None;b.remote['configured']=False
        with patch('tools.sidevision.cooperative.load_config',return_value={'identity':'verified'}):
            await b.automatic_step()
        self.assertEqual(b.remote_command.await_args.args,('pair',));self.assertFalse(b.remote['armed'])
        b.auto_next=0
        await b.automatic_step();b.remote_command.assert_awaited_with('arm',seconds=None)
        self.assertTrue(b.status()['armed'])

    async def test_manual_stop_latches_across_restart_until_new_vehicle_session(self):
        b=self.bridge;self.state['armed']=True;b.remote=dict(self.state)
        await b.command('disarm');self.assertFalse(b.status()['armed'])
        calls=b.remote_command.await_count
        await b.automatic_step();self.assertEqual(b.remote_command.await_count,calls)
        restarted=mod.TrackBridge(self.root,SimpleNamespace(simulation=False))
        self.assertEqual(restarted.auto_policy['paused_epoch'],'boot:route1')
        self.state['automatic_admission']=dict(pair_ready=True,arm_ready=True,vehicle_epoch='boot:route2')
        b.remote=dict(self.state)
        await b.automatic_step();self.assertTrue(b.status()['armed'])
        self.assertIsNone(b.auto_policy['paused_epoch'])

    async def test_auto_command_rechecks_manual_pause_after_acquiring_lock(self):
        b=self.bridge;b.auto_policy['paused_epoch']='boot:route1'
        with self.assertRaises(ValueError):await b.command('arm',automatic=True)
        b.remote_command.assert_not_awaited()

    async def test_refused_auto_arm_does_not_claim_activation(self):
        b=self.bridge;b.remote_command=AsyncMock(side_effect=ValueError('fresh_vehicle_state_required'))
        await b.automatic_step()
        self.assertFalse(b.status()['armed']);self.assertTrue(b.auto_state['error'])


if __name__=='__main__':unittest.main()
