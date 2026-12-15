"""Viewer update, private pairing and explicit session controls without a vehicle."""
import asyncio
import json
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from . import track_bridge as bridge
from . import track_ui

HASHES = dict(engine='a'*64, road_engine='b'*64, profile='c'*64)
CONFIG = dict(schema=1, enabled=True, token='d'*64, perception_sha256=HASHES)


class BridgeTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)
        self.args = SimpleNamespace(simulation=False)
        for name in HASHES:
            path = self.root/name
            path.write_bytes(name.encode())
            setattr(self.args, name, path)
        self.bridge = bridge.TrackBridge(self.root, self.args)
        self.bridge.hashes = HASHES
        self.bridge.config = dict(CONFIG)
        self.bridge.remote = dict(configured=True, config_id=bridge.configuration_id(CONFIG), armed=False)
        self.bridge.remote_at = time.monotonic()

    async def asyncTearDown(self):
        if self.bridge.http is not None:
            await self.bridge.close()
        self.folder.cleanup()

    async def test_receipt_outage_during_hold_and_recovery_without_detections(self):
        b = self.bridge
        b.pending_disarm = False
        b.remote.update(armed=True,session_id='arm')
        b.remote_at = 10.
        obs = SimpleNamespace(counts=dict(received=5,processed=3,gpu_deferred=2,private='hidden'),
            video_diagnostics={'road':dict(source='usb_road',usb_requests=12,usb_responses=11,
                       last_frame_id=39387,priority_reason='model_lag',untrusted='hidden')})
        gaps = b.gaps
        self.assertIsNone(gaps.sample(b,obs,10.))
        gaps.accepted('arm',10.1,39387)
        self.assertIsNone(gaps.sample(b,obs,10.2))
        self.assertIsNone(gaps.sample(b,obs,10.59))
        sample = gaps.sample(b,obs,10.75)
        self.assertEqual((sample['gap_ms'],sample['gpu_deferred'],sample['last_frame_id']), (650.,2,39387))
        self.assertEqual(sample['usb_requests']-sample['usb_responses'],1)
        self.assertEqual(sample['priority'],'model_lag')
        self.assertIsNone(gaps.sample(b,obs,11.))
        b.held_session = bridge.SessionBinding('redacted','arm',1,'private')
        b.stop_input()
        self.assertTrue(gaps.sample(b,obs,11.8)['held'])
        b.held_session = None
        b.remote.update(armed=True,session_id='arm')
        gaps.accepted('arm',13.45,39454)
        gaps.accepted('arm',13.49,39456)
        event = gaps.sample(b,obs,13.5)
        self.assertEqual((event['phase'],event['gap_ms'],event['ack_frame']),('resumed',3350.,39454))
        b.event_path = self.root/'track-events.jsonl'
        await b.record_event('observation_gap', **event)
        self.assertEqual(json.loads(b.event_path.read_text())['gap_ms'],3350.)
        self.assertEqual(len(b.input_diagnostics()['receipt_gaps']),3)
        self.assertNotIn('hidden',json.dumps(b.input_diagnostics()))
        for n in range(1,16):
            gaps.sample(b,obs,14.+n)
        self.assertEqual(len(gaps.history),8)
        b.remote['session_id'] = 'different'
        self.assertIsNone(gaps.sample(b,obs,35.))
        self.assertEqual(len(gaps.history),0)
        self.assertNotIn('ack_frame',gaps.sample(b,obs,36.))
        b.pending_disarm = True
        self.assertIsNone(gaps.sample(b,obs,38.))
        self.assertIsNone(gaps.epoch)

    async def test_critical_handoff_freezes_only_the_same_session_exposure_window(self):
        b = self.bridge
        event = dict(mono_ns=8_000_000_000,age_ms=430.,critical=True,alert_type='canError/immediateDisable')
        b.remote.update(session_id='active',comma_status=dict(recent_handoffs=[event]))
        def sample(t, camera='camera', arm='active'):
            return dict(source_session=camera,session_id=arm,source_timestamp_ns=t*1_000_000,
                        outcome='accepted',ingress_age_ms=98.,published_age_ms=110.,secret='private')
        b.timing_history.extend([sample(4800),sample(5000,'old'),sample(5400,arm='old'),
                                 sample(5900),sample(7700,'new'),sample(7850,'new'),sample(8010,'new')])
        with patch('tools.sidevision.diagnostics.emit'):
            b.log_comma()
        frozen = b.input_diagnostics()['before_handoff']
        self.assertEqual((frozen['samples'],frozen['first_offset_ms'],frozen['last_offset_ms']),(2,-300.,-150.))
        self.assertEqual(frozen['outcomes']['accepted'],2)
        self.assertEqual(frozen['publication_gaps']['maximum_ms'],60.)
        for value in ('new','private','active'):
            self.assertNotIn(value,json.dumps(frozen))
        b.timing_history.extend(sample(n) for n in range(8050,18000,50))
        b.remember_handoff()
        self.assertEqual(b.input_diagnostics()['before_handoff'],frozen)
        b.remote.update(session_id='new_arm')
        self.assertIsNone(b.input_diagnostics()['before_handoff'])
        b.timing_history.extend([sample(7900,arm='new_arm')])
        for changes in (dict(age_ms=3001.),dict(critical=False),dict(mono_ns=True)):
            b.remote['comma_status']['recent_handoffs']=[dict(event,**changes)]
            with patch('tools.sidevision.diagnostics.emit'):
                b.log_comma()
            self.assertIsNone(b.input_diagnostics()['before_handoff'])

    async def test_only_bounded_native_telemetry_survives(self):
        b = self.bridge
        b.remote['application'] = dict(observation_supply=dict(checks=70,expired=66,consecutive=66,
            longest=66,longest_span_ms=3237.962,unavailable=False,identity='private'))
        data = b.input_diagnostics()['observation_supply']
        self.assertNotIn('identity',data)
        self.assertNotIn('unavailable',data)
        self.assertEqual(data['longest_span_ms'],3237.962)
        sample = bridge.CommaLog.clean(dict(recent_can_faults=[dict(source='radarState',age_ms=3.,
            previous_sample_ms=52.,last_healthy_ms=54.,peer_healthy_ms=-1,untrusted='private')]))['recent_can_faults'][0]
        self.assertEqual((sample['previous_sample_ms'],sample['last_healthy_ms']),(52.,54.))
        self.assertNotIn('untrusted',sample)
        self.assertNotIn('peer_healthy_ms',sample)

    async def test_driver_turn_checkbox_is_bound_and_uses_verified_readback(self):
        b=self.bridge
        b.pending_disarm=False
        self.assertIsNone(b.status()['driver_turn'])
        b.remote.update(armed=True,session_id='same',driver_turn=dict(version=1,enabled=True,editable=True))
        state=b.status()['driver_turn']
        self.assertTrue(state['enabled'] and state['editable'])
        b.remote_command=AsyncMock(return_value={'enabled':False})
        b.request=AsyncMock(return_value=dict(b.remote,driver_turn=dict(version=1,enabled=False,editable=True)))
        status=await b.set_driver_turn(state['binding'],True,False)
        b.remote_command.assert_awaited_once_with('driver_turn',expected=True,enabled=False)
        b.request.assert_awaited_once_with('/api/sidevision/track/status')
        self.assertFalse(status['driver_turn']['enabled'])
        self.assertTrue(status['armed'])
        self.assertEqual(status['session_id'],'same')
        with self.assertRaises(ValueError):
            await b.set_driver_turn(state['binding'],True,False)
        b.remote_command.assert_awaited_once()

    async def test_driver_turn_checkbox_stale_wrong_peer_malformed_and_unconfirmed(self):
        b=self.bridge
        b.pending_disarm=False
        b.remote.update(driver_turn=dict(version=1,enabled=True,editable=True))
        binding=b.driver_turn_status()['binding']
        b.remote_command=AsyncMock(return_value={'enabled':False})
        for values in [('different',True,False),(binding,1,False),(binding,True,0),(binding,True,True)]:
            with self.assertRaises(ValueError):
                await b.set_driver_turn(*values)
        for field,value in [('enabled',1),('version',True),('editable',False)]:
            data=b.remote['driver_turn']
            old,data[field]=data[field],value
            with self.assertRaises(ValueError):
                await b.set_driver_turn(binding,True,False)
            data[field]=old
        b.remote_at=time.monotonic()-2
        self.assertIsNone(b.driver_turn_status())
        with self.assertRaises(ValueError):
            await b.set_driver_turn(binding,True,False)
        b.remote_command.assert_not_awaited()
        b.remote_at=time.monotonic()
        b.request=AsyncMock(return_value=dict(b.remote))
        with self.assertRaises(ValueError):
            await b.set_driver_turn(binding,True,False)
        self.assertTrue(b.driver_turn_status()['enabled'])

    async def test_strength_end_to_end_readback_history_and_session_without_rearming(self):
        b=self.bridge
        basic=dict(steering=0,curve=0,cutin=0)
        choice=dict(steering=1,curve=-1,cutin=0)
        b.pending_disarm=False
        b.event_path=self.root/'track-events.jsonl'
        self.assertIsNone(b.status()['strength'])
        b.remote.update(armed=True,session_id='first',session_issued_ns=71,
                        strength=dict(version=1,editable=True,saved=basic,session=basic))
        state=b.status()['strength']
        b.remote_command=AsyncMock(return_value={'saved':choice})
        response=dict(b.remote,strength=dict(b.remote['strength'],saved=choice))
        b.request=AsyncMock(return_value=response)
        with patch('tools.sidevision.diagnostics.emit') as emit:
            result=await b.set_strength(state['binding'],basic,choice)
            self.assertEqual(result['strength']['saved'],choice)
            self.assertEqual(result['strength']['session'],basic)
            b.remote_command.assert_awaited_once_with('strength',expected=basic,levels=choice)
            await b.observe_strength()
            b.remote=dict(response,session_id='second',session_issued_ns=82,
                          strength=dict(response['strength'],session=choice))
            await b.observe_strength()
            self.assertEqual(emit.call_count,2)
        events=b.strength_diagnostics()['history']
        self.assertEqual([e['event'] for e in events],['saved','session_start'])
        self.assertEqual(events[-1]['session'],choice)
        self.assertEqual(events[-1]['session_issued_ns'],82)
        self.assertEqual(len(b.event_path.read_text().splitlines()),2)
        self.assertNotIn(state['binding'],b.strength_path.read_text())
        restarted=bridge.TrackBridge(self.root,self.args)
        self.assertIsNone(restarted.strength_status())
        self.assertEqual(restarted.strength_diagnostics()['history'],events)
        self.assertFalse(restarted.armed())

    async def test_strength_fail_closed_and_never_uses_local_cache_as_authority(self):
        b=self.bridge
        b.pending_disarm=False
        basic=dict(steering=0,curve=0,cutin=0)
        choice=dict(basic,cutin=1)
        b.remote.update(strength=dict(version=1,editable=False,saved=basic,session=None))
        binding=b.strength_status()['binding']
        b.remote_command=AsyncMock(return_value={'saved':choice})
        with self.assertRaises(ValueError):await b.set_strength(binding,basic,choice)
        b.remote['strength']['editable']=True
        for invalid in (dict(basic,steering=True),{},dict(basic,cutin=2),dict(basic,curve=-1.),dict(choice,token='bad')):
            with self.assertRaises(ValueError):await b.set_strength(binding,basic,invalid)
        with self.assertRaises(ValueError):await b.set_strength('old',basic,choice)
        with self.assertRaises(ValueError):await b.set_strength(binding,choice,basic)
        with self.assertRaises(ValueError):await b.set_strength(binding,None,choice)
        b.remote_at=time.monotonic()-2
        with self.assertRaises(ValueError):await b.set_strength(binding,basic,choice)
        b.remote_command.assert_not_awaited()
        b.remote_at=time.monotonic()
        b.request=AsyncMock(return_value=b.remote)
        with self.assertRaises(ValueError):await b.set_strength(binding,basic,choice)
        self.assertEqual(b.strength_diagnostics()['history'],[])

    async def test_extended_strength_validation_and_session_sync(self):
        from .cutin_observer import Observer
        b=self.bridge
        b.observer=SimpleNamespace(cutin=Observer(self.root/'entry.jsonl'))
        b.pending_disarm=False
        b.event_path=self.root/'track-events.jsonl'
        old=dict(steering=0,curve=0,cutin=0,entry=True,sensitivity=-1,side_percent=31)
        for bad in (dict(entry=1),dict(sensitivity=True),dict(side_percent=24),dict(side_percent=101),dict(side_percent=25.)):
            self.assertFalse(bridge.strength_levels(dict(old,**bad)))
        new=dict(old,entry=False,side_percent=45)
        b.remote.update(armed=True,session_id='first',session_issued_ns=1,
                        strength=dict(version=1,editable=True,saved=new,session=old))
        await b.observe_strength()
        obs=b.observer.cutin
        self.assertTrue(b.cutin_managed and obs.enabled)
        self.assertEqual((obs.sensitivity,obs.side_percent),(-1,31))
        b.offer_cutin_display(time.monotonic(),1,100)
        b.remote.update(armed=False)
        await b.observe_strength()
        self.assertFalse(obs.enabled)
        self.assertIsNone(b.display_cutin)
        b.remote_command=AsyncMock(return_value={'saved':old})
        b.request=AsyncMock(return_value=dict(b.remote,strength=dict(b.remote['strength'],saved=old)))
        await b.set_strength(b.strength_status()['binding'],new,old)
        self.assertTrue(obs.enabled)

    async def test_approach_only_uses_display_endpoint_and_never_replaces_confirmation(self):
        b=self.bridge
        b.request=AsyncMock(return_value={'protocol':bridge.PROTOCOL})
        b.offer_cutin_display(time.monotonic(),1,101,approach=True)
        await b.send_cutin_display()
        self.assertEqual(b.request.await_args.args,('/api/sidevision/track/cutin-display',dict(frame=1,stamp=101,stage='approach')))
        b.offer_cutin_display(time.monotonic(),2,102)
        b.offer_cutin_display(time.monotonic()+.2,3,103,approach=True)
        self.assertEqual(b.display_cutin[1:],(2,102))

    async def test_cutin_bypasses_slow_monitor_retries_only_marker_and_logs_receipt(self):
        b = self.bridge
        b.event_path = self.root/'track-events.jsonl'
        b.request = AsyncMock(side_effect=[asyncio.TimeoutError(), {'protocol':bridge.PROTOCOL}])
        task = asyncio.create_task(b.display_worker())
        try:
            b.offer_cutin_display(time.monotonic(), 3900, 249701423793)
            async def recorded():
                while not b.event_path.exists() or not b.event_path.stat().st_size:
                    await asyncio.sleep(.005)
            await asyncio.wait_for(recorded(), 1)
            row = json.loads(b.event_path.read_text())
            self.assertEqual((row['kind'],row['result'],row['frame'],row['attempts']),
                             ('cutin_display','accepted',3900,2))
            self.assertEqual(b.request.await_args_list[0], b.request.await_args_list[1])
            self.assertEqual(b.request.await_args.args, ('/api/sidevision/track/cutin-display',
                                                       {'frame':3900,'stamp':249701423793}))
            self.assertTrue(b.queue.empty())
            self.assertFalse(b.armed())
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def test_cutin_never_retries_superseded_stale_or_unpaired_confirmation(self):
        b = self.bridge
        async def replace(*args, **kwargs):
            b.offer_cutin_display(time.monotonic(), 2, 102)
            raise asyncio.TimeoutError
        b.request = AsyncMock(side_effect=replace)
        b.offer_cutin_display(time.monotonic(), 1, 101)
        await b.send_cutin_display()
        self.assertEqual(b.display_result['result'], 'unconfirmed')
        self.assertEqual(b.display_cutin[1:], (2, 102))
        b.config = None
        await b.send_cutin_display()
        b.offer_cutin_display(time.monotonic()-3, 3, 103)
        await b.send_cutin_display()
        self.assertEqual(b.request.await_count, 1)
        self.assertTrue(b.queue.empty())

    async def test_display_only_confirmation_never_arms_or_changes_observation_delivery(self):
        self.bridge.request = AsyncMock(side_effect=ValueError('old peer'))
        self.bridge.display_cutin = (time.monotonic(), 123, 456)
        await self.bridge.send_cutin_display()
        self.bridge.request.assert_awaited_once_with('/api/sidevision/track/cutin-display',
            {'frame':123,'stamp':456}, token=CONFIG['token'], timeout=.2)
        self.bridge.display_cutin = (time.monotonic()-3, 123, 456)
        await self.bridge.send_cutin_display()
        self.assertEqual(self.bridge.request.await_count,1)
        self.assertFalse(self.bridge.armed())
        self.assertTrue(self.bridge.queue.empty())

    async def test_status_and_default_state_never_expose_key_or_arm(self):
        value = self.bridge.status()
        self.assertTrue(value['paired'])
        self.assertFalse(value['armed'])
        self.assertNotIn(CONFIG['token'], json.dumps(value))
        self.assertNotIn('token', value)
        fresh = bridge.TrackBridge(self.root, self.args)
        self.assertFalse(fresh.status()['armed'])
        self.assertFalse(fresh.status()['paired'])

    async def test_atomic_pairing_storage_is_private_and_identity_bound(self):
        bridge.save_configuration(self.bridge.path, CONFIG)
        self.assertEqual(bridge.validate_configuration(json.loads(self.bridge.path.read_text()), HASHES), CONFIG)
        for invalid in ({}, dict(CONFIG, token='bad'), dict(CONFIG, perception_sha256={}), dict(CONFIG, enabled=False)):
            with self.assertRaises(ValueError):
                bridge.validate_configuration(invalid, HASHES)
        if hasattr(__import__('os'), 'geteuid'):
            self.assertEqual(self.bridge.path.stat().st_mode & 0o777, 0o600)

    async def test_restart_disarms_existing_session_before_observation(self):
        hashes = bridge.identity({name:getattr(self.args, name) for name in HASHES})
        config = dict(CONFIG, perception_sha256=hashes)
        bridge.save_configuration(self.bridge.path, config)
        state = dict(configured=True, config_id=bridge.configuration_id(config), armed=True)
        actions = []
        async def status(request):
            return web.json_response(dict(protocol=bridge.PROTOCOL, **state))
        async def command(request):
            data = await request.json()
            actions.append(data['action'])
            self.assertEqual(request.headers['Authorization'], 'Bearer '+config['token'])
            if data['action'] == 'disarm':
                state['armed'] = False
            return web.json_response(dict(protocol=bridge.PROTOCOL, ok=True, nonce=data['nonce']))
        app = web.Application()
        app.router.add_get('/api/sidevision/track/status', status)
        app.router.add_post('/api/sidevision/track/session', command)
        async with TestServer(app) as server:
            with patch.object(bridge, 'ORIGIN', str(server.make_url('/')).rstrip('/')):
                await self.bridge.start()
                for _ in range(100):
                    if self.bridge.remote_at and actions:
                        break
                    await asyncio.sleep(.005)
                self.assertIn('disarm', actions)
                self.assertNotIn('arm', actions)
                self.assertFalse(self.bridge.status()['armed'])
                await self.bridge.close()
                self.bridge.http = None

    async def test_failed_disarm_cannot_restore_old_arm(self):
        self.bridge.remote['armed'] = True
        self.bridge.pending_disarm = True
        self.bridge.remote_command = AsyncMock(side_effect=ValueError('unavailable'))
        task = asyncio.create_task(self.bridge.monitor())
        await asyncio.sleep(.02)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        self.assertTrue(self.bridge.pending_disarm)
        self.assertFalse(self.bridge.status()['armed'])
        self.assertEqual(self.bridge.queue.qsize(), 0)

    async def test_stale_remote_status_cannot_admit_frames(self):
        self.bridge.pending_disarm = False
        self.bridge.remote['armed'] = True
        self.bridge.remote_at = time.monotonic()-2
        with ThreadPoolExecutor(max_workers=1) as executor:
            await self.bridge.offer({}, None, executor)
        self.assertTrue(self.bridge.queue.empty())
        self.assertFalse(self.bridge.status()['armed'])

    async def test_queue_keeps_only_latest_exact_frame_and_masks(self):
        self.bridge.pending_disarm = False
        self.bridge.remote['armed'] = True
        masks = np.ones((2, 330, 526), dtype=np.bool_)
        with ThreadPoolExecutor(max_workers=1) as executor:
            for i in range(3):
                record = dict(session='source', width=526, height=330, detections=[], source_frame_id=i,
                              source_timestamp_eof_ns=10_000_000_000+i*50_000_000)
                await self.bridge.offer(record, masks, executor)
        self.assertEqual(self.bridge.queue.qsize(), 1)
        packet = self.bridge.queue.get_nowait()
        self.assertEqual(packet['source_frame_id'], 2)
        self.assertFalse(packet['simulation'])
        self.assertEqual(packet['perception_sha256'], HASHES)

    async def test_pair_and_arm_are_distinct_explicit_actions(self):
        self.bridge.http = SimpleNamespace(close=AsyncMock())
        self.bridge.remote_command = AsyncMock(return_value=dict(configuration=CONFIG))
        self.bridge.request = AsyncMock(return_value=dict(protocol=bridge.PROTOCOL, configured=True,
                                                         config_id=bridge.configuration_id(CONFIG), armed=False))
        with patch('tools.sidevision.cooperative.load_config', return_value={'identity':'verified'}):
            await self.bridge.command('pair')
        self.assertEqual(self.bridge.remote_command.call_args.args[0], 'pair')
        self.assertFalse(self.bridge.status()['armed'])
        await self.bridge.command('arm')
        self.bridge.remote_command.assert_awaited_with('arm', seconds=None)
        await self.bridge.command('disarm')
        self.bridge.remote_command.assert_awaited_with('disarm')

    async def test_session_event_log_never_persists_pairing_key(self):
        self.bridge.event_path=self.root/'track-events.jsonl'
        async def reply(path, packet=None, **kwargs):
            return dict(protocol=bridge.PROTOCOL,nonce=packet['nonce'],ok=True,configuration=CONFIG)
        self.bridge.request=reply
        await self.bridge.remote_command('pair',perception_sha256=HASHES)
        raw=self.bridge.event_path.read_text()
        self.assertNotIn(CONFIG['token'],raw)
        self.assertNotIn('configuration',raw)
        self.assertTrue(json.loads(raw)['accepted'])

    async def test_request_rejects_redirect_and_wrong_protocol(self):
        secret_headers = []
        async def redirect(request):
            secret_headers.append(request.headers.get('Authorization'))
            raise web.HTTPFound('/destination')
        async def destination(request):
            self.fail('Pairing key must never follow a redirect')
        app = web.Application()
        app.router.add_get('/redirect', redirect)
        app.router.add_get('/destination', destination)
        async with TestServer(app) as server:
            import aiohttp
            self.bridge.http = aiohttp.ClientSession()
            with patch.object(bridge, 'ORIGIN', str(server.make_url('/')).rstrip('/')), self.assertRaises(ValueError):
                await self.bridge.request('/redirect', token=CONFIG['token'])
            await self.bridge.http.close()
            self.bridge.http = None
        self.assertEqual(secret_headers, ['Bearer '+CONFIG['token']])

    async def test_manual_session_has_no_countdown_and_link_loss_requires_disarm(self):
        self.bridge.pending_disarm = False
        self.bridge.remote.update(armed=True, manual_session=True, expires_in_s=None)
        self.assertIsNone(self.bridge.status()['expires_in_s'])
        state = dict(self.bridge.remote)
        attempts = 0
        async def request(*args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise OSError('USB disconnected')
            return dict(state)
        async def command(action, **kwargs):
            self.assertEqual(action, 'disarm')
            state['armed'] = False
        self.bridge.request = request
        self.bridge.remote_command = AsyncMock(side_effect=command)
        task = asyncio.create_task(self.bridge.monitor())
        try:
            await asyncio.sleep(.02)
            self.assertTrue(self.bridge.pending_disarm)
            self.assertFalse(self.bridge.status()['armed'])
            await asyncio.sleep(.55)
            self.bridge.remote_command.assert_awaited_once_with('disarm')
            self.assertFalse(self.bridge.status()['armed'])
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def active_session(self):
        b = self.bridge
        b.pending_disarm = False
        b.remote = dict(protocol=bridge.PROTOCOL, configured=True, config_id=bridge.configuration_id(CONFIG),
                        session_id='a'*32, armed=True, session_issued_ns=12, manual_session=True, expires_in_s=None,
                        status_mono_ns=100, automatic_admission=dict(vehicle_epoch='boot:route', arm_ready=False))
        b.remote_at = time.monotonic()
        b.auto_policy = dict(schema=1, enabled=True, paused_epoch=None)
        b.remote_command = AsyncMock()
        return dict(b.remote)

    async def test_real_slow_status_holds_but_never_forwards_or_rearms(self):
        import aiohttp
        state = self.active_session()
        b = self.bridge
        calls = []
        async def status(request):
            calls.append(request.method)
            if len(calls) == 1:
                await asyncio.sleep(.85)
            return web.json_response(dict(state, status_mono_ns=201))
        app = web.Application()
        app.router.add_get('/api/sidevision/track/status', status)
        b.queue.put_nowait({'old': True})
        b.last_delivery = {'accepted': True}
        stream = SimpleNamespace(close=AsyncMock())
        b.stream = stream
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            b.http = http
            with patch.object(bridge, 'ORIGIN', str(server.make_url('/')).rstrip('/')):
                self.assertFalse(await b.poll_status())
                snapshot = b.status()
                self.assertTrue(snapshot['session_held'])
                self.assertFalse(snapshot['armed'] or b.armed() or snapshot['control_request'])
                self.assertEqual(snapshot['automatic']['phase'], 'status_timeout')
                self.assertFalse(snapshot['application']['input']['fresh'])
                self.assertTrue(b.queue.empty())
                stream.close.assert_awaited_once()
                self.assertIsNone(b.last_delivery)
                self.assertFalse(await b.offer({}, None, None))
                self.assertTrue(await b.poll_status())
                await b.automatic_step()
                self.assertTrue(b.armed())
                self.assertEqual(b.status()['recoveries'], 1)
                self.assertEqual(calls, ['GET', 'GET'])
                b.remote_command.assert_not_awaited()
                self.assertFalse(b.pending_disarm)
                self.assertEqual(b.status()['session_id'], state['session_id'])
                floor = b.recovery_floor[1]
                masks = np.ones((2, 32, 32), dtype=np.bool_)
                frame = dict(session='cam', detections=[], width=32, height=32, source_frame_id=1,
                             _compact_control_masks=bridge.compact_masks(masks,32,32))
                for received, stamp in [(None,202),(floor,202),(time.monotonic(),201)]:
                    row = dict(frame, received_monotonic_s=received, source_timestamp_eof_ns=stamp)
                    self.assertFalse(await b.offer(row,None,None))
                row = dict(frame, received_monotonic_s=time.monotonic(), source_timestamp_eof_ns=202)
                self.assertTrue(await b.offer(row,None,None))
                self.assertEqual(b.queue.get_nowait()['source_timestamp_eof_ns'], 202)
            b.http = None

    async def test_short_gaps_use_original_deadline_and_legacy_peer_drains_frames(self):
        b = self.bridge
        for gap in (2.064, 2.310, 4.795, 2.079, 5.99):
            state = self.active_session()
            del state['status_mono_ns'], b.remote['status_mono_ns']
            b.request = AsyncMock(side_effect=[asyncio.TimeoutError(), asyncio.TimeoutError(), state])
            # The 5.99s case is only 10ms from the deadline. Exercise the
            # specified interval independently of the test runner's load.
            now = time.monotonic()
            clock = SimpleNamespace(monotonic=lambda: now, time=time.time, time_ns=time.time_ns)
            with patch.object(bridge, 'time', clock):
                b.remote_at = now - gap
                original = b.remote_at
                for _ in range(2):
                    self.assertFalse(await b.poll_status())
                    self.assertEqual(original, b.remote_at)
                    self.assertFalse(b.pending_disarm or b.armed())
                self.assertTrue(await b.poll_status())
                self.assertFalse(b.new_input(now, 300))
                self.assertTrue(b.armed())
                b.remote_command.assert_not_awaited()

    async def test_timeout_limit_retries_stop_before_accepting_status(self):
        state = self.active_session()
        b = self.bridge
        b.request = AsyncMock(side_effect=[asyncio.TimeoutError(), dict(state, armed=False)])
        self.assertFalse(await b.poll_status())
        b.remote_at = time.monotonic()-bridge.SESSION_HOLD_S
        b.remote_command = AsyncMock(side_effect=[asyncio.TimeoutError(), {}])
        with self.assertRaises(asyncio.TimeoutError):
            await b.poll_status()
        self.assertTrue(b.pending_disarm)
        self.assertFalse(b.armed() or b.status()['session_held'])
        self.assertTrue(await b.poll_status())
        self.assertEqual([c.args for c in b.remote_command.await_args_list], [('disarm',), ('disarm',)])
        self.assertFalse(b.armed())
        self.assertEqual(b.recovery_count, 0)

    async def test_changed_session_or_invalid_response_never_resumes(self):
        b = self.bridge
        for update in [dict(session_id='b'*32), dict(session_issued_ns=13), dict(config_id='wrong'),
                       dict(automatic_admission={'vehicle_epoch':'newboot:route'}), dict(armed=False),
                       dict(manual_session=False), dict(status_mono_ns=-1), dict(status_mono_ns=100),
                       dict(status_mono_ns=99), dict(status_mono_ns=None), dict(configured=False),
                       dict(automatic_admission=None), dict(expires_in_s=2)]:
            state = dict(self.active_session(), status_mono_ns=120)
            b.request = AsyncMock(side_effect=[asyncio.TimeoutError(), dict(state, **update)])
            self.assertFalse(await b.poll_status())
            task = asyncio.create_task(b.monitor())
            try:
                await asyncio.sleep(.02)
                self.assertTrue(b.pending_disarm, update)
                self.assertFalse(b.armed() or b.status()['session_held'])
                self.assertEqual(b.recovery_count, 0)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_stop_during_hold_latches_route_even_when_stop_ack_is_lost(self):
        b = self.bridge
        state = self.active_session()
        b.http = SimpleNamespace(close=AsyncMock())
        b.request = AsyncMock(side_effect=[asyncio.TimeoutError(), dict(state, armed=False)])
        self.assertFalse(await b.poll_status())
        for action in ('arm','pair'):
            with self.assertRaises(ValueError):
                await b.command(action)
        b.remote_command = AsyncMock(side_effect=[asyncio.TimeoutError(), {}])
        with self.assertRaises(asyncio.TimeoutError):
            await b.command('disarm')
        self.assertEqual(b.auto_policy['paused_epoch'], 'boot:route')
        self.assertTrue(b.pending_disarm)
        self.assertFalse(b.status()['session_held'])
        self.assertTrue(await b.poll_status())
        b.remote['automatic_admission']['arm_ready'] = True
        await b.automatic_step()
        self.assertEqual([c.args for c in b.remote_command.await_args_list], [('disarm',), ('disarm',)])
        self.assertFalse(b.armed())
        b.http = None

    async def test_ineligible_timeout_and_transport_errors_are_not_holds(self):
        b = self.bridge
        for error, update in [(OSError('cable'),{}), (ValueError('protocol'),{}),
                              (asyncio.TimeoutError(),dict(armed=False)), (asyncio.TimeoutError(),dict(session_id=None)),
                              (asyncio.TimeoutError(),dict(manual_session=False,expires_in_s=15))]:
            self.active_session()
            b.remote.update(update)
            b.request = AsyncMock(side_effect=error)
            task = asyncio.create_task(b.monitor())
            try:
                await asyncio.sleep(.02)
                self.assertTrue(b.pending_disarm)
                self.assertFalse(b.armed() or b.status()['session_held'])
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_vehicle_error_is_specific_and_does_not_echo_untrusted_error_text(self):
        async def rejected(request):
            return web.json_response(dict(error_code='vehicle_ignition_required', error='secret-not-for-ui'), status=400)
        app = web.Application()
        app.router.add_post('/command', rejected)
        async with TestServer(app) as server:
            import aiohttp
            self.bridge.http = aiohttp.ClientSession()
            with patch.object(bridge, 'ORIGIN', str(server.make_url('/')).rstrip('/')):
                with self.assertRaisesRegex(ValueError, '차량 신호가 없습니다') as caught:
                    await self.bridge.request('/command', dict(action='arm'))
                self.assertNotIn('secret-not-for-ui', str(caught.exception))
            await self.bridge.http.close()
            self.bridge.http = None


class UiTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.backend = SimpleNamespace(status=lambda:dict(paired=False, armed=False), command=AsyncMock(return_value=dict(armed=False)))
        app = web.Application()
        track_ui.add_routes(app, self.backend)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.origin = str(self.client.make_url('/')).rstrip('/')

    async def asyncTearDown(self):
        await self.client.close()

    async def test_startup_get_has_no_mutation(self):
        response = await self.client.get('/api/track')
        self.assertEqual(response.status, 200)
        self.assertFalse((await response.json())['armed'])
        self.backend.command.assert_not_awaited()

    async def test_display_status_omits_history_and_preserves_controls(self):
        current = dict(armed=False, paired=True, connected=True, session_held=True, supported=True,
                       manual_session=True, session_id='a', expires_in_s=None, control_request=False,
                       lateral_request=False, longitudinal_request=False, automatic={'phase':'status_timeout'},
                       error='', application={'available':False}, strength={'editable':False})
        full = dict(current, recent_deliveries=[{'extra':'x'*10000}], outcomes={'count':30})
        self.backend.status = lambda: full
        result = await (await self.client.get('/api/track', headers={'X-Viewer-Display':'1'})).json()
        self.assertGreater(result.pop('sampled_ms'), 0)
        self.assertEqual(result, current)
        self.assertEqual(await (await self.client.get('/api/track')).json(), full)
        self.backend.command.assert_not_awaited()

    async def test_display_receipts_are_bounded_and_never_cross_a_camera_or_arm(self):
        now = time.monotonic()
        base = dict(source_session='camera', session_id='a', received_monotonic_s=now-.2,
                    outcome='accepted', reason='source_path_waiting', accepted=True)
        rows = [base,dict(base, source_session='other'),base,
                dict(base, outcome='native_rejected', accepted=False, reason='stale_or_future_source',
                     ingress_age_ms=193.1, check_age_ms=194.9, source_age_ms=201.5),
                dict(base, outcome='native_rejected', accepted=False, reason='invalid_mask_size'),
                dict(base, outcome='unconfirmed', accepted=False, reason='response_timeout'),
                dict(base, outcome='local_skipped', accepted=False, reason='predicted_late'),base]
        current = dict(armed=True, connected=True, session_id='a', session_held=False, recent_deliveries=rows,
                       application=dict(available=True, session_id='a', armed=True, input=dict(fresh=True)))
        self.backend.status = lambda:current

        async def read():
            data = await (await self.client.get('/api/track',headers={'X-Viewer-Display':'1'})).json()
            self.assertNotIn('recent_deliveries',data)
            return data['application']['input'].get('recent')

        self.assertEqual(await read(),dict(accepted=2,late=1,rejected=1,skipped=1,unconfirmed=1))
        self.assertNotIn('recent',current['application']['input'])
        rows[-2] = dict(base,session_id='other')
        self.assertEqual((await read())['accepted'],1)
        rows[:] = [base]*30
        self.assertEqual((await read())['accepted'],20)
        for field, value in [('session_held',True),('connected',False),('armed',False),('session_id','b')]:
            self.backend.status = lambda:dict(current,**{field:value})
            self.assertIsNone(await read())
        self.backend.status = lambda:current
        rows[-1] = dict(base,received_monotonic_s=now-6)
        self.assertIsNone(await read())
        rows[-1] = dict(base,outcome='native_rejected',accepted=False,reason='stale_or_future_source',source_age_ms=-1)
        self.assertEqual((await read())['rejected'],1)
        current['application']['input']['fresh'] = False
        self.assertIsNone(await read())
        self.backend.command.assert_not_awaited()

    async def test_cross_origin_or_unbounded_actions_rejected(self):
        for headers in ({}, {'Origin':'http://evil.invalid'}):
            response = await self.client.post('/api/track', json={'action':'arm'}, headers=headers)
            self.assertEqual(response.status, 403)
        for data in ({'action':'exec'}, {'action':'arm','seconds':3600}, {'action':'pair','token':'injected'}):
            response = await self.client.post('/api/track', json=data, headers={'Origin':self.origin})
            self.assertEqual(response.status, 400)
        self.backend.command.assert_not_awaited()

    async def test_driver_turn_route_exact_checkbox_and_same_origin(self):
        choice=dict(binding='b'*16,enabled=False,editable=True)
        self.backend.set_driver_turn=AsyncMock(return_value={'driver_turn':choice})
        payload=dict(action='driver_turn',binding=choice['binding'],expected=True,enabled=False)
        async def send(data,origin):
            return await self.client.post('/api/track',json=data,headers={'Origin':origin})
        self.assertEqual((await send(payload,'http://other.invalid')).status,403)
        for invalid in (dict(payload,extra=True),dict(payload,enabled=0),dict(payload,expected='on')):
            self.assertEqual((await send(invalid,self.origin)).status,400)
        self.backend.set_driver_turn.assert_not_awaited()
        result=await send(payload,self.origin)
        self.assertEqual(result.status,200)
        self.assertEqual((await result.json())['driver_turn'],choice)
        self.backend.set_driver_turn.assert_awaited_once_with(choice['binding'],True,False)
        self.backend.status=lambda:{'driver_turn':choice}
        result=await self.client.get('/api/track',headers={'X-Viewer-Display':'1'})
        self.assertEqual((await result.json())['driver_turn'],choice)
        self.backend.command.assert_not_awaited()

    async def test_strength_route_needs_exact_keys_and_same_origin(self):
        basic=dict(steering=0,curve=0,cutin=0)
        payload=dict(action='strength',binding='a'*16,expected=basic,levels=dict(basic,steering=1))
        self.backend.set_strength=AsyncMock(return_value={'strength':{'saved':payload['levels']}})
        send=lambda p,origin:self.client.post('/api/track',json=p,headers={'Origin':origin})
        self.assertEqual((await send(payload,'http://other.invalid')).status,403)
        self.assertEqual((await send(dict(payload,enabled=True),self.origin)).status,400)
        self.backend.set_strength.assert_not_awaited()
        self.assertEqual((await send(payload,self.origin)).status,200)
        self.backend.set_strength.assert_awaited_once_with(payload['binding'],basic,payload['levels'])
        self.backend.command.assert_not_awaited()

    async def test_explicit_buttons_map_to_fixed_commands(self):
        for action in ('pair', 'arm', 'disarm'):
            response = await self.client.post('/api/track', json={'action':action}, headers={'Origin':self.origin})
            self.assertEqual(response.status, 200)
        self.assertEqual([c.args for c in self.backend.command.await_args_list], [('pair',), ('arm',), ('disarm',)])


if __name__ == '__main__':
    unittest.main()
