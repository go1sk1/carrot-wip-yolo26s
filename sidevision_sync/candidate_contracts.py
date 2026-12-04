# Ported from the retained, verified maintenance/QR regression tests.
import os
from pathlib import Path
ROOT=Path(os.environ['SIDEVISION_TARGET_ROOT'])
API=ROOT/'openpilot/selfdrive/carrot/server/features/sidevision_maintenance.py'
"""Exact public broker/SubMaster Python logic; transport is a deterministic fake.

No native CAN/IPC, device access, service writes or control output in these tests.
"""
import ast
import asyncio
import copy
import importlib.util
import io
import json
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch
NONCE = '0123456789abcdef0123456789abcdef'

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
fixed = load('fixed_maintenance', API)
manager = load('candidate_manager', Path(__file__).with_name('maintenance_client_fixture.py'))
tree = ast.parse((ROOT / 'openpilot/cereal/messaging/__init__.py').read_text(encoding='utf-8'))
submaster_node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'SubMaster'))
native_globals = {'recv_one_or_none': lambda socket: socket.receive(), 'SERVICE_LIST': {name: NS(frequency=100.0) for name in ('carState', 'selfdriveState', 'carControl', 'navInstructionCarrot', 'navRoute')}}
exec('from __future__ import annotations\n' + ast.unparse(submaster_node), native_globals)
ActualSubMaster = native_globals['SubMaster']
services = load('source_services', ROOT / 'openpilot/selfdrive/carrot/server/live_runtime/services.py')
startup = ast.parse((ROOT / 'openpilot/selfdrive/carrot/server/app.py').read_text(encoding='utf-8'))
call = next((n for n in ast.walk(startup) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and (n.func.id == 'RealtimeBroker')))
startup_args = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
NAMES = services.build_service_list(startup_args['include_optional'], startup_args['exclude_services'])
package = ModuleType('vehicle_fixture_runtime')
package.__path__ = [str(ROOT / 'openpilot/selfdrive/carrot/server/live_runtime')]
sys.modules[package.__name__] = package
broker_module = load('vehicle_fixture_runtime.broker', ROOT / 'openpilot/selfdrive/carrot/server/live_runtime/broker.py')

class Clock:

    def __init__(self):
        self.value = 100.0

    def __call__(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds

def event(name, at, valid=True, **changes):
    values = {'carState': dict(vEgo=0.0, standstill=True, gasPressed=False, canValid=True, canTimeout=False), 'selfdriveState': dict(enabled=False, active=False), 'carControl': dict(enabled=False, latActive=False, longActive=False)}.get(name, {})
    values.update(changes)
    return NS(which=lambda: name, valid=valid, logMonoTime=int(at * 1000000000.0), **{name: NS(**values)})

class Socket:

    def __init__(self, clock, events):
        self.clock, self.events = (clock, list(events))

    def ready(self):
        return bool(self.events and self.events[0][0] <= self.clock())

    def receive(self):
        value = None
        while self.ready():
            _, value = self.events.pop(0)
        return value

def broker(clock, delays=None, names=None, invalid=None, future=None, hud_delay=0.0):
    names = NAMES if names is None else names
    sm = ActualSubMaster.__new__(ActualSubMaster)
    native_globals['time'] = NS(monotonic=clock)
    sm.services = names
    sm.frame = -1
    sm.seen = dict.fromkeys(names, False)
    sm.valid = dict.fromkeys(names, False)
    sm.alive = dict.fromkeys(names, False)
    sm.freq_ok = dict.fromkeys(names, False)
    sm._received_freq_ok = dict.fromkeys(names, False)
    sm.updated = dict.fromkeys(names, False)
    sm.recv_time = dict.fromkeys(names, 0.0)
    sm.recv_frame = dict.fromkeys(names, 0)
    sm.logMonoTime = dict.fromkeys(names, 0)
    sm.data = {name: NS() for name in names}
    sm.static_freq_services = set(names)
    sm.non_polled_services = set()
    sm.simulation = False
    sm.freq_tracker = {name: NS(record_recv_time=lambda _: None, valid=True) for name in names}
    sm.sock = {}
    for name in names:
        delay = (delays or {}).get(name, 0.0)
        receipt = clock() + delay
        header = clock() + (future or {}).get(name, delay - 0.001)
        sm.sock[name] = Socket(clock, [(receipt, event(name, header, name != invalid))])
    sm.poller = NS(poll=lambda timeout: [sock for sock in sm.sock.values() if sock.ready()])
    obj = broker_module.RealtimeBroker.__new__(broker_module.RealtimeBroker)
    obj.sm = sm
    obj.params = NS(get_bool=lambda name: name == 'IsOnroad')
    obj.repo_flavor = 'c3'
    obj.selected_camera = 'road'
    obj.service_names = names
    obj.last_snapshot = {}
    obj._read_params = lambda: (clock.sleep(hud_delay), {})[1]
    return obj

class AcquisitionTests(unittest.TestCase):

    def blocked(self, body, code='stale_vehicle_state'):
        with self.assertRaises(manager.UpdateBlocked) as caught:
            manager.maintenance_facts(body, NONCE)
        self.assertEqual(caught.exception.code, code)
        return str(caught.exception)

    def test_actual_startup_still_subscribes_to_all_signals(self):
        self.assertTrue(set(fixed.FIELDS) <= set(NAMES))

    def test_bounded_acquisition_collects_late_publisher(self):
        clock = Clock()
        obj = broker(clock, delays={'carControl': 0.012})
        body = fixed.poll_snapshot(obj, NONCE, clock, clock.sleep)
        self.assertEqual(manager.maintenance_facts(body, NONCE), 'stationary_speed')
        self.assertGreater(body['acquisition']['attempts'], 1)
        self.assertLess(body['acquisition']['elapsed_ms'], 100.0)
        self.assertEqual(body['freshness_failures'], {})

    def test_acquisition_does_not_build_hud_or_read_unrelated_params(self):
        clock = Clock()
        obj = broker(clock, hud_delay=0.3)
        obj.poll = lambda *_: self.fail('must not build UI snapshot')
        body = fixed.poll_snapshot(obj, NONCE, clock, clock.sleep)
        self.assertEqual(manager.maintenance_facts(body, NONCE), 'stationary_speed')
        self.assertEqual(body['acquisition']['attempts'], 1)
        self.assertEqual(body['acquisition']['elapsed_ms'], 0)

    def test_absent_publisher_times_out_without_invented_facts(self):
        clock = Clock()
        obj = broker(clock, delays={'carControl': 100.0})
        body = fixed.poll_snapshot(obj, NONCE, clock, clock.sleep)
        self.assertLessEqual(body['acquisition']['attempts'], 21)
        self.assertLessEqual(body['acquisition']['elapsed_ms'], 100.0001)
        self.assertFalse(body['services']['carControl']['seen'])
        self.assertIn('carControl', body['freshness_failures'])
        self.assertIn('아직 수신', self.blocked(body))

    def test_invalid_can_is_reported_immediately(self):
        clock = Clock()
        obj = broker(clock, invalid='carState')
        body = fixed.poll_snapshot(obj, NONCE, clock, clock.sleep)
        self.assertEqual(body['acquisition']['attempts'], 1)
        self.assertFalse(body['services']['carState']['valid'])
        self.assertIn('유효하지 않은', self.blocked(body))

    def test_missing_subscription_returns_unknown_without_retry(self):
        clock = Clock()
        obj = broker(clock, names=[n for n in NAMES if n != 'carControl'])
        body = fixed.poll_snapshot(obj, NONCE, clock, clock.sleep)
        self.assertEqual(body['acquisition']['attempts'], 1)
        self.assertFalse(body['services']['carControl']['subscribed'])
        self.assertIn('수신 항목 누락', self.blocked(body))

    def test_future_timestamp_is_not_waited_into_validity(self):
        clock = Clock()
        obj = broker(clock, future={'carState': 0.05})
        body = fixed.poll_snapshot(obj, NONCE, clock, clock.sleep)
        self.assertEqual(body['acquisition']['attempts'], 1)
        self.assertIn('신호 생성 경과 -', self.blocked(body))

    def test_no_cached_success_when_publishers_stop(self):
        clock = Clock()
        obj = broker(clock)
        good = fixed.poll_snapshot(obj, NONCE, clock, clock.sleep)
        self.assertEqual(manager.maintenance_facts(good, NONCE), 'stationary_speed')
        clock.sleep(0.3)
        bad = fixed.poll_snapshot(obj, 'b' * 32, clock, clock.sleep)
        self.assertEqual(bad['nonce'], 'b' * 32)
        with self.assertRaises(manager.UpdateBlocked):
            manager.maintenance_facts(bad, 'b' * 32)
        self.assertFalse(bad['services']['carState']['alive'])

    def test_every_assistance_flag_still_blocks(self):
        clock = Clock()
        body = fixed.poll_snapshot(broker(clock), NONCE, clock, clock.sleep)
        for name, fields in [('selfdriveState', ['enabled', 'active']), ('carControl', ['enabled', 'latActive', 'longActive'])]:
            for field in fields:
                modified = copy.deepcopy(body)
                modified['services'][name]['values'][field] = True
                self.blocked(modified, 'assistance_engaged')

    def test_original_flag_and_age_limits_preserved(self):
        clock = Clock()
        body = fixed.poll_snapshot(broker(clock), NONCE, clock, clock.sleep)
        for name in fixed.FIELDS:
            for key in ['seen', 'valid', 'alive']:
                for value in [False, None, 1, 'true']:
                    changed = copy.deepcopy(body)
                    changed['services'][name][key] = value
                    self.blocked(changed)
            for key in ['receive_age_ms', 'event_age_ms']:
                for value in [250.0, -0.001, float('nan'), float('inf'), None, True, '1']:
                    changed = copy.deepcopy(body)
                    changed['services'][name][key] = value
                    self.blocked(changed)

    def test_all_failed_services_are_named(self):
        clock = Clock()
        body = fixed.poll_snapshot(broker(clock), NONCE, clock, clock.sleep)
        body['services']['carState']['valid'] = False
        body['services']['carControl']['receive_age_ms'] = 300.0
        text = self.blocked(body)
        self.assertIn('carState', text)
        self.assertIn('carControl', text)
        self.assertIn('300.0ms', text)

    def test_untrusted_diagnostic_metadata_cannot_allow_operation(self):
        clock = Clock()
        body = fixed.poll_snapshot(broker(clock), NONCE, clock, clock.sleep)
        body['freshness_failures'] = {}
        body['acquisition'] = {'attempts': 1}
        body['services']['carState']['valid'] = False
        self.blocked(body)

    def test_offroad_still_uses_original_device_mode(self):
        clock = Clock()
        obj = broker(clock, invalid='carState')
        obj.params.get_bool = lambda name: name == 'IsOffroad'
        body = fixed.poll_snapshot(obj, NONCE, clock, clock.sleep)
        self.assertEqual(body['services'], {})
        self.assertEqual(manager.maintenance_facts(body, NONCE), 'offroad')

    def test_continuous_three_second_hold_and_rechecks_unchanged(self):
        clock = Clock()
        samples = []

        def sample():
            samples.append(clock())
            return 'stationary_speed'
        gate = manager.MaintenanceGate(sample, clock, clock.sleep)
        gate()
        self.assertGreaterEqual(clock() - 100, 3)
        count = len(samples)
        gate()
        self.assertEqual(len(samples), count + 1)
        clock.sleep(1.1)
        start = clock()
        gate()
        self.assertGreaterEqual(clock() - start, 3)

        def bad():
            raise manager.UpdateBlocked('stale_vehicle_state', 'missing')
        gate.sample = bad
        with self.assertRaises(manager.UpdateBlocked):
            gate()
        self.assertIsNone(gate.last)

    def test_no_control_publishers_or_parameter_writes_added(self):
        source = (API).read_text(encoding='utf-8')
        parsed = ast.parse(source)
        forbidden = {'PubMaster', 'pub_sock', 'put', 'put_bool', 'put_nonblocking', 'send'}
        for node in ast.walk(parsed):
            if isinstance(node, ast.Call):
                self.assertNotIn(getattr(node.func, 'attr', getattr(node.func, 'id', '')), forbidden)

class HttpTests(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        from aiohttp import web
        from aiohttp.test_utils import TestClient, TestServer
        self.clock = Clock()
        self.obj = broker(self.clock)
        self.app = web.Application()
        self.app['realtime_broker'] = self.obj
        self.app['realtime_broker_poll_lock'] = asyncio.Lock()
        fixed.register(self.app)
        self.client = TestClient(TestServer(self.app))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    async def test_invalid_nonce_rejected_before_poll(self):
        with patch.object(fixed, 'poll_snapshot', side_effect=AssertionError('polled')):
            response = await self.client.get('/api/sidevision/maintenance?nonce=bad')
            self.assertEqual(response.status, 400)

    async def test_real_http_route_preserves_nonce_facts_and_no_store(self):
        actual = fixed.poll_snapshot
        with patch.object(fixed, 'poll_snapshot', lambda b, n: actual(b, n, self.clock, self.clock.sleep)):
            response = await self.client.get('/api/sidevision/maintenance?nonce=' + NONCE)
            self.assertEqual(response.status, 200)
            self.assertEqual(response.headers['Cache-Control'], 'no-store')
            body = await response.json()
            self.assertEqual(manager.maintenance_facts(body, NONCE), 'stationary_speed')
            self.assertEqual(body['revision'], fixed.REVISION)

    async def test_poll_exception_never_returns_cached_success(self):
        with patch.object(fixed, 'poll_snapshot', side_effect=RuntimeError('failed')):
            response = await self.client.get('/api/sidevision/maintenance?nonce=' + NONCE)
            self.assertEqual(response.status, 503)
            self.assertNotIn('services', await response.json())

    async def test_parallel_requests_hold_the_existing_shared_lock(self):
        active = 0
        maximum = 0
        mutex = threading.Lock()

        def poll(obj, nonce):
            nonlocal active, maximum
            with mutex:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.015)
            with mutex:
                active -= 1
            return {'nonce': nonce}
        with patch.object(fixed, 'poll_snapshot', poll):
            replies = await asyncio.gather(*[self.client.get('/api/sidevision/maintenance?nonce=' + NONCE) for _ in range(4)])
        self.assertEqual([r.status for r in replies], [200] * 4)
        self.assertEqual(maximum, 1)

    async def test_cancellation_does_not_release_lock_during_worker_read(self):
        entered = threading.Event()
        release = threading.Event()

        def poll(obj, nonce):
            entered.set()
            release.wait(1)
            return {'nonce': nonce}
        request = NS(query={'nonce': NONCE}, app=self.app)
        with patch.object(fixed, 'poll_snapshot', poll):
            task = asyncio.create_task(fixed.status(request))
            await asyncio.to_thread(entered.wait, 1)
            task.cancel()
            await asyncio.sleep(0.01)
            self.assertTrue(self.app['realtime_broker_poll_lock'].locked())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(self.app['realtime_broker_poll_lock'].locked())

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from openpilot.cereal import car
from openpilot.common.sidevision_viewer import SCHEMA, ViewerRegistry
connect=load('candidate_connect',ROOT/'openpilot/selfdrive/carrot/server/features/sidevision_connect.py')
class CandidateIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_native_car_enum_is_exposed_and_accepted_at_zero_onroad(self):
        clock=Clock();obj=broker(clock);obj.sm.update(0)
        for gear in ("park","drive","neutral","reverse"):
            obj.sm.data["carState"]=car.CarState.new_message(vEgo=0.,gearShifter=gear,standstill=True,gasPressed=False,canValid=True)
            body=fixed.snapshot(obj,NONCE,clock)
            self.assertEqual(body["services"]["carState"]["values"]["gearShifter"],gear)
            self.assertEqual(manager.maintenance_facts(body,NONCE),"parked_gear" if gear=="park" else "stationary_speed")
    async def test_motion_or_enabled_assistance_remains_blocked(self):
        clock=Clock();obj=broker(clock);obj.sm.update(0)
        for speed in (-1.,.1,20.):
            obj.sm.data["carState"]=car.CarState.new_message(vEgo=speed,gearShifter="park",standstill=False,gasPressed=False)
            with self.assertRaises(manager.UpdateBlocked):
                manager.maintenance_facts(fixed.snapshot(obj,NONCE,clock),NONCE)
        obj.sm.data["carState"]=car.CarState.new_message(vEgo=0.,gearShifter="park",standstill=True,gasPressed=False)
        obj.sm.data["selfdriveState"].enabled=True
        with self.assertRaises(manager.UpdateBlocked):
            manager.maintenance_facts(fixed.snapshot(obj,NONCE,clock),NONCE)
    async def test_merged_registration_preserves_all_sidevision_routes(self):
        source=(ROOT/"openpilot/selfdrive/carrot/server/features/__init__.py").read_text()
        for entry in ("sidevision_connect","sidevision_review","sidevision_shadow","sidevision_maintenance"):
            self.assertIn(entry,source)
    async def test_viewer_http_returns_current_wifi_then_expires_without_reboot(self):
        clock=[10.]
        registry=ViewerRegistry(lambda:clock[0])
        registry.receive({"schema":SCHEMA,"port":8787,"wifi_ipv4":["10.145.202.115"]})
        app=web.Application()
        with patch.object(connect,"ViewerRegistry",return_value=registry):connect.register(app)
        client=TestClient(TestServer(app));await client.start_server()
        try:
            result=await client.get("/api/sidevision/viewer")
            self.assertEqual(result.status,200);self.assertEqual(result.headers["Cache-Control"],"no-store")
            self.assertEqual((await result.json())["state"],"ready")
            clock[0]=23.
            result=await client.get("/api/sidevision/viewer")
            self.assertEqual((await result.json())["state"],"expired")
            result=await client.post("/api/sidevision/viewer",json={"schema":SCHEMA,"port":8787,"wifi_ipv4":["10.1.2.3"]})
            self.assertEqual(result.status,403)
        finally:await client.close()
