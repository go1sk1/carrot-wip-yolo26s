"""Exact-frame recording regressions, including real delayed HTTP responses."""
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import time
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from aiohttp import web
from aiohttp.test_utils import TestServer

from .driving_models import MODELS
from .live import Observer
from .trial_capture import TrialCapture, FEATURE_SCHEMA


def selection(key='cd210-research'):
    return {'ok': True, 'library': {'effective': key, 'models': [
        {'id': key, 'jetson_sha256': MODELS[key][1]}]},
        'jetlink': {'active': True, 'fresh': True, 'state': 'ready'}}


def fixture():
    from .control_adapter import TIMES
    series = {'t': TIMES.tolist(), 'x': [0.] * 33, 'y': [0.] * 33, 'z': [0.] * 33}
    model = {key: copy.deepcopy(series) for key in
             ('position', 'velocity', 'acceleration', 'orientation', 'orientationRate')}
    model.update(timestamp=1_000_000_000, action={
        'desiredCurvature': .01, 'desiredAcceleration': 0., 'desiredVelocity': 10.})
    packet = {'schema': 'sidevision-shadow-context-v1', 'available': True,
              'vehicle_control_enabled': False, 'epoch': 'e', 'route_id': 'route-a',
              'frame_id': 7, 'timestamp_ns': 1_000_000_000, 'source_now_ns': 1_100_000_000,
              'source_valid': {key: True for key in
                               ('carState', 'roadCameraState', 'liveCalibration', 'modelV2')},
              'state': {'frame_id': 7, 'timestamp': 1_000_000_000, 'model': model,
                        'car': {'vEgo': 10., 'gasPressed': False, 'brakePressed': False}}}
    row = {'session': 's', 'route_id': 'route-a', 'source_frame_id': 7,
           'source_timestamp_eof_ns': 1_000_000_000,
           'perception_features': {'schema': FEATURE_SCHEMA, 'available': True,
                                   'vehicle_control_enabled': False, 'values': [0.] * 164}}
    return packet, row


class TrialTransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.packet, self.row = fixture()
        self.delay = 0
        self.requests = []
        self.responses = []
        self.started = asyncio.Event()
        self.release = None
        async def context(request):
            self.requests.append(request.query['frame_id'])
            self.started.set()
            if self.release is not None:
                await self.release.wait()
            await asyncio.sleep(self.delay)
            value = self.responses.pop(0) if self.responses else self.packet
            return web.json_response(value)
        app = web.Application()
        app.router.add_get('/api/sidevision/shadow_context', context)
        self.server = TestServer(app)
        await self.server.start_server()
        self.capture = TrialCapture({}, str(self.server.make_url('/')).rstrip('/'))
        self.capture.update_selection(selection())
        await self.capture.start()

    async def asyncTearDown(self):
        if self.release is not None:self.release.set()
        await self.capture.close()
        await self.server.close()

    def prefetch(self, frame=lambda: 7, session='s'):
        self.capture.prefetch(session, frame, time.monotonic() + .2)

    async def test_90ms_http_completes_during_processing(self):
        self.delay = .09
        self.prefetch()
        await self.started.wait()
        # Represents independent inference/association work, not a larger join.
        await asyncio.sleep(.11)
        began = time.monotonic()
        result = await self.capture.evaluate(self.row)
        self.assertTrue(result['available'], result)
        self.assertLess(time.monotonic() - began, .06)
        self.assertEqual(self.requests, ['7'])
        self.assertFalse(result['vehicle_control_enabled'])

    async def test_real_consume_overlaps_lookup_and_records_exact_context(self):
        self.delay = .09
        observer = Observer.__new__(Observer)
        observer.args = SimpleNamespace(max_fps=0)
        observer.stop = asyncio.Event()
        observer.frame_queue = asyncio.Queue(maxsize=1)
        observer.session_id = 's'
        observer.route_id, observer.source_segment_index = 'route-a', 3
        observer.started = time.monotonic()
        observer.counts = Counter()
        observer.processing, observer.local_latency = [], []
        observer.trial = self.capture
        observer.shadow, observer.shadow_error = None, None
        observer.gpu_allowed = lambda: True
        observer.limits_ok = lambda: True
        observer.transition = Mock()
        observer.sync = SimpleNamespace(frame_id=lambda *args: 7)
        observer.history = SimpleNamespace(associated=lambda *args: {
            'model_frame_id_exact': True,
            'roadCameraState': {'value': {'timestampEof': 1_000_000_000}}})
        processing = threading.Event()
        def process(*args):
            processing.set()
            time.sleep(.11)
            processing.clear()
            return {'processing_ms': 110., 'perception_features': self.row['perception_features']}, b'jpeg'
        observer.detector = SimpleNamespace(process=process)
        published, recorded = [], []
        observer.publish_preview = lambda record, jpeg: published.append(record.copy())
        loop = asyncio.get_running_loop()
        def record(row, *args):
            recorded.append(row)
            loop.call_soon_threadsafe(observer.stop.set)
            return []
        observer.recorder = SimpleNamespace(observe=record)
        observer.executor = ThreadPoolExecutor(max_workers=1)
        observer.frame_queue.put_nowait((object(), time.monotonic(), 's', 123))
        try:
            task = asyncio.create_task(observer.consume())
            await asyncio.wait_for(self.started.wait(), 1)
            self.assertTrue(processing.is_set(), 'Context request did not overlap inference')
            await asyncio.wait_for(task, 1)
        finally:
            observer.stop.set()
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            observer.executor.shutdown()
        self.assertEqual(observer.counts['processed'], 1)
        self.assertTrue(recorded[0]['trial_capture']['available'], recorded[0]['trial_capture'])
        self.assertTrue(published[0]['trial_capture']['available'])
        self.assertEqual(recorded[0]['source_frame_id'], 7)

    async def test_blocked_request_still_has_60ms_join_limit(self):
        self.release = asyncio.Event()
        self.prefetch()
        await self.started.wait()
        began = time.monotonic()
        result = await self.capture.evaluate(self.row)
        self.assertFalse(result['available'])
        self.assertEqual(result['reason'], 'TimeoutError')
        self.assertLess(time.monotonic() - began, .12)
        self.assertIsNone(self.capture.pending)

    async def test_sync_arriving_after_inference_starts_uses_exact_mapping(self):
        mapping = [None]
        self.prefetch(lambda: mapping[0])
        await asyncio.sleep(.02)
        self.assertEqual(self.requests, [])
        mapping[0] = 7
        await self.started.wait()
        self.assertTrue((await self.capture.evaluate(self.row))['available'])
        self.assertEqual(self.requests, ['7'])

    async def test_missing_cache_retries_same_frame_once(self):
        self.responses = [{'available': False, 'reason': 'exact_frame_unavailable'}]
        self.prefetch()
        await asyncio.sleep(.04)
        self.assertTrue((await self.capture.evaluate(self.row))['available'])
        self.assertEqual(self.requests, ['7', '7'])

    async def test_invalid_context_is_not_retried_or_repaired(self):
        self.packet = {'available': False, 'reason': 'invalid_source_message',
                       'schema': 'sidevision-shadow-context-v1', 'vehicle_control_enabled': False}
        self.prefetch()
        await self.capture.pending[1]
        result = await self.capture.evaluate(self.row)
        self.assertFalse(result['available'])
        self.assertEqual(result['reason'], 'context_invalid_source_message')
        self.assertEqual(self.requests, ['7'])

    async def test_mismatched_prefetch_is_not_attached_to_another_frame(self):
        self.prefetch(lambda: 8)
        await self.capture.pending[1]
        result = await self.capture.evaluate(self.row)
        self.assertFalse(result['available'])
        self.assertEqual(result['reason'], 'context_frame_mismatch')

    async def test_other_route_is_rejected(self):
        self.packet['route_id'] = 'route-b'
        self.prefetch()
        await self.capture.pending[1]
        result = await self.capture.evaluate(self.row)
        self.assertEqual(result['reason'], 'context_route_mismatch')
        self.assertFalse(result['available'])

    async def test_missing_route_cancels_request(self):
        self.release = asyncio.Event()
        self.prefetch()
        task = self.capture.pending[1]
        await self.started.wait()
        result = await self.capture.evaluate({**self.row, 'route_id': None})
        await asyncio.wait((task,), timeout=.5)
        self.assertFalse(result['available'])
        self.assertTrue(task.cancelled())

    async def test_new_session_does_not_consume_previous_context(self):
        self.prefetch(session='old')
        task = self.capture.pending[1]
        result = await self.capture.evaluate(self.row)
        await asyncio.wait((task,), timeout=.5)
        self.assertTrue(result['available'])
        self.assertTrue(task.cancelled())

    async def test_model_change_during_prefetch_rejects_result(self):
        self.prefetch()
        await self.started.wait()
        self.capture.update_selection(selection('n16'))
        result = await self.capture.evaluate(self.row)
        self.assertEqual(result['reason'], 'driving_model_active_selection_changed')
        self.assertFalse(result['available'])

    async def test_held_response_cannot_extend_700ms_freshness(self):
        self.packet['source_now_ns'] = 1_680_000_000
        self.prefetch()
        await self.capture.pending[1]
        self.capture.clock = lambda: time.monotonic() + .05
        result = await self.capture.evaluate(self.row)
        self.assertEqual(result['reason'], 'context_stale_or_future')
        self.assertFalse(result['available'])

    async def test_duplicate_context_is_still_rejected(self):
        self.prefetch()
        await self.capture.pending[1]
        self.assertTrue((await self.capture.evaluate(self.row))['available'])
        self.prefetch()
        await self.capture.pending[1]
        result = await self.capture.evaluate(self.row)
        self.assertEqual(result['reason'], 'duplicate_or_reordered_context')

    async def test_replacement_and_close_cancel_pending_work(self):
        self.release = asyncio.Event()
        self.prefetch()
        first = self.capture.pending[1]
        await self.started.wait()
        self.prefetch(lambda: 8)
        second = self.capture.pending[1]
        # Python 3.10 propagates wait_for cancellation over several loop turns.
        # wait observes completion without cancelling the task on our behalf.
        await asyncio.wait((first,), timeout=.5)
        self.assertTrue(first.cancelled())
        await self.capture.close()
        self.assertTrue(second.cancelled())


class RouteRefreshTests(unittest.IsolatedAsyncioTestCase):
    async def run_refresh(self, review):
        observer = Observer.__new__(Observer)
        observer.args = SimpleNamespace(endpoint='http://test', resident_socket=None, cooperative_schedule=None)
        observer.gpu_admission = Mock()
        observer.offroad_since = None
        observer.offroad_observations = 0
        observer.route_id, observer.source_segment_index = 'route-a', 3
        waiting, release = asyncio.Event(), asyncio.Event()
        class Response:
            status = 200
            def __init__(self, url):self.url = url
            async def __aenter__(self):return self
            async def __aexit__(self, *args):pass
            def raise_for_status(self):pass
            async def json(self):
                if self.url.endswith('review_status'):
                    waiting.set()
                    await release.wait()
                    if isinstance(review, Exception):raise review
                    return review
                return {'device': {'is_onroad': True, 'carrot_vision_enabled': False}}
        http = SimpleNamespace(get=lambda url, **kwargs: Response(url))
        task = asyncio.create_task(observer.runtime(http))
        await waiting.wait()
        try:
            self.assertEqual((observer.route_id, observer.source_segment_index), ('route-a', 3))
        finally:
            release.set()
            await task
        return observer

    async def test_route_is_not_erased_while_refresh_is_in_flight(self):
        observer = await self.run_refresh({'schema': 'sidevision-review-status-v1',
            'is_onroad': True, 'route_id': 'route-b', 'active_segment': 0})
        self.assertEqual((observer.route_id, observer.source_segment_index), ('route-b', 0))

    async def test_failed_refresh_clears_unknown_route_after_response(self):
        observer = await self.run_refresh(asyncio.TimeoutError())
        self.assertEqual((observer.route_id, observer.source_segment_index), (None, None))

    async def test_offroad_refresh_does_not_retain_previous_route(self):
        observer = await self.run_refresh({'schema': 'sidevision-review-status-v1', 'is_onroad': False})
        self.assertEqual((observer.route_id, observer.source_segment_index), (None, None))


class TrialSchedulingTests(unittest.IsolatedAsyncioTestCase):
    async def test_next_control_offer_is_independent_of_the_previous_trial_join(self):
        from .test_observer_shadow_logging import consume_frames
        from unittest.mock import patch
        first, release = asyncio.Event(), asyncio.Event()
        calls, saved, offered = [], [], []
        capture = TrialCapture({}, 'unused')
        capture.update_selection(selection())
        packet, row = fixture()

        async def lookup(fid):
            calls.append(fid)
            if fid == 100:
                first.set()
                await release.wait()
            result = copy.deepcopy(packet)
            stamp = 1_000_000_000 + (fid-100)*100_000_000
            result.update(frame_id=fid, timestamp_ns=stamp, source_now_ns=stamp+100_000_000)
            result['state'].update(frame_id=fid, timestamp=stamp)
            result['state']['model']['timestamp'] = stamp
            return result
        capture.request_context = lookup

        async def prepare(obj, _):
            obj.args.resident_socket = 'test'
            obj.shadow, obj.trial = None, capture
            obj.control_observations_active = lambda: True
            obj.session_id, obj.route_id = 's', 'route-a'
            obj.sync.source_timestamp = lambda fid, now: 1_000_000_000 + (fid-100)*100_000_000
            obj.detector.process = lambda *_: ({'processing_ms': 1., 'perception_features':row['perception_features']}, b'img')
            obj.recorder = SimpleNamespace(observe=lambda r, *_: saved.append(r), state={})
            obj.publish_preview = lambda *_: None
            async def offer(record, masks):
                offered.append(record['source_frame_id'])
                if len(offered) == 2:
                    release.set()
                    obj.stop.set()
            obj.offer_control_observation = offer
            async def next_frame():
                await first.wait()
                return object(), time.monotonic(), 's', 101
            obj.frame_queue.get = next_frame

        # Turn the short production deadline into a synchronization barrier:
        # only the second control offer can complete the first context query.
        with patch('tools.sidevision.trial_capture.JOIN_TIMEOUT_S', .4):
            obj, _, _, _ = await consume_frames(Observer.consume, on_ready=prepare)
        self.assertEqual(offered, [100, 101])
        self.assertEqual(calls, offered)
        self.assertEqual([r['trial_capture']['available'] for r in saved], [True, True])
        self.assertEqual([r['trial_capture']['source_frame_id'] for r in saved], offered)
        self.assertEqual([r['index'] for r in saved], [0, 1])
        self.assertIsNone(capture.pending)
        self.assertIsNone(obj.output_task)
        self.assertEqual(obj.detection_counts['frames'], 2)
        self.assertEqual(obj.detection_counts['last_frame_id'], 101)
