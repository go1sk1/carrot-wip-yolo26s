"""The traffic signal panel consumes preview images only and never commands a vehicle."""
import base64
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock

import cv2
import numpy as np
from aiohttp.test_utils import TestClient, TestServer

from . import signal_worker as worker
from .signal_preview import SignalPreview
from .wifi_view import Preview, application


class CandidateTests(unittest.TestCase):
    def setUp(self):
        self.output = np.zeros((8, 8400), dtype=np.float32)
        self.image = np.zeros((600, 960, 3), dtype=np.uint8)

    def detect(self):
        def predict(tile):
            self.assertEqual(tile.shape, (640, 640, 3))
            return self.output
        return worker.recognize(cv2.imencode('.jpg', self.image)[1].tobytes(), predict)

    def test_no_lamp_without_pixels_or_confident_candidate(self):
        self.assertEqual(worker.recognize(b'bad jpeg', None), {'state': 'waiting'})
        self.assertEqual(self.detect(), {'state': 'empty'})
        self.output[:, 0] = [320, 210, 60, 28, 0, .44, 0, 0]
        self.assertEqual(self.detect(), {'state': 'empty'})
        self.output[:, 0] = [320, 610, 60, 28, 0, .94, 0, 0]
        self.assertEqual(self.detect(), {'state': 'empty'})

    def test_verified_output_order_and_matched_crop(self):
        for i, kind in enumerate(('red', 'green', 'yellow', 'left')):
            self.output[:, 0] = [320, 210, 60, 28, 0, 0, 0, 0]
            self.output[i + 4, 0] = .81
            result = self.detect()
            self.assertEqual((result['state'], result['kind'], result['score']), ('candidate', kind, .81))
            image = cv2.imdecode(np.frombuffer(base64.b64decode(result['jpeg']), np.uint8), 1)
            self.assertEqual(image.shape, (240, 384, 3))
            x, y, w, h = result['box']
            self.assertAlmostEqual(x + w / 2, .5, delta=.01)
            self.assertAlmostEqual(y + h / 2, .5, delta=.01)

    def test_conflicting_colours_or_obvious_red_withhold_lamp_and_score(self):
        self.output[:, 0] = [250, 200, 70, 22, 0, 0, .88, 0]
        self.output[:, 1] = [400, 200, 66, 21, .8, 0, 0, 0]
        self.assertEqual(set(self.detect()), {'state', 'box', 'jpeg'})
        self.output[:, 1] = 0
        self.image[121:155, 397:455, 2] = 245
        outcome = self.detect()
        self.assertEqual(outcome['state'], 'uncertain')
        self.assertNotIn('kind', outcome)
        self.assertNotIn('score', outcome)
        self.output[1, 1] = np.nan
        self.assertEqual(self.detect(), {'state': 'uncertain'})

    def test_untrusted_engine_is_never_loaded(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d, worker.ENGINE)
            target.write_bytes(b'untrusted')
            with self.assertRaises(ValueError):
                worker.engine_bytes(d)
            with target.open('wb') as f:
                f.truncate(worker.ENGINE_BYTES)
            with self.assertRaisesRegex(ValueError, 'digest'):
                worker.engine_bytes(d)


class ViewerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.now = 1.
        self.preview = Preview(lambda: self.now)
        self.state = {'session': 'A', 'state': 'receiving'}
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.signal = SignalPreview(self.preview, lambda: self.state, directory.name)
        self.signal.directory.mkdir()
        (self.signal.directory / worker.ENGINE).touch()
        self.signal.infer = AsyncMock(return_value={'state': 'candidate', 'kind': 'red'})
        self.addAsyncCleanup(self.signal.close, None)

    def video(self, index=1):
        self.preview.publish_video({'session': self.state['session'], 'index': index, 'received': self.now}, b'jpg')

    async def test_resident_only_one_timer_and_one_attempt_even_when_deferred(self):
        from unittest.mock import Mock
        scheduling = self.signal
        worker = scheduling.resident = Mock(signal_ready=True)
        worker.phase_anchor.return_value = 1.
        worker.preview_signal.return_value = None
        self.video()
        scheduling.snapshot()
        timer = scheduling.wake
        self.assertIsNotNone(timer)
        for _ in range(10):
            scheduling.snapshot()
            self.assertIs(scheduling.wake,timer)
        timer.cancel()
        self.now = 1.210
        self.video(2)
        scheduling.tick(1.2)
        await scheduling.task
        worker.preview_signal.assert_called_once_with(b'jpg', self.now)
        self.assertEqual((scheduling.completed,scheduling.deferred),(0,1))
        scheduling.infer.assert_not_called()
        scheduling.snapshot()
        worker.preview_signal.return_value = dict(state='empty')
        scheduling.wake.cancel()
        self.now = 1.460
        self.video(3)
        scheduling.tick(1.45)
        await scheduling.task
        self.assertEqual(scheduling.snapshot()['index'],3)
        self.assertEqual(scheduling.completed,1)
        await scheduling.close(None)
        self.assertIsNone(scheduling.wake)

    async def test_single_task_across_viewers_no_backlog_no_recording_fallback(self):
        self.assertEqual(self.signal.snapshot(), {'state': 'waiting'})
        self.video()
        for _ in range(10):
            self.assertEqual(self.signal.snapshot(), {'state': 'preparing'})
        await self.signal.task
        self.assertEqual(self.signal.snapshot()['index'], 1)
        self.now += .1
        self.video(2)
        self.assertEqual(self.signal.snapshot()['index'], 1)
        self.now += .18
        self.video(3)
        self.signal.snapshot()
        await self.signal.task
        self.assertEqual(self.signal.snapshot()['index'], 3)
        self.assertEqual(self.signal.infer.await_count, 2)
        self.assertEqual(self.preview.last_requested, 0)

    async def test_expiry_disconnect_session_switch_and_simulation(self):
        self.video()
        self.signal.snapshot()
        await self.signal.task
        self.assertEqual(self.signal.snapshot()['kind'], 'red')
        self.now += .75
        self.assertEqual(self.signal.snapshot(), {'state': 'waiting'})
        self.video(2)
        self.signal.snapshot()
        self.state['session'] = 'B'
        await self.signal.task
        self.assertEqual(self.signal.snapshot(), {'state': 'waiting'})
        self.video(3)
        self.state['simulation'] = True
        self.assertEqual(self.signal.snapshot(), {'state': 'waiting'})
        self.state.update(simulation=False, state='camera_waiting')
        self.assertEqual(self.signal.snapshot(), {'state': 'waiting'})

    async def test_failed_engine_has_backoff_and_does_not_change_main_video(self):
        self.video()
        self.signal.infer.side_effect = RuntimeError('device missing')
        self.signal.snapshot()
        with self.assertLogs(level='WARNING'):
            await self.signal.task
        self.assertEqual(self.signal.snapshot(), {'state': 'unavailable'})
        self.assertEqual(self.preview.video_jpeg, b'jpg')
        self.assertEqual(self.preview.video['index'], 1)
        self.signal.infer.assert_awaited_once()

    async def test_read_only_route_and_unprovisioned_device(self):
        async with TestClient(TestServer(application(self.preview, lambda: self.state))) as client:
            url = '/api/traffic-signal'
            self.assertEqual((await client.get(url)).status, 403)
            self.assertEqual((await client.post(url)).status, 405)
            headers = {'X-Viewer-Signal': '1'}
            reply = await client.get(url, headers=headers)
            self.assertEqual(await reply.json(), {'state': 'waiting'})
            self.assertEqual(reply.headers['Cache-Control'], 'no-store')
            self.video()
            self.assertEqual(await (await client.get(url, headers=headers)).json(), {'state': 'unavailable'})
