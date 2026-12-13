import asyncio
import json
import struct
import time
import unittest

from aiohttp import WSMsgType, web
from aiohttp.test_utils import TestClient, TestServer

from .test_wifi_view import frame
from .viewer_stream import WINDOW, VideoWindow, add_routes
from .wifi_view import Preview


def unpack(raw):
    size = struct.unpack('!I', raw[:4])[0]
    return json.loads(raw[4:4+size]), raw[4+size:]


class WindowTests(unittest.TestCase):
    def test_recover_after_spike_on_a_stable_longer_round_trip(self):
        window = VideoWindow()
        window.acknowledge(.4)
        for limit in (1, 2):
            for _ in range(7):
                window.acknowledge(.15)
                self.assertEqual(window.limit, limit)
            window.acknowledge(.15)
            self.assertEqual(window.limit, limit + 1)
        for _ in range(20):
            window.acknowledge(.36)
        self.assertEqual(window.limit, 1)

    def test_congestion_limits_only_the_slow_display_and_recovers_gradually(self):
        slow, other = VideoWindow(), VideoWindow()
        for seconds, expected in ((.093, 3), (.214, 2), (.341, 2), (.391, 1), (.247, 1), (.09, 1), (.08, 1),
                                  (.11, 2), (.08, 2), (.13, 2), (.07, 2), (.06, 2), (.08, 3), (.05, 3)):
            slow.acknowledge(seconds)
            self.assertEqual(slow.limit, expected)
            self.assertEqual(other.limit, WINDOW)


class StreamTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.preview = Preview()
        self.state = {'session': 'one', 'state': 'receiving'}
        app = web.Application()
        add_routes(app, self.preview, lambda: dict(self.state))
        self.client = TestClient(TestServer(app))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    def publish(self, index):
        self.preview.publish_video({'session': 'one', 'index': index, 'width': 960, 'height': 540,
                                    'received': time.monotonic()}, b'jpeg-' + str(index).encode())

    async def connect(self, mode='video'):
        ws = await self.client.ws_connect('/api/preview-stream?mode=' + mode)
        await ws.send_json({'ping': 123})
        clock = await ws.receive_json(timeout=1)
        self.assertEqual(clock['type'], 'clock')
        self.assertEqual(clock['echo'], 123)
        return ws

    async def next_frame(self, ws):
        while True:
            message = await ws.receive(timeout=1)
            if message.type == WSMsgType.BINARY:
                return unpack(message.data)
            self.assertEqual(message.type, WSMsgType.TEXT)

    async def test_binary_jpeg_and_http_compatibility(self):
        self.publish(1)
        ws = await self.connect()
        value, jpeg = await self.next_frame(ws)
        self.assertEqual(jpeg, b'jpeg-1')
        self.assertIsNone(value['frame']['jpeg'])
        self.assertEqual(value['frame']['index'], 1)
        self.assertTrue(value['fresh'])
        self.assertGreaterEqual(value['age_ms'], 0)
        self.assertEqual(self.preview.snapshot(self.state, 'video')['frame']['jpeg'], 'anBlZy0x')
        await ws.close()

    async def test_slow_client_window_is_bounded_and_resumes_latest_only(self):
        ws = await self.connect()
        sent = []
        for i in range(WINDOW):
            self.publish(i)
            value, _ = await self.next_frame(ws)
            sent.append(value)
        # No acknowledgement: only three frames may be in flight, even though
        # the shared producer continues publishing for other viewers.
        for i in range(3, 30):
            self.publish(i)
        await asyncio.sleep(.05)
        await ws.send_json({'ack': sent[0]['sequence']})
        value, jpeg = await self.next_frame(ws)
        self.assertEqual(value['frame']['index'], 29)
        self.assertEqual(jpeg, b'jpeg-29')
        await ws.close()

    async def test_display_sends_only_overlays_without_losing_live_data_or_changing_the_record(self):
        record = frame(received=time.monotonic())
        record.update(native_comparison={'available': True, 'path_pixels': [[2, 3]], 'published_track_request': {'x': 1},
                                         'native_action': {'desiredAcceleration': -.4}, 'driving_model': {'name': 'CD210'}},
                      cutin_observation={'session': 'one'}, road_layers={'lane': 'png'},
                      control_application={'diagnostics': 'x' * 50000}, shadow_decision={'debug': 'y' * 50000})
        self.preview.publish(record, b'full')
        ws = await self.connect('overlays&view=display')
        value, jpeg = await self.next_frame(ws)
        self.assertEqual(jpeg, b'')
        self.assertNotIn('trial_capture', value)
        self.assertNotIn('sampled_ms', value)
        self.assertLessEqual(value['sent_ms'], self.preview.clock()*1000)
        self.assertLess(len(json.dumps(value)), 2000)
        shown = value['frame']
        for k in ('detections', 'road_layers', 'cutin_observation', 'processing_ms', 'receive_to_result_ms'):
            self.assertEqual(shown[k], record[k])
        for k in ('available', 'path_pixels', 'native_action', 'driving_model'):
            self.assertEqual(shown['native_comparison'][k], record['native_comparison'][k])
        self.assertNotIn('published_track_request', shown['native_comparison'])
        for k in ('control_application', 'native_comparison', 'shadow_decision'):
            self.assertEqual(self.preview.frame[k], record[k])
        await ws.close()

    async def test_overlay_has_no_jpeg_and_keeps_frame_identity(self):
        self.preview.publish(frame(received=time.monotonic()), b'full-size-recording')
        ws = await self.connect('overlays')
        value, jpeg = await self.next_frame(ws)
        self.assertEqual(jpeg, b'')
        self.assertIsNone(value['frame']['jpeg'])
        self.assertEqual(value['frame']['source_frame_id'], 18)
        self.assertEqual(value['frame']['detections'][0]['label'], 'car')
        await ws.close()

    async def test_new_session_cannot_send_old_image(self):
        self.publish(1)
        self.state['session'] = 'two'
        ws = await self.connect()
        value = await ws.receive_json(timeout=1)
        self.assertEqual(value['type'], 'status')
        self.assertFalse(value['fresh'])
        await ws.close()

    async def test_invalid_ack_cannot_expand_window(self):
        ws = await self.connect()
        await ws.send_json({'ack': 999})
        while True:
            message = await ws.receive(timeout=1)
            if message.type in (WSMsgType.CLOSE, WSMsgType.CLOSED):
                break
            self.assertEqual(message.type, WSMsgType.TEXT)

    async def test_other_viewer_is_not_blocked_by_slow_client(self):
        slow = await self.connect()
        fast = await self.connect()
        for i in range(8):
            self.publish(i)
            value, _ = await self.next_frame(fast)
            await fast.send_json({'ack': value['sequence']})
            self.assertEqual(value['frame']['index'], i)
        await slow.close()
        await fast.close()

    async def test_cross_origin_and_unknown_mode_rejected(self):
        response = await self.client.get('/api/preview-stream?mode=video', headers={'Origin': 'https://elsewhere.example'})
        self.assertEqual(response.status, 403)
        response = await self.client.get('/api/preview-stream?mode=control')
        self.assertEqual(response.status, 400)


if __name__ == '__main__':
    unittest.main()
