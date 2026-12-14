"""Preview tests use synthetic in-memory frames and loopback HTTP only."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from aiohttp.test_utils import TestClient, TestServer

from tools.sidevision.wifi_view import Preview, application, settings_root


class BackupApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_start_requires_an_explicit_same_origin_post_and_no_path(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from .storage_policy import configuration
        with TemporaryDirectory() as tmp, patch('tools.sidevision.usb_activity.manual_backup') as job:
            root=Path(tmp);spool=root/'candidates';spool.mkdir()
            app=application(Preview(),lambda:{'state':'camera_waiting'},root)
            async with TestClient(TestServer(app)) as client:
                origin={'Origin':str(client.make_url('/')).rstrip('/')}
                url='/api/usb-backup'
                self.assertEqual((await client.post(url,json={'action':'start'})).status,403)
                self.assertEqual((await client.get(url)).status,405)
                self.assertEqual((await client.post(url,json={'action':'start','path':'other'},headers=origin)).status,400)
                job.assert_not_called()
                job.return_value={'state':'idle'}
                self.assertEqual((await (await client.get('/api/storage?backup=1')).json())['backup'],job.return_value)
                job.assert_called_once_with(spool)
                for reply,code in [({'state':'running','started':True},202),({'state':'running','started':False},409),({'state':'unavailable'},503)]:
                    job.reset_mock();job.return_value=reply
                    self.assertEqual((await client.post(url,json={'action':'start'},headers=origin)).status,code)
                    job.assert_called_once_with(spool,start=True)
                job.reset_mock()
                self.assertEqual((await client.post('/api/storage',json={'delete_oldest':False},headers=origin)).status,400)
                self.assertEqual((await client.post('/api/storage',json={'delete_after_usb':True},headers=origin)).status,200)
                self.assertTrue(configuration(spool)['delete_after_usb'])
                job.assert_not_called()


def frame(session='one', index=1, received=10.0):
    return {'session': session, 'index': index, 'width': 100, 'height': 60,
            'received_monotonic_s': received, 'detections': [
                {'box': [1, 2, 50, 55], 'label': 'car', 'confidence': .9}],
            'processing_ms': 20., 'receive_to_result_ms': 40., 'source_frame_id': 18}


class PreviewTests(unittest.TestCase):
    def test_versioned_models_keep_original_settings_root(self):
        root=Path('/installation')
        args=SimpleNamespace(engine=root/'model-releases/v2/yolo26s-fp16.plan',installation_root=root)
        self.assertEqual(settings_root(args),root)
        self.assertEqual(settings_root(SimpleNamespace(engine=root/'models/engine')),root)

    def setUp(self):
        self.now = 10.
        self.preview = Preview(lambda: self.now)
        self.state = {'state': 'receiving', 'session': 'one'}

    def test_fresh_jpeg_and_boxes_are_one_frame(self):
        self.preview.publish(frame(), b'jpeg-one')
        value = self.preview.snapshot(self.state)
        self.assertTrue(value['fresh'])
        self.assertEqual(value['frame']['jpeg'], 'anBlZy1vbmU=')
        self.assertEqual(value['frame']['source_frame_id'], 18)
        self.assertEqual(value['frame']['detections'][0]['box'], [1, 2, 50, 55])

    def test_stale_or_changed_session_removes_image_and_boxes(self):
        self.preview.publish(frame(), b'jpeg')
        for state in ({'state': 'camera_waiting', 'session': 'one'},
                      {'state': 'receiving', 'session': 'two'},
                      {'state': 'receiving', 'session': None}):
            self.assertIsNone(self.preview.snapshot(state)['frame'])
        self.now += .76
        self.assertFalse(self.preview.snapshot(self.state)['fresh'])

    def test_latest_only_rate_and_size_are_bounded(self):
        self.preview.publish(frame(), b'first')
        self.now += .1
        self.preview.publish(frame(index=2), b'second')
        self.assertEqual(self.preview.frame['index'], 2)
        self.now += .3
        self.preview.publish(frame(index=3), b'third')
        self.assertEqual(self.preview.frame['index'], 3)
        self.now += .4
        self.preview.publish(frame(index=4), b'x' * (2 * 1024 * 1024 + 1))
        self.assertIsNone(self.preview.frame)

    def test_no_objects_is_a_fresh_valid_frame(self):
        empty = frame()
        empty['detections'] = []
        self.preview.publish(empty, b'jpeg')
        value = self.preview.snapshot(self.state)
        self.assertTrue(value['fresh'])
        self.assertEqual(value['frame']['detections'], [])

class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.preview = Preview(lambda: 10.)
        self.preview.publish(frame(), b'jpeg')
        self.client = TestClient(TestServer(application(
            self.preview, lambda: {'state': 'receiving', 'session': 'one'})))
        await self.client.start_server()

    async def asyncTearDown(self):
        await self.client.close()

    async def test_direct_page_and_api_without_credentials(self):
        page = await self.client.get('/')
        self.assertEqual(page.status, 200)
        self.assertIn('젯슨 객체인식', await page.text())
        self.assertNotIn('id="login"', await page.text())
        self.assertNotIn('type="password"', await page.text())
        self.assertEqual(page.headers['Cache-Control'], 'no-store')
        for value in ('', 'Bearer obsolete-code', 'Bearer 가나다'):
            response = await self.client.get('/api/frame', headers={'Authorization': value})
            self.assertEqual(response.status, 200)
            self.assertTrue((await response.json())['fresh'])
        response = await self.client.get('/api/frame')
        self.assertEqual(response.status, 200)
        self.assertTrue((await response.json())['fresh'])
        self.assertNotIn('Access-Control-Allow-Origin', response.headers)

    async def test_compact_http_fallback_keeps_frame_identity_and_uses_snapshot_time(self):
        self.preview.publish_video({'session':'one', 'index':'video-4', 'received':9.8,
                                    'width':96, 'height':54, 'source_fps':15}, b'frame')
        for mode in ('video', 'overlays'):
            reply = await self.client.get('/api/frame?view=display&mode='+mode)
            value = await reply.json()
            self.assertEqual(value['sampled_ms'], 10000)
            self.assertNotIn('hardware', value)
            self.assertNotIn('trial_capture', value)
            self.assertEqual(value['frame']['session'], 'one')
            if mode == 'video':
                self.assertEqual(value['frame']['jpeg'], 'ZnJhbWU=')
                self.assertEqual(value['age_ms'], 200)
            else:
                self.assertNotIn('jpeg', value['frame'])
                self.assertEqual(value['frame']['detections'][0]['label'], 'car')
        full = await (await self.client.get('/api/frame?mode=overlays')).json()
        self.assertIn('hardware', full)
        self.assertIn('control_application', full['frame'])
        self.preview.clock = lambda: 11.
        expired = await (await self.client.get('/api/frame?view=display&mode=overlays')).json()
        self.assertIsNone(expired['frame'])
        self.assertFalse(expired['fresh'])

    async def test_stream_and_http_display_skip_drive_history_but_keep_session_checks(self):
        calls = []
        state = dict(state='receiving', session='one', simulation=False)
        def full():
            calls.append(1)
            return dict(state, reason='complete diagnostics')
        self.preview.publish_video(dict(session='one', index=1, received=10., width=100, height=60), b'video')
        app = application(self.preview, full, display_status=lambda: dict(state))
        async with TestClient(TestServer(app)) as client:
            for mode in ('overlays', 'video'):
                query = '?view=display&mode='+mode
                self.assertTrue((await (await client.get('/api/frame'+query)).json())['fresh'])
                async with client.ws_connect('/api/preview-stream'+query) as ws:
                    await ws.send_json({'ping':1})
                    self.assertEqual((await ws.receive_json())['type'], 'clock')
                    self.assertTrue(await ws.receive_bytes(timeout=1))
            state['session'] = 'two'
            self.assertFalse((await (await client.get('/api/frame'+query)).json())['fresh'])
            self.assertEqual(calls, [])
            self.assertEqual((await (await client.get('/api/preview-status')).json())['reason'], 'complete diagnostics')
            self.assertEqual(calls, [1])

    async def test_multiple_clients_read_same_frame(self):
        for _ in range(3):
            response = await self.client.get('/api/frame')
            self.assertEqual((await response.json())['frame']['index'], 1)

    async def test_no_control_or_arbitrary_file_routes(self):
        response = await self.client.post('/api/frame', json={'control': 'start'})
        self.assertEqual(response.status, 405)
        response = await self.client.get('/wifi-view.json')
        self.assertEqual(response.status, 404)


if __name__ == '__main__':
    unittest.main()
