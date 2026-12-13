import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from aiohttp.test_utils import TestClient, TestServer
from tools.sidevision.viewer_diagnostics import snapshot, resident_runtime
from tools.sidevision.wifi_view import Preview, application


def observer(**changes):
    schedule={'updated':10.,'enabled':True,'busy':False,'frames':42,
              'last_wait_ms':.2,'max_wait_ms':.5,'timeouts':0,'private_field':'must not be returned'}
    scheduler=SimpleNamespace(read_state=lambda:schedule,
        snapshot=Mock(side_effect=AssertionError('Do not reopen GPU locks')),
        run=Mock(side_effect=AssertionError('Do not run inference')))
    result=SimpleNamespace(args=SimpleNamespace(cooperative_schedule='/run/carrot-jetlink'),
        detector=SimpleNamespace(cooperative_prepared=True,scheduler=scheduler),
        state='driving_model_priority',reason='legacy ambiguous message',preparation_error=None,
        started=1.,last_frame_at=None,counts={'received':10,'processed':4,'gpu_deferred':2})
    for key,value in changes.items():setattr(result,key,value)
    return result,schedule


class DiagnosticsTests(unittest.TestCase):
    def test_camera_counts_and_reclaim_survive_without_archives_and_do_not_cross_sessions(self):
        counts=dict(session='s',frames=12,objects=30,vehicles=17,with_objects=8,last_frame_id=34)
        state=dict(state='storage_reclaim_pending',frames_saved=0,frames_dropped=4,
                   required_bytes=100,free_bytes=80,reserve_bytes=50,last_archive='private path')
        obj,_=observer(session_id='s',detection_counts=counts,recorder=SimpleNamespace(state=state))
        result=snapshot(obj,lambda:10.)
        self.assertEqual(result['camera_detections'],counts)
        self.assertEqual(result['recording']['frames_dropped'],4)
        self.assertNotIn('last_archive',result['recording'])
        obj.session_id='other'
        self.assertIsNone(snapshot(obj,lambda:10.)['camera_detections'])

    def test_loaded_worker_version_not_selected_pointer_is_reported(self):
        detector=SimpleNamespace(worker_pid=1572)
        with patch('tools.sidevision.viewer_diagnostics.runtime_revision',return_value='2026.12.11.13'), \
             patch('tools.sidevision.viewer_diagnostics.os.readlink',return_value='/run/carrot-data/sidevision-learning/app-updater/releases/2026.12.11.4'):
            value=resident_runtime(detector)
            self.assertTrue(value['restart_required'])
            self.assertEqual(value['running_revision'],'2026.12.11.4')
            detector.worker_revision='2026.12.11.13'
            self.assertFalse(resident_runtime(detector)['restart_required'])
        with patch('tools.sidevision.viewer_diagnostics.os.readlink',side_effect=FileNotFoundError):
            detector.worker_revision=None
            self.assertIsNone(resident_runtime(detector)['running_revision'])

    def test_completed_then_cooldown_is_distinct_from_preparation(self):
        obj,schedule=observer();schedule.update(enabled=False,timeouts=3,max_wait_ms=12.1)
        result=snapshot(obj,lambda:10.1)
        self.assertEqual(result['wait_code'],'primary_cooldown')
        self.assertTrue(result['cooperative_prepared'])
        self.assertEqual(result['counts']['processed'],4)
        self.assertEqual(result['scheduler']['timeouts'],3)
        obj.detector.scheduler.snapshot.assert_not_called();obj.detector.scheduler.run.assert_not_called()

    def test_preparation_missing_and_error_are_separate(self):
        obj,_=observer();obj.detector.cooperative_prepared=False
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'needs_initial_preparation')
        obj.preparation_error='failed to deserialize'
        value=snapshot(obj,lambda:10.1)
        self.assertEqual(value['wait_code'],'preparation_failed')
        self.assertEqual(value['preparation_error'],'failed to deserialize')

    def test_no_cooperative_configuration_is_explicit(self):
        obj,_=observer();obj.args.cooperative_schedule=None
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'cooperative_not_configured')

    def test_missing_stale_future_and_enabled_schedule_are_distinct(self):
        obj,schedule=observer()
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'gpu_window_wait')
        for now in (9.,13.):
            self.assertEqual(snapshot(obj,lambda:now)['wait_code'],'scheduler_stale')
        schedule.clear()
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'scheduler_unavailable')

    def test_read_failure_is_bounded_and_does_not_change_state(self):
        obj,_=observer();obj.detector.scheduler.read_state=Mock(side_effect=OSError('missing'))
        result=snapshot(obj,lambda:10.1)
        self.assertEqual(result['wait_code'],'scheduler_unavailable')
        self.assertEqual(obj.state,'driving_model_priority')
        self.assertTrue(obj.detector.cooperative_prepared)

    def test_offroad_camera_waiting_not_misdiagnosed_as_gpu_failure(self):
        obj,schedule=observer(state='camera_waiting');schedule['enabled']=False
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'camera_waiting')

    def test_connected_no_video_distinguishes_legacy_native_from_camera_timeout(self):
        road = {'usb_supported':False}
        obj,_ = observer(state='camera_waiting',runtime_diagnostics={'is_onroad':True},
                         video_diagnostics={'connection':'connected','road':road})
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'camera_update_needed')
        road.update(usb_supported=True,usb_attempts=1)
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'camera_recovery')
        road['usb_error']='camera_timeout'
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'camera_source_missing')
        obj.runtime_diagnostics['is_onroad']=False
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'camera_waiting')

    def test_receiving_does_not_claim_error_from_instantaneous_busy_flag(self):
        obj,schedule=observer(state='receiving');schedule['busy']=True
        self.assertEqual(snapshot(obj,lambda:10.1)['wait_code'],'receiving')

    def test_handoff_counters_are_read_only_and_missing_on_older_hosts(self):
        obj, state = observer()
        self.assertIsNone(snapshot(obj,lambda:10.)['scheduler']['handoffs'])
        state.update(host_revision='../../other',handoff_status='arbitrary')
        invalid = snapshot(obj,lambda:10.)['scheduler']
        self.assertIsNone(invalid['host_revision'])
        self.assertIsNone(invalid['handoff_status'])
        measured = dict(handoffs=42,stream_deferrals=3,handoff_errors=1,last_reply_overlap_ms=1.37,
                        host_revision='2026.12.14.14',handoff_status='verified',probe_frames=55)
        state.update(measured)
        result=snapshot(obj,lambda:10.)['scheduler']
        self.assertEqual({k:result[k] for k in measured},measured)
        self.assertNotIn('private_field',result)

    def test_output_whitelist_and_nonfinite_values(self):
        obj,schedule=observer();schedule['last_wait_ms']=float('nan')
        obj.counts['received']=float('inf');obj.preparation_error='x'*999
        result=snapshot(obj,lambda:10.1)
        raw=json.dumps(result,allow_nan=False)
        self.assertLess(len(raw),4096);self.assertNotIn('private_field',raw)
        self.assertIsNone(result['scheduler']['last_wait_ms'])
        self.assertIsNone(result['counts']['received'])
        self.assertEqual(len(result['preparation_error']),250)


class DiagnosticsHttpTests(unittest.IsolatedAsyncioTestCase):
    async def test_camera_wait_reports_packets_without_private_peer_details(self):
        from tools.sidevision.live import video_connection_snapshot
        peer=SimpleNamespace(connectionState='connected',iceConnectionState='completed',getStats=AsyncMock(return_value={
            'video':SimpleNamespace(type='inbound-rtp',kind='video',packetsReceived=123,packetsLost=4,remoteAddress='private'),
            'audio':SimpleNamespace(type='inbound-rtp',kind='audio',packetsReceived=99,packetsLost=0)}))
        self.obj.video_diagnostics=await video_connection_snapshot(peer)
        result=snapshot(self.obj,lambda:10.1)['video_connection']
        self.assertEqual(result['packets_received'],123)
        self.assertEqual(result['packets_lost'],4)
        self.assertNotIn('private',json.dumps(result))
        peer.getStats.side_effect=TimeoutError
        self.assertTrue((await video_connection_snapshot(peer))['stats_unavailable'])

    async def asyncSetUp(self):
        self.obj,_=observer()
        self.client=TestClient(TestServer(application(Preview(),
            lambda:{'state':'driving_model_priority','session':None,'reason':'specific reason'},
            diagnostics=lambda:snapshot(self.obj,lambda:10.1))))
        await self.client.start_server()

    async def asyncTearDown(self):await self.client.close()

    async def test_phone_diagnostic_is_read_only_no_store(self):
        response=await self.client.get('/api/diagnostics')
        value=await response.json()
        self.assertEqual(response.status,200);self.assertTrue(value['read_only'])
        self.assertEqual(response.headers['Cache-Control'],'no-store')
        response=await self.client.post('/api/diagnostics',json={'action':'restart'})
        self.assertEqual(response.status,405)
        response=await self.client.get('/etc/passwd');self.assertEqual(response.status,404)

    async def test_reason_reaches_frame_api_without_stale_image(self):
        response=await self.client.get('/api/frame');value=await response.json()
        self.assertEqual(value['reason'],'specific reason');self.assertIsNone(value['frame'])
        page=await self.client.get('/');html=await page.text()
        self.assertIn('인식 대기 원인 · 진단 정보',html)
        self.assertIn("$('diagnosticText').textContent",html)

    async def test_bounded_health_reply_keeps_real_version_and_newest_failure(self):
        status={'recent_deliveries':[{'source_frame_id':i,'data':'x'*3900} for i in range(20)],
                'last_failure':{'reason':'source_timestamp_mismatch'}}
        bridge=SimpleNamespace(status=lambda:status,input_diagnostics=lambda:{'samples':120})
        with patch('tools.sidevision.track_ui.add_routes'):
            app=application(Preview(),lambda:{},diagnostics=lambda:{'viewer_revision':'v','resident':{'running_revision':'old'}},track_bridge=bridge)
        async with TestClient(TestServer(app)) as client:
            body=await (await client.get('/api/diagnostics')).read()
            self.assertLess(len(body),65536)
            data=json.loads(body)
            self.assertTrue(data['history_trimmed'])
            self.assertEqual(data['resident']['running_revision'],'old')
            self.assertEqual(data['track']['recent_deliveries'][-1]['source_frame_id'],19)
            self.assertEqual(data['track']['last_failure']['reason'],'source_timestamp_mismatch')
            self.assertEqual(data['track']['input_diagnostics']['samples'],120)
            self.assertEqual(len(status['recent_deliveries']),20)

    async def test_current_strength_and_history_survive_report_export_without_binding(self):
        from .github_diagnostics import bundle, observation_summary
        import tempfile
        basic=dict(steering=0,curve=0,cutin=0)
        choice=dict(basic,steering=1,curve=-1)
        status=dict(saved=choice,session=basic,binding='not-for-logs',editable=True)
        event=dict(event='saved',saved=choice,session=basic)
        bridge=SimpleNamespace(status=lambda:dict(strength=status),strength_diagnostics=lambda:dict(history=[event]))
        with patch('tools.sidevision.track_ui.add_routes'):
            app=application(Preview(),lambda:{},diagnostics=lambda:{},track_bridge=bridge)
        async with TestClient(TestServer(app)) as client:
            snap=await (await client.get('/api/diagnostics')).json()
            with tempfile.TemporaryDirectory() as folder:
                raw=bundle(folder,snap,'b'*32)
            self.assertNotIn(b'not-for-logs',raw)
            self.assertEqual(json.loads(raw)['diagnostics']['track']['strength'],
                             dict(history=[event],confirmed=True,saved=choice,session=basic))
        large=observation_summary(dict(track_session=dict(strength=status,other='x'*9600),index=1))
        self.assertEqual(large['track_strength'],dict(saved=choice,session=basic))
        self.assertNotIn('not-for-logs',str(large))

    async def test_report_snapshot_includes_actual_rejection_and_counters(self):
        status={'last_delivery':{'accepted':False,'reason':'invalid_calibration','source_age_ms':183},
                'sent':12,'rejected':6,'application':{'input':{'reason':'invalid_calibration'}}}
        bridge=SimpleNamespace(status=lambda:status)
        # Route registration requires these methods, but a diagnostic GET never calls them.
        bridge.command=Mock(side_effect=AssertionError('read-only'))
        with patch('tools.sidevision.track_ui.add_routes'):
            app=application(Preview(),lambda:{},diagnostics=lambda:{'read_only':True},track_bridge=bridge)
        async with TestClient(TestServer(app)) as client:
            value=await (await client.get('/api/diagnostics')).json()
            self.assertEqual(value['track'],status)
            bridge.command.assert_not_called()


if __name__=='__main__':unittest.main()
