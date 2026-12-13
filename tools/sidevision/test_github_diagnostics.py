import asyncio
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from .github_diagnostics import Reports, Intake, IntakeError, REPOSITORY, bundle, add_routes, atomic


class FakeIntake:
    def __init__(self): self.calls = []; self.fail = False; self.wrong = False
    async def submit(self, raw, digest):
        self.calls.append((raw, digest))
        if self.fail: self.fail = False; raise TimeoutError()
        return {'ok': True, 'schema': 12, 'id': 'bad' if self.wrong else digest, 'sha256': digest,
                'repository': REPOSITORY, 'number': 123, 'receipt': 'JS-123',
                'issue_url': 'https://github.com/' + REPOSITORY + '/issues/123',
                'file_url': 'https://github.com/' + REPOSITORY + '/blob/main/diagnostic-reports/test.json'}


class ReportTests(unittest.IsolatedAsyncioTestCase):
    async def test_archives_are_matched_against_live_camera_not_the_track_epoch(self):
        with tempfile.TemporaryDirectory() as root:
            records=[{'manifest':{'session':s}} for s in ('current','earlier')]+[{'read_error':'bad ZIP'}]
            with patch('tools.sidevision.github_diagnostics.trial_records',return_value={'records': records}):
                status={'camera_detections':{'session':'current'}, 'track':{'session_id':'earlier'}}
                doc=json.loads(bundle(root,status,'a'*32))
            self.assertEqual([r['current_camera_session'] for r in doc['driving_model_trials']['records']],[True,False,False])

    async def test_comma_faults_survive_disconnect_and_report_without_hud_text(self):
        from .track_bridge import CommaLog
        from .wifi_view import application, Preview
        from types import SimpleNamespace
        import time
        log = CommaLog()
        now = time.monotonic()
        log.cores.add(dict(device_mono_ns=910, comma_cpu_per_core_percent=[89, 100, 97, 78],
                           comma_cpu_temp_c=[55, 56], location='private content'), now-1.)
        common = dict(fresh=True,valid=True,age_ms=10)
        remote = dict(comma_status=dict(
            selfdrive=dict(common,state='softDisabling',alert_type='commIssue/softDisable',
                           alert_status='critical',active=True,enabled=True,alertText2='private content'),
            events=dict(common,codes=['canError/immediateDisable','private content']),
            can=dict(common,can_valid=False,timeout=True),
            pose=dict(common,inputs_ok=True,sensors_ok=True,posenet_ok=True,position='private content'),
            odometry=dict(common,frame_id=300),
            recent_events=[dict(mono_ns=968,age_ms=42,codes=['commIssue/softDisable',
                                  'locationdTemporaryError/softDisable','private content'])],
            recent_can_faults=[dict(source='radarState',valid=False,age_ms=70,radar_can_error=True,
                                    mono_ns=888,extra='private content')],
            recent_pose_faults=[dict(source='odometry',valid=False,age_ms=50,frame_id=299,mono_ns=900,
                                     model_ms=34,previous_model_ms=55,model_drop_percent=.49,other='private content'),
                                dict(source='pose',valid=True,age_ms=45,inputs_ok=False,mono_ns=950)],
            recent_handoffs=[dict(age_ms=30,critical=True,disabled=True,alert_type='controlsMismatch/immediateDisable')]))
        log.update(remote, now-1)
        self.assertIsNone(log.update(remote,now-.8))
        log.update({},now-.5,TimeoutError('private content'))
        track = SimpleNamespace(status=lambda:dict(supported=True),comma_log=log)
        app = application(Preview(),lambda:{},diagnostics=lambda:dict(comma=dict(is_onroad=True)),track_bridge=track)
        async with TestClient(TestServer(app)) as client:
            response = await client.get('/api/diagnostics')
            self.assertEqual(response.status,200)
            sample = await response.json()
            self.assertTrue(sample['comma']['is_onroad'])
            with tempfile.TemporaryDirectory() as temp:
                raw = bundle(Path(temp), sample, 'b'*32)
        self.assertNotIn(b'private content',raw)
        status = json.loads(raw)['diagnostics']['comma']['status']
        self.assertFalse(status['connected'] or status['selfdrive']['fresh'])
        self.assertTrue(status['can']['timeout'])
        self.assertTrue(status['pose']['inputs_ok'])
        self.assertFalse(status['pose']['fresh'])
        self.assertEqual(status['odometry']['frame_id'],300)
        self.assertEqual(status['recent_pose_faults'][0]['frame_id'],299)
        self.assertEqual(status['recent_pose_faults'][0]['previous_model_ms'],55)
        self.assertTrue(status['recent_can_faults'][0]['radar_can_error'])
        cpu = json.loads(raw)['diagnostics']['comma']['cpu_cores']
        self.assertEqual(cpu['recent'][0]['usage_percent'],[89, 100, 97, 78])
        self.assertEqual(cpu['fault_windows'][0]['samples'][0]['cpu_temp_c'],[55,56])
        self.assertEqual(status['recent_events'][0]['codes'],['commIssue/softDisable','locationdTemporaryError/softDisable'])
        self.assertFalse(status['recent_changes'][0]['recent_pose_faults']['inputs_ok'])
        self.assertEqual(status['events']['codes'],['canError/immediateDisable'])
        self.assertEqual(status['recent_handoffs'][0]['alert_type'],'controlsMismatch/immediateDisable')
        self.assertEqual(status['recent_changes'][-1]['error'],'TimeoutError')
        self.assertEqual(log.update(remote,now)['outage_ms'],500)
        self.assertTrue(log.snapshot(now)['selfdrive']['fresh'])
        self.assertNotIn('selfdrive',log.snapshot(now+601))

    def test_lane_history_and_radar_input_ages_reach_report_without_text_or_synthetic_atc(self):
        from .track_bridge import CommaLog
        log = CommaLog()
        lane = dict(phase='laneChangeStarting',direction='right',atc=True,start_ns=500,mono_ns=800,
                    age_ms=50,route='private content')
        rows = [lane,dict(lane,phase='off',atc=False,direction='none',start_ns=900,mono_ns=900,age_ms=45)]
        can = dict(source='radarState',age_ms=30,mono_ns=950,valid=False,radar_can_error=True,
                   radar_car_age_ms=113.42,radar_model_age_ms=4.91,private='private content')
        passed = dict(age_ms=20,mono_ns=960,alert_type='canError/immediateDisable',disabled=True)
        raw = dict(comma_status=dict(recent_lane_changes=rows,recent_can_faults=[can],recent_handoffs=[passed]))
        log.update(raw,10.)
        log.update({},10.1,TimeoutError())
        with tempfile.TemporaryDirectory() as folder:
            data = bundle(Path(folder),dict(comma=dict(status=log.snapshot(10.5))),'c'*32)
        self.assertNotIn(b'private content',data)
        status = json.loads(data)['diagnostics']['comma']['status']
        self.assertEqual([row['atc'] for row in status['recent_lane_changes']],[True,False])
        self.assertEqual(status['recent_lane_changes'][0]['age_ms'],550.)
        self.assertEqual(status['recent_handoffs'][0]['mono_ns'],960)
        fault, = status['recent_can_faults']
        self.assertEqual((fault['radar_car_age_ms'],fault['radar_model_age_ms']),(113.42,4.91))
        self.assertFalse(log.snapshot(611.).get('recent_lane_changes'))
        invalid = dict(can,radar_car_age_ms=True,radar_model_age_ms=-1)
        clean = log.clean(dict(recent_can_faults=[invalid],recent_lane_changes=[dict(lane,atc=1)]))
        self.assertNotIn('radar_car_age_ms',clean['recent_can_faults'][0])
        self.assertNotIn('radar_model_age_ms',clean['recent_can_faults'][0])
        self.assertFalse(clean.get('recent_lane_changes'))

    def test_older_comma_without_health_fields_still_reports_its_link(self):
        from .track_bridge import CommaLog
        log = CommaLog()
        for i in range(18):
            log.update({},i,TimeoutError() if i % 2 == 0 else None)
        self.assertTrue(log.snapshot(17)['connected'])
        self.assertNotIn('selfdrive',log.snapshot(17))
        self.assertEqual(len(log.snapshot(17)['recent_changes']),12)
        self.assertFalse(log.snapshot(19)['connected'])

    def test_model_diagnosis_preserves_only_reviewed_ids_and_keeps_vin_redaction(self):
        with tempfile.TemporaryDirectory() as temp:
            sample={'comma':{'driving_model':{'effective':'n16','selected':'cd210-research','vin':'private'},
                             'model_update_error':'release_identity','vehicleVin':'private'}}
            raw=bundle(Path(temp),sample,'e'*32)
            result=json.loads(raw)['diagnostics']['comma']
            self.assertEqual(result['model_effective'],'n16')
            self.assertEqual(result['model_selected'],'cd210-research')
            self.assertEqual(result['model_update_error'],'release_identity')
            self.assertNotIn(b'private',raw)
            sample['comma']['driving_model']['effective']='private'
            self.assertNotIn(b'private',bundle(Path(temp),sample,'f'*32))

    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name); self.client = FakeIntake()
        async def collect(): return {'wait_code': 'gpu_window_wait', 'trial_capture': {'enabled': True}, 'token': 'private'}
        self.collect = collect; self.reports = Reports(self.root, collect, self.client); self.id = 'a' * 32
    async def asyncTearDown(self): self.tmp.cleanup()
    async def run_report(self, identity=None):
        await self.reports.start(identity or self.id)
        if self.reports.task: await self.reports.task
        return self.reports.status()

    async def test_tokenless_submission_receipt_and_repeat(self):
        state = await self.run_report()
        self.assertEqual((state['state'], state['receipt'], state['number']), ('complete', 'JS-123', 123))
        self.assertFalse(state['token_required']); self.assertNotIn('browser_upload', state)
        self.assertNotIn(b'private', self.client.calls[0][0]); self.assertIn(b'trial_capture', self.client.calls[0][0])
        await self.run_report(); self.assertEqual(len(self.client.calls), 1)

    async def test_lost_response_retry_reuses_exact_bytes_and_hash(self):
        self.client.fail = True
        state = await self.run_report(); self.assertEqual(state['state'], 'failed'); self.assertNotIn('number', state)
        self.reports = Reports(self.root, self.collect, self.client)
        self.assertEqual((await self.run_report())['receipt'], 'JS-123'); self.assertEqual(self.client.calls[0], self.client.calls[1])

    async def test_pending_report_cannot_be_replaced(self):
        self.client.fail = True; await self.run_report()
        with self.assertRaises(ValueError): await self.reports.start('b' * 32)

    async def test_wrong_receipt_never_appears_successful(self):
        self.client.wrong = True
        state = await self.run_report(); self.assertEqual(state['state'], 'failed'); self.assertNotIn('number', state)

    async def test_tampered_local_report_is_not_uploaded(self):
        self.client.fail = True; await self.run_report(); (self.reports.directory / 'report.json').write_text('{}')
        self.assertEqual((await self.run_report())['state'], 'failed'); self.assertEqual(len(self.client.calls), 1)

    async def test_concurrent_clicks_share_task(self):
        await asyncio.gather(self.reports.start(self.id), self.reports.start(self.id)); await self.reports.task
        self.assertEqual(len(self.client.calls), 1)

    async def test_legacy_pending_request_migrates_without_token(self):
        self.reports.directory.mkdir(parents=True); raw = bundle(self.root, await self.collect(), self.id)
        atomic(self.reports.directory / 'report.json', json.loads(raw))
        self.reports.save({'request_id': self.id, 'state': 'creating_issue', 'issue_attempted': True,
                          'sha256': hashlib.sha256(raw).hexdigest(), 'created_utc': '2026-12-11T00:00:00+00:00'})
        self.assertEqual((await self.run_report())['receipt'], 'JS-123'); self.assertEqual(self.client.calls[0][0], raw)

    async def test_existing_completed_receipt_preserved(self):
        self.reports.directory.mkdir(parents=True)
        self.reports.save({'request_id': self.id, 'state': 'complete', 'number': 9, 'issue_url': 'https://github.com/go1sk1/carrot-wip-yolo26s/issues/9'})
        self.assertEqual((await self.run_report())['number'], 9); self.assertEqual(self.client.calls, [])

    async def test_export_observations_bounded_and_redacted(self):
        spool = self.root / 'candidates'; spool.mkdir()
        with zipfile.ZipFile(spool / 'trial.zip', 'w') as z:
            z.writestr('event.json', json.dumps({'frames': 30}))
            z.writestr('observations.jsonl', '\n'.join(json.dumps({'index': i, 'latitude': 37.5,
                'shadow_decision': {'reason': 'original_model'}, 'message': 'github_pat_abc123'}) for i in range(30)))
        data = json.loads(bundle(self.root, await self.collect(), self.id)); item = data['driving_model_trials']['records'][0]
        self.assertEqual(len(item['observations']), 20); self.assertTrue(item['observations_truncated'])
        self.assertEqual([r['index'] for r in item['observations']],list(range(10,30)))
        self.assertEqual(item['observations'][0]['latitude'], '[redacted]'); self.assertNotIn('github_pat_', json.dumps(data))

    async def test_old_oversize_or_damaged_line_does_not_hide_later_timing_evidence(self):
        spool=self.root/'candidates';spool.mkdir()
        rows=[json.dumps({'index':1,'road_layers':{'image':'x'*145000},'track_session':{'recent_deliveries':[{'x':'private'}]}}),
              'bad{', 'x'*600000, json.dumps({'index':4,'observation_timing':{'camera_dispatch_ms':32.}})]
        with zipfile.ZipFile(spool/'a.zip','w') as z:
            z.writestr('event.json',json.dumps({'frames':4}))
            z.writestr('observations.jsonl','\n'.join(rows))
        raw=bundle(self.root,await self.collect(),self.id)
        item=json.loads(raw)['driving_model_trials']['records'][0]
        self.assertEqual([r['index'] for r in item['observations']],[1,4])
        self.assertEqual(item['skipped_observations'],dict(line_size=1,invalid_row=1))
        self.assertEqual(item['observations'][1]['observation_timing']['camera_dispatch_ms'],32.)
        self.assertNotIn(b'road_layers',raw)
        self.assertNotIn(b'private',raw)

    async def test_archive_member_failure_is_classified_without_raw_exception(self):
        spool=self.root/'candidates';spool.mkdir()
        with zipfile.ZipFile(spool/'a.zip','w') as z:
            z.writestr('event.json',json.dumps({'frames':4}))
        item=json.loads(bundle(self.root,await self.collect(),self.id))['driving_model_trials']['records'][0]
        self.assertEqual(item['error_stage'],'observation_member')
        self.assertEqual(item['error_type'],'KeyError')
        self.assertEqual(item['observations'],[])

    async def test_large_model_context_keeps_newest_evidence_and_rejection(self):
        spool=self.root/'candidates';spool.mkdir()
        for n in range(3):
            with zipfile.ZipFile(spool/(str(n)+'.zip'),'w') as z:
                z.writestr('event.json',json.dumps({'frames':40,'files':{'frame'+str(i):'a'*64 for i in range(150)}}))
                z.writestr('observations.jsonl','\n'.join(json.dumps({'index':i,'source_frame_id':i,
                    'context':{'roadCameraState':{'value':{'sensor':'ox03c10','timestampEof':123}},
                               'modelV2':{'value':{'frameId':i,'rawPredictions':[[1.]*50 for _ in range(50)]}}},
                    'trial_capture':{'available':True,'reason':'original_model'}}) for i in range(40)))
        snapshot={'track':{'last_delivery':{'reason':'invalid_calibration','source_age_ms':183},'rejected':4900}}
        raw=bundle(self.root,snapshot,self.id);data=json.loads(raw)
        self.assertLess(len(raw),768*1024)
        self.assertEqual(data['diagnostics'],snapshot)
        for item in data['driving_model_trials']['records']:
            self.assertEqual(len(item['observations']),20)
            self.assertEqual(item['observations'][-1]['source_frame_id'],39)
            self.assertEqual(item['observations'][-1]['context']['roadCameraState']['value']['sensor'],'ox03c10')
            self.assertIn('diagnostic_detail_omitted',item['observations'][-1])
            self.assertNotIn('rawPredictions',item['observations'][-1]['context']['modelV2']['value'])
            self.assertNotIn('files',item['manifest'])
            self.assertEqual(item['manifest_file_count'],150)

    async def test_routes_reject_cross_origin_and_remove_credential_actions(self):
        app = web.Application(); add_routes(app, self.root, self.collect)
        async with TestClient(TestServer(app)) as client:
            self.assertEqual((await client.post('/api/diagnostic-report', json={'request_id': self.id})).status, 403)
            r = await client.get('/api/diagnostic-report/export'); self.assertEqual(r.status, 200)
            self.assertIn('driving_model_trials', await r.json())
            self.assertEqual((await client.post('/api/diagnostic-report/claim', json={'request_id': self.id})).status, 404)
            self.assertEqual((await client.get('/api/diagnostic-report/payload')).status, 404)

    async def test_transport_has_no_authentication_header(self):
        received = []
        async def handler(request):
            received.append((dict(request.headers), await request.json())); return web.json_response({'ok': True, 'schema': 12})
        app = web.Application(); app.router.add_post('/exec', handler)
        async with TestServer(app) as server:
            with patch('tools.sidevision.github_diagnostics.ENDPOINT', str(server.make_url('/exec'))):
                self.assertTrue((await Intake().submit(b'{}', 'a' * 64))['ok'])
        self.assertNotIn('Authorization', received[0][0]); self.assertEqual(set(received[0][1]), {'schema', 'id', 'report_json'})

    async def test_transport_rejects_non_google_redirect(self):
        async def handler(request): return web.Response(status=302, headers={'Location': 'https://example.com/stolen'})
        app = web.Application(); app.router.add_post('/exec', handler)
        async with TestServer(app) as server:
            with patch('tools.sidevision.github_diagnostics.ENDPOINT', str(server.make_url('/exec'))):
                with self.assertRaises(IntakeError): await Intake().submit(b'{}', 'a' * 64)

    async def test_rate_limit_is_not_success(self):
        async def handler(request): return web.json_response({'ok': False, 'code': 'RATE_LIMIT'})
        app = web.Application(); app.router.add_post('/exec', handler)
        async with TestServer(app) as server:
            with patch('tools.sidevision.github_diagnostics.ENDPOINT', str(server.make_url('/exec'))):
                with self.assertRaises(IntakeError): await Intake().submit(b'{}', 'a' * 64)


if __name__ == '__main__': unittest.main()
