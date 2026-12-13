"""Real HTTP, recorder, USB/PC roundtrip and actual consume-method regressions.

All inputs are synthetic, all disk writes are under the owned temporary root.
No camera, CAN, device service or inference engine is invoked by this suite.
"""
import asyncio
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=next(p for p in Path(__file__).absolute().parents
          if (p/'app-source/tools/sidevision/trial_capture.py').is_file() or (p/'tools/sidevision/trial_capture.py').is_file())
SOURCE=ROOT/'app-source' if (ROOT/'app-source').is_dir() else ROOT
TEMP=Path(os.environ.get('SIDEVISION_TEST_ROOT',str(ROOT/'temporary/tests')))
TEMP.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(SOURCE),str(ROOT/'temporary/deps')]
from aiohttp import web
from aiohttp.test_utils import TestClient,TestServer
import cv2
import numpy as np
from tools.sidevision import trial_capture as tc
from tools.sidevision.control_adapter import TIMES
from tools.sidevision.research_sampling import ResearchSampler
from tools.sidevision.learning_events import EventRecorder,read_event
from tools.sidevision.rlog_capture import capture,read_bundle
from tools.sidevision.usb_export import export_to,usb_volumes
from tools.sidevision.event_inbox import import_folder
from tools.sidevision.wifi_view import Preview,application

CONFIG=dict(schema=1,enabled=True,mode='cd210-observation',expected_cd210_sha256=tc.CD210,normal_period_s=180)

def model():
    return dict(ok=True,library={'internal':'CD210','effective':'cd210-research',
        'models':[{'id':'cd210-research','jetson_sha256':tc.CD210}]},
        jetlink={'state':'ready','active':True,'fresh':True})

def fixture(i=0):
    stamp=10_000_000_000+i*50_000_000
    groups={k:{**{axis:[0.]*33 for axis in ('x','y','z')},'t':TIMES.tolist()}
            for k in ('position','velocity','acceleration','orientation','orientationRate')}
    groups.update(timestamp=stamp,action=dict(desiredAcceleration=.1,desiredCurvature=.002,desiredVelocity=10.))
    packet=dict(schema='sidevision-shadow-context-v1',available=True,vehicle_control_enabled=False,
        frame_id=i,route_id='00000abc--synthetic',epoch='synthetic-boot',timestamp_ns=stamp,source_now_ns=stamp+60_000_000,
        source_valid={k:True for k in ('carState','roadCameraState','liveCalibration','modelV2')},
        state={'frame_id':i,'timestamp':stamp,'model':groups,
               'car':{'vEgo':10.,'aEgo':.05,'gasPressed':False,'brakePressed':False}},
        calibration={'sensor':'ox03c10','rpy':[0.,0.,0.],'height':1.22})
    row=dict(session='synthetic',index=i,source_frame_id=i,route_id=packet['route_id'],
        source_timestamp_eof_ns=stamp,source_segment_index=7,received_monotonic_s=i*.2,
        width=160,height=96,detections=[],brightness_jump=0.,processing_ms=8.,receive_to_result_ms=70.,
        perception_features=dict(schema=tc.FEATURE_SCHEMA,available=True,vehicle_control_enabled=False,values=[0.]*164))
    return row,packet

def sampled(i,brake=False):
    row,packet=fixture(i);packet['state']['car']['brakePressed']=brake
    row['trial_capture']=dict(schema=tc.SCHEMA,available=True,vehicle_control_enabled=False,
        correction_applied=False,source_context=packet,expected_cd210_sha256=tc.CD210)
    return row

class ContractTests(unittest.TestCase):
    def test_disabled_default_and_valid_configuration(self):
        root=Path(tempfile.mkdtemp(dir=TEMP));self.assertIsNone(tc.configuration(root))
        (root/'research-trial.json').write_text(json.dumps(CONFIG))
        self.assertEqual(tc.configuration(root),CONFIG)
        (root/'research-trial.json').write_text(json.dumps(CONFIG|{'enabled':False}))
        self.assertIsNone(tc.configuration(root))
    def test_invalid_configuration_fails_explicitly(self):
        root=Path(tempfile.mkdtemp(dir=TEMP))
        for value in ([],CONFIG|{'enabled':1},CONFIG|{'mode':'control'},CONFIG|{'expected_cd210_sha256':'0'*64},
                      CONFIG|{'normal_period_s':59},CONFIG|{'normal_period_s':float('nan')}):
            (root/'research-trial.json').write_text(json.dumps(value))
            with self.subTest(value=value),self.assertRaises(ValueError):tc.configuration(root)
    def test_only_pinned_active_model_identity_matches(self):
        self.assertTrue(tc.selection(model()))
        from tools.sidevision.driving_models import MODELS
        for key, (_, digest, _) in MODELS.items():
            active = model()
            active['library'] = {'effective':key,'models':[{'id':key,'jetson_sha256':digest}]}
            self.assertEqual(tc.selected_model(active)['id'],key)
            active['library']['models'][0]['jetson_sha256'] = '0'*64
            self.assertIsNone(tc.selected_model(active))
        cases=[None,[],{},model()|{'library':None},model()|{'jetlink':None}]
        for mutation in ('inactive','stale','N16','wrong_hash','duplicate','bad_list'):
            m=model()
            if mutation=='inactive':m['jetlink']['active']=False
            elif mutation=='stale':m['jetlink']['fresh']=False
            elif mutation=='N16':m['library']['effective']='N16'
            elif mutation=='wrong_hash':m['library']['models'][0]['jetson_sha256']='0'*64
            elif mutation=='duplicate':m['library']['models']*=2
            else:m['library']['models']=None
            cases.append(m)
        for m in cases:self.assertFalse(tc.selection(m))
    def test_both_original_perception_features_required(self):
        row,packet=fixture();tc.verify(packet,row)
        for feature in (None,{},row['perception_features']|{'values':[0.]*175},
                        row['perception_features']|{'values':[float('nan')]*164},
                        row['perception_features']|{'available':False}):
            with self.subTest(feature=str(feature)[:60]),self.assertRaises(ValueError):
                tc.verify(packet,row|{'perception_features':feature})
    def test_unknown_steering_does_not_invent_override(self):
        sampler=ResearchSampler(True);a=sampled(0);b=sampled(1)
        b['trial_capture']['source_context']['state']['car']['steeringAngleDeg']=40.
        self.assertEqual(sampler.update(a),[]);self.assertEqual(sampler.update(b),[])
    def test_normal_and_input_sampling_independent_of_failed_shadow(self):
        sampler=ResearchSampler(True,period=180);events=[]
        for i in range(1001):
            row=sampled(i,brake=(i==2));row['shadow_decision']={'available':False,'reason':'unloaded_model'}
            events.extend((i*.2,x) for x in sampler.update(row))
        self.assertIn((.4,'research_driver_input_context'),events)
        self.assertEqual([t for t,kind in events if kind=='research_normal_reference'],[10.,190.])
    def test_missing_context_and_gaps_do_not_invent_input_edge(self):
        sampler=ResearchSampler(True);sampler.update(sampled(0))
        self.assertEqual(sampler.update(sampled(20,True)),[])
        self.assertEqual(sampler.update(sampled(50,True)),['research_normal_reference'])
        missing=sampled(51);missing['trial_capture'].pop('source_context')
        self.assertEqual(sampler.update(missing),[])
    def test_ntfs_fat32_selection_unchanged(self):
        for fs in ('vfat','ntfs','ntfs3'):
            data={'blockdevices':[dict(tran='usb',type='disk',mountpoints=[],children=[dict(type='part',path='/dev/sda1',uuid='abcd-1234',fstype=fs,ro=False,mountpoints=[])])]}
            self.assertEqual(usb_volumes(data)[0]['filesystem'],fs)
        data['blockdevices'][0]['mountpoints']=['/'];self.assertEqual(usb_volumes(data),[])

class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.requests=[];self.modify=lambda p:p;self.delay=0;self.status=200;self.payload=None
        async def context(request):
            self.requests.append((request.method,request.path,dict(request.query)))
            if self.delay:await asyncio.sleep(self.delay)
            if self.payload is not None:return web.Response(body=self.payload,status=self.status)
            _,packet=fixture(int(request.query['frame_id']))
            return web.json_response(self.modify(packet),status=self.status)
        app=web.Application();app.router.add_get('/api/sidevision/shadow_context',context)
        self.server=TestServer(app);await self.server.start_server()
        self.now=100.;self.trial=tc.TrialCapture(CONFIG,str(self.server.make_url('/')).rstrip('/'),lambda:self.now)
        await self.trial.start();self.trial.update_selection(model())
    async def asyncTearDown(self):
        await self.trial.close();await self.server.close()
    async def test_exact_context_is_read_only_and_missing_steering_unknown(self):
        row,_=fixture();value=await self.trial.evaluate(row)
        self.assertTrue(value['available'],value);self.assertFalse(value['vehicle_control_enabled'])
        self.assertFalse(value['correction_applied']);self.assertIsNone(value['driver_input']['steeringPressed'])
        self.assertIn('steeringPressed',value['missing_driver_fields'])
        self.assertEqual(value['published_cd210_action']['desiredAcceleration'],.1)
        self.assertEqual(self.requests,[('GET','/api/sidevision/shadow_context',{'frame_id':'0'})])
        self.assertNotIn('source_context',tc.compact(value));self.assertIsNone(value['camera_to_result_ms'])
    async def test_model_check_expires_without_request(self):
        self.now+=3.01;value=await self.trial.evaluate(fixture()[0])
        self.assertEqual(value['reason'],'driving_model_active_selection_unconfirmed');self.assertEqual(self.requests,[])
    async def test_wrong_frame_route_timestamp_epoch_and_validity(self):
        for change in ({'frame_id':99},{'route_id':'other'},{'timestamp_ns':0},{'epoch':None},
                       {'source_now_ns':20_000_000_000},{'source_valid':{}},{'available':False}):
            self.modify=lambda p,c=change:p|c
            with self.subTest(change=change):self.assertFalse((await self.trial.evaluate(fixture()[0]))['available'])
    async def test_duplicate_reordered_and_new_epoch(self):
        self.assertTrue((await self.trial.evaluate(fixture(2)[0]))['available'])
        self.assertEqual((await self.trial.evaluate(fixture(2)[0]))['reason'],'duplicate_or_reordered_context')
        self.assertFalse((await self.trial.evaluate(fixture(1)[0]))['available'])
        self.modify=lambda p:p|{'epoch':'new-epoch'}
        self.assertTrue((await self.trial.evaluate(fixture(1)[0]))['available'])
    async def test_nonfinite_action_and_optional_source_fields_are_rejected(self):
        for where in ('action','optional'):
            def mutate(p):
                if where=='action':p['state']['model']['action']['desiredAcceleration']=float('nan')
                else:p['state']['car']['aEgo']=float('nan')
                return p
            self.modify=mutate
            self.assertFalse((await self.trial.evaluate(fixture()[0]))['available'])
    async def test_invalid_payload_and_bounded_response(self):
        for payload in (b'[]',b'null',b'not json',b'x'*(128*1024+1)):
            self.payload=payload
            with self.subTest(size=len(payload)):self.assertFalse((await self.trial.evaluate(fixture()[0]))['available'])
        self.assertEqual(self.trial.last_result['reason'],'context_too_large')
    async def test_context_timeout_and_http_failure_do_not_escape(self):
        self.delay=.09;started=time.monotonic();value=await self.trial.evaluate(fixture()[0])
        self.assertFalse(value['available']);self.assertLess(time.monotonic()-started,.3)
        self.delay=0;self.status=503
        self.assertEqual((await self.trial.evaluate(fixture()[0]))['reason'],'context_http_503')
    async def test_page_frame_and_trial_status_remain_available_on_context_failure(self):
        self.status=503;await self.trial.evaluate(fixture()[0]);preview=Preview(lambda:0.)
        row,_=fixture();row['trial_capture']=self.trial.last_result;preview.publish(row,b'jpeg')
        client=TestClient(TestServer(application(preview,lambda:dict(state='receiving',session='synthetic',trial_capture=self.trial.status()))))
        await client.start_server()
        try:
            for route in ('/','/api/frame','/api/trial'):
                response=await client.get(route);self.assertEqual(response.status,200)
                self.assertEqual(response.headers['Cache-Control'],'no-store')
            status=await (await client.get('/api/trial')).json();self.assertEqual(status['last_reason'],'context_http_503')
            value=await (await client.get('/api/frame')).json();self.assertTrue(value['trial_capture']['enabled'])
            self.assertNotIn('source_context',value['frame']['trial_capture'])
            self.assertEqual((await client.post('/api/trial',json={'control':True})).status,405)
        finally:await client.close()

class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.root=Path(tempfile.mkdtemp(dir=TEMP));self.spool=self.root/'spool'
        ok,jpeg=cv2.imencode('.jpg',np.zeros((96,160,3),np.uint8));self.assertTrue(ok)
        self.jpeg=jpeg.tobytes();self.masks=np.zeros((2,96,160),bool);self.masks[0,48:]=True;self.masks[1,:,70:72]=True
    def record(self,brake=False,max_mb=2048):
        recorder=EventRecorder(self.spool,{'research_capture_schema':tc.FEATURE_SCHEMA,'trial_capture':CONFIG},reserve_mb=0,max_mb=max_mb)
        recorder.research.period=180
        try:
            for i in range(76):recorder.observe(sampled(i,brake=brake and i>=10),self.jpeg,self.masks)
        finally:recorder.close()
        return recorder
    def test_event_both_masks_and_actual_baseline_context(self):
        recorder=self.record();self.assertEqual(recorder.state['saved'],1)
        meta,rows,data=read_event(next(self.spool.glob('*.zip')))
        self.assertEqual(meta['sample_kind'],'research_observation');self.assertFalse(meta['confirmed_false_positive'])
        self.assertFalse(meta['control_enabled']);self.assertFalse(meta['truncated_post_roll'])
        self.assertEqual((rows[0]['received_monotonic_s'],rows[-1]['received_monotonic_s']),(5.,15.))
        self.assertTrue(all(len(r['masks'])==2 and len(r['perception_features']['values'])==164 for r in rows))
        self.assertTrue(all(r['source_frame_id']==r['trial_capture']['source_context']['frame_id'] for r in rows))
        self.assertTrue(all(data[r['image']]==self.jpeg for r in rows))
    def test_input_candidate_is_not_automatically_labeled_as_error(self):
        self.record(brake=True);meta,rows,_=read_event(next(self.spool.glob('*.zip')))
        self.assertIn('research_driver_input_context',{r['code'] for r in meta['reasons']})
        self.assertTrue(meta['human_review_required']);self.assertFalse(meta['confirmed_false_positive'])
    def test_storage_full_keeps_existing_and_reports_failure(self):
        recorder=self.record(max_mb=0);self.assertEqual(list(self.spool.glob('*.zip')),[])
        self.assertEqual(recorder.state['state'],'storage_limit')
    def test_closed_rlog_usb_root_and_pc_learning_roundtrip(self):
        self.record();event=next(self.spool.glob('*.zip'));payload=b'synthetic opaque rlog transport fixture'
        entry=dict(segment='00000abc--synthetic--7',index=7,exists=True,closed=True,name='rlog.zst',
            bytes=len(payload),sha256=hashlib.sha256(payload).hexdigest())
        def opener(url,**kwargs):
            if '/api/sidevision/rlogs?' in url:
                return io.BytesIO(json.dumps({'schema':'sidevision-rlog-catalog-v1','route_id':'00000abc--synthetic','segments':[entry]}).encode())
            return io.BytesIO(payload)
        with patch('urllib.request.urlopen',side_effect=opener):bundle=capture(event,self.spool,'http://127.0.0.1:7000')
        self.assertEqual(read_bundle(bundle['bundle'])['event_sha256'],hashlib.sha256(event.read_bytes()).hexdigest())
        usb=self.root/'usb';usb.mkdir();(usb/'personal.txt').write_text('preserve')
        self.assertEqual(export_to(self.spool,usb)['copied'],2)
        self.assertEqual(export_to(self.spool,usb)['copied'],0)
        self.assertFalse((usb/'Sidevision').exists());self.assertEqual((usb/'personal.txt').read_text(),'preserve')
        reviews=import_folder(usb,self.root/'inbox');self.assertEqual(len(reviews),1)
        review=reviews[0];self.assertEqual((review/'logs/00000abc--synthetic--7/rlog.zst').read_bytes(),payload)
        row=json.loads((review/'observations.jsonl').read_text().splitlines()[0])
        self.assertEqual(row['trial_capture']['source_context']['state']['model']['action']['desiredAcceleration'],.1)
        self.assertTrue((review/row['masks'][0]).is_file());self.assertTrue((review/row['masks'][1]).is_file())
        (review/'annotations.json').write_text('human edits');import_folder(usb,self.root/'inbox')
        self.assertEqual((review/'annotations.json').read_text(),'human edits')

class ConsumeTests(unittest.IsolatedAsyncioTestCase):
    async def test_actual_consume_survives_context_and_disk_failure(self):
        from tools.sidevision.live import Observer
        seen=[];counts=Counter();stop=asyncio.Event();queue=asyncio.Queue(maxsize=1)
        def process(frame,session,received):
            return dict(width=160,height=96,detections=[],processing_ms=1.,_masks=None),b'jpeg'
        def observe(*args):raise OSError('synthetic disk full')
        async def evaluate(row):return dict(available=False,vehicle_control_enabled=False,reason='context_http_503')
        def publish(row,jpeg):
            seen.append(row)
            if len(seen)==3:stop.set()
            else:queue.put_nowait((None,time.monotonic(),'s',len(seen)))
        with ThreadPoolExecutor(max_workers=1) as executor:
            obj=Observer.__new__(Observer)
            obj.__dict__.update(stop=stop,frame_queue=queue,session_id='s',counts=counts,
                args=SimpleNamespace(max_fps=100),executor=executor,detector=SimpleNamespace(process=process),
                gpu_allowed=lambda:True,gpu_reason=lambda:'',sync=SimpleNamespace(frame_id=lambda *a:1),
                history=SimpleNamespace(associated=lambda *a:{'model_frame_id_exact':True}),limits_ok=lambda:True,
                route_id='r',source_segment_index=1,started=time.monotonic(),shadow=None,shadow_error=None,
                trial=SimpleNamespace(evaluate=evaluate,prefetch=lambda *a:None,cancel_prefetch=lambda:None),recorder=SimpleNamespace(observe=observe,state={'skipped':0}),
                processing=[],local_latency=[],transition=lambda *a:None,publish_preview=publish)
            queue.put_nowait((None,time.monotonic(),'s',0))
            with self.assertLogs(level='ERROR') as logs:await asyncio.wait_for(obj.consume(),2)
        self.assertEqual(counts['processed'],3);self.assertEqual(counts['recording_errors'],3)
        self.assertEqual(obj.recorder.state['state'],'write_failed');self.assertEqual(len(logs.output),1)
        self.assertTrue(all(x['trial_capture']['reason']=='context_http_503' for x in seen))

if __name__=='__main__':unittest.main(verbosity=2)
