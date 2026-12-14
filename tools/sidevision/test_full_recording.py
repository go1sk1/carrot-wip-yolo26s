import asyncio
import hashlib
import io
import json
import tempfile
import unittest
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from . import rlog_capture
from .learning_events import EventRecorder, event_archive, read_event
from .replay_ui import Library, add_routes
from .research_frames import FrameAssessment, native_view


def sample(index=0):
    stamp=10_000_000_000+index*50_000_000
    path={'x':[1.5*i for i in range(33)],'y':[0.]*33,'z':[0.]*33}
    context={'available':True,'frame_id':index,'timestamp_ns':stamp,
             'calibration':{'valid':True,'sensor':'ox03c10','rpy':[0.,0.,0.],'height_m':1.2},
             'state':{'frame_id':index,'car':{'vEgo':10.},'model':{'position':path,
                 'action':{'desiredCurvature':.004,'desiredAcceleration':1.,'desiredVelocity':10.},
                 'sidevisionTrack':{'active':True,'longitudinalActive':True,'accelerationLimit':-.5}}}}
    return {'index':index,'session':'recorded-session','route_id':'route-a','source_segment_index':4,
            'source_frame_id':index,'source_timestamp_eof_ns':stamp,'width':526,'height':330,
            'received_monotonic_s':index*.05,'detections':[],'raw_detections':[],
            'trial_capture':{'available':True,'model_selection_confirmed':True,'source_context':context},
            'context':{},'brightness_jump':0.}


class FullRecordingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        ok,jpeg=cv2.imencode('.jpg',np.zeros((330,526,3),np.uint8));assert ok
        self.jpeg=jpeg.tobytes();self.masks=np.ones((2,330,526),np.bool_)
    def tearDown(self):self.temp.cleanup()

    def test_js69_event_freezes_then_saves_one_original_after_space_recovers(self):
        spool=self.root/'events'
        recorder=EventRecorder(spool,{})
        disk=SimpleNamespace(free=4499304448)
        policy=dict(delete_after_usb=True,delete_oldest=True,reserve_mb=4096)
        def feed(i):
            row=dict(session='same',received_monotonic_s=i/10,width=526,height=330,frame_id=i)
            if i==0:
                row['shadow_decision']=dict(review_reasons=['fusion_numerical_rejection'],vehicle_control_enabled=False)
            recorder.observe(row,self.jpeg,self.masks)
        with patch('tools.sidevision.storage_policy.configuration',return_value=policy), \
             patch('tools.sidevision.learning_events.shutil.disk_usage',return_value=disk), \
             patch('tools.sidevision.learning_events.time.monotonic',return_value=0) as clock:
            for i in range(800):
                clock.return_value=i/10
                feed(i)
            self.assertEqual(len(recorder.pending),51)
            self.assertEqual(recorder.state['waiting_frames'],51)
            self.assertEqual(recorder.state['frames_dropped'],749)
            self.assertFalse(recorder.ring)
            self.assertIsNone(recorder.future)
            self.assertEqual(recorder.state['reserve_bytes'],4563402752)
            disk.free=6*1024**3;clock.return_value=81
            feed(810)
            recorder.close()
        self.assertEqual(recorder.state['frames_saved'],51)
        self.assertNotIn('waiting_frames',recorder.state)
        files=list(spool.glob('*.zip'))
        self.assertEqual(len(files),1)
        _,rows,_=read_event(files[0])
        self.assertEqual([row['frame_id'] for row in rows],list(range(51)))

    def test_blocked_event_never_combines_two_sessions(self):
        recorder=EventRecorder(self.root/'gap',{})
        with patch('tools.sidevision.learning_events.shutil.disk_usage',return_value=SimpleNamespace(free=1)):
            row=dict(received_monotonic_s=1,session='first',width=526,height=330,
                     shadow_decision=dict(review_reasons=['fusion_numerical_rejection'],vehicle_control_enabled=False))
            recorder.observe(row,self.jpeg,self.masks)
            recorder.observe(dict(row,session='second'),self.jpeg,self.masks)
            self.assertEqual([v[0]['session'] for v in recorder.pending],['first'])
            recorder.close()
            self.assertEqual(recorder.state['frames_dropped'],2)
            self.assertFalse(recorder.pending)

    def test_all_frames_survive_rotation_and_final_flush_without_event_trigger(self):
        recorder=EventRecorder(self.root/'all',{},max_mb=.0001,reserve_mb=0)
        recorder.record_all=True
        for i in range(90):recorder.observe(sample(i),self.jpeg,self.masks)
        recorder.close();rows=[]
        for path in (self.root/'all').glob('*.zip'):
            meta,records,_=read_event(path)
            self.assertEqual(meta['recording_mode'],'continuous');rows.extend(records)
        self.assertEqual(sorted(r['index'] for r in rows),list(range(90)))
        self.assertEqual(recorder.state['frames_saved'],90)
        self.assertEqual(recorder.state['frames_dropped'],0)
        self.assertTrue(all(r['research_assessment']['human_review_required'] for r in rows))

    def test_recording_uses_lossless_masks_without_duplicate_display_pngs(self):
        recorder=EventRecorder(self.root/'all',{},reserve_mb=0)
        recorder.record_all=True
        row=dict(sample(),road_layers={'display':'x'*160000})
        recorder.observe(row,self.jpeg,self.masks)
        recorder.close()
        _,records,_=read_event(next((self.root/'all').glob('*.zip')))
        self.assertNotIn('road_layers',records[0])
        self.assertEqual(len(records[0]['masks']),2)
        self.assertIn('road_layers',row)

    def test_writer_backlog_is_counted_instead_of_claiming_complete_capture(self):
        recorder=EventRecorder(self.root/'backlog',{},reserve_mb=0);recorder.record_all=True
        blocker=Future();recorder.future=blocker
        for i in range(125):recorder.observe(sample(i),self.jpeg,self.masks)
        self.assertEqual(recorder.state['frames_dropped'],15)
        blocker.set_result(self.root/'finished');recorder.close()
        self.assertEqual(recorder.state['frames_saved'],110)

    def test_storage_failure_retains_existing_files_and_reports_lost_frames(self):
        spool=self.root/'full';spool.mkdir();keep=spool/'existing.zip';keep.write_bytes(b'existing evidence')
        recorder=EventRecorder(spool,{},reserve_mb=1);recorder.record_all=True
        with patch('tools.sidevision.learning_events.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
            recorder.observe(sample(),self.jpeg,self.masks);recorder.close()
        self.assertEqual(keep.read_bytes(),b'existing evidence')
        self.assertEqual(recorder.state['state'],'storage_limit')
        self.assertEqual(recorder.state['frames_dropped'],1)

    def test_usb_pair_headroom_defers_writes_then_recovers(self):
        spool=self.root/'usb-fifo'
        recorder=EventRecorder(spool,{});recorder.record_all=True
        usage=SimpleNamespace(free=4096*1024**2+128*1024**2)
        policy=dict(delete_after_usb=True,delete_oldest=True,reserve_mb=4096)
        with patch('tools.sidevision.storage_policy.configuration',return_value=policy), \
             patch('tools.sidevision.learning_events.shutil.disk_usage',return_value=usage):
            for i in range(40):recorder.observe(sample(i),self.jpeg,self.masks)
            self.assertEqual(recorder.state['state'],'storage_reclaim_pending')
            self.assertIsNone(recorder.future)
            usage.free=5*1024**3
            recorder.observe(sample(40),self.jpeg,self.masks)
            recorder.close()
        self.assertEqual(recorder.state['frames_saved'],41)
        self.assertEqual(recorder.state['frames_dropped'],0)

    def test_reclaim_retries_do_not_rescan_archives_or_hide_storage_pressure(self):
        spool=self.root/'busy';spool.mkdir()
        recorder=EventRecorder(spool,{},reserve_mb=0);recorder.record_all=True
        usage=SimpleNamespace(free=0)
        with patch('tools.sidevision.storage_policy.configuration',return_value={'delete_oldest':True,'reserve_mb':1024}), \
             patch('tools.sidevision.learning_events.shutil.disk_usage',return_value=usage), \
             patch.object(Path,'glob',side_effect=AssertionError('continuous quota scan')):
            for i in range(115):recorder.observe(sample(i),self.jpeg,self.masks)
            self.assertIsNone(recorder.future)
            self.assertEqual(recorder.state['state'],'storage_reclaim_pending')
            self.assertEqual(recorder.state['frames_dropped'],5)
            usage.free=2*1024**3
            recorder.observe(sample(115),self.jpeg,self.masks)
            recorder.close()
        self.assertEqual(recorder.state['frames_saved'],111)
        self.assertEqual(recorder.state['frames_dropped'],5)
        self.assertEqual(len(list(spool.glob('*.zip'))),2)

    def test_partial_space_recovery_preserves_frame_order_and_reason_ownership(self):
        spool=self.root/'partial'
        recorder=EventRecorder(spool,{});recorder.record_all=True
        reserve=1024*1024**2
        usage=SimpleNamespace(free=reserve)
        with patch('tools.sidevision.storage_policy.configuration',return_value={'delete_oldest':True,'reserve_mb':1024}), \
             patch('tools.sidevision.learning_events.shutil.disk_usage',return_value=usage):
            for i in range(70):recorder.observe(sample(i),self.jpeg,self.masks)
            self.assertEqual(recorder.state['state'],'storage_reclaim_pending')
            self.assertIsNone(recorder.future)
            usage.free=reserve+15*1024**2
            recorder.observe(sample(70),self.jpeg,self.masks)
            self.assertIsNotNone(recorder.future)
            self.assertLess(recorder.future_frames,70)
            self.assertTrue(recorder.pending)
            recorder.close()
        rows=[]
        for file in spool.glob('*.zip'):
            meta,records,_=read_event(file)
            self.assertEqual([r['received_monotonic_s'] for r in records],
                             [r['time_s'] for r in meta['reasons'] if r['code']=='research_continuous'])
            rows.extend(records)
        self.assertEqual(sorted(r['index'] for r in rows),list(range(71)))
        self.assertEqual(recorder.state['frames_saved'],71)
        self.assertEqual(recorder.state['frames_dropped'],0)

    def test_shutdown_during_reclaim_reports_the_unsaved_tail(self):
        recorder=EventRecorder(self.root/'tail',{});recorder.record_all=True
        with patch('tools.sidevision.storage_policy.configuration',return_value={'delete_oldest':True,'reserve_mb':1024}), \
             patch('tools.sidevision.learning_events.shutil.disk_usage',return_value=SimpleNamespace(free=0)):
            for i in range(9):recorder.observe(sample(i),self.jpeg,self.masks)
            recorder.close()
        self.assertEqual(recorder.state['frames_saved'],0)
        self.assertEqual(recorder.state['frames_dropped'],9)
        self.assertEqual(recorder.state['state'],'storage_limit')

    def test_projection_requires_exact_frame_and_reports_review_cues_without_truth_labels(self):
        row=sample();view=native_view(row)
        self.assertTrue(view['available']);self.assertTrue(view['path_pixels'])
        self.assertTrue(all(abs(p[0]-263)<1e-7 for p in view['path_pixels']))
        row['source_frame_id']=123
        self.assertFalse(native_view(row)['available'])
        assess=FrameAssessment();masks=np.zeros_like(self.masks)
        for i in range(3):result=assess.observe(sample(i),masks)
        self.assertIn('native_path_outside_yolop_road',result['possible_disagreements'])
        self.assertIn('native_acceleration_vs_yolo_deceleration_request',result['possible_disagreements'])
        self.assertFalse(result['actual_application_verified'])

    def test_replay_is_read_only_and_cannot_escape_verified_archive(self):
        event_archive(self.root/'clip.zip',[(sample(),self.jpeg,self.masks)],{},[{'code':'research_test'}])
        library=Library(self.root)
        with self.assertRaises(ValueError):library.read('../outside.zip')
        async def run():
            app=web.Application();add_routes(app,self.root)
            async with TestClient(TestServer(app)) as client:
                response=await client.get('/api/replay/clip',params={'name':'clip.zip'})
                value=await response.json();self.assertTrue(value['recorded']);self.assertFalse(value['vehicle_control_enabled'])
                self.assertTrue(value['frames'][0]['native']['available'])
                image=await client.get('/api/replay/image',params={'name':'clip.zip','index':'0'})
                self.assertEqual(await image.read(),self.jpeg)
                self.assertEqual((await client.post('/api/replay/clip',json={'action':'arm'})).status,405)
                self.assertEqual((await client.get('/api/replay/image',params={'name':'../bad.zip','index':'0'})).status,404)
        asyncio.run(run())

    def test_legacy_camera_clock_uses_only_verified_exact_frame_trial_context(self):
        import copy

        from .test_shadow_decision import fixture
        packet,row=fixture();row.update(width=964,height=604,source_timestamp_eof_ns=None)
        row['trial_capture']={'schema':'sidevision-cd210-trial-v1','available':True,
                              'source_frame_id':row['source_frame_id'],'source_timestamp_ns':packet['timestamp_ns'],
                              'source_context':packet}
        view=native_view(row)
        self.assertTrue(view['available']);self.assertTrue(view['path_pixels'])
        self.assertEqual(view['timestamp_source'],'recorded_exact_frame_context')
        for field in ('route','frame','trial_clock','nested_clock','invalid_source','missing_trial_clock'):
            bad=copy.deepcopy(row);trial=bad['trial_capture'];ctx=trial['source_context']
            if field=='route':ctx['route_id']='other'
            if field=='frame':ctx['frame_id']+=1
            if field=='trial_clock':trial['source_timestamp_ns']+=2_000_000
            if field=='nested_clock':ctx['state']['timestamp']+=2_000_000
            if field=='invalid_source':ctx['source_valid']['roadCameraState']=False
            if field=='missing_trial_clock':trial.pop('source_timestamp_ns')
            self.assertFalse(native_view(bad)['available'],field)

    def test_continuous_rlogs_are_downloaded_once_per_route_segment(self):
        for index in range(2):
            event_archive(self.root/f'clip{index}.zip',[(sample(index),self.jpeg,self.masks)],
                          {'recording_mode':'continuous'},[{'code':'research_continuous'}])
        source=b'original rlog bytes';digest=hashlib.sha256(source).hexdigest();downloads=[]
        catalog={'schema':'sidevision-rlog-catalog-v1','route_id':'route-a','segments':[
            {'segment':'route-a--4','index':4,'exists':True,'closed':True,'name':'rlog.zst','bytes':len(source),'sha256':digest}]}
        def fetch(url,**kwargs):
            if '/api/sidevision/rlogs?' in url:return io.BytesIO(json.dumps(catalog).encode())
            downloads.append(url);return io.BytesIO(source)
        with patch.object(rlog_capture.urllib.request,'urlopen',fetch),patch.object(rlog_capture.shutil,'disk_usage',return_value=SimpleNamespace(free=20*1024**3)):
            a=rlog_capture.capture(self.root/'clip0.zip',self.root,'http://192.168.60.1:7000')
            b=rlog_capture.capture(self.root/'clip1.zip',self.root,'http://192.168.60.1:7000')
        self.assertEqual(a['bundles'],b['bundles']);self.assertEqual(len(downloads),1)
        self.assertEqual(len(list((self.root/'rlogs').glob('*.zip'))),1)


if __name__=='__main__':unittest.main()
