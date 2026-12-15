"""Native road display and observation transport, no camera or vehicle required."""
from types import SimpleNamespace
import unittest

import numpy as np

from . import live, native_surface, resident_inference as resident, track_bridge, trial_capture
from .cutin_observer import lane_bounds
from .test_resident_inference import FakeDetector, header
from .test_trial_transport import fixture, selection
from .driving_models import MODELS


def scene():
    packet, row = fixture()
    row.pop('perception_features')
    row.update(road_source=track_bridge.NATIVE_ROAD,width=964,height=604,detections=[])
    packet.update(calibration={'valid':True,'sensor':'ox03c10','height_m':1.2,'rpy':[0.,0.,0.]})
    model=packet['state']['model']
    xs=[i*1.5 for i in range(33)]
    model['position']['x']=xs
    model['laneLines']=[dict(x=xs,y=[n]*33) for n in (-5.4,-1.8,1.8,5.4)]
    model['laneLineProbs']=[.1,.98,.98,.1]
    model['roadEdges']=[dict(x=xs,y=[n]*33) for n in (-4.,4.)]
    model['roadEdgeStds']=[.1,.2]
    return packet,row,model


class NativeRoad(unittest.TestCase):
    def test_road_and_visible_footprints(self):
        packet,row,model=scene()
        masks,info=native_surface.render(row,packet)
        self.assertTrue(info['cutin_allowed'])
        self.assertTrue(masks[0,460,482])
        self.assertFalse(masks[0,100,482])
        self.assertIsNotNone(lane_bounds(masks[1],460,np,projected=True))
        row['detections']=[dict(class_id=0,confidence=.8,box=[451,400,510,500])]
        masked,_=native_surface.render(row,packet)
        self.assertFalse(masked[0,460,482])
        model['laneLineProbs'][1]=.2
        edges,info=native_surface.render(row,packet)
        self.assertFalse(info['cutin_allowed'])
        self.assertFalse(edges[1].any())
        model['roadEdgeStds'][1]=1.
        self.assertIsNone(native_surface.render(row,packet)[0])

    def test_clock_calibration_crossover_and_width_rejection(self):
        for change in ('frame','clock','calibration','crossed','edge','short','nonfinite'):
            with self.subTest(change=change):
                p,r,m=scene()
                if change=='frame':r['source_frame_id']+=1
                if change=='clock':r['source_timestamp_eof_ns']+=1
                if change=='calibration':p['calibration']['valid']=False
                if change=='crossed':m['laneLines'].reverse()
                if change=='edge':m['roadEdges'][1]['y']=[1.1]*33
                if change=='short':m['position']['x']=[0.]*33
                if change=='nonfinite':m['position']['y'][0]=float('nan')
                self.assertIsNone(native_surface.render(r,p)[0])

    def test_curving_and_lane_change_block_entry_display(self):
        p,r,m=scene()
        m['meta']={'laneChangeState':'laneChangeStarting'}
        self.assertFalse(native_surface.render(r,p)[1]['cutin_allowed'])
        m['meta']={}
        m['action']['desiredCurvature']=.02
        self.assertFalse(native_surface.render(r,p)[1]['cutin_allowed'])

    def test_trial_preserves_exact_sources_without_legacy_logits(self):
        p,r,_=scene()
        for key in MODELS:
            self.assertEqual(trial_capture.selected_model(selection(key))['id'],key)
        self.assertEqual(trial_capture.verify(p,r)[0],100.)
        r['source_timestamp_eof_ns']+=1
        with self.assertRaises(ValueError):trial_capture.verify(p,r)
        r.pop('road_source')
        with self.assertRaises(ValueError):trial_capture.verify(p,r)

    def test_worker_sends_vehicle_only_before_preview(self):
        class Detector(FakeDetector):
            args=SimpleNamespace(native_road=True)
            def process(self, frame, session, received, observation_ready=None):
                result={'width':16,'height':16,'_masks':None,'detections':[],
                        'processing_ms':1.,'road_source':track_bridge.NATIVE_ROAD}
                observation_ready(result)
                return result,b'jpeg'
        replies=[]
        worker=resident.Worker(Detector(),'models',lambda:10.)
        reply,data=worker.handle(dict(header(),early_observation=True),bytes(768),replies.append)
        self.assertEqual(reply['mask_bytes'],0)
        self.assertEqual(data,b'jpeg')
        self.assertEqual(len(replies),1)
        row=dict(replies[0]['result'],session='s',source_frame_id=4,source_timestamp_eof_ns=10)
        hashes={'engine':'e'*64,'profile':'f'*64}
        prepared=track_bridge.pack_packet(row,None,hashes,False)
        self.assertEqual(prepared['road_source'],track_bridge.NATIVE_ROAD)
        self.assertTrue({'masks','boundaries','path'}.isdisjoint(prepared))
        self.assertIsNone(track_bridge.pack_packet(row,None,dict(hashes,road_engine='a'*64),False))
        self.assertIsNone(track_bridge.pack_packet(row,np.zeros((2,16,16),bool),hashes,False))

    def test_no_segmentation_engine_in_deployed_arguments(self):
        import inspect
        from . import device_setup
        for function in (resident.serve,device_setup.observe):
            self.assertNotIn('yolop-fp16.plan',inspect.getsource(function))
        self.assertIn('--native-road',live.parser().format_help())

    def test_replay_projects_only_from_verified_context_and_keeps_legacy_labels_separate(self):
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        from .replay_ui import Library

        context,row,_=scene()
        row.update(trial_capture={'source_context':context},received_monotonic_s=22.,index=1)
        with tempfile.TemporaryDirectory() as directory:
            sample=Path(directory)/'sample.zip'
            sample.write_bytes(b'logging-fixture')
            with patch('tools.sidevision.replay_ui.read_event',return_value=({},[row],{})):
                clip,rows,data=Library(directory).read('sample.zip')
            self.assertTrue(clip['frames'][0]['has_masks'])
            self.assertNotIn('native_path_in_yolop_road_fraction',clip['frames'][0]['assessment'])
            self.assertTrue(all(data[k].startswith(b'\x89PNG') for k in rows[0]['masks']))
            self.assertNotIn('masks',row)


class CutinSettingsTests(unittest.TestCase):
    def run_series(self, *, clipped, score, sensitivity=0, percent=25, enabled=True, right=False,
                   points=(150,166,180,215,222), gap=False):
        import tempfile
        from pathlib import Path
        from .cutin_observer import Observer
        masks=np.zeros((2,400,800),dtype=bool)
        masks[1,:,199:202]=masks[1,:,599:602]=True
        with tempfile.TemporaryDirectory() as root:
            observer=Observer(Path(root)/'events.jsonl')
            observer.configure(enabled,sensitivity,percent)
            result=[]
            for i,x in enumerate(points):
                x1,x2=(0,x) if clipped else (x-45,x+45)
                if right:x1,x2=800-x2,800-x1
                d=dict(class_id=2,confidence=score,box=[x1,200,x2,320],track_id=44)
                row=dict(height=400,width=800,index=i,session='s',received_monotonic_s=i*.1,road_source='modelV2-v1',
                         detections=[] if gap and i==2 else [d])
                result.append(observer.observe(row,masks,observer.epoch))
            old=observer.epoch
            observer.set_enabled(False)
            self.assertIsNone(observer.observe(row,masks,old))
            self.assertIsNone(observer.latest)
            return result

    def test_shared_switch_percentage_and_approach(self):
        for right in (True,False):
            items=self.run_series(clipped=True,score=.25,right=right)
            self.assertEqual(items[2]['stage'],'approach')
            self.assertNotIn('confirmed_s',items[2])
            self.assertEqual(items[-1]['kind'],'side')
            self.assertEqual(items[-1]['side'],'right' if right else 'left')
            self.assertFalse(any(self.run_series(clipped=True,score=.25,percent=26,right=right)))
        for clipped in (True,False):
            self.assertFalse(any(self.run_series(clipped=clipped,score=.95,enabled=False)))
            self.assertFalse(any(self.run_series(clipped=clipped,score=.96,points=[170]*5)))
            self.assertFalse(any(self.run_series(clipped=clipped,score=.96,gap=True)))
            self.assertIsNone(self.run_series(clipped=clipped,score=.96,points=(150,166,180,160))[-1])

    def test_general_scores_do_not_override_side_percentage(self):
        for level,score in ((-1,.45),(0,.35),(1,.25)):
            self.assertFalse(any(self.run_series(clipped=False,score=score-.001,sensitivity=level)))
            items=self.run_series(clipped=False,score=score,sensitivity=level,percent=100)
            self.assertEqual(items[-1]['kind'],'normal')
            self.assertFalse(any(self.run_series(clipped=True,score=.99,sensitivity=level,percent=100)))


class FlankWarningTests(unittest.TestCase):
    def series(self, edges, *, right=False, period=.05, bottom=222, missing=(), reason='no_reliable_boundaries',
               lost=(), split=None, scores=(), level=0, grow=False, shift=False, change_class=None):
        import tempfile
        from pathlib import Path
        from .cutin_observer import Observer
        results=[]
        with tempfile.TemporaryDirectory() as root:
            obs=Observer(Path(root)/'events.jsonl')
            obs.configure(True,level,25)
            for i,edge in enumerate(edges):
                masks=np.zeros((2,400,800),dtype=bool)
                dx=110-edge if shift else 0
                masks[1,:,199+dx:202+dx]=masks[1,:,599+dx:602+dx]=True
                x1,x2=(edge-100,edge)
                if grow:x1=240-edge
                if shift:x1,x2=10,110
                if right:x1,x2=800-x2,800-x1
                d=dict(class_id=7 if i==change_class else 2,confidence=scores[i] if scores else .9,
                       box=[x1,125,x2,bottom],track_id=42)
                row=dict(height=400,width=800,index=i,session='live',received_monotonic_s=i*period,
                         route_id='a' if split is None or i<split else 'b',road_source='modelV2-v1',
                         detections=[] if i in lost else [d])
                if i in missing:
                    obs.unavailable(row,reason)
                    self.assertIsNone(obs.latest)
                    self.assertIsNone(obs.approach)
                    results.append(None)
                else:
                    results.append(obs.observe(row,masks,obs.epoch))
            return results

    def test_approach_outside_then_two_inside_before_centre(self):
        for right in (False,True):
            for period in (.049,.1,.2):
                items=self.series([110,132,150,173,193,204,211],right=right,period=period)
                self.assertEqual(items[:2],[None,None])
                self.assertEqual(items[2]['stage'],'approach')
                self.assertEqual(items[2]['track'],42)
                self.assertNotIn('confirmed_s',items[5] or {})
                entry=items[-1]
                self.assertEqual(entry['side'],'right' if right else 'left')
                self.assertEqual(entry['kind'],'normal')
                self.assertEqual((entry['first_inside_frame'],entry['confirmed_frame']),(5,6))
                self.assertAlmostEqual(entry['confirmed_s'],6*period)

    def test_no_early_event_from_growth_projection_or_existing_overlap(self):
        for opts in (dict(shift=True),dict(grow=True),dict(bottom=190)):
            self.assertFalse(any(self.series([140,152,165,180,205,215],**opts)))
        for edges in ([205,211,216,224,230],[160]*10,[170,155,143,125,110],[122,124,123,125,123]):
            self.assertFalse(any(self.series(edges)))

    def test_one_missing_lane_pair_keeps_only_verified_outside_motion(self):
        edges=[110,132,158,182,196,202,206,213]
        for dt in (.05,.1,.2):
            result=self.series(edges,missing=(5,),period=dt)
            self.assertIsNone(result[5])
            self.assertNotIn('confirmed_s',result[6] or {})
            self.assertEqual(result[7]['confirmed_frame'],7)
        for extra in (dict(split=5),dict(split=6),dict(lost=(5,)),dict(reason='invalid_projection'),
                      dict(reason=None),dict(change_class=5),dict(scores=[.8]*5+[.1,.8,.8])):
            self.assertFalse(any(self.series(edges,missing=(5,),**extra)[5:]))
        self.assertFalse(any(self.series(edges,missing=(4,5))[4:]))

    def test_no_stale_track_history_or_fresh_warning_after_reversal(self):
        for opts in (dict(lost=(3,)),dict(split=3),dict(change_class=3),dict(period=.5)):
            self.assertFalse(any(self.series([110,135,150,190,204,215],**opts)[3:]))
        items=self.series([110,135,150,120])
        self.assertEqual(items[2]['stage'],'approach')
        self.assertIsNone(items[-1])
        items=self.series([110,135,150]+[150]*15)
        self.assertEqual(items[3]['observed_s'],items[2]['observed_s'])
        self.assertIsNone(items[-1])

    def test_general_thresholds_and_no_centre_duplicate(self):
        for level,score in ((-1,.45),(0,.35),(1,.25)):
            edges=[110,130,155,185,206,215,245,270,285]
            self.assertFalse(any(self.series(edges,level=level,scores=[score-.001]*len(edges))))
            items=self.series(edges,level=level,scores=[score]*len(edges),bottom=320)
            self.assertEqual(items[2]['stage'],'approach')
            self.assertEqual([x.get('confirmed_frame') for x in items[5:]],[5]*4)
