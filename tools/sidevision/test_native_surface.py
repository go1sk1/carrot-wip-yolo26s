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
