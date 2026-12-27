"""No vehicle, network, API keys or private recordings needed."""
import copy
import json
from pathlib import Path
import tempfile
import threading
import unittest
from types import SimpleNamespace as NS

import av
import numpy as np
from PIL import Image

import archive
import cutin
import cutin_models
import cutin_tracks as tracks
import cutin_ui
import experiments
import pipeline
import road_metrics as road
import turn_video
import turnlab


def straight(dx,dy=0.):
    return np.arange(1.,7.)[None,:,None]*np.array([dx,dy])


def group(geometry):
    return road.summarize(geometry,np.array(['a']),np.array([True]))


class RoadGeometry(unittest.TestCase):
    def test_different_speed_same_line_and_common_support(self):
        g=road.measure(straight(2.),dict(fast=straight(3.),slow=straight(1.)))
        row=group(g)
        self.assertEqual(row['span_m'][-1],6.)
        self.assertEqual(row['reference_m'][-1],12.)
        for k,p in row['paths'].items():
            self.assertEqual(p['equal_distance_m'],[0.]*6)
            self.assertEqual(p['lateral_m'],[0.]*6)
            self.assertEqual(p['longitudinal_m'][-1],6.)

    def test_right_angle_exact_distance_and_normal(self):
        q=group(road.measure(straight(1.),{'turn':straight(0.,1.)}))['paths']['turn']
        self.assertEqual(q['lateral_m'][-1],6.)
        self.assertEqual(q['longitudinal_m'][-1],6.)
        # Ten equally spaced stations, 0.6 ... 6.0 metres.
        self.assertAlmostEqual(q['equal_distance_m'][-1],3.3*np.sqrt(2),places=4)

    def test_turn_normal_is_local_and_rotation_invariant(self):
        actual=np.array([[[2,0],[4,0],[6,0],[6,2],[6,4],[6,6]]],float)
        guess=actual+[3.,1.]
        row=group(road.measure(actual,dict(x=guess)))
        self.assertEqual(row['paths']['x']['lateral_m'],[1.]*3+[3.]*3)
        self.assertEqual(row['paths']['x']['longitudinal_m'],[3.]*3+[1.]*3)
        rot=np.array([[.6,.8],[-.8,.6]])
        self.assertEqual(row,group(road.measure(actual@rot,dict(x=guess@rot))))

    def test_distance_uses_prefix_only_and_no_extrapolation(self):
        actual=straight(1.)
        guess=straight(1.)
        guess[0,2:,1]=50.
        m=road.measure(actual,dict(x=guess,y=straight(.25)))
        self.assertTrue(np.allclose(m['paths']['x']['equal_distance_m'],0.))
        self.assertEqual(m['span_m'][0,5],1.5)
        self.assertEqual(m['paths']['x']['lateral_m'][0,5],50.)

    def test_missing_optional_path_never_becomes_zero_error(self):
        actual=np.repeat(straight(2.),2,axis=0)
        partial=actual*.25
        partial[0]=np.nan
        g=road.measure(actual,{'comma':partial,'vision':actual},optional=('comma',))
        self.assertEqual(g['span_m'][:,-1].tolist(),[12.,3.])
        self.assertTrue(np.isnan(g['paths']['comma']['equal_distance_m'][0]).all())
        with self.assertRaises(ValueError):
            road.measure(actual,{'required':partial})
        with self.assertRaises(ValueError):
            road.measure(actual,{'bad':straight(2.)})

    def test_stopped_samples_are_omitted(self):
        stop=straight(0.)
        row=group(road.measure(stop,{'x':straight(1.)}))
        self.assertEqual(row['distance_n'],[0]*6)
        self.assertEqual(row['lateral_n'],[0]*6)
        self.assertEqual(row['paths']['x']['equal_distance_m'],[None]*6)
        a=straight(1.)
        a[:,3:]=a[:,2:3]
        row=group(road.measure(a,{'x':a}))
        self.assertEqual(row['lateral_n'],[1,1,1,0,0,0])
        self.assertEqual(row['paths']['x']['equal_distance_m'],[0.]*6)
        json.dumps(row,allow_nan=False)

    def test_turn_weight_not_frame_weight(self):
        a=road.mean_by_turn([[1.,3.],[1.,np.nan],[9.,5.]],['a','a','b'],[1,1,1])
        self.assertEqual(a,[5.,4.])
        self.assertIsNone(road.mean_by_turn([[4]],['a'],[0]))

    def test_training_average_boundary(self):
        def reason(speed,slow=False):
            t=NS(edge=False,route='route',speed=speed,a=12)
            return pipeline.screen(t,[t],slow)
        self.assertFalse(reason(50.))
        self.assertFalse(reason(49.99))
        self.assertTrue(reason(50.001))
        self.assertTrue(reason(50.001,True))
        self.assertTrue(reason(11.99))
        self.assertFalse(reason(4.,True))
        self.assertTrue(reason(3.99,True))


class Ranking(unittest.TestCase):
    def test_candidates_share_span_even_if_tuned_trajectory_is_shorter(self):
        data=dict(route=np.array(['a']),angle=np.array([90.]),speed=np.array([45.]),
                  id=np.array(['one']),y=straight(3.))
        raw=(np.array([0]),{'x':(straight(2.),None)})
        tuned=(np.array([0]),{'x':(straight(.5),None)})
        groups=experiments.comparison(data,{'base':raw,'tuned':tuned})
        for name in groups:
            row=groups[name]['x']['all']
            self.assertEqual(row['span_m'],[1.,2.,3.])
            self.assertEqual(row['equal_distance_m'],[0.]*3)
        with self.assertRaises(ValueError):
            experiments.comparison(data,{'base':raw,'test':(np.array([1]),raw[1])})

    def test_ranking_ties_and_missing_criteria(self):
        values={'a':dict(lateral_m=[1.],equal_distance_m=[3.],wheel_mae_deg=[30.]),
                'b':dict(lateral_m=[2.],equal_distance_m=[3.],wheel_mae_deg=[20.])}
        self.assertEqual(road.primary_rank(values),{'a':4.5,'b':4.5})
        del values['a']['wheel_mae_deg']
        self.assertFalse(road.primary_rank(values))
        del values['b']['wheel_mae_deg']
        self.assertEqual(road.primary_rank(values),{'a':2.5,'b':3.5})

    def test_one_improvement_cannot_cover_direction_or_angle_regression(self):
        base={k:dict(turns=1,errors_m=[1.,2.,3.],lateral_m=[1.,2.,3.],
                     equal_distance_m=[.2,.3,.4],wheel_mae_deg=[10.,20.,30.])
              for k in ('all','left','right')}
        candidate=copy.deepcopy(base)
        candidate['all']['errors_m'][-1]=2.
        self.assertFalse(experiments.improves(base,candidate))
        candidate['all']['equal_distance_m'][-1]=.35
        self.assertTrue(experiments.improves(base,candidate))
        for key in ('lateral_m','equal_distance_m','wheel_mae_deg','errors_m'):
            new=copy.deepcopy(candidate)
            new['right'][key][-1]+=.1
            self.assertFalse(experiments.improves(base,new))
            new=copy.deepcopy(candidate)
            new['all'][key][0]+=.1
            self.assertFalse(experiments.improves(base,new))


def track(side=1,tail=(.62,.54,.48,.4)):
    return [tracks.Point(i,i*.25,[100,100,120,130,.91,2],10.,0.,0.,0,40.,side*c,None)
            for i,c in enumerate([1.]*5+[.9,.8,.72]+list(tail))]


class EntryEvidence(unittest.TestCase):
    def test_edge_overlap_does_not_train_either_class(self):
        for side in (-1,1):
            for reason,tail in [('center',(.62,.61,.58)),('short',(.62,.61,.49)),
                                ('retreat',(.62,.6,.47,.43,.68))]:
                block=track(side,tail)
                label,idx,code,confirm=tracks.assess(block,side)
                self.assertEqual((label,code,confirm),('review',reason,None))
                self.assertEqual(tracks.windows(block,side,label,idx),[])

    def test_large_width_or_time_jump_is_held(self):
        for field,value in [('lane',61.),('t',3.8)]:
            block=track()
            setattr(block[9],field,value)
            self.assertEqual(tracks.assess(block,1),('review',8,'geometry',None))

    def test_radar_consistency_left_and_right(self):
        for side in (-1,1):
            for after,ident,reason in ((1.,2,'paired'),(3.,2,'radar'),(1.,7,'identity')):
                block=track(side)
                for i,p in enumerate(block):
                    p.radar=(2 if i<8 else ident,10.,-side*(3. if i<8 else after),0.,0.)
                stamp=tracks.assess(block,side)
                self.assertEqual(stamp[1:3],(8,reason))
                if reason=='paired':
                    self.assertEqual(stamp,('enter',8,'paired',11))
                    self.assertTrue(all(i<8 for i,_ in tracks.windows(block,side,'enter',8)))
                else:
                    self.assertEqual(stamp[0],'review')
            self.assertEqual(tracks.assess(track(side),side),('enter',8,'vision',11))

    def test_labels_can_be_overridden_without_using_preview_tail(self):
        frames=[dict(i=i,t=i*.25,box=[0,0,1,1]) for i in range(10)]
        index={i:dict(i=i,t=i*.25,car=[8.]) for i in range(40)}
        timeline=cutin_ui.review_frames({'frames':frames},index)
        self.assertEqual((len(timeline),len(frames)),(26,10))
        self.assertTrue(all(a['box'] is None for a in timeline[10:]))
        for label in ('enter','pass','skip'):
            self.assertEqual(cutin.edited({'a':dict(label=label,index=6)},'a','review',8,10),(label,6,True))
        with self.assertRaises(ValueError):
            cutin.edited({'a':dict(label='enter',index=10)},'a','review',8,10)

    def test_negative_only_split_no_positive_claims(self):
        truth=np.zeros((3,3))
        scores=cutin_models.score(truth,np.array([[1.]*3,[0.]*3,[.5]*3]))
        for s in scores:
            self.assertEqual((s['fp'],s['tn']),(2,1))
            self.assertIsNone(s['precision'])
            self.assertIsNone(s['recall'])
            self.assertIsNone(s['f1'])


class Replay(unittest.TestCase):
    def test_projection_preserves_observed_left_and_right(self):
        p=straight(5.)[0]
        self.assertEqual(len(turn_video.ground(p,None)),0)
        pose=(np.eye(3),1.2)
        a=turn_video.ground(p,pose)
        b=turn_video.ground(p+[0.,1.],pose)
        self.assertTrue(np.all(b[:,0]>a[:,0]))
        self.assertTrue(np.all(np.diff(a[:,1])<0))
        self.assertTrue(np.all(turn_video.ground(p,pose,20.)[:,0]<a[:,0]))

    def test_reject_replay_when_recording_or_model_changed(self):
        rows=[{'구간 번호':'2','광각 프레임':'13','주 카메라 프레임':'14','콤마 촬영 ns':'228',
               '복원 전방 m':'1','복원 오른쪽 m':'0','결합 전방 m':'1','결합 오른쪽 m':'0',
               '콤마 전방 m':'1','콤마 오른쪽 m':'0','미래 실측 °':'0'}]*6
        path=np.array([[1.,0.]]*6)
        def confirm(fid=13,pred=path):
            return turn_video._anchor(rows,NS(number=2),fid,14,228,path,path,pred,None,np.zeros(7))
        np.testing.assert_allclose(confirm()[0],path)
        with self.assertRaises(ValueError):
            confirm(fid=14)
        with self.assertRaises(ValueError):
            confirm(pred=path+1.)

    def test_stop_before_creating_movie(self):
        stop=threading.Event()
        stop.set()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(archive.Stop):
                turn_video.export(Path(d),[],lambda *_:None,stop)
            self.assertFalse(list(Path(d).iterdir()))

    def test_h264_constant_rate_repeated_images(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'비교.mp4'
            img=Image.new('RGB',turn_video.SIZE,'black')
            count=turn_video.encode(p,[(img,4),(img,2)],lambda:None)
            with av.open(str(p)) as movie:
                frames=list(movie.decode(video=0))
                self.assertEqual(count,len(frames))
                self.assertEqual(len(movie.streams),1)
                np.testing.assert_allclose(np.diff([fr.time for fr in frames]),1./turn_video.FPS)

    def test_legacy_results_still_open(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)/'20250101'
            folder.mkdir()
            (folder/'summary.json').write_text('{"version":"1.6.0"}',encoding='utf-8')
            for f in ('결과.html','turn_model.npz','cnn_gru.npz','vehicle_mlp.npz','fusion.npz'):
                (folder/f).touch()
            self.assertEqual(turnlab.latest(Path(d))[0],folder)


if __name__=='__main__':
    unittest.main()
