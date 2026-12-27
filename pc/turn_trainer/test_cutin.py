"""All tests run offline. Only synthetic drives, cameras, and API responses."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import json
import numpy as np

import archive
import auto_import as auto
import cutin
import cutin_detector as det
import cutin_source as src
import cutin_models as models
import cutin_tracks as tr
import coach
import analysis_api
import local_key
import turnlab
from test_auto import Device,A,B,recording,movie,nothing
from test_coach import SAMPLE


def point(i,center):
    return tr.Point(i,i*.25,[100,100,120,134,.9,2],10.,0.,0.,0,40.,center,None)


def dataset():
    from itertools import product
    d={}
    rng=np.random.default_rng(3)
    values=list(product(range(3),range(2),range(7)))
    d['images']=rng.integers(0,255,size=(len(values),4,24,48),dtype=np.uint8)
    d['states']=rng.normal(size=(len(values),4,24)).astype(np.float32)
    d['y']=np.array([[v and i<2,v and i<4,v] for _,v,i in values],int)
    d['side']=np.array([-1 if i%2 else 1 for _,_,i in values])
    d['manual']=np.zeros(len(values),int)
    d['split']=np.array([r for r,_,_ in values])
    d['route']=np.array(['private-drive-'+str(r) for r,_,_ in values])
    d['event']=np.array([r*2+v for r,v,_ in values])
    d['tick']=np.arange(len(values))
    return d


class Tracks(unittest.TestCase):
    def test_crossing_both_sides_and_future_exclusion(self):
        for side in (-1,1):
            rows=[point(i,c*side) for i,c in enumerate([1.1]*5+[.94,.84,.78,.61,.49,.4,.35])]
            y,idx=tr.classify(rows,side)
            self.assertEqual((y,idx),('enter',8))
            w=tr.windows(rows,side,y,idx)
            self.assertEqual(w[0],(3,[0,0,1]))
            self.assertEqual(w[-1],(7,[1,1,1]))
            before=tr.features(rows[:4],side)
            rows[-1].speed=42
            np.testing.assert_array_equal(before,tr.features(rows[:4],side))
            self.assertEqual(before.shape,(4,24))
            self.assertTrue(all(i<idx for i,_ in w))

    def test_pass_or_not_enough_future(self):
        group=[point(i,-1.) for i in range(14)]
        self.assertEqual(tr.classify(group,-1)[0],'pass')
        self.assertEqual(tr.windows(group[:9],-1,'pass',6),[])
        self.assertEqual(tr.windows(group,-1,'review',6),[])
        self.assertEqual(tr.windows(group,-1,'skip',6),[])
        self.assertEqual(len(tr.windows(group,-1,'pass',6)),3)
        group[7].center=-.4
        self.assertEqual(tr.classify(group,-1)[0],'review')

    def test_no_stale_or_ambiguous_data(self):
        self.assertEqual(src.nearest([(1,'a'),(2,'b')],1.1,.2),'a')
        self.assertIsNone(src.nearest([(1,'a')],.7,.2))
        self.assertIsNone(src.nearest([(1,'a')],1.3,.2))
        self.assertIsNone(tr.project(dict(cal=None,lanes=[])))
        row=dict(cal=[0]*6,car=[10.,0,0,0],radar=[[32,9,0,0,0],[39,9,.03,0,0]])
        self.assertIsNone(tr.radar_match(row,192,20))
        row['radar'].pop()
        self.assertEqual(tr.radar_match(row,192,20)[0],32)
        b=[20,20,45,60,.9,2]
        self.assertEqual(tr.link([[(row,b)]],[b,b]),({},set()))
        self.assertEqual(len(list(tr.tracks([dict(boxes=[b],t=x) for x in (1,1.25,1.7)]))),2)

    def test_exclude_ego_change_and_gap(self):
        rows=[(dict(i=i,t=i*.25,car=[5,0,0,int(i==4)],cal=[0]*6,radar=[]),[196,100,217,140,.8,2]) for i in range(10)]
        lines=[np.array([[x,110],[x,180]]) for x in (172,212)]
        self.assertEqual([len(x) for x in tr.points(rows,{i:lines for i in range(10)})],[4,5])
        self.assertIsNone(tr.boundary(lines,200))

    def test_wire_projection(self):
        e=archive.SCHEMA.Event.new_message(logMonoTime=10**9)
        r=e.init('liveTracks')
        p=r.init('points',1)[0]
        p.id=54
        p.measured=True
        p.d=8.5
        p.y=1.
        s=src.Signals()
        s('liveTracks',e,1.)
        self.assertEqual(s.radar[-1][1][0][0],54)
        r.errors.can=True
        s('liveTracks',e,1.1)
        self.assertEqual(s.radar[-1][1],[])

    def test_decoding_and_detector(self):
        raw=np.array([[3,30,29,71,.6,2],[1,20,50,76,.91,0],[2,20,52,77,.24,3],[1,np.nan,60,60,.91,7]])
        self.assertEqual(src.decode_boxes(raw),[[3,22,29,63,.6,2]])
        rgb=np.random.default_rng(1).integers(0,255,(240,384,3),dtype=np.uint8)
        boxes=[[100,100,151,140,.7,2]]
        x,y=det.training_rows(rgb,boxes,np.random.default_rng(2))
        self.assertEqual(x.shape[1],det.FEATURES)
        net=det.fit((x,y),nothing)
        self.assertTrue(np.isfinite(net['W']).all())
        self.assertIsInstance(det.detect(net,rgb),list)
        self.assertEqual(det.compare(boxes,boxes*2).tolist(),[1,1,0])
        self.assertEqual(det.scores([0,4,0])['recall'],None)

    def test_group_partition_and_no_optimistic_single_class(self):
        d=dataset()
        a,b=models.split(list('abcdefghij'),list('abc'))
        self.assertFalse(a&b)
        self.assertTrue(a&set('abc') and b&set('abc'))
        m=models.metrics(d,d['split']==2,d['y'][d['split']==2])
        self.assertTrue(models.sufficient(m))
        self.assertEqual(m['all'][2]['brier'],0)
        d['y'][:]=0
        self.assertFalse(models.testable(d))
        self.assertFalse(models.sufficient(models.metrics(d,d['split']==2,d['y'][d['split']==2])))

    def test_review_edits(self):
        self.assertEqual(cutin.edited({},'k','pass',4,8),('pass',4,False))
        self.assertEqual(cutin.edited({'k':dict(index=6,label='enter')},'k','pass',4,8),('enter',6,True))
        with self.assertRaises(ValueError):
            cutin.edited({'k':dict(index=-1,label='enter')},'k','pass',4,8)


class Offline(unittest.TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home=Path(tmp.name)
        self.store=self.home/'store'
        self.store.mkdir()
        auto.write_json(self.home/auto.PROFILE,dict(enabled=True,store=str(self.store)))

    def test_on_records_never_enter_turn_training(self):
        packets=movie()
        ch=Device({A:recording(packets,b'1'),B:recording(packets)})
        auto.sync(ch,self.store,nothing,nothing)
        self.assertEqual(len(list(cutin.approved(self.store))),1)
        result=auto.sync(ch,self.store,nothing,nothing,assisted=True)
        self.assertEqual(result['new'],1)
        self.assertEqual(len(list(cutin.approved(self.store))),2)
        self.assertEqual([p.name for p,_ in auto.approved(self.store)],[B])
        self.assertEqual(auto.sync(ch,self.store,nothing,nothing,assisted=True)['new'],0)
        auto.write_json(self.home/src.CONFIG,dict(automatic=True,assisted=True))
        with patch.object(cutin,'run',return_value=(Path('test'),dict(when='now'))) as call:
            cutin.automatic(self.home,self.store,nothing,nothing)
            cutin.automatic(self.home,self.store,nothing,nothing)
            call.assert_called_once()

    def test_assisted_only_no_turn_pollution(self):
        ch=Device({A:recording(movie(),b'1')})
        auto.write_json(self.home/src.CONFIG,dict(automatic=True,assisted=True))
        with patch.object(auto,'connect',return_value=ch),patch.object(cutin,'run',return_value=(Path('x'),dict(when='now'))) as call:
            self.assertEqual(auto.watch(self.home,once=True),0)
            call.assert_called_once()
        self.assertFalse((self.store/'학습결과').exists())
        self.assertEqual(auto.approved(self.store),[])

    def test_empty_video_cache_reuse_and_old_result(self):
        p=self.store/A
        p.mkdir()
        for k,v in recording(movie(),b'1').items():
            (p/k).write_bytes(v)
        model=self.home/'fake.onnx'
        model.write_bytes(b'x')
        auto.write_json(self.home/src.CONFIG,dict(model=str(model)))
        with patch.object(src,'check_model'),patch.object(src,'Teacher') as teacher:
            teacher.return_value.detect.return_value=[]
            path,info=cutin.run(self.home,[p])
            second,_=cutin.run(self.home,[p])
            self.assertEqual(path,second)
            self.assertEqual(teacher.call_count,1)
            self.assertFalse(info['models'])
            self.assertTrue((path/cutin.REPORT).is_file())
            self.assertFalse((path/coach.JOB).exists())
            with self.assertRaises(ValueError):
                cutin.run(self.home,[self.home/'missing'])
            self.assertEqual(cutin.latest(self.home)[0],path)
        with self.assertRaises(ValueError):
            src.check_model(model)

    def test_training_analysis_and_reuse(self):
        data=dataset()
        folder=cutin.output(self.home)/'20261227-020202-012345'
        folder.mkdir(parents=True)
        auto.write_json(self.home/coach.CONFIG,dict(enabled=True))
        cfg={k:dict(v,epochs=2) for k,v in models.BASE.items()}
        base=models.experiment(data,cfg,folder,nothing,nothing)
        np.savez_compressed(folder/'windows.npz',**data)
        info=dict(task='cutin',models=base,windows_hash=auto.file_hash(folder/'windows.npz'),version='1.4.0')
        auto.write_json(folder/'summary.json',info)
        coach.queue(folder)
        with patch.object(local_key,'read',return_value=''):
            coach.process(self.home,folder)
        self.assertEqual(auto.read_json(folder/coach.JOB)['state'],'key')
        with patch.object(local_key,'read',return_value='fake'),patch.object(analysis_api,'ask',
                 return_value=(SAMPLE,dict(input_tokens=2,output_tokens=3))) as ask:
            with patch.object(models,'experiment',side_effect=RuntimeError('test')):
                coach.process(self.home,folder,force=True)
            self.assertTrue((folder/coach.PLAN).is_file())
            coach.process(self.home,folder,force=True)
            coach.process(self.home,folder,force=True)
            ask.assert_called_once()
            payload=json.dumps(ask.call_args.args[0])
            for forbidden in ('private-drive','holdout','images','path','windows_hash','fake'):
                self.assertNotIn(forbidden,payload)
        result=auto.read_json(folder/coach.RESULT/'analysis.json')
        self.assertFalse(result['deployment'])
        self.assertTrue(result['reused_plan'])
        self.assertNotIn('<script>',(folder/coach.RESULT/coach.REPORT).read_text(encoding='utf8'))
        cutin.verify_files(folder/coach.RESULT,result['models'])
        self.assertEqual(models.decision(base,base),'기존 설정 유지')
        with np.load(folder/'probabilities.npz',allow_pickle=False) as f:
            for name in models.STEMS.values():
                self.assertTrue((np.diff(f[name],axis=1)>=0).all())

    def test_preserve_old_turn_reports(self):
        old=self.home/'학습결과'/'20261226-100000-000001'
        old.mkdir(parents=True)
        auto.write_json(old/'summary.json',dict(version='1.3.1'))
        for name in ('결과.html','turn_model.npz','cnn_gru.npz'):
            (old/name).touch()
        self.assertEqual(turnlab.latest(old.parent)[0],old)


if __name__=='__main__':
    unittest.main()
