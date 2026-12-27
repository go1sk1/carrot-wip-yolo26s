"""Synthetic regression tests for the PC-only road/acceleration steering learner."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import archive
import pipeline
import steering
import turn_memory as memory
import turn_models as tm
import turn_review as review
import turn_scene as scene
from test_turn_memory import examples, nothing


def bend(sign=1., offset=0.):
    # Exact circle at all sampling stations. Vehicle axes are right positive.
    x=np.unique(np.r_[0.,scene.STATIONS,25.])
    return SimpleNamespace(x=x,y=offset+sign*(np.sqrt(50.**2-x*x)-50.))


def road(sign=1.):
    left,right=bend(sign,-1.8),bend(sign,1.8)
    return SimpleNamespace(laneLines=[left,left,right,right],laneLineProbs=[0.,.95,.9,0.],
                           laneLineStds=[0.,.1,.1,0.],roadEdges=[bend(sign,-4.),bend(sign,4.)],
                           roadEdgeStds=[1.,1.],frameId=2,frameIdExtra=7,timestampEof=970_000_000)


def sample_context():
    return np.array([.6,.1,1.,.020,.015,.7,1.,.05])


class CausalPerception(unittest.TestCase):
    def test_circle_and_mirror(self):
        for sign in (1.,-1.):
            a,b,q,src=scene.geometry(road(sign))
            self.assertEqual(src,1)
            self.assertGreater(q,.7)
            np.testing.assert_allclose([a,b],[.02*sign]*2,atol=1.e-8)

    def test_reject_unknown_crossed_or_too_short_lines(self):
        m=road()
        m.laneLineProbs=[.01]*4
        self.assertEqual(scene.geometry(m)[3],3)
        m.roadEdgeStds[0]=10.
        self.assertEqual(scene.geometry(m)[3],4)
        m.roadEdges[1].x[-1]=10.
        self.assertEqual(scene.geometry(m),(0.,0.,0.,0))
        m=road()
        m.roadEdges=[]
        m.laneLines[2].y[-2]=-12.
        self.assertEqual(scene.geometry(m)[2],0.)
        m=road()
        m.laneLineProbs[2]=.01
        self.assertEqual(scene.geometry(m)[3],2)
        m.laneLines[1].y[1]=float('nan')
        self.assertEqual(scene.geometry(m)[3],3)

    def test_sensor_wire_and_publication_cutoff(self):
        signals=steering.Signals()
        ev=archive.SCHEMA.Event.new_message()
        ev.init('initData').gitBranch=scene.BRANCH
        signals.observe('initData',ev)
        self.assertTrue(signals.scene.hybrid)
        ev=archive.SCHEMA.Event.new_message()
        ev.init('carState').aEgo=-1.25
        self.assertAlmostEqual(ev.carState.aEgo,-1.25)
        past,future=road(),road(-1.)
        future.frameId=9
        future.frameIdExtra=10
        for t,m in [(990_000_000,past),(1_000_000_001,future)]:
            signals.scene.observe_model(SimpleNamespace(logMonoTime=t,modelV2=m))
        signals.scene.accel=[(i*10_000_000,-.5 if i<=80 else 1. if i<=100 else 8.) for i in range(50,110)]
        frames=[(0,7,970_000_000,0,0),(1,10,970_000_000,0,0)]
        stamps={2:970_000_000,9:970_000_000}
        part=[None]*3+[frames,{},stamps,signals]
        h=np.zeros((3,4))
        history=scene.History([part])
        values=history.sample(1_000_000_000,h)
        np.testing.assert_allclose(values[:5],[1.,-.5,1.,.02,.02])
        self.assertGreater(values[5],0.)
        self.assertLess(history.sample(1_000_000_001,h)[3],0.)
        self.assertEqual(history.sample(1_200_000_000,h)[5],0.)
        stamps[2]+=1
        self.assertEqual(scene.History([part]).sample(1_000_000_000,h)[5],0.)
        stamps[2]-=1
        frames[0]=(0,7,940_000_000,0,0)
        self.assertEqual(scene.History([part]).sample(1_000_000_000,h)[5],0.)

    def test_dropped_or_invalid_acceleration_uses_only_previous_speed(self):
        h=np.zeros((3,4))
        h[:,0]=[5.,4.8,4.7]
        for readings in ([],[(i*10_000_000,1.) for i in range(50,101) if not 70<i<80],
                         [(i*10_000_000,np.nan if i==81 else 1.) for i in range(50,101)]):
            signals=steering.Signals()
            signals.scene.accel=readings
            past=scene.History([[None]*3+[[],{},{},signals]])
            np.testing.assert_allclose(past.sample(10**9,h)[:3],[-.4,-.8,0.])

    def test_missing_geometry_not_a_straight_observation(self):
        unknown=np.array([[1.,1.,0.,0.,0.]])
        known=np.array([[1.,1.,.05,.05,.7]])
        self.assertEqual(memory._drive_dist(unknown,known)[0,0],0.)
        unknown[0,4]=.8
        self.assertGreater(memory._drive_dist(unknown,known)[0,0],1.)


class DriverModel(unittest.TestCase):
    def test_acceleration_and_curvature_change_winding_forecast(self):
        for axis in (0,3):
            a=examples()[2]  # left turn, initially +80 degrees
            a['scene']=sample_context()
            b=copy.deepcopy(a)
            a['scene'][axis]=1.5 if axis==0 else .05
            b['scene'][axis]=-a['scene'][axis]
            a['wheel_deg']=np.array([110.,140.,150.,140.,110.,90.])
            b['wheel_deg']=np.array([60.,40.,20.,10.,0.,0.])
            data=tm.pack([a,b])
            f=tm.inputs(data,slice(None))
            bank=memory.train(f,data['y'],data['wheel_deg'],np.array([.5,.5]))
            np.testing.assert_allclose(bank['change'][:,0],[30.,-20.])
            path,angles=memory.predict(bank,f,data['origin'],np.full((2,6),80.))
            self.assertGreater(angles[0,1],angles[1,1]+10.)
            np.testing.assert_allclose(path[0],path[1])
            np.testing.assert_allclose(angles[0,3:],angles[1,3:])
            with self.assertRaises(ValueError):
                memory.predict(bank,{k:v for k,v in f.items() if k!='scene'},data['origin'],angles)

    def test_roundtrip_corrupt_model_and_held_out_labels(self):
        samples=examples()
        for a in samples:
            a.update(scene=sample_context(),hybrid=True,wheel_now=float(-a['x'][10]))
        altered=copy.deepcopy(samples)
        for a in altered[:4]:
            a['wheel_deg']*=-3.
            a['comma_deg']*=2.
            a['y']+=5.
        nets,summary=pipeline.fit(samples,nothing,nothing)
        pipeline.fit(altered,nothing,nothing)
        self.assertEqual(summary['driver']['measured'],len(samples))
        for a,b in zip(samples[:4],altered[:4]):
            np.testing.assert_allclose(a['wheel_predictions']['fusion'],b['wheel_predictions']['fusion'])
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'fusion.npz'
            model=nets[tm.FUSION]
            tm.save(tm.FUSION,path,model)
            f=tm.inputs(tm.pack(samples),slice(None))
            other=tm.load(tm.FUSION,path)
            for a,b in zip(tm.predict(tm.FUSION,model,f),tm.predict(tm.FUSION,other,f)):
                np.testing.assert_allclose(a,b)
            model['memory']['drive'][0,4]=2.
            tm.save(tm.FUSION,path,model)
            with self.assertRaises(ValueError):
                tm.load(tm.FUSION,path)

    def test_format_two_does_not_read_scene(self):
        samples=examples()
        net=pipeline.fit(samples,nothing,nothing)[0][tm.FUSION]
        f=tm.inputs(tm.pack(samples),slice(None))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'old.npz'
            tm.save(tm.FUSION,path,net)
            with np.load(path) as saved:
                self.assertEqual(int(saved['version']),2)
            old=tm.load(tm.FUSION,path)
            before=tm.predict(tm.FUSION,old,f)
            f['scene']=np.full((len(samples),scene.WIDTH),np.nan)
            for a,b in zip(before,tm.predict(tm.FUSION,old,f)):
                np.testing.assert_allclose(a,b)

    def test_cache_metadata_and_mask(self):
        for j,bad in [(0,13),(2,.5),(3,.2),(4,np.nan),(5,-1.),(6,5.),(7,.21)]:
            a=sample_context()
            a[j]=bad
            with self.assertRaises(ValueError):
                scene.validate(a[None],1)


class PCReview(unittest.TestCase):
    def check_case(self,sign=1.,**changes):
        x=np.zeros(408)
        x[8:11]=[6.,-.25*sign,-80.*sign]
        x[6]=-75.*sign
        context=sample_context()
        context[3:5]*=sign
        args=dict(hybrid=True,manual=True,fold=1,x=x,scene=context,
                  base=np.array([70.,90.])*sign,prediction=np.array([95.,110.])*sign)
        args.update(changes)
        return review.compare(**args)

    def test_agreement_and_release_gates(self):
        for sign in (1.,-1.):
            self.assertEqual(self.check_case(sign)['gap'],[25.,20.])
        for change in (dict(base=[90.,100.]),dict(base=[70.,115.]),dict(base=[-75.,-60.]),
                       dict(prediction=[98.,87.]),dict(prediction=[65.,80.]),dict(x=np.zeros(408))):
            self.assertEqual(self.check_case(**change)['status'],review.KEEP)
        for change in (dict(hybrid=False),dict(manual=False),dict(fold=0),dict(base=[np.nan,60.]),
                       dict(scene=np.zeros(scene.WIDTH)),dict(base=None)):
            self.assertEqual(self.check_case(**change)['status'],review.UNKNOWN)
        for index,value in [(2,0.),(5,.1),(6,4.),(7,.21)]:
            data=sample_context()
            data[index]=value
            self.assertEqual(self.check_case(scene=data)['status'],review.UNKNOWN)

    def test_signed_step_and_crossing(self):
        actions=review.movements(-15.,[-30.,-28.,-10.,15.,3.,-2.])
        self.assertEqual([a['action'] for a in actions],['감기','유지','풀기','방향 전환','풀기','유지'])
        self.assertEqual(actions[0]['delta'],-15.)
        self.assertEqual(actions[2]['delta'],18.)


if __name__=='__main__':
    unittest.main()
