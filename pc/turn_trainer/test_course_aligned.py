"""The new trajectory uses current inputs and the two near trials differ only by the offset."""
from copy import deepcopy
import unittest

import numpy as np

import course_aligned as matched
import course_drive as drive
import course_extension as extension
import course_suite as suite
import guide_inference
import guide_vision as vision
import turn_progress as projection
import turn_return
from test_turn_replay import sample


def advance(d):
    q,w=turn_return.predict(d,d['raw'],d['mixed'])
    return projection.predict(d['x'],d['scene'],d['stamp_ns'],d['route'],d['comma'],d['raw'],q,w)


class ProjectionTests(unittest.TestCase):
    def test_equivalent_stream_after_fork_and_recovery(self):
        for side in (-1,1):
            d=sample(n=114,side=side,step=50_000_000)
            d['stamp_ns']=np.arange(1,115,dtype=np.int64)*50_000_000
            d['stamp_ns'][101:]+=500_000_000
            d['x'][20:70,9:11]=[.23*side,85.*side]
            d['x'][70:,9:11]=[.015*side,3.*side]
            d['scene'][65:,:2]=1.5
            d['turn_context'][:80,0]=-1.2*side
            expected=advance(d)
            history=matched.Trajectory()
            for j,ns in enumerate(d['stamp_ns']):
                packet={k:d[k][j] for k in ('x','scene','turn_context','comma')}
                actual=history.next(int(ns//50_000_000)-1,packet,d['raw'][j],d['mixed'][j])
                np.testing.assert_allclose(actual,expected[j],atol=1e-9)
            self.assertFalse(np.shares_memory(expected,d['comma']))

    def test_past_only_mirror_and_input_checks(self):
        a,b=sample(side=1),sample(side=-1)
        left,right=advance(a),advance(b)
        np.testing.assert_allclose(left,right*np.array([1.,-1.]))
        del a['y']
        a['x'][-1]=np.nan
        a['raw'][-1]=np.nan
        a['scene'][-1]=np.nan
        a['comma'][-1]=np.nan
        np.testing.assert_allclose(advance(a)[:-1],left[:-1])
        d=sample()
        with self.assertRaises(ValueError):
            projection.predict(d['x'][:,:22],d['scene'],d['stamp_ns'],d['route'],
                               d['comma'],d['raw'],d['mixed'],np.zeros((6,2)))

    def test_reset_between_routes_and_on_bad_data(self):
        d=sample(n=10)
        x=d['x']
        x[:2,10]=60.
        x[2:,10]=0.
        x[7,10]=90.
        streams=np.zeros(10,int)
        streams[5:]=1
        valid=np.ones(10,bool)
        valid[8]=False
        m=projection.memory(streams,d['stamp_ns'],x,valid)
        self.assertTrue(m[4]>0.)
        self.assertTrue(m[5]==m[9]==0.)
        self.assertEqual(m[7],1.)
        order=np.arange(9,-1,-1)
        np.testing.assert_allclose(m,projection.memory(streams[order],d['stamp_ns'][order],
                                                    x[order],valid[order])[order])

    def test_launch_cannot_be_treated_as_a_recent_turn(self):
        a=sample()
        a['x'][:,8:12]=[2.,0.,0.,0.]
        a['x'][:,0]=1.
        a['scene'][:,:2]=2.
        old,_=turn_return.predict(a,a['raw'],a['mixed'])
        np.testing.assert_allclose(advance(a),old,atol=1e-8)


class FairDistanceTests(unittest.TestCase):
    def camera(self,side):
        t=vision.STATIONS
        p=np.column_stack((7.*np.sin(t/7.),side*7.*(1.-np.cos(t/7.))))
        return dict(points=p,visible=np.ones(len(t)),seen=1,risk=np.zeros(len(t)))

    def test_hold_and_evidence(self):
        for side in (1,-1):
            packet=sample(side=side)
            native=packet['comma'][0]
            orig=native.copy()
            base=matched.baseline(native,5.)
            history=extension.Corridor()
            values=[]
            for i in range(3):
                v=matched.pair(i,history,native,self.camera(side),5.,-.1*side,-45.*side,-side)
                values.append(v)
            self.assertTrue(all(q[0]==base and not q[1] for q in values[:2]))
            self.assertAlmostEqual(values[-1][1],.15)
            self.assertNotEqual(values[-1][0],base)
            for pic,light in [(dict(self.camera(side),seen=0),-side),(self.camera(side),0)]:
                goal,amt,_=matched.pair(3,history,native,pic,5.,-.1*side,-45.*side,light)
                self.assertEqual((goal,amt),(base,0.))
            np.testing.assert_array_equal(orig,native)

    def test_no_free_success_when_an_inactive_path_differs(self):
        tr=[[j,0.,0.,0.,4.,0.,0.,.2,0.,0] for j in (41,42)]
        score=dict(drive._result(tr,'시간 초과',3.5,{}),alignment=matched.REV)
        records=dict(near=score,aligned=dict(deepcopy(score),camera_model=guide_inference.SHA256))
        matched.validate(records)
        records['aligned']['track'][1][1]=.1
        with self.assertRaises(ValueError):
            matched.validate(records)
        records['aligned']['active']=1
        records['aligned']['track'][1][8]=.03
        with self.assertRaises(ValueError):
            matched.validate(records)

    def test_paired_scores_only_on_common_eligible_cases(self):
        def scores(ok):
            return dict(success=ok,maximum=.5 if ok else 2.,active=0,under=0,over=0,outside=.1)
        def row(a,b,valid=True):
            return dict(valid=valid,reference=dict(valid=True),part='test',
                        scores=dict(comma=scores(False),near=scores(a),aligned=scores(b)))
        summary=suite.summary([row(True,False),row(False,True),row(True,True),row(True,False,False)])
        a=summary['all']['paired']['aligned']
        self.assertEqual((a['n'],a['before'],a['after'],a['rescued'],a['lost']),(3,2,2,1,1))


if __name__=='__main__':
    unittest.main()
