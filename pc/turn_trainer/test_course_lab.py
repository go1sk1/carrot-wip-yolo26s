"""Regression tests for the PC-only feedback laboratory. No devices or network."""
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import course_candidate as candidate
import course_drive as drive
import course_gate as gate
import course_learning as learning
import course_report as reports
import course_run as run
import course_scores as scores
import guide_challenge
import guide_inference as vision
import guide_vision as gv
import simulation_link as link
import turn_courses as roads


def measurements():
    count=30
    x=np.zeros((count,408))
    x[:,0:12]=[6.,.18,42.,1.,6.,.19,50.,1.,6.,.21,58.,1.]
    ctx=np.zeros((count,5))
    hand=np.arange(1,7,dtype=float)[None,:]
    y=np.stack([3.*hand,.12*hand**2],axis=2).repeat(count,0)
    scene=np.zeros((count,8))
    scene[:,5:8]=[.35,3.,.05]
    return dict(x=x,turn_context=ctx,scene=scene,comma=y.copy(),y=y.copy(),
                id=np.repeat(np.arange(6),5),route=np.repeat(['a','b','c'],10))


class World(unittest.TestCase):
    def test_partitions(self):
        q=[roads.courses(k) for k in ('train','tune','test','stress')]
        self.assertEqual([len(g) for g in q],[120,24,72,12])
        self.assertEqual(len(set(c.name for g in q for c in g)),228)
        for attr in ('kph','angle','radius'):
            for i,j in ((0,1),(1,2),(0,2)):
                self.assertFalse({getattr(c,attr) for c in q[i]}&{getattr(c,attr) for c in q[j]})
        for sign in (-1,1):
            self.assertEqual({c.shape for c in q[2] if c.sign==sign},set(range(6)))
        for group in q:
            for c in group:
                self.assertLessEqual(c.kph,60 if c.sign==1 else 40)

    def test_tangent_and_mirror(self):
        for shape in range(6):
            pair=[roads.Route(roads.Course('x',sign,28,100,18,shape)) for sign in (-1,1)]
            paths=[q.point(np.linspace(-2.,q.c.length+5.,100)) for q in pair]
            np.testing.assert_allclose(paths[0],paths[1]*[1.,-1.],atol=1e-8)
            for r in pair:
                self.assertAlmostEqual(math.degrees(r.angle[-1]),100*r.c.sign)
                at=r.c.length*.34
                s,l=r.nearest(r.point(at,.22))
                self.assertAlmostEqual(at,s,places=2)
                self.assertAlmostEqual(l,.22,places=3)
                self.assertTrue(0<r.min_radius<=28.001)

    def test_moving_reference(self):
        for c in roads.courses('test')[:2]:
            _,states=run.reference(c)
            self.assertEqual(len(states),run.scan_time(c)+60)
            self.assertLessEqual(np.max(abs(np.diff(states[:,5]))),28./20.+1.e-6)
            idx=np.where(states[:,6]>-.2)[0][0]
            path,wheel=run.labels(states,np.array([idx]))
            self.assertGreater(c.sign*wheel[0,1],0.)
            self.assertLess(c.sign*path[0,1,1],0.)

    def test_never_feed_targets(self):
        r=measurements()
        a=candidate.prepare(r)
        net=candidate.train(a,a,learning.CONFIG)
        self.assertEqual(set(candidate.batch(r)),{'x','scene','turn_context','comma'})
        expect=candidate.raw(net,r)
        r['y'][:]=1.e12
        r['id'][:]=77
        np.testing.assert_array_equal(expect,candidate.raw(net,r))
        net['hidden'][0,0]=np.nan
        with self.assertRaises(ValueError):
            candidate.verify(net,learning.CONFIG)

    def test_holdout_and_supplemental(self):
        r=measurements()
        train=candidate.prepare(r)
        m0,_,_=learning.folds(train,r,27,r['comma'],lambda:None)
        r['y'][:10]=2.
        r['y'][27:]=4.
        m1,_,_=learning.folds(train,r,27,r['comma'],lambda:None)
        np.testing.assert_allclose(m1[:10],m0[:10])
        r['y'][:10]=r['comma'][:10]
        m2,_,_=learning.folds(train,r,27,r['comma'],lambda:None)
        np.testing.assert_allclose(m2,m0)

    def test_invalid_course_configuration(self):
        for opts in [dict(sign=-1,kph=41),dict(kph=7),dict(shape=1.5),dict(kph=float('nan')),
                     dict(tilt=4.),dict(width=5),dict(angle=150),dict(marks=4),dict(name='../x'),
                     dict(radius=True),dict(seed=-1),dict(profile='0')]:
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                reports.parse(dict(dict(sign=1,radius=15,kph=20,angle=90),**opts))
        self.assertEqual(reports.parse(None).radius,17)

    def test_separate_challenges(self):
        demo=guide_challenge.reserved()
        self.assertEqual(len(demo),48)
        self.assertEqual(len(set(c.name for c in demo)),48)
        for c,d in zip(demo[::2],demo[1::2]):
            self.assertEqual((c.radius,c.angle,c.kph,c.sign),(d.radius,d.angle,d.kph,d.sign))
            self.assertNotEqual(c.marks,d.marks)
        for key in ('radius','angle','kph'):
            self.assertFalse({getattr(c,key) for c in demo}&
                             {getattr(c,key) for c in roads.courses('train')})

    def test_sensor_projection(self):
        normal=np.full((400,640,3),210,np.uint8)
        wide=np.full_like(normal,72)
        patch=gv.project(normal,wide,.5)
        self.assertEqual(patch.shape,(2,80,80))
        self.assertEqual(patch[0,2,40],72)
        self.assertEqual(patch[1,-1,40],210)
        self.assertEqual(patch[0,0,0],0)
        with self.assertRaises(ValueError):
            gv.project(normal,wide[:220],0.)
        h=gv.causal(6.,.3,70.,1,.2,35.)
        q=gv.causal(6.,-.3,-70.,-1,-.2,-35.)
        np.testing.assert_allclose(h,q*[1,-1,-1,-1,-1,-1])

    def test_physical_heading(self):
        p=np.array([gv.STATIONS,gv.STATIONS**2*.012]).T
        self.assertLess(vision.following(p,4.),0.)
        self.assertGreater(vision.following(p*[1,-1],4.),0.)
        np.testing.assert_allclose(vision.transport(p,0.,0.),p)

    def test_scoring_applies_limits(self):
        good=[[3,0,0,0,4,0,0,.1,0,0],[4,0,0,0,4,0,0,.1,.15,0]]
        measure=lambda:drive._result(good,'진출 완료',3.5,{})
        self.assertTrue(measure()['success'])
        good[0][7]=1.76
        self.assertFalse(measure()['success'])
        good[0][7]=1.74
        good[0][-1]=1
        self.assertFalse(measure()['success'])

    def test_held_when_evidence_missing(self):
        r=measurements()
        side=1
        native=r['comma'][0].copy()
        changed=native.copy()
        changed[:,1]+=.9
        screen=gate.Evidence()
        v=dict(count=4,confirmed=1,proposal=1,reason='shadow',station=10.,joint_m=.6,independent_m=.7)
        def propose(i,scene,target):
            return screen.apply(native,r['x'][0],scene,v,target,target,50_000_000*(i+1))
        for i in range(3):
            path,amount,_=propose(i,r['scene'][0],changed)
        self.assertGreater(amount,0.)
        self.assertLessEqual(amount,.15)
        np.testing.assert_allclose(r['comma'][0],native)
        self.assertFalse(np.shares_memory(path,native))
        for i,sc in enumerate(([0,0,0,0,0,.7,4,.02],[0,0,0,0,0,.7,3,.25],np.zeros(8)),3):
            path,value,_=propose(i,np.asarray(sc),changed)
            np.testing.assert_array_equal(path,native)
            self.assertEqual(value,0.)
        self.assertEqual(propose(6,r['scene'][0],changed)[1],0.)
        self.assertEqual(propose(7,r['scene'][0],changed)[1],0.)
        self.assertEqual(propose(8,r['scene'][0],2*native-changed)[1],0.)

    def test_lens_rejects_missing_line_or_signal(self):
        lens=vision.LensProposal()
        base=np.stack((np.arange(1.,7.)*3.,np.arange(1.,7.)*.12),axis=1)
        obs=dict(points=np.array([gv.STATIONS,gv.STATIONS*.18]).T,
                 visible=np.ones_like(gv.STATIONS),risk=np.zeros_like(gv.STATIONS),seen=1)
        def propose(t,sig=-1):
            return lens.step(t,6.,-.2,-41.,sig,base,obs)
        for t in range(3):
            path,peak,_=propose(t)
        self.assertTrue(0.<peak<=.15)
        self.assertLessEqual(np.max(np.linalg.norm(path-base,axis=1)),.15000001)
        self.assertEqual(propose(3,0)[1],0.)
        self.assertEqual(propose(4)[1],0.)
        self.assertEqual(propose(6)[1],0.)
        obs['seen']=0
        self.assertEqual(propose(7)[1],0.)
        np.testing.assert_array_equal(propose(8)[0],base)

    def test_fixed_population_counts(self):
        a=gate.compare(dict(u=dict(n=2,evaluated=2,better=2,worse=0,opposite=0,neutral=0,
                             before=.7,after=.5,worst_increase=0.),
                       o=dict(n=1,evaluated=1,better=0,worse=0,opposite=0,neutral=1,
                             before=.4,after=.4,worst_increase=0.)))
        self.assertEqual(a['n'],3)
        self.assertAlmostEqual(a['before'],.6)
        self.assertAlmostEqual(a['after'],1.4/3.)

    def test_same_interpolation_span(self):
        r=measurements()
        mask,d=scores.errors(r['y'],dict(one=r['y'],half=r['y']*.5))
        self.assertTrue(mask.all())
        self.assertLess(np.max(abs(d['one'])),1.e-6)
        self.assertGreater(d['half'][0,2],0.)
