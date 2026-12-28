"""Regression tests shared by the PC assessment and the exported C3X observer."""
import unittest
from unittest.mock import patch

import numpy as np

import sim_models
import sim_world as world
import training_views as views
import turn_motion as motion
import turn_observer as ob
import turn_models as tm


def fixture():
    n = 12
    x = np.zeros((n,408))
    x[:,:12] = [5.,.12,65.,1.]*3
    y = np.stack([np.arange(1,7)*2.5,np.arange(1,7)**2*.08],axis=1)
    return dict(x=x,scene=np.zeros((n,8)),id=np.arange(n),turn_context=np.zeros((n,5)),
                route=np.repeat(['a','b','c'],4),y=np.tile(y,(n,1,1)),paired=np.tile(y*.9,(n,1,1)))


class Motion(unittest.TestCase):
    def test_geometry_and_speed_holdout(self):
        self.assertEqual(world.corner_for(1,60,'auto')+2*world.WIDTH,72.)
        self.assertEqual(world.corner_for(-1,40,'auto'),40.)
        self.assertTrue(set(world.SPEEDS).isdisjoint(views.SPEEDS))
        for sign in (-1,1):
            for kph in world.SPEEDS:
                for layout in [*world.RADII,'auto']:
                    if kph<=world.MAX_KPH[sign]:
                        self.assertNotIn(world.corner_for(sign,kph,layout),views.CORNERS)
                    else:
                        with self.assertRaises(ValueError):
                            world.corner_for(sign,kph,layout)
        self.assertTrue(ob.eligible(np.float32(60/3.6),-1))
        self.assertTrue(ob.eligible(np.float32(40/3.6),1))
        for v,l in [(60.1,-1),(40.1,1),(0,1),(40,0),(float('nan'),1)]:
            self.assertFalse(ob.eligible(v/3.6,l))
        self.assertFalse(ob.eligible(15.,-1,left=61))
        self.assertFalse(ob.eligible(5.,1,right=41))

    def test_pair_is_same_exposure_only(self):
        p = fixture()['y'][:7]
        t = np.full(7,2_000_000_000,np.int64)
        model = t.copy()
        model[1] += 20_000_001
        published = t+40_000_000
        published[2] = t[2]-1
        decision = t+80_000_000
        decision[3] = published[3]-1
        decision[4] = t[4]+200_000_001
        p[5,0,1] = np.nan
        valid = np.ones(7,bool)
        valid[6] = False
        q = motion.paired(p,t,model,published,decision,valid)
        np.testing.assert_array_equal(p[:1],q[:1])
        self.assertTrue(np.isnan(q[1:]).all())
        with self.assertRaises(ValueError):
            motion.paired(p,t*.001,model,published,decision,valid)

    def test_unmatched_keeps_independent_and_does_not_use_future(self):
        f = fixture()
        p = f['y']*.8
        net = motion.fit(f,p)
        a = motion.predict(net,{k:v for k,v in f.items() if k!='paired'},p)
        b = motion.predict(net,f,p)
        self.assertGreater(np.max(abs(a-b)),1.e-6)
        f['paired'][1] = np.nan
        f['y'][:] = np.nan
        check = motion.predict(net,f,p)
        np.testing.assert_allclose(check[1],a[1])
        np.testing.assert_allclose(check[2:],b[2:])
        self.assertTrue(np.isfinite(check).all())
        net['heading'][1,0] = np.nan
        with self.assertRaises(ValueError):
            motion.validate(net)

    def test_training_subsets_do_not_see_the_drive_they_predict(self):
        f = fixture()
        f['x'][:,30] = np.arange(12)
        seen = []
        def fit(data,mask,*a):
            return {tm.FUSION:set(data['route'][mask])}
        def predict(key,train,inputs):
            idx = inputs['x'][:,30].astype(int)
            self.assertFalse(train.intersection(f['route'][idx]))
            seen.extend(idx.tolist())
            return f['y'][idx],None
        with patch.object(tm,'fit_fusion',fit),patch.object(tm,'predict',predict), \
                patch.object(tm,'inputs',lambda data,m:{'x':data['x'][m]}):
            motion.train(f)
        self.assertEqual(sorted(seen),list(range(12)))


class CompareOnly(unittest.TestCase):
    def make(self,side=1,kind=1):
        row = fixture()
        self.c = row['y'][0]
        self.c[:,1] *= side
        self.ind = self.c.copy()
        self.ind[:,1] += side*kind*np.arange(1,7)*.12
        self.joint = .5*(self.c+self.ind)
        self.x = row['x'][0]
        self.x[[1,2,3,5,6,7,9,10,11]] *= side
        self.ctx = np.array([-.25*side,.6,-65.*side,0.,0.])
        self.tracker = ob.Observer()
        self.stamp = 1_000_000_000

    def tick(self,*,advance=50_000_000,late=0,matched=True):
        self.stamp += advance
        now = self.stamp
        return self.tracker.observe(now,now,now+25_000_000,now+28_000_000+late,
                                     self.x,self.ctx,self.c,self.ind,self.joint,matched=matched)

    def test_both_signs_and_both_hypotheses_on_a_detached_copy(self):
        for direction in (-1,1):
            for kind in (ob.UNDER,ob.OVER):
                self.make(direction,kind)
                before = self.c.copy()
                self.assertEqual(self.tick()['proposal'],ob.KEEP)
                self.assertEqual(self.tick()['proposal'],ob.KEEP)
                vote = self.tick()
                self.assertEqual(vote['proposal'],kind)
                q,peak = ob.shadow_path(self.c,vote,direction)
                self.assertFalse(np.shares_memory(q,self.c))
                self.assertGreater(peak*kind,0.)
                self.assertLessEqual(np.linalg.norm(q-self.c,axis=1).max(),ob.MAX_SHIFT_M)
                self.assertGreater(ob.offset(self.c,q,vote['station'],direction)*kind,0.)
                np.testing.assert_array_equal(self.c,before)

    def test_fail_closed_and_reset(self):
        self.make()
        self.tick()
        self.tick()
        for opts in [dict(matched=False),dict(advance=0),dict(late=200_000_001),dict(advance=300_000_000)]:
            vote = self.tick(**opts)
            self.assertEqual(vote['proposal'],0)
            np.testing.assert_array_equal(ob.shadow_path(self.c,vote,1)[0],self.c)
            self.assertEqual(self.tick()['proposal'],0)
        self.ctx[0] = -1.2
        self.assertEqual(self.tick()['reason'],'release')
        self.ctx[0] = -.2
        self.x[6] = 80.
        self.assertEqual(self.tick()['reason'],'unwinding')
        self.joint = 2*self.c-self.ind
        self.assertEqual(self.tick()['reason'],'agreement')
        self.assertIsNone(ob.point(self.c*.01,6.))


    def test_turning_in_suppresses_early_reduction_both_sides(self):
        for side in (-1,1):
            self.make(side,ob.OVER)
            self.x[6] = 55.*side
            self.x[2] = 50.*side
            for _ in range(4):
                vote = self.tick()
                self.assertEqual(vote['proposal'],ob.KEEP)
                path,delta = ob.shadow_path(self.c,vote,side)
                self.assertEqual(delta,0.)
                np.testing.assert_array_equal(path,self.c)
            self.assertEqual(vote['reason'],'winding')
            self.x[6] = self.x[10]
            self.assertEqual(self.tick()['proposal'],ob.OVER)

    def test_reapplying_after_unwinding_has_no_early_reduction(self):
        for side in (-1,1):
            for interval in (200_000_000,250_000_000):
                for earlier,middle,now,expected in [(65.,61.,67.,ob.KEEP),
                                                    (65.,60.,68.,ob.KEEP),
                                                    (65.,63.,68.,ob.OVER),
                                                    (56.,60.,68.,ob.OVER)]:
                    self.make(side,ob.OVER)
                    self.x[[2,6,10]] = side*np.array([earlier,middle,now])
                    self.ctx[2] = -side*now
                    for _ in range(3):
                        vote = self.tick(advance=interval)
                    self.assertEqual(vote['proposal'],expected)
                    if expected==ob.KEEP:
                        self.assertEqual(vote['reason'],'winding')
                        self.assertEqual(ob.shadow_path(self.c,vote,side)[1],0.)

    def test_weak_addition_conflicts_with_present_motion(self):
        for side in (-1,1):
            self.make(side,ob.UNDER)
            self.x[9] = .05*side
            for _ in range(3):
                vote = self.tick()
            self.assertEqual(vote['reason'],'weak_motion')
            self.assertEqual(vote['proposal'],ob.KEEP)
            self.assertEqual(ob.shadow_path(self.c,vote,side)[1],0.)
            self.ctx[1] = 2.
            self.assertEqual(self.tick()['proposal'],ob.UNDER)
            self.x[2] = self.x[6] = 45.*side
            self.assertEqual(self.tick()['reason'],'weak_motion')
            self.ind[:,1] += .30*side
            self.joint[:,1] += .30*side
            vote = self.tick()
            self.assertEqual(vote['proposal'],ob.UNDER)
            first = ob.shadow_path(self.c,vote,side)[1]
            self.assertAlmostEqual(first,.25*min(vote['independent_m'],vote['joint_m']))
            self.tick()
            last = self.tick()
            self.assertGreater(ob.shadow_path(self.c,last,side)[1],first)
            self.assertEqual(self.tick(advance=300_000_000)['sustained_m'],0.)

    def test_motion_check_and_large_gap_limit(self):
        for side in (-1,1):
            ref = (np.array([5.,0.]),np.array([0.,1.]))
            self.assertAlmostEqual(ob.measured_offset(ref,5.,5.,0.,side),0.)
            self.assertAlmostEqual(ob.measured_offset(ref,5.,5.,.1*side,side),50.*(1.-np.cos(.1)))
            for kind in (ob.UNDER,ob.OVER):
                self.make(side,kind)
                self.ind[:,1] += 1.2*side*kind
                self.joint[:,1] += .9*side*kind
                for _ in range(3):
                    vote = self.tick()
                result,delta = ob.shadow_path(self.c,vote,side)
                self.assertAlmostEqual(delta,kind*ob.MAX_SHIFT_M)
                self.assertLessEqual(np.linalg.norm(result-self.c,axis=1).max(),ob.MAX_SHIFT_M+1.e-10)
                self.assertFalse(np.shares_memory(result,self.c))


class TestComparisonReport(unittest.TestCase):
    def test_extra_road_and_unsafe_links(self):
        import tempfile
        from pathlib import Path
        import review_paths
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)/'report.html'
            links = [dict(link=f'{case}/20261227-225136-986885/시뮬레이션.html')
                     for case in ['B18','R40P','L60X','B24M','L40W']]
            review_paths.write_report(dest,[],{},links)
            text = dest.read_text(encoding='utf8')
            self.assertTrue(all(row['link'] in text for row in links))
            self.assertIn('모의 계산 · 조향 미반영',text)
            self.assertIn('감소 보류 예시',text)
            self.assertIn('수정 전 m',text)
            for path in ('B18/../시뮬레이션.html','L50/123/시뮬레이션Xhtml','R40/1/시뮬레이션.html?bad',
                         'B18/--/시뮬레이션.html','//a.test/B18/1/시뮬레이션.html'):
                with self.assertRaises(ValueError):
                    review_paths.write_report(dest,[],{},[dict(link=path)])


if __name__=='__main__':
    unittest.main()
