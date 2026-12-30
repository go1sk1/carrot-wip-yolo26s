"""Regression tests for the PC closed-loop delay check and disjoint drive review."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import loop_data as data
import loop_engine as engine
import loop_followup as follow
import loop_pool as pool
import loop_road as road
import loop_transfer as tr
import loop_transfer_data as corpus
import loop_transfer_eval as evaluation
import simulation_link as link
import test_balance
import test_loop_transfer
import turn_courses as world
import turn_models as tm


class Delay(unittest.TestCase):
    def test_history_at_exact_substeps(self):
        for ms in (0,10,40,50,60,70,80,90,100,190):
            commands=[]
            def advance(current,speed,*,held,previous):
                commands.extend([previous]*held+[current]*(5-held))
            q=road.GoalDelay(-1.,ms)
            for goal in (10.,10.,10.,10.,-8.,7.,3.,-3.):
                q.advance(SimpleNamespace(step=advance),goal,7.)
            expect=[-1.]*(ms//10)+[10.]*20+[-8.]*5+[7.]*5+[3.]*5+[-3.]*5
            self.assertEqual(commands,expect[:len(commands)])
        for ms in (True,1.2,-1,-10,65,200):
            with self.assertRaises(ValueError):
                road.GoalDelay(0.,ms)

    def test_actuator_has_exactly_three_changed_substeps_in_second_tick(self):
        c=world.Course('probe',1,16.,73.,18.,lag=.11)
        car=world.Bicycle(c)
        idle=road.clone(car)
        q=road.GoalDelay(0.,70)
        q.advance(car,2.,5.)
        idle.step(0.,5.)
        np.testing.assert_array_equal(car.position,idle.position)
        self.assertEqual(car.steer,0.)
        q.advance(car,2.,5.)
        self.assertAlmostEqual(car.steer,2.*(1.-(1.-.01/c.lag)**3))
        self.assertEqual(c.lag,.11)
        for held in (False,-1,1.5,6):
            with self.assertRaises(ValueError):
                idle.step(1.,5.,held=held)

    def test_zero_delay_matches_regular_step(self):
        c=world.Course('probe',-1,12.,61.,16.,lag=.18)
        x=world.Bicycle(c)
        y=road.clone(x)
        q=road.GoalDelay(x.steer,0)
        for n in range(90):
            command=(n%19)-9.
            v=c.speed(n*world.DT)+.3*np.sin(n*.25)
            x.step(command,v)
            q.advance(y,command,v)
            self.assertEqual((x.steer,x.yaw,x.hd,x.v,x.saturated),(y.steer,y.yaw,y.hd,y.v,y.saturated))
            np.testing.assert_array_equal(x.position,y.position)

    def test_no_teacher_no_future_and_unmodified_approach(self):
        c=world.Course('check',1,14.,64.,17.,drift=.13)
        scene=road.prepare(c)
        captures=[]
        def predict(kind,net,f):
            captures.append(f['x'][0].copy())
            return np.tile([4.,-.55],(1,6,1)),None
        with patch.object(tm,'predict',side_effect=predict),patch.object(road,'target',side_effect=AssertionError):
            _,_,ta=road.trial(scene,{})
            x=np.stack(captures)
            captures.clear()
            out,rows,tb=road.trial(scene,{},delay_ms=70)
            np.testing.assert_array_equal(x[0],captures[0])
            self.assertFalse(np.array_equal(x[1],captures[1]))
        self.assertEqual(ta[0],tb[0])
        self.assertEqual(out['interventions'],0)
        self.assertEqual(out['delay_ms'],70)
        self.assertFalse(rows)
        with self.assertRaises(ValueError):
            pool.simulate(c,{},None,0.,70)

    def test_delayed_declines_veto_only(self):
        a=dict(n=24,left_n=12,left=10,right=11,success=21,body_ok=13,departed=3,saturation=0,
               score=.22,mean=.18)
        sample=dict(ms=70,old=a,new=dict(a))
        self.assertEqual(engine.declines(sample),[])
        for field,step in [('success',-1),('body_ok',-1),('left',-1),('right',-1),('saturation',1),
                           ('departed',1),('score',.01),('mean',.01)]:
            b=dict(a,**{field:a[field]+step})
            self.assertEqual(engine.declines(dict(sample,new=b)),[field])
        for other in (dict(sample,ms=0),dict(sample,new=dict(a,n=23)),dict(sample,new=dict(a,left_n=11))):
            with self.assertRaises(ValueError):
                engine.declines(other)

    def test_identical_roads_for_the_two_conditions(self):
        rows=[dict(name='trial-'+str(i),side=(-1)**i,delay_ms=0) for i in range(4)]
        first=dict(old=dict(n=4),first=30,next=36,excluded=2,base=rows,test=[dict(r)for r in rows])
        repeated=[dict(r,delay_ms=70) for r in rows]
        normal=dict(first,base=repeated,test=repeated)
        variances=(dict(normal,next=37),dict(normal,excluded=1),dict(normal,test=repeated[::-1]),
                   dict(normal,base=repeated[:-1]),dict(normal,test=rows))
        for q in variances:
            with patch.object(engine,'compare',return_value=(q,{})),self.assertRaises(ValueError):
                engine.delayed_comparison('select',first,'a','b',None)
        self.assertNotIn('delayed',rows[0])
        with patch.object(engine,'compare',return_value=(normal,{})) as fn:
            comparison=engine.delayed_comparison('audit',first,'a','b',None)
        fn.assert_called_once_with('audit',30,4,'a','b',None,delay_ms=70)
        self.assertEqual(comparison['ms'],70)
        self.assertNotIn('test',comparison)
        self.assertEqual(rows[1]['delayed']['delay_ms'],70)


class Followup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=test_loop_transfer.examples()
        cls.net=test_balance.network(test_balance.example())
        cls.variants={name:cls.net for name in tr.MODES}

    def test_whole_drives_including_other_turns_from_same_drive_are_excluded(self):
        seen=tr.take(self.raw,np.array([0,16]))
        future=follow.fresh(self.raw,seen)
        self.assertEqual(set(future['route']),{'c'})
        self.assertEqual(len(future['id']),16)
        self.assertIsNone(follow.fresh(self.raw,self.raw))
        self.assertEqual(set(future['id']),{5,6})

    def test_single_direction_can_be_reported_but_cannot_validate_training(self):
        new=tr.take(self.raw,np.arange(8))
        result=follow.score(new,self.variants)
        self.assertEqual(result['drives'],1)
        self.assertEqual(result['turns'],1)
        self.assertIsNone(result['scores']['joint']['combined']['left'])
        self.assertGreaterEqual(result['scores']['joint']['combined']['right'],0.)
        data.encode(result)
        with self.assertRaises(ValueError):
            evaluation.score(new,{k:new['y'] for k in tr.MODES})

    def test_new_labels_cannot_change_weights_or_predicted_geometry(self):
        saved=data.bytes_of(self.net)
        first=follow.score(self.raw,self.variants)
        alt=self.raw['y'].copy()
        alt[:,1,1]+=.3
        second=follow.score(dict(self.raw,y=alt),self.variants)
        self.assertNotEqual(first['scores']['joint']['combined']['one'],second['scores']['joint']['combined']['one'])
        self.assertEqual(first['agreement'],second['agreement'])
        self.assertEqual(data.bytes_of(self.net),saved)

    def test_missing_or_unverified_data_leaves_training_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            home=Path(folder).resolve()
            info=dict(session='20251228-000000-000000')
            path=home/'자동수집'/'학습상태.json'
            def status():
                return follow.assess(home,info,self.raw,self.variants)['status']
            self.assertEqual(status(),'waiting')
            for session,want in [(info['session'],'waiting'),('../','unavailable'),('20251230-010000-000000','unavailable')]:
                data.write(path,dict(result=session))
                self.assertEqual(status(),want)
            with patch.object(link,'source',return_value=SimpleNamespace(weights={})):
                self.assertEqual(status(),'pending')

    def test_later_dataset_bound_to_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            home=Path(folder).resolve()
            test='20251230-010000-000000'
            info=dict(session='20251228-000000-000000')
            root=home/'자동수집'
            data.write(root/'학습상태.json',dict(result=test))
            name=root/'학습결과'/test
            data.write(name/'summary.json',dict(mock=True))
            ctx=link.Source(name,dict(samples=48,routes=3),'base','b'*64,dict(v5=dict(sha256='f'*64)))
            pointer=ctx.motion_folder/'current-v5.json'
            idx=ctx.motion_folder/'분리검증'/ctx.motion/link.FOLD_LAYOUT/'목록.json'
            data.write(idx,dict(model=ctx.motion,base=ctx.parent,session=test,source=link.sha(name/'summary.json')))
            rec=dict(manual=48,turns=6,drives=3,sha256=ctx.motion,
                     balance=dict(layout=link.FOLD_LAYOUT,courses=1200,validation=link.sha(idx)))
            ctx.weights['v5']=rec
            data.write(pointer,rec)
            seen=tr.take(self.raw,np.arange(32))
            def check():
                return follow.assess(home,info,seen,self.variants)
            with (patch.object(link,'source',return_value=ctx),
                  patch.object(corpus,'_manual',return_value=(self.raw,set(self.raw['route']),48))):
                measured=check()
                self.assertEqual(measured['status'],'measured')
                self.assertEqual(measured['excluded'],32)
                self.assertEqual(measured['samples'],16)
                self.assertNotIn('rows',measured)
                data.write(pointer,dict(rec,drives=5))
                self.assertEqual(check()['status'],'unavailable')
                data.write(pointer,rec)
                data.write(idx,dict(bad=True))
                self.assertEqual(check()['status'],'unavailable')


if __name__=='__main__':
    unittest.main()
