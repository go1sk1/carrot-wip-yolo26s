"""K5 learning invariants. These fixtures have no vehicle or network access."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import k5_coach as coach
import k5_control as k
import k5_loss as loss
import k5_metrics as metrics
import k5_projection as projection
import k5_records as records
import k5_replay as replay
import k5_response as plant
import k5_study as study
import loop_engine as engine
import loop_pool as pool
import loop_road as road
import loop_transfer as tr
import turn_models
import test_loop_transfer as demo
import test_balance


def sequence(n=22):
    """One synthetic controller fixture. Two anchors, one camera every 50 ms."""
    t = 8_000_000_000+np.arange(n,dtype=np.int64)*50_000_000
    stamps = t+30_000_000
    past = np.zeros((n,records.PRE,4))
    past[:,:,0] = 7.
    x = np.zeros((n,408))
    x[:,8] = 7.
    future = np.zeros((n,records.POST,2))
    future[:,:,0] = t[:,None]+((np.arange(100)*10-30)//50*50+30)*1_000_000
    future[:,:,1] = .001
    return dict(stamp_ns=t,published_ns=stamps,id=np.ones(n,int),k5_valid=np.ones(n,bool),
                k5_history=past,k5_ready=np.ones(n,bool),k5_anchor=np.arange(n)<2,
                k5_future=future,k5_live=np.tile([.001,13.55,1.,0.,0.,.35],(n,1)),x=x,
                route=np.full(n,'group'),side=np.ones(n,int),wheel_deg=np.zeros((n,6)),y=np.zeros((n,6,2)))


class CausalReplay(unittest.TestCase):
    def test_previous_exposure_never_crosses_anchor_or_turn(self):
        d = sequence()
        r = replay.Replay(d)
        np.testing.assert_array_equal(r.frames[0,:13],[-1]*7+[0]+[-1]*4+[1])
        np.testing.assert_array_equal(r.frames[1,:13],[-1]*7+[1]+[-1]*4+[2])
        d['id'][1] = 8
        self.assertEqual(replay.Replay(d).frames[0,12],-1)
        d['k5_valid'][0] = False
        self.assertEqual(replay.Replay(d).frames[0,7],-1)
        d['published_ns'][3] = d['published_ns'][2]
        with self.assertRaises(ValueError):
            replay.Replay(d)

    def test_plan_deadline_and_new_publication_are_independent(self):
        d = sequence()
        idx = np.array([0])
        f = d['k5_future'][idx]
        f[0,7:15,0] = d['published_ns'][0]
        self.assertEqual(replay.frame_index(d,idx,f,74)[0,8],0)
        self.assertEqual(replay.frame_index(d,idx,f,75)[0,8],-1)
        self.assertEqual(replay.frame_index(d,idx,f,70)[0,13],-1)
        self.assertEqual(replay.frame_index(d,idx,f,10)[0,3],-1)
        d['k5_valid'][:] = False
        self.assertTrue((replay.frame_index(d,idx,f,70)==-1).all())

    def test_labels_are_not_control_inputs_or_feedback(self):
        d = sequence()
        correction = np.tile([0.,.003],(len(d['id']),1))
        run = replay.Replay(d)
        a = run.run(correction)
        b = run.run(correction)
        for key in a:
            np.testing.assert_array_equal(a[key],b[key])
        self.assertTrue(np.any(a['output'][:,0]!=a['output'][:,1]))
        np.testing.assert_array_equal(a['output'][:,0,:7],a['output'][:,1,:7])
        d['wheel_deg'][:] = 180.
        d['y'][:] = 66.
        shifted = replay.Replay(d).run(correction)
        for key in ('output','wheel','position','pulses','full','slew'):
            np.testing.assert_array_equal(a[key],shifted[key])
        self.assertFalse(np.array_equal(a['loss'],shifted['loss']))
        late = run.run(correction,camera_ms=80)
        np.testing.assert_array_equal(late['output'][:,0],late['output'][:,1])
        self.assertTrue((late['pulses']==0).all())
        self.assertTrue((run.run(correction,sequence=False)['pulses']==1).all())
        for bad in (correction*np.nan,correction[:-1],correction[:,0]):
            with self.assertRaises(ValueError):
                run.run(bad)

    def test_history_is_past_only_fresh_and_not_interpolated(self):
        s = 9_000_000_000
        data = dict(stamp_ns=np.array([s]))
        times = range(-records.PRE,records.POST)
        states = [(s+i*records.NS,7.,float(i),0.) for i in times]
        actions = [(s+i*records.NS,.01) for i in times if i%5==0]
        history = np.zeros((1,records.PRE,4))
        future = np.zeros((1,records.POST,2))
        def record(rows,base):
            valid = np.zeros(1,bool)
            records._windows(data,[0],rows,base,history,future,valid)
            return bool(valid[0])
        self.assertTrue(record(states,actions))
        self.assertEqual(history[0,-1,1],-1.)
        self.assertEqual(future[0,4,0],s)
        self.assertFalse(record(states[4:],actions))
        self.assertFalse(record(states,actions[:-2]))
        self.assertFalse(record([],actions))

    def test_shared_planner_direction_geometry_and_cap(self):
        grid = np.zeros((33,6))
        grid[:,0] = projection.T*7.
        grid[:,3] = 7.
        edit = np.column_stack((np.zeros(6),.06*np.array([.3,.75,1.,.82,.3,.1])))
        original = grid.copy()
        def delta(q,mode):
            import k5_mpc as mpc
            previous = np.zeros(mpc.SIZE)
            basis = mpc.solve(previous,np.zeros(4),mpc.parameters(grid[:,3]),grid[:,[1,4,5]])
            return projection.response(grid,q,7.,.35,.001,1,mode,
                                       (previous,0.,0.,basis),False,np.zeros(2))
        self.assertGreater(delta(edit,1),0.)
        self.assertEqual(delta(edit,-1),0.)
        self.assertEqual(delta(0.*edit,1),0.)
        self.assertEqual(delta(edit*3.,1),0.)
        self.assertAlmostEqual(delta(edit,1),-delta(-edit,-1),9)
        np.testing.assert_array_equal(grid,original)

    def test_no_invented_control_source_or_duplicate_drives(self):
        data = dict(id=np.array([1,1,2,3]),route=np.array(['a','a','b','c']))
        train,trial = dict(route=np.array(['a','b'])),dict(route=np.array(['c']))
        a,b = study.split(data,train,trial)
        self.assertEqual(set(a['id']),{1,2})
        self.assertEqual(set(b['id']),{3})
        with self.assertRaises(ValueError):
            study.split(data,train,train)
        data['id'][-1] = 1
        with self.assertRaises(ValueError):
            study.split(data,train,trial)
        with tempfile.TemporaryDirectory() as p:
            none,receipt = study.controls(Path(p),data,lambda:None)
            self.assertIsNone(none)
            self.assertEqual(receipt['status'],'unavailable')


class Learning(unittest.TestCase):
    def test_evaluation_uses_no_reference_or_teacher_and_matches_clocks(self):
        case = road.W.Course('t',1,12.,55.,15.,drift=.12)
        calls = []
        def predict(_,net,f):
            self.assertEqual(set(f),{'x','turn_context','origin','scene'})
            calls.append(1)
            path = np.zeros((1,6,2))
            path[0,:,0] = np.arange(1,7)*2.1
            path[0,3,1] = net
            return path,None
        with patch.object(turn_models,'predict',side_effect=predict),patch.object(
                road,'target',side_effect=AssertionError),patch.object(coach,'relabel',side_effect=AssertionError):
            l,r,a,b = pool.simulate(case,0.,-.4,0.,70,controlled=True)
        self.assertEqual(5*len(calls),l['ticks']+r['ticks'])
        self.assertEqual(l['interventions']+r['interventions'],0)
        self.assertEqual(l['camera_hz'],20)
        self.assertEqual(r['matched_ticks'],min(l['ticks'],r['ticks']))
        self.assertGreater(r['changed_ticks'],0)
        self.assertGreater(r['wheel_delta'],.1)
        self.assertEqual(a[0],b[0])

    def test_relabel_needs_motion_and_tracking_and_preserves_targets(self):
        y = np.array([[t*3.,-.3*t] for t in range(1,7)])
        before = y.copy()
        records0 = [(np.zeros(408),np.zeros(5),y,10.,1.)]
        state = [(6.,0.,0.,0.,0.,0,False,0,0.,0.,*([0]*plant.PIPE),0.)]
        positions = np.zeros((1,10,3))
        wheel = np.full_like(positions,5.)
        counts = np.ones((1,10))
        zeros = np.zeros((1,10))
        def evaluate():
            with patch.object(coach,'rollout',return_value=(positions,wheel,counts,zeros,zeros)):
                return coach.relabel(records0,state,70,1,lambda:None)
        positions[:,2,:] = y[:3,1]
        pending,stats = evaluate()
        self.assertEqual(stats['improved'],0)
        np.testing.assert_array_equal(pending[0][2],y)
        wheel[:,2,2] = 5.2
        self.assertEqual(evaluate()[1]['improved'],0)  # more residual steering
        wheel[:,2,:] = 0.
        counts[:,2] = 0
        self.assertEqual(evaluate()[1]['improved'],0)
        counts[:,2] = 2
        new,stats = evaluate()
        self.assertEqual((stats['probes'],stats['reachable'],stats['improved']),(1,1,1))
        self.assertEqual(stats['relabeled'],1)
        mask = np.ones(y.shape,bool)
        mask[3,1] = False
        self.assertNotEqual(new[0][2][3,1],y[3,1])
        np.testing.assert_array_equal(new[0][2][mask],y[mask])
        np.testing.assert_array_equal(y,before)
        # If the ordinary teacher is just as good, keep the unmodified target.
        positions[:,1,:] = y[:3,1]
        wheel[:,1,:] = 0.
        direct,stats = evaluate()
        self.assertEqual((stats['improved'],stats['relabeled']),(1,0))
        np.testing.assert_array_equal(direct[0][2],y)

    def test_controller_gate_rejects_more_torque_without_improvement(self):
        a = dict(controller=k.MODEL,ticks=2000,slow_n=5,full=400,slew=800,cut=10,finish=23,
                 mean=.4,score=1.1,p95=.75,slow=.37,n=24,left_n=12,left=11,right=10,success=21,
                 body_ok=12,saturation=0,departed=2)
        b = dict(a,matched_ticks=1900,changed_ticks=560,mean=.39,score=1.02)
        case = dict(old=a,new=b,ms=70,changed_roads=5,moved_roads=3)
        self.assertEqual(engine.steering_veto(case),[])
        self.assertIn('unreachable',engine.steering_veto(dict(case,moved_roads=1)))
        for key,value,reason in [('mean',.399,'tracking'),('slow',.39,'slow'),('p95',.77,'tail'),
                                 ('slew',825,'slew'),('full',430,'full'),('cut',40,'cut'),('finish',21,'finish')]:
            self.assertIn(reason,engine.steering_veto(dict(case,new=dict(b,**{key:value}))))
        with self.assertRaises(ValueError):
            engine.steering_veto(dict(case,new=dict(b,changed_ticks=3000)))
        self.assertEqual(metrics.veto({}),['no_windows'])

    def test_no_archive_never_invents_an_actuator_score(self):
        rows = demo.examples()
        net = test_balance.network(test_balance.example())
        variants,detail = loss.fit(net,rows,rows['origin'],demo.virtual(rows),lambda:None)
        self.assertEqual(set(variants),set(tr.MODES))
        self.assertEqual(detail,{'status':'unavailable'})
        self.assertEqual(metrics.compare(rows,{})['status'],'unavailable')


if __name__=='__main__':
    unittest.main()
