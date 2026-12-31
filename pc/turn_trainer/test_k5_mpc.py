"""Native planning, objective and causal replay regression tests."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import k5_control as control
import k5_loss as loss
import k5_metrics as metrics
import k5_mpc as mpc
import k5_records as records
import k5_replay as replay
import k5_track as track
import k5_virtual as virtual
import test_balance
import test_k5_learning as samples
import test_loop_transfer as demo


class NativePlanner(unittest.TestCase):
    def test_binary_hash(self):
        dll = Path(mpc.__file__).parent/'native_lateral'/'K5Lateral.dll'
        self.assertEqual(hashlib.sha256(dll.read_bytes()).hexdigest(),mpc.SHA256)
        if os.name=='nt':
            with patch.object(mpc,'SHA256','0'*64),self.assertRaises(ValueError):
                mpc.Lateral()

    @unittest.skipUnless(os.name=='nt','Windows x64 runtime')
    def test_original_linux_solver_and_independent_warm_starts(self):
        # Generated independently with d40b3daf LateralMpc and the pinned
        # Linux acados Python extension. No archived road data is needed.
        t = records.GRID
        v = 7.+np.cos(.6*t)
        p = np.column_stack((v,np.maximum(0.,1.71-.0058*v**2)))
        def inputs(j):
            return ([0.,0.,0.,.025+j*.01],p,
                    np.column_stack(((1.+.1*j)*np.sin(.4*t),.025*np.cos(.4*t),-.01*np.sin(.4*t))))
        solver = mpc.Lateral()
        self.addCleanup(solver.close)
        zero = np.zeros(mpc.SIZE)
        first,c0 = solver.solve(zero,*inputs(0))
        seed = first.copy()
        second,c1 = solver.solve(first,*inputs(1))
        self.assertAlmostEqual(c0,.4913896031164341,10)
        self.assertAlmostEqual(c1,.5963880965574232,10)
        np.testing.assert_allclose(mpc.states(first)[8],
            [4.98954461586127,.08915566328264489,.023942100679038677,.03806846506053642],rtol=0.,atol=1.e-10)
        np.testing.assert_allclose(mpc.states(second)[16],
            [19.25727536909042,.77347433208877,.045365645499489356,-.01532622811233226],rtol=0.,atol=1.e-10)
        self.assertAlmostEqual(second[132],.08625469630754609,10)
        np.testing.assert_array_equal(first,seed)
        np.testing.assert_array_equal(zero,np.zeros(mpc.SIZE))
        cold,_ = solver.solve(zero,*inputs(1))
        self.assertGreater(abs(cold-second).max(),.001)
        np.testing.assert_allclose(solver.solve(seed,*inputs(1))[0],second,rtol=0.,atol=1.e-11)
        for invalid in (np.full(mpc.SIZE,np.nan),zero[:-1],zero[:,None]):
            with self.assertRaises(ValueError):
                solver.solve(invalid,*inputs(0))
        with self.assertRaises(ValueError):
            solver.solve(first,[0.]*4,p*0.,inputs(1)[2])
        solver.close()
        with self.assertRaises(ValueError):
            solver.solve(zero,*inputs(0))

    def test_invalid_plans_and_lane_change_precedence(self):
        q = SimpleNamespace(mpcSolutionValid=True,dPathPoints=[0.]*33,useLaneLines=True,
                            psis=[0.]*17,curvatures=[0.]*17,distances=list(range(17)))
        self.assertTrue(track.plan(q)[2])
        q.distances[1] = 0.
        self.assertIsNone(track.plan(q))
        m = SimpleNamespace(meta=SimpleNamespace(desireState=[0.,.5,0.,.6,0.]))
        self.assertFalse(track.lane_change(m))
        m.meta.desireState[1] = 0.
        self.assertTrue(track.lane_change(m))

    def test_mixed_lane_and_model_filter(self):
        batch = control.Geometry([6.,6.],batch=True)
        a = batch.filtered(np.array([.002,.002]),np.array([.001,.001]),lane=np.array([False,True]))
        vm = control.Geometry(6.)
        self.assertNotEqual(a[0],a[1])
        self.assertAlmostEqual(a[0],vm.filtered(.002,.001),14)
        self.assertAlmostEqual(a[1],vm.filtered(.002,.001,lane_tau=.13),14)


class OfflineTests(unittest.TestCase):
    def test_expiry_before_new_model_and_mismatched_plan(self):
        d = samples.sequence()
        count = len(d['id'])
        d.update(k5_native=np.ones(count,bool),k5_same=np.ones((count,records.POST),bool),
                 k5_plan_ns=d['published_ns']+12_000_000)
        idx = np.array([0])
        future = d['k5_future'][idx]
        future[0,7:14,0] = d['published_ns'][0]
        self.assertEqual(replay.frame_index(d,idx,future,70)[0,7],0)
        self.assertEqual(replay.frame_index(d,idx,future,78)[0,8],-1)
        d['k5_same'][0,7] = False
        self.assertEqual(replay.frame_index(d,idx,future,70)[0,7],-1)
        d['k5_plan_ns'][0] += 25_000_000
        self.assertEqual(replay.frame_index(d,idx,future,70)[0,8],-1)

    def test_current_wheel_and_intervention_never_use_later_labels(self):
        d = samples.sequence()
        count = len(d['id'])
        d['x'][:,10] = 75.
        d['k5_history'][:,:,1] = -75.
        d['k5_history'][:,:,3] = .026
        d['k5_future'][:,:,1] = .026
        d['k5_live'][:,0] = .026
        d['k5_speed'] = np.full((count,100),7.)
        d['k5_indicator'] = np.zeros((count,100))
        d['k5_permit'] = np.ones((count,100),bool)
        edits = np.tile([0.,.003],(count,1))
        limits = np.zeros((*edits.shape,2))
        original = replay.Replay(d).run(edits,bounds=limits)
        self.assertTrue(original['admitted'].any())
        d['wheel_deg'][:] = 180.
        d['y'][:] = 123.
        again = replay.Replay(d).run(edits,bounds=limits)
        np.testing.assert_array_equal(original['output'],again['output'])
        limits[:,1] = [.09,.15]
        none = replay.Replay(d).run(edits,bounds=limits)
        self.assertFalse(none['effective'].any())
        d['k5_permit'][:] = False
        blocked = replay.Replay(d).run(edits)
        self.assertTrue(blocked['offered'].any())
        self.assertFalse(blocked['admitted'].any())
        np.testing.assert_array_equal(blocked['output'][:,0],blocked['output'][:,1])

    def test_policy_cache_and_no_label_leak(self):
        d = demo.examples()
        net = test_balance.network(d)
        run = loss._prepare(net,d)
        for changed in (net,dict(net,motion=dict(net['motion'],heading=net['motion']['heading']*.96))):
            for actual,expected in zip(run(changed),loss.paths(changed,d),strict=True):
                np.testing.assert_allclose(actual,expected,atol=1.e-11,rtol=0.)

    def test_changes_are_not_rewards(self):
        output = np.array([[[0,1,2,1,0],[1,0,3,1,0],[0,0,0,0,0]]])
        self.assertEqual(metrics.effects(output,0,1,2),
            dict(changed=3,assisted=3,retained=1,lost=1,gained=1,modified=1))
        aligned = dict(target=output,request=np.array([[[9,1,0,3,1],[9,5,0,2,1]]]),output=output)
        self.assertEqual(metrics.stages(aligned,0,1),
                         dict(target_ticks=3,requested_ticks=2,masked_ticks=1,carry_ticks=2))
        high = np.array([0.,0.,1.])
        s = dict(loss=-high,path=-high,angle=-high,full=-high,slew=-high,motion=3*high)
        g = np.ones((3,2))
        good = {ms:s for ms in replay.TRAIN_DELAYS}
        self.assertEqual(loss.choose(good,g,s),(2,True))
        # A useful research direction is still unqualified when all
        # movement belongs to one drive or a single drive regresses.
        for attr in (dict(motion_drives=high,motion_turns=3*high),
                     dict(motion_drives=3*high,motion_turns=high),
                     dict(worst_drive=high),dict(slew=high),dict(full=high)):
            single = {ms:dict(s,**attr) for ms in replay.TRAIN_DELAYS}
            self.assertEqual(loss.choose(single,g,s),(2,False))
        self.assertEqual(loss.choose(good,g,dict(s,angle=high*0.)),(0,False))
        self.assertEqual(loss.choose(good,g,dict(s,slew=high*.011)),(0,False))
        worse = dict(good)
        worse[60] = dict(s,path=high)
        self.assertEqual(loss.choose(worse,g,s),(0,False))
        self.assertEqual(loss.choose(good,g,dict(s,motion=high)),(0,False))
        static = {ms:dict(s,motion=high*0.,loss=high*0.) for ms in good}
        self.assertEqual(loss.choose(static,g),(0,False))
        with self.assertRaises(ValueError):
            loss.choose(good,g,dict(s,angle=np.full(3,np.nan)))

    def test_virtual_commands_use_the_tracker(self):
        d = demo.examples()
        expected = [samples.road.follow(q,3) for q in d['y']]
        np.testing.assert_allclose(virtual.commands(d['y']),np.clip(expected,-32.,32.),atol=1.e-6)

    def test_virtual_search_leaves_other_channels_untouched(self):
        tr = loss.transfer
        net = test_balance.network(demo.examples())
        count = 1+2*len(tr.COLUMNS)
        effect = np.zeros(count)
        effect[1:5] = [1.,0.,0.,1.]
        trial = dict(angle=-effect,path=-effect,loss=-effect,full=0.*effect,slew=0.*effect,motion=3*effect)
        frozen = {k:v.copy() for k,v in net['motion'].items() if isinstance(v,np.ndarray)}
        with patch.object(virtual,'compare',return_value=trial):
            candidates = list(virtual.proposals({},net,lambda:None))
        self.assertEqual(len(candidates),6)
        for v in candidates:
            self.assertIs(v['path'],net['path'])
            for k,old in frozen.items():
                np.testing.assert_array_equal(net['motion'][k],old)
                new = v['motion'][k]
                if k in tr.HEADS:
                    delta = new-old
                    self.assertLessEqual(abs(delta).max(),tr.MAX_COEFFICIENT+1.e-6)
                    self.assertGreater(abs(delta).max(),0.)
                    np.testing.assert_array_equal(delta[4:],0.)
                    np.testing.assert_array_equal(np.delete(delta,tr.COLUMNS[:2],axis=1),0.)
                else:
                    np.testing.assert_array_equal(new,old)
        with self.assertRaises(ValueError):
            virtual._shared_step(net,np.full(len(tr.COLUMNS),tr.MAX_COEFFICIENT+.001))
        with patch.object(virtual,'compare',return_value=dict(trial,path=effect)):
            self.assertEqual(list(virtual.proposals({},net,lambda:None)),[])

    def test_nonsteering_vetoes_on_the_manual_counterfactual(self):
        flags = ('standstill','gasPressed','brakePressed','canTimeout','aeb','fcw','espActive',
                 'espDisabled','vehicleSensorsInvalid','faultTemporary','faultPermanent','parking',
                 'hold','regenBraking','stockSccFault','stockFcaFault','stockFcaFaultConfirmed')
        state = dict.fromkeys(flags,False) | dict(gear=2,canValid=True)
        self.assertTrue(track.conditions(SimpleNamespace(**state)))
        for key in (*flags,'gear','canValid'):
            invalid = dict(state,**{key:not state[key]})
            self.assertFalse(track.conditions(SimpleNamespace(**invalid)),key)

    def test_pedal_reasons_partition_ticks_without_counting_frames_twice(self):
        sim = SimpleNamespace(index=np.array([0]),permit=np.array([[0,0,0,0,1,1,1,1,1]],bool),
                              rows=dict(k5_pedal=np.array([[3,2,1,0,0,0,0,0,0]])),
                              schedule={70:np.array([[0,0,0,1,1,1,2,2,-1]])})
        edits = np.column_stack([np.zeros(4),np.ones(4)])
        a = np.zeros((1,2,9))
        a[0,1,5:] = 1.
        b = a.copy()
        b[0,1,5] = 0.
        t = b.copy()
        t[0,1,6] = 0.
        result = dict(permitted=a,filtered=b,target=t)
        stats = metrics.opportunities(sim,edits,result,0,1,70)
        self.assertEqual(stats,dict(changed_frames=4,timed_frames=3,missing_frames=1,slots=8,
                                   brake=2,gas=1,vehicle=1,motion=1,curvature=2,delivered=1))
        sim.permit[0,2] = True
        with self.assertRaises(ValueError):
            metrics.opportunities(sim,edits,result,0,1,70)

    def test_actuator_fit_needs_independent_useful_examples(self):
        rows = samples.sequence()
        rows['route'][1] = 'b'
        rows['id'][1] = 2
        a = np.full((2,3,2),1.)
        a[:,1,:] = .5
        wheel = a.copy()
        cmd = np.zeros((2,3,100))
        cmd[:,1,7] = 1
        def evidence(**overrides):
            def run(probes,*,first_block):
                self.assertTrue(first_block)
                return dict(angle=a,path=a,wheel=wheel,loss=a.mean(2),output=cmd) | overrides
            return loss.control_weights(rows,SimpleNamespace(index=np.array([0,1]),run=run))
        weights,stats = evidence()
        self.assertEqual((stats['blocks'],stats['drives'],stats['turns']),(2,2,2))
        self.assertTrue(np.all(weights>0.))
        for key,value in (('output',cmd*0.),('angle',a*0.),('path',a*0.),('wheel',wheel*.05)):
            no,stats = evidence(**{key:value})
            self.assertIsNone(no)
            self.assertEqual(stats['blocks'],0)
        rows['route'][1] = rows['route'][0]
        self.assertIsNone(evidence()[0])

    def test_block_probes_include_intermediate_frames_only_up_to_next_label(self):
        rows = samples.sequence()
        sim = replay.Replay(rows)
        edit = np.tile([0.,.003],(len(rows['id']),1))
        short = sim.run(edit,first_block=True,trace=True)
        self.assertEqual(short['pulses'][0],4)
        self.assertEqual(np.flatnonzero(short['permitted'][0,1]).tolist(),[7,12,17,22])
        edit[4:,1] *= -1.
        later = sim.run(edit,first_block=True)
        np.testing.assert_array_equal(short['output'][0],later['output'][0])
        self.assertEqual(short['pulses'][1],4)


if __name__=='__main__':
    unittest.main()
