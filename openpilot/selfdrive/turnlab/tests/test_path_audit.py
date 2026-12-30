"""Trace a past prediction without providing any feedback to the observer."""
import copy
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.turnlab import assist_contract as c,diagnostics,observations,path_audit as audit,runtime
from test_assist import fixture

MS = 1_000_000


def history(duration=1000, yaw=0.):
    h = observations.History()
    for i in range(-10,duration+1,10):
        h.add(((1000+i)*MS,5.,yaw,50.+i/10.,1.,0.))
    return h


def comparison():
    _,r,_,_ = fixture()
    r.update(turn_side=1,path_only=False,wide_prepared=True,model_seen_ns=1034*MS,
             request_checked_ns=1051*MS,submitted_ns=1052*MS,candidate_queued=True)
    base = np.asarray(r['independent'])[None]
    readout = NS(independent=base,motion=base-[0.,.05],weight=np.full((1,1,1),.25),
                 direct=base+[0.,.15])
    return r,readout


class Scoring(unittest.TestCase):
    def setUp(self):
        self.raw,self.readout=comparison()
        self.sample=audit.with_learning(self.raw,self.readout)
        self.audit=audit.PathAudit('a-boot',self.raw['weight'])

    def test_telemetry_never_enters_request_or_mutates_predictions(self):
        cfg,r,md,_ = fixture()
        before=copy.deepcopy(r)
        sent=c.request(r,'boot',cfg)
        self.assertIsNot(audit.with_learning(r,self.readout),r)
        self.assertEqual(before,r)
        self.assertNotIn('learning',sent['record'])
        self.assertEqual(c.checked_request(sent,cfg,'boot',md,r['published_ns'],1051*MS),r)
        self.assertAlmostEqual(self.sample['learning']['independent_shift_mm'],50.)
        self.assertLess(len(runtime.encode(self.sample)),4096)
        self.readout.weight[:] = np.nan
        self.assertIs(audit.with_learning(r,self.readout),r)
        self.assertIs(audit.with_learning(r,None),r)

    def test_result_requires_a_full_second_and_keeps_wheel_sign_and_origin(self):
        h=history(990)
        self.assertIsNone(self.audit.update(h,'cd210',0,self.sample))
        self.assertIsNone(self.audit.update(h,'cd210',0,self.sample))
        self.assertEqual(len(self.audit.pending),1)
        h.add((2000*MS,5.,0.,150.,1.,0.))
        row=self.audit.update(h,'cd210',0,None)
        self.assertEqual(row['observed_1s'],[5.,0.])
        self.assertEqual(row['measured_steering_deg'],[-50.,-150.])
        # The original model's quadratic path is linearly interpolated from
        # the 33-point controller grid, not evaluated analytically at 1 s.
        lateral=self.sample['native'][1][1]
        self.assertAlmostEqual(row['position_error_m']['native'],lateral,places=6)
        self.assertAlmostEqual(row['position_error_m']['direct'],lateral+.51,places=5)
        self.assertEqual(row['frame'],self.sample['frame'])
        self.assertIsNone(row['observed_control_ns'])
        self.assertIsNone(self.audit.update(h,'cd210',0,None))
        self.assertEqual(self.audit.counts['scored'],1)
        self.assertLess(len(runtime.encode(row)),4096)

    def test_motion_is_right_positive_and_uses_real_nonuniform_samples(self):
        h=history(1010,.2)
        data=h.rows[:h.n].copy()
        data[1:-1:2,0]+=2*MS
        positive,wheel=audit.observed_position(data,1000*MS)
        data[:,2]*=-1
        negative,_=audit.observed_position(data,1000*MS)
        self.assertGreater(positive[1],.4)
        np.testing.assert_allclose(positive,negative*[1.,-1.],rtol=1e-12)
        np.testing.assert_allclose(wheel,[-49.833333333,-149.833333333],atol=1.e-6)

    def test_no_score_for_missing_invalid_or_discontinuous_samples(self):
        h=history()
        data=h.rows[:h.n]
        for bad in (data[:-1],data[2:],np.delete(data,slice(40,46),axis=0)):
            self.assertIsNone(audit.observed_position(bad,1000*MS))
        for column,value in ((0,data[32,0]),(1,-.1),(2,np.nan),(3,770.)):
            bad=data.copy()
            bad[33,column]=value
            self.assertIsNone(audit.observed_position(bad,1000*MS))
        self.assertIsNone(self.audit.update(history(500),'cd210',0,self.sample))
        self.assertIsNone(self.audit.update(h,'cd210',0,None))
        self.assertEqual(self.audit.counts['dropped'],1)

    def test_no_reuse_across_model_or_profile(self):
        h=history(800)
        self.audit.update(h,'cd210',0,self.sample)
        self.audit.update(h,'scarab',0,self.sample)
        self.audit.update(h,'cd210',0,dict(self.sample,weight='f'*64))
        self.assertFalse(self.audit.pending)
        self.assertEqual(self.audit.counts['predictions'],1)

    def test_target_observation_is_optional_and_bound_to_this_exact_frame(self):
        h=history(100)
        trace=dict(active=True,status='control_target',weight='a'*64,frame=100,modelMonoTime=1030*MS,
                   nativeDesiredCurvature=.01,curvatureDelta=-.0002)
        self.audit.update(h,'cd210',0,self.sample)
        for changes in ({'active':False},{'weight':'f'*64},{'modelMonoTime':1029*MS},
                        {'frame':101},{'status':'no_correction_plan'},{'curvatureDelta':0.},
                        {'nativeDesiredCurvature':np.nan},{'curvatureDelta':np.inf}):
            self.audit.update(h,'cd210',0,None,(1060*MS,NS(**dict(trace,**changes))))
        for t in (1049,1050,1130):
            self.audit.update(h,'cd210',0,None,(t*MS,NS(**trace)))
        self.assertEqual(self.audit.counts['observed_targets'],0)
        for t in (1060,1070):
            self.audit.update(h,'cd210',0,None,(t*MS,NS(**trace)))
        for i in range(1110,2001,10):
            h.add((i*MS,5.,0.,100.,1.,0.))
        row=self.audit.update(h,'cd210',1800*MS,None)
        self.assertEqual(row['observed_control_ns'],1060*MS)
        self.assertEqual(row['native_curvature'],.01)
        self.assertEqual(row['curvature_delta'],-.0002)
        self.assertEqual(row['last_control_ns'],1070*MS)
        self.assertEqual(row['observed_ticks'],2)
        self.assertEqual(row['torque_samples'],0)
        self.assertIsNone(row['max_abs_torque'])
        self.assertTrue(row['blocked'])
        self.assertEqual(self.audit.counts['observed_targets'],1)

    def test_count_matched_distinct_ticks_and_preserve_first_target(self):
        h=history(100)
        self.audit.update(h,'cd210',0,self.sample)
        p=self.audit.pending[0]
        self.assertEqual(p['predictions']['requested'],self.sample['shadow'][1])
        base=dict(active=True,status='control_target',weight='a'*64,frame=100,modelMonoTime=1030*MS,
                  nativeDesiredCurvature=.01)
        def observe(t,delta,torque,*,error=0.,active=True):
            state=NS(desiredCurvature=.01+delta+error,lateralControlState=NS(
                which=lambda:'torqueState',torqueState=NS(output=torque,active=active)))
            self.audit.update(h,'cd210',0,None,(t*MS,NS(**base,curvatureDelta=delta),state))
        observe(1060,-.0001,1.)
        observe(1060,-.0002,.5)
        observe(1055,-.0002,.5)
        observe(1070,-.0008,.5,error=.0002)
        observe(1080,-.0002,-.6)
        observe(1090,-.0003,np.nan)
        observe(1100,-.0002,.8,active=False)
        self.assertEqual((p['observed_ticks'],p['torque_samples'],p['torque_at_limit']),(4,2,1))
        self.assertEqual((p['observed_control_ns'],p['last_control_ns']),(1060*MS,1100*MS))
        self.assertEqual((p['curvature_delta'],p['max_abs_delta'],p['max_abs_torque']),(-.0001,.0003,1.))
        self.assertEqual(self.audit.counts['observed_targets'],1)

    def test_no_target_for_an_unsent_comparison_or_an_invalid_message(self):
        class Signals(dict):
            pass
        trace=NS(active=True,status='control_target',weight='a'*64,frame=100,modelMonoTime=1030*MS,
                 nativeDesiredCurvature=.01,curvatureDelta=.0002)
        for queued,valid,alive in ((False,True,True),(True,False,True),(True,True,False)):
            reader=NS(history=history(),owner='cd210',blocked_until=0)
            signals=Signals(controlsState=NS(turnlabAssist=trace))
            signals.updated={'controlsState':True}
            signals.valid={'controlsState':valid}
            signals.alive={'controlsState':alive}
            signals.logMonoTime={'controlsState':1060*MS}
            with patch.object(runtime,'append') as write:
                runtime.audit_step(None,self.audit,reader,dict(self.sample,candidate_queued=queued),signals)
                self.assertIsNone(write.call_args.args[1]['observed_control_ns'])
        self.assertEqual(self.audit.counts['observed_targets'],0)
        self.assertEqual(self.audit.counts['errors'],0)

    def test_corrupt_or_full_diagnostic_storage_does_not_raise_in_control_loop(self):
        reader=NS(history=history(),owner='cd210',blocked_until=0)
        sm=NS(updated={'controlsState':False})
        with patch.object(runtime,'append',side_effect=OSError('full')) as write:
            runtime.audit_step(None,self.audit,reader,self.sample,sm)
            self.assertEqual(write.call_args.kwargs,{'stream_name':'path-audit'})
        self.assertEqual(self.audit.counts['errors'],1)
        self.assertNotIn('learning',self.raw)
        self.assertFalse(self.audit.pending)

    @unittest.skipUnless(hasattr(os,'O_NOFOLLOW'),'device private file mode')
    def test_owner_only_bounded_log_separate_from_original_comparisons(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with patch.object(runtime,'LIMIT_BYTES',12):
                runtime.append(root,dict(x=0))
                for i in range(1,4):
                    runtime.append(root,dict(x=i),stream_name='path-audit')
            for name,value in [('comparisons',0),('path-audit.previous',2),('path-audit',3)]:
                p=root/(name+'.jsonl')
                self.assertFalse(p.stat().st_mode&0o077)
                self.assertEqual(json.loads(p.read_bytes()),{'x':value})
            with self.assertRaises(ValueError):
                runtime.append(root,{},stream_name='../../unrelated')
            (root/'path-audit.jsonl').unlink()
            (root/'path-audit.jsonl').symlink_to(root/'comparisons.jsonl')
            with self.assertRaises(ValueError):
                runtime.append(root,dict(x=4),stream_name='path-audit')
            self.assertEqual(json.loads((root/'comparisons.jsonl').read_bytes()),{'x':0})

    def test_viewer_gets_bounded_summary_and_no_future_data(self):
        data=dict(proposal=1,model_ns=1030*MS)
        self.sample['learning']['unrelated']='private'
        with patch.object(c,'read_private',side_effect=FileNotFoundError):
            out=diagnostics.comparison({'record':self.sample},data,'boot',1080*MS)
            self.assertEqual(set(out['learning']),{'direct_weight','independent_shift_mm'})
            self.assertEqual(out['learning']['direct_weight'],.25)
            self.sample['learning']['direct_weight']=float('inf')
            out=diagnostics.comparison({'record':self.sample},data,'boot',1080*MS)
            self.assertNotIn('learning',out)
