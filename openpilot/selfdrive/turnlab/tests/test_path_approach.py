"""The same current prediction must reach an isolated, bounded native grid."""
from copy import deepcopy
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.turnlab import assist, assist_contract as c, runtime, turn_observer as turn
import test_assist_control as ctl
from test_wide_assist import curves


def proposal(record, plan=None):
    return turn.supported_path(record['native'],record['vote'],record['turn_side'],
                               record['independent'],record['paired'],record['v_kph']/3.6,
                               record['yaw_rate'],plan=plan)


class Approach(unittest.TestCase):
    def sample(self, side=1, mode=1):
        cfg,record,md,xyz=curves(side,mode)
        record.update(approach=True,turn_side=side)
        return cfg,record,md,xyz

    def test_signed_budget_common_gaps_exit_and_native_state(self):
        for side in (-1,1):
            for mode in (-1,1):
                cfg,r,md,xyz=self.sample(side,mode)
                original=deepcopy(r)
                old=xyz.copy()
                new,amount=proposal(r)
                self.assertEqual(original,r)
                base=np.asarray(r['native'])
                shift=np.linalg.norm(new-base,axis=1)
                self.assertEqual(amount,r['peak_m'])
                self.assertGreater(mode*amount,0.)
                self.assertLessEqual(shift.max(),abs(amount)+1.e-12)
                self.assertGreater(shift[1],np.linalg.norm(original['shadow'][1]-base[1]))
                np.testing.assert_array_equal(new[2:],np.asarray(original['shadow'])[2:])
                body=turn.trajectory.baseline(np.array([[r['v_kph']/3.6,r['yaw_rate'],0.,0.]]))
                arc=np.linalg.norm(np.diff(np.vstack(([0.,0.],base)),axis=0),axis=1).cumsum()
                for j in (0,1):
                    for support in (r['independent'],r['paired'],body):
                        gap=turn.offset(base,support,float(arc[j]),side)
                        self.assertLessEqual(shift[j],max(0.,mode*gap)+1.e-12)
                r['shadow']=new.round(5).tolist()
                c.checked_request(c.request(r,'boot',cfg),cfg,'boot',md,r['published_ns'],1_060_000_000)
                changed,peak=c.candidate_path(xyz,c.TIMES,r)
                self.assertEqual(amount,peak)
                np.testing.assert_array_equal(xyz,old)
                np.testing.assert_array_equal(changed[0],xyz[0])
                np.testing.assert_array_equal(changed[c.TIMES>=4.],xyz[c.TIMES>=4.])
                np.testing.assert_array_equal(changed[:,2],xyz[:,2])
                self.assertLessEqual(np.linalg.norm(changed-xyz,axis=1).max(),c.MAX_SHIFT_M+1.e-10)

    def test_near_prediction_matters_even_with_identical_far_vote(self):
        for field in ('independent','paired'):
            _,r,_,_=self.sample()
            before,amount=proposal(r)
            same=deepcopy(r['vote'])
            r[field][0]=list(r['native'][0])
            after,peak=proposal(r)
            self.assertEqual(r['vote'],same)
            self.assertEqual(peak,amount)
            self.assertGreater(np.linalg.norm(before[0]-after[0]),.001)
            np.testing.assert_allclose(after[0],r['native'][0],rtol=0.,atol=1.e-12)
            np.testing.assert_array_equal(before[2:],after[2:])
            old=np.asarray(r['shadow'])[1]-r['native'][1]
            self.assertLessEqual(np.linalg.norm(after[1]-r['native'][1]),np.linalg.norm(old)+1.e-12)

    def test_reconstruct_against_native_lane_plan_and_reject_tampering(self):
        for side in (-1,1):
            _,r,_,xyz=self.sample(side)
            with self.assertRaisesRegex(ValueError,'already accounts for approach'):
                proposal(r,plan=r['paired'])
            r['shadow']=proposal(r)[0].tolist()
            for key,value in (('approach',1),('yaw_rate',0.),('v_kph',30.)):
                with self.assertRaises(ValueError):
                    c.candidate_path(xyz,c.TIMES,dict(r,**{key:value}))
            r['shadow'][1][1]+=.0001
            with self.assertRaises(ValueError):
                c.candidate_path(xyz,c.TIMES,r)

    def test_legacy_requests_keep_their_exact_interpolation(self):
        _,r,_,xyz=self.sample()
        r.pop('approach')
        delta=np.zeros((8,2))
        delta[1:-1]=np.asarray(r['shadow'])-r['native']
        expected=xyz.copy()
        expected[:,:2]+=np.array([np.interp(c.TIMES,c.SHIFT_TIMES,q,right=0.) for q in delta.T]).T
        np.testing.assert_array_equal(c.candidate_path(xyz,c.TIMES,r)[0],expected)

    def test_fused_stations_match_single_queries_and_reject_bad_tails(self):
        rng=np.random.default_rng(39)
        for _ in range(100):
            path=rng.uniform([1.,-2.],[2.,2.],(6,2)).cumsum(axis=0)
            near,far=sorted(rng.uniform(.01,6.,2))
            b,a=turn._stations(path,far,earlier=near)
            np.testing.assert_allclose(a,turn.point(path,near),atol=1.e-12)
            np.testing.assert_allclose(b,turn.point(path,far),atol=1.e-12)
            self.assertIsNone(turn._stations(path,near,earlier=far))
            path[-1]=path[-2]
            self.assertIsNone(turn._stations(path,far,earlier=near))

    def test_monotone_grid_is_inside_every_chord_and_has_no_initial_heading_step(self):
        rng=np.random.default_rng(302)
        for side in (-1,1):
            for _ in range(200):
                d=np.zeros((8,2))
                theta=rng.uniform(-1.,1.)
                sizes=rng.uniform(0.,c.MAX_SHIFT_M,(6,1))
                sizes[1]=sizes[0]
                d[1:-1]=side*sizes*np.array([-math.sin(theta),math.cos(theta)])
                result=c.approach_grid(d)
                self.assertTrue(np.isfinite(result).all())
                np.testing.assert_array_equal(result[0],d[0])
                np.testing.assert_array_equal(result[c.TIMES>=4.],0.)
                i=np.searchsorted(c.SHIFT_TIMES,c.TIMES,side='right').clip(1,7)-1
                self.assertTrue((result>=np.minimum(d[i],d[i+1])-1.e-12).all())
                self.assertTrue((result<=np.maximum(d[i],d[i+1])+1.e-12).all())
                self.assertLessEqual(np.linalg.norm(result,axis=1).max(),c.MAX_SHIFT_M+1.e-12)
                chord=np.linalg.norm(d[1])/.5
                self.assertLess(np.linalg.norm(result[1])/c.TIMES[1],.1*chord)

    def test_projection_requires_every_coordinate_on_the_exact_time_grid(self):
        cfg,r,md,_=self.sample()
        src=md.position
        before=turn.native_points(src)
        self.assertFalse(before.flags.writeable)
        self.assertIs(turn.native_points(src),before)
        src.y[10]+=.1
        self.assertIsNot(turn.native_points(src),before)
        with self.assertRaises(ValueError):
            c.checked_request(c.request(r,'boot',cfg),cfg,'boot',md,r['published_ns'],1_060_000_000)
        src.y[10]-=.1
        src.t[-1]+=.001
        with self.assertRaises(ValueError):
            turn.native_points(src)
        src.t=c.TIMES.tolist()
        src.x[-1]=np.nan
        with self.assertRaises(ValueError):
            turn.native_points(src)


class Mailbox(unittest.TestCase):
    def test_optional_poll_hint_cannot_validate_a_request(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(c,'REQUEST',Path(folder)/'request'):
            self.assertFalse(assist.TurnAssist.may_have_request())
            runtime.replace(c.REQUEST,{})
            self.assertFalse(assist.TurnAssist.may_have_request())
            runtime.replace(c.REQUEST,dict(schema=1,record=None))
            self.assertTrue(assist.TurnAssist.may_have_request())

    def test_short_write_cannot_replace_the_last_complete_message(self):
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'plan'
            runtime.replace(target,dict(example=1))
            old=target.read_bytes()
            with patch.object(runtime.os,'write',return_value=1),self.assertRaises(OSError):
                runtime.replace(target,dict(example=2))
            self.assertEqual([target],list(target.parent.iterdir()))
            self.assertEqual(old,target.read_bytes())
            if os.name=='posix':
                self.assertEqual(target.stat().st_mode & 0o077,0)
                self.assertEqual(c.read_private(target),dict(example=1))
                with patch.object(c.os,'read',return_value=old[:-1]),self.assertRaises(ValueError):
                    c.read_private(target)

    def test_empty_mailbox_clears_the_previous_trace_without_reusing_authority(self):
        test=ctl.Control()
        test.make()
        self.assertGreater(test.refine(),.01)
        test.payload={}
        with patch.object(ctl.c,'checked_request',side_effect=AssertionError('no request')) as check:
            self.assertEqual(test.refine(),.01)
            check.assert_not_called()
        self.assertIsNone(test.h.trace)
        self.assertEqual(test.h.reason,'no_correction_plan')
        test.make()
        test.sm['carState'].brakePressed=True
        self.assertEqual(test.refine(),.01)
        self.assertIsNone(test.h.trace)
