"""Unsignalled turns keep real inputs, native direction and full original displacement."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.selfdrive.turnlab import assist_contract as c,turn_observer as o,runtime
from openpilot.selfdrive.turnlab.assist import state
from openpilot.selfdrive.ui import steering_badge
import test_assist_control as control
import test_observation as observation


def without_indicator(fx):
    rec=fx.payload['record'];side=fx.side
    cs,md=fx.sm['carState'],fx.sm['modelV2']
    cs.leftBlinker=cs.rightBlinker=False
    rec.update(indicator=0,turn_side=side,direction_inferred=True,
               yaw_rate=-float(cs.yawRate),model_curvature=float(md.action.desiredCurvature))
    return rec


class Unsignalled(unittest.TestCase):
    def make(self,side=1,kind=1,kph=20):
        fx=control.Control();fx.make(side,kind,kph)
        return fx,without_indicator(fx)

    def test_direction_requires_native_path_curvature_yaw_and_wheel_agreement(self):
        for side in (-1,1):
            fx,rec=self.make(side)
            cs,md=fx.sm['carState'],fx.sm['modelV2']
            original=deepcopy(rec)
            self.assertEqual(o.current_side(cs,md),side)
            self.assertEqual(c.record_side(rec),side)
            self.assertEqual(rec,original)
            for item,field,value in (
                    (cs,'yawRate',0.),(cs,'yawRate',side*.12),(cs,'steeringAngleDeg',side*65.),
                    (md.action,'desiredCurvature',0.),(md.action,'desiredCurvature',-side*.01),
                    (md.meta.laneChangeState,'raw',2)):
                old=getattr(item,field);setattr(item,field,value)
                self.assertEqual(o.current_side(cs,md),0,field)
                setattr(item,field,old)
            old=md.position.y;md.position.y=(-np.asarray(old)).tolist()
            self.assertEqual(o.current_side(cs,md),0)
            md.position.y=old
            cs.leftBlinker=cs.rightBlinker=True
            self.assertEqual(o.current_side(cs,md),0)

    def test_both_native_modes_and_turn_sides_keep_original_amount_and_filter(self):
        for side,cap in ((-1,60),(1,40)):
            for kind in (-1,1):
                for speed in (12,20,40,cap):
                    for manual in (False,True):
                        fx,rec=self.make(side,kind,speed)
                        if manual:
                            fx.sm['selfdriveState'].active=fx.sm['selfdriveState'].enabled=False
                            fx.sm['selfdriveState'].state='disabled'
                            fx.cc.enabled=fx.cc.longActive=False
                            fx.params.get_bool=lambda key:key=='AlwaysLateral'
                        expected=side*.01+(1-np.exp(-.01/.13))*side*kind*.0003
                        self.assertAlmostEqual(fx.refine(),expected)
                        self.assertEqual(fx.h.trace['peak'],rec['peak_m'])
                        self.assertEqual(fx.h.trace['indicator'],0)
                        self.assertTrue(fx.h.trace['inferred'])
                        message=NS(active=False)
                        fx.h.annotate(message,fx.sm.logMonoTime['modelV2'],True,expected)
                        self.assertTrue(message.active)
                        self.assertTrue(message.directionInferred)
                        self.assertEqual(message.indicator,0)
                        self.assertFalse(fx.sm['carState'].leftBlinker or fx.sm['carState'].rightBlinker)

    def test_bad_proofs_signal_changes_driver_intervention_and_straight_motion_hold(self):
        changes=(('direction_inferred',False),('turn_side',-1),('yaw_rate',-.12),('model_curvature',-.01))
        for key,bad in changes:
            fx,rec=self.make();rec[key]=bad
            self.assertEqual(fx.refine(),.01)
            self.assertIsNone(fx.h.trace)
        for field,bad in (('leftBlinker',True),('steeringPressed',True),('brakePressed',True),
                          ('gasPressed',True),('yawRate',0.),('vEgo',40.01/3.6)):
            fx,_=self.make();setattr(fx.sm['carState'],field,bad)
            self.assertEqual(fx.refine(),.01,field)
            self.assertIsNone(fx.h.trace)
        fx,rec=self.make()
        def changed(*args):
            fx.sm['carState'].rightBlinker=True
            return fx.payload
        with patch.object(c,'read_private',side_effect=changed),patch.object(runtime,'replace') as write:
            self.assertEqual(fx.h.refine(fx.sm,fx.cc,.01,.01,0.,.13),.01)
            write.assert_not_called()

    def test_the_observer_uses_zero_lamp_features_without_rewriting_them(self):
        for side in (-1,1):
            fx,rec=self.make(side)
            x=np.zeros(408);x[8:12]=[20/3.6,side*.12,side*65.,0.]
            x[2]=x[6]=side*65.
            context=np.array([-side*.3,2.,-side*65.,0.,0.])
            before=x.copy();voter=o.Observer()
            for index in range(10):
                stamp=1_000_000_000+index*50_000_000
                vote=voter.observe(stamp,stamp,stamp+25_000_000,stamp+35_000_000,
                    x,context,rec['native'],rec['independent'],rec['paired'],matched=True,
                    curvature=side*.01)
            self.assertEqual(vote['proposal'],1)
            np.testing.assert_array_equal(x,before)
            x[11]=side
            next_stamp=stamp+50_000_000
            vote=voter.observe(next_stamp,next_stamp,next_stamp+25_000_000,next_stamp+35_000_000,
                x,context,rec['native'],rec['independent'],rec['paired'],matched=True,curvature=side*.01)
            self.assertEqual(vote['count'],1,'changing the real lamp resets confirmation')
            self.assertEqual(vote['proposal'],0)

    def test_real_feature_stream_keeps_lamps_off_and_emits_an_inferred_request(self):
        seen=[]
        def prepare(seq,reader,sm,camera):
            md=sm['modelV2'];side=1
            md.position.t=c.TIMES.tolist();md.position.x=(5*c.TIMES).tolist()
            md.position.y=(side*.004*(5*c.TIMES)**2).tolist()
            md.action=NS(desiredCurvature=.01)
            sm['carState'].leftBlinker=sm['carState'].rightBlinker=False
            reader.period_ns=45_000_000;reader.min_evidence_ns=c.MIN_EVIDENCE_NS
            # Fixture history is constructed from real lamp samples, not an inferred cue.
            reader.history.rows[:reader.history.n,4]=0.
        def predict(_,features,native,*,with_wheel):
            self.assertFalse(with_wheel)
            seen.append((features['x'][0,11],features['turn_context'][0,3:].copy()))
            independent=native.copy();independent[:,:,1]+=.72
            return independent,independent,None
        with patch.object(observation.inference,'predict',predict):
            _,_,records=observation.replay(observation.CFG,None,observation.CD210,1,last=24,reader_fn=prepare)
        proposed=[r for r in records if r['vote']['proposal']]
        self.assertTrue(proposed)
        self.assertTrue(all(r['indicator']==0 and r['direction_inferred'] and r['turn_side']==1 for r in proposed))
        self.assertTrue(all(r['evidence_ns']>=c.MIN_EVIDENCE_NS for r in proposed))
        self.assertTrue(all(lamp==0 and not flags.any() for lamp,flags in seen))

    def test_badges_distinguish_real_lamps_and_inferred_target_provenance(self):
        fx,rec=self.make()
        badge=runtime.badge(rec,'boot')
        self.assertEqual(badge['indicator'],0)
        self.assertTrue(badge['direction_inferred'])
        ui=NS(sm=fx.sm,started_time=.1)
        self.assertEqual(steering_badge._mode(ui,badge,'boot',fx.now,fx.now),1)
        old=dict(badge);old.pop('indicator');old.pop('direction_inferred')
        self.assertIsNone(steering_badge._mode(ui,old,'boot',fx.now,fx.now))
        trace=NS(active=True,status='control_target',side=1,mode=1,frame=rec['frame'],
                 modelMonoTime=rec['published_ns'],pathPeakM=rec['peak_m'],curvatureDelta=.001,
                 weight='a'*64,directionInferred=True,indicator=0)
        fx.sm['controlsState'].turnlabAssist=trace
        self.assertEqual(steering_badge.control_current(ui,fx.now),2)
        trace.directionInferred=False
        self.assertIsNone(steering_badge.control_current(ui,fx.now))
        trace.directionInferred=True;fx.sm['carState'].leftBlinker=fx.sm['carState'].rightBlinker=True
        self.assertIsNone(steering_badge.control_current(ui,fx.now))


if __name__=='__main__':unittest.main()
