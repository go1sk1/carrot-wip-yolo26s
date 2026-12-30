"""Native filtering, cancellation and provenance of the isolated MPC contribution."""
from copy import deepcopy
import math
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.common.internal_identity import CD210
from openpilot.selfdrive.turnlab import assist_contract as c, runtime
from openpilot.selfdrive.turnlab.assist_control import CurvatureAssist
import test_assist as fixtures
from test_assist_response import Helpers


class Control(unittest.TestCase):
    def make(self,side=1,kind=1,kph=20):
        gates=fixtures.Gates(); gates.make(side,kph)
        self.sm,self.params=gates.sm,gates.params
        cfg,rec,md,_=fixtures.fixture(side,kind,kph/3.6)
        md.meta=NS(laneChangeState=NS(raw=0),cutinModelSha256=CD210)
        md.action=NS(desiredCurvature=side*.01)
        self.sm['modelV2']=md
        self.sm.logMonoTime={k:rec['published_ns'] for k in self.sm}
        self.cc=self.sm['carControl']
        self.now=1_060_000_000
        native=dict(psis=[0.]*17,curvatures=[0.]*17,distances=list(map(float,range(17))))
        proposed=deepcopy(native)
        proposed['psis']=(side*kind*.00015*np.arange(17)).tolist()
        self.payload=dict(schema=2,boot='boot',record=rec,model_mono_ns=rec['published_ns'],
                          planned_ns=1_055_000_000,native=native,proposed=proposed)
        self.h=CurvatureAssist.__new__(CurvatureAssist)
        self.h.vehicle=NS(carFingerprint='KIA_K5_DL3_24',notCar=False)
        self.h.params,self.h.cfg,self.h.boot=self.params,cfg,'boot'
        self.h.helpers=Helpers
        self.h.now=lambda:self.now
        self.h.shown=False; self.h.received=None; self.h.trace=None; self.h.reason='ready'
        self.writes=[]
        self.side,self.kind=side,kind

    def refine(self,tau=.13,baseline=None):
        baseline=self.side*.01 if baseline is None else baseline
        with patch.object(c,'read_private',return_value=self.payload),patch.object(runtime,'replace',side_effect=lambda p,v:self.writes.append((p,v))):
            return self.h.refine(self.sm,self.cc,baseline,baseline,0.,tau)

    def test_both_modes_all_speeds_keep_raw_amplitude_and_native_filter(self):
        for side,cap in ((-1,60),(1,40)):
            for kind in (-1,1):
                for speed in (12,20,30,40,cap):
                    for tau in (0.,.13,.8):
                        self.make(side,kind,speed)
                        result=self.refine(tau)
                        alpha=1-math.exp(-.01/tau) if tau else 1.
                        self.assertAlmostEqual(result,side*.01+alpha*side*kind*.0003)
                        self.assertEqual(self.h.trace['peak'],self.payload['record']['peak_m'])
                        self.assertEqual(self.sm['modelV2'].action.desiredCurvature,side*.01)
                        msg=NS(active=False)
                        self.h.annotate(msg,self.sm.logMonoTime['modelV2'],True,result)
                        self.assertTrue(msg.active)
                        self.assertEqual(msg.frame,self.sm['modelV2'].frameId)
                        self.assertEqual(msg.weight,'a'*64)
                        self.assertAlmostEqual(msg.nativeDesiredCurvature,side*.01)

    def test_intervention_during_read_falls_back_without_a_partial_target(self):
        self.make()
        def read(*args):
            self.sm['carState'].steeringPressed=True
            return self.payload
        with patch.object(c,'read_private',side_effect=read),patch.object(runtime,'replace') as write:
            self.assertEqual(self.h.refine(self.sm,self.cc,.01,.01,0.,.13),.01)
            self.assertIsNone(self.h.trace)
            write.assert_not_called()

    def test_current_control_loop_needs_no_self_subscription_and_rejects_new_motion(self):
        self.make()
        for topic in ('carControl','controlsState'):
            self.sm.pop(topic)
            for mapping in (self.sm.valid,self.sm.alive,self.sm.logMonoTime):
                mapping.pop(topic)
        self.assertGreater(self.refine(),.01)
        for field,value in (('vEgo',20/3.6+.51),('steeringAngleDeg',-63.9),('steeringRateDeg',-40.1),
                            ('steeringRateDeg',float('nan'))):
            self.make(kind=-1)
            setattr(self.sm['carState'],field,value)
            self.assertEqual(self.refine(),.01)
            self.assertIsNone(self.h.trace)

    def test_stale_mismatched_and_missing_receipts_leave_native_exactly_unchanged(self):
        for key,value in (('boot','other'),('model_mono_ns',1_030_000_001),('planned_ns',1_080_000_000)):
            self.make()
            self.payload[key]=value
            self.assertEqual(self.refine(),.01)
            self.assertIsNone(self.h.trace)
        self.make()
        self.sm['modelV2'].frameId+=1
        self.assertEqual(self.refine(),.01)
        self.make()
        with patch.object(c,'read_private',side_effect=FileNotFoundError):
            self.assertEqual(self.h.refine(self.sm,self.cc,.01,.01,0.,.13),.01)
            self.assertEqual(self.h.reason,'no_correction_plan')
            self.assertIsNone(self.h.trace)
        self.make()
        self.payload['record']['source']='scarab'
        self.assertEqual(self.refine(),.01)
        self.make()
        self.payload['proposed']['psis'][6]=float('nan')
        self.assertEqual(self.refine(),.01)

    def test_no_native_intent_reversal_or_competing_steering_owner(self):
        self.make()
        self.sm['modelV2'].action.desiredCurvature=-.01
        self.assertEqual(self.refine(),.01)
        self.make(kind=-1)
        self.assertEqual(self.refine(0.,baseline=.0001),.0001)
        self.make()
        with patch.object(c,'read_private') as read:
            self.assertEqual(self.h.refine(self.sm,self.cc,.01,.01,0.,.13,allowed=False),.01)
            read.assert_not_called()
        self.make()
        self.cc.actuators.parallaxActive=True
        self.assertEqual(self.refine(),.01)

    def test_original_clipping_and_disabled_mode_are_preserved(self):
        self.make()
        class Clipped(Helpers):
            @staticmethod
            def clip_curvature(*args):
                return .01,True
        self.h.helpers=Clipped
        self.assertEqual(self.refine(),.01)
        self.make()
        self.h.cfg=None
        with patch.object(c,'read_private') as read:
            self.assertEqual(self.h.refine(self.sm,self.cc,.0123,.01,0.,.13),.0123)
            read.assert_not_called()

    def test_native_clip_and_lag_helpers_when_available(self):
        try:
            from openpilot.common.params import Params
            from openpilot.cereal import car,messaging
            from openpilot.selfdrive.controls.lib import drive_helpers
        except ImportError:
            self.skipTest('native openpilot libraries are tested on C3X')
        cp=messaging.log_from_bytes(Params().get('CarParamsPersistent'),car.CarParams)
        accepted=0
        for side,cap in ((-1,60),(1,40)):
            for kind in (-1,1):
                for speed in (12,20,30,40,cap):
                    self.make(side,kind,speed)
                    self.h.vehicle=cp
                    self.h.helpers=drive_helpers
                    value=self.refine()
                    self.assertGreaterEqual(side*kind*(value-side*.01),0.)
                    accepted+=self.h.trace is not None
        self.assertEqual(accepted,20)


if __name__ == '__main__':
    unittest.main()
