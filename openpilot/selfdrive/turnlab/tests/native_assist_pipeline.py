"""Native end-to-end bench: no live subscriptions, publishers, CAN or actuation."""
from copy import deepcopy
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.cereal import car,messaging
from openpilot.common.internal_identity import CD210
from openpilot.common.params import Params
from openpilot.selfdrive.controls.lib import drive_helpers
from openpilot.selfdrive.controls.lib.lateral_mpc_lib.lat_mpc import LateralMpc
from openpilot.selfdrive.controls.lib.lateral_planner import yaw_from_path_no_scipy
from openpilot.selfdrive.turnlab import assist_contract as c, runtime,turn_observer as observer
from openpilot.selfdrive.turnlab.assist import TurnAssist
from openpilot.selfdrive.turnlab.assist_control import CurvatureAssist
import test_assist as fixtures


class Pipeline(unittest.TestCase):
    def test_two_path_references_match_native_yaw_and_rate_at_all_33_points(self):
        from openpilot.selfdrive.turnlab import paired_heading
        from test_paired_heading import references
        for a,b,v in references(180):
            pair=paired_heading.pair(a,b,v)
            for path,observed in zip((a,b),pair,strict=True):
                expected=yaw_from_path_no_scipy(path,v,smooth_window=5,clip_rate=2.,align_first_yaw=None)
                for result,want in zip(observed,expected,strict=True):
                    self.assertEqual(result.dtype,want.dtype)
                    np.testing.assert_array_equal(result,want)

    def test_batch_lag_response_is_the_native_scalar_result_at_every_probe(self):
        rng=np.random.default_rng(123)
        delays=np.array([0.,.01,.35,.45,.55,1.15,*c.TIMES[:17]])
        for speed in (1.,2.,5.,5.01,10.,60./3.6):
            for side in (-1,1):
                for _ in range(8):
                    curvature=side*rng.uniform(-.01,.09,17)
                    distance=np.r_[0.,rng.uniform(.02,4.,16).cumsum()]
                    yaw=distance*curvature
                    paths=(yaw.tolist(),curvature.tolist(),distance.tolist())
                    def native(d):
                        return drive_helpers.get_lag_adjusted_curvature(None,speed,paths[0],paths[1],d,paths[2])
                    np.testing.assert_array_equal(native(delays),[native(float(dt)) for dt in delays])

    def prepare(self,side,kind,kph,lane,*,indicated=True,manual=False):
        gates=fixtures.Gates(); gates.make(side,kph)
        self.sm,self.params=gates.sm,gates.params
        cfg,rec,md,path=fixtures.fixture(side,kind,kph/3.6)
        self.cp=messaging.log_from_bytes(Params().get('CarParamsPersistent'),car.CarParams)
        self.assertEqual(self.cp.carFingerprint,'KIA_K5_DL3_24')
        self.assertFalse(self.cp.notCar)
        speed=kph/3.6; k=side*.01; times=c.TIMES.copy()
        path=np.column_stack((np.sin(speed*times*k)/k,(1-np.cos(speed*times*k))/k,np.zeros(33)))
        md.position=NS(t=times.tolist(),x=path[:,0].tolist(),y=path[:,1].tolist())
        md.meta=NS(laneChangeState=NS(raw=0),cutinModelSha256=CD210)
        md.action=NS(desiredCurvature=k)
        self.sm['modelV2']=md; self.sm['carrotMan']=NS()
        self.sm.valid={key:True for key in self.sm}; self.sm.alive=self.sm.valid.copy()
        self.sm.logMonoTime={key:rec['published_ns'] for key in self.sm}
        self.now=rec['published_ns']+25_000_000
        six=np.column_stack([np.interp(np.arange(1,7)*.5,times,q) for q in path[:,:2].T])
        ind=six.copy(); ind[:,1]+=side*kind*np.arange(1,7)*.3
        paired=six+.7*(ind-six)
        vote=rec['vote']; station=vote['station']
        a=observer.offset(six,ind,station,side); b=observer.offset(six,paired,station,side)
        vote.update(independent_m=a,joint_m=b,sustained_m=min(abs(a),abs(b)))
        shadow,amount=observer.shadow_path(six,vote,side)
        rec.update(native=six.tolist(),independent=ind.tolist(),paired=paired.tolist(),shadow=shadow.tolist(),
                   peak_m=amount,decision_ns=self.now)
        if not indicated:
            cs=self.sm['carState'];cs.leftBlinker=cs.rightBlinker=False
            rec.update(indicator=0,turn_side=side,direction_inferred=True,
                       yaw_rate=-float(cs.yawRate),model_curvature=k)
        if manual:
            sd,cc=self.sm['selfdriveState'],self.sm['carControl']
            sd.active=sd.enabled=False;sd.state='disabled'
            cc.enabled=cc.longActive=False
            self.params.get_bool=lambda key:key=='AlwaysLateral'
        factor1=self.cp.wheelbase-self.cp.centerToFront
        factor2=self.cp.centerToFront*self.cp.mass/(self.cp.wheelbase*self.cp.tireStiffnessRear)
        v=np.full(33,speed); self.p=np.column_stack((v,np.clip(factor1-factor2*v*v,0.,np.inf)))
        self.weights=(1.,.11,0.,.04,700.)
        x0=np.array([0.,0.,0.,max(speed,6.)*k]); native=LateralMpc(); native.set_weights(*self.weights)
        yaw=speed*times*k; rate=np.full(33,speed*k)
        for _ in range(12):
            native.run(x0,self.p,path[:,1],yaw,rate)
        self.plan=NS(params=self.params,lat_mpc=native,solution_invalid_cnt=0,laneless_only=False,
                     lanelines_active=lane,path_xyz=path,v_plan=v,t_idxs=times,x0=x0,
                     plan_yaw=yaw,plan_yaw_rate=rate,y_pts=path[:,1].copy())
        with patch.object(c,'profile',return_value=cfg):
            self.assist=TurnAssist(self.cp,LateralMpc,yaw_from_path_no_scipy,now=lambda:self.now)
            self.control=CurvatureAssist(self.cp,self.params,now=lambda:self.now)
        self.assertIsNotNone(self.assist.cfg)
        self.assist.capture(self.plan,self.sm,self.p,self.weights)
        self.assertIsNotNone(self.assist.frame)
        native.run(x0,self.p,path[:,1],yaw,rate)
        self.saved=(native.x_sol.copy(),native.u_sol.copy(),x0.copy(),path.copy())
        self.box={c.REQUEST:c.request(rec,self.assist.boot,cfg)}
        self.raw=deepcopy(rec)

    def read(self,path,*args):
        return self.box[path]

    def write(self,path,value):
        self.box[path]=value

    def publish(self):
        with patch.object(c,'read_private',side_effect=self.read),patch.object(runtime,'replace',side_effect=self.write):
            return self.assist.publish_if_ready(self.plan,self.sm,None,None)

    def test_complete_native_path_preserves_amount_solver_and_selector(self):
        for side,cap in ((-1,60),(1,40)):
            for kind in (-1,1):
                for kph in (12,cap):
                    for lane in (False,True):
                        with self.subTest(side=side,kind=kind,kph=kph,lane=lane):
                            self.prepare(side,kind,kph,lane)
                            current=deepcopy(self.box[c.REQUEST])
                            self.box[c.REQUEST]['record']['frame']-=1
                            self.assertFalse(self.publish())
                            self.assertIsNotNone(self.assist.frame,'preceding frame must not consume the current frame')
                            self.box[c.REQUEST]=current
                            self.assertTrue(self.publish(),self.assist.reason)
                            self.assertIn(c.CURVATURE,self.box)
                            self.assertEqual(self.box[c.CURVATURE]['record'],self.raw)
                            self.assertEqual(self.plan.lanelines_active,lane)
                            for actual,saved in zip((self.plan.lat_mpc.x_sol,self.plan.lat_mpc.u_sol,
                                                     self.plan.x0,self.plan.path_xyz),self.saved,strict=True):
                                np.testing.assert_array_equal(actual,saved)
                            base=side*.01
                            tau=.1 if lane else drive_helpers.laneless_curvature_smooth_tau(kph/3.6,base,base)
                            cc=self.sm.pop('carControl')
                            self.sm.pop('controlsState')
                            for topic in ('carControl','controlsState'):
                                for mapping in (self.sm.valid,self.sm.alive,self.sm.logMonoTime):
                                    mapping.pop(topic)
                            with patch.object(c,'read_private',side_effect=self.read),patch.object(runtime,'replace',side_effect=self.write):
                                target=self.control.refine(self.sm,cc,base,base,0.,tau)
                            self.assertIsNotNone(self.control.trace,self.control.reason)
                            self.assertGreater(side*kind*(target-base),0.)
                            self.assertEqual(self.box[c.RECEIPT]['shift_um'],round(self.raw['peak_m']*1.e6))

    def test_vehicle_updates_while_the_same_model_result_is_pending(self):
        for side in (-1,1):
            for manual in (False,True):
                with self.subTest(side=side,manual=manual):
                    self.prepare(side,1,24,True,manual=manual)
                    pending=self.box.pop(c.REQUEST)
                    self.box[c.REQUEST]={}
                    for step in (27,32):
                        self.now=self.raw['published_ns']+step*1_000_000
                        for name in ('carState','controlsState','carControl'):
                            self.sm.logMonoTime[name]=self.now-1_000_000
                        self.sm['carState'].vEgo-=.009
                        self.sm['carState'].steeringAngleDeg-=side*.2
                        self.sm['controlsState'].desiredCurvature+=side*.0001
                        self.sm['carControl'].actuators.curvature+=side*.0001
                        self.assertFalse(self.publish())
                        self.assertIsNotNone(self.assist.frame)
                    self.box[c.REQUEST]=pending
                    self.now+=2_000_000
                    self.assertTrue(self.publish(),self.assist.reason)
                    base=side*.01
                    with patch.object(c,'read_private',side_effect=self.read),patch.object(runtime,'replace',side_effect=self.write):
                        target=self.control.refine(self.sm,self.sm['carControl'],base,base,0.,.1)
                    self.assertGreater(side*(target-base),0.,self.control.reason)
                    self.assertEqual(self.box[c.RECEIPT]['frame'],self.raw['frame'])
                    np.testing.assert_array_equal(self.saved[0],self.plan.lat_mpc.x_sol)

    def test_intervention_and_deadline_during_solve_never_emit_a_candidate(self):
        for scenario in ('intervention','deadline'):
            self.prepare(1,-1,30,False)
            solve=self.assist.solver.run
            def interrupted(*args):
                solve(*args)
                if scenario=='intervention':
                    self.sm['carState'].steeringPressed=True
                else:
                    self.now=self.raw['published_ns']+c.MAX_MODEL_AGE_NS
            with patch.object(self.assist.solver,'run',side_effect=interrupted):
                self.assertFalse(self.publish())
            self.assertNotIn(c.CURVATURE,self.box)

    def test_no_indicator_in_both_modes_keeps_the_native_plan_and_published_provenance(self):
        for side,cap in ((-1,60),(1,40)):
            for kind in (-1,1):
                for kph in (12,cap):
                    for lane in (False,True):
                        for manual in (False,True):
                            with self.subTest(side=side,kind=kind,kph=kph,lane=lane,manual=manual):
                                self.prepare(side,kind,kph,lane,indicated=False,manual=manual)
                                self.assertTrue(self.publish(),self.assist.reason)
                                for actual,saved in zip((self.plan.lat_mpc.x_sol,self.plan.lat_mpc.u_sol,
                                                         self.plan.x0,self.plan.path_xyz),self.saved,strict=True):
                                    np.testing.assert_array_equal(actual,saved)
                                base=side*.01;tau=.1 if lane else drive_helpers.laneless_curvature_smooth_tau(kph/3.6,base,base)
                                cc=self.sm['carControl']
                                with patch.object(c,'read_private',side_effect=self.read),patch.object(runtime,'replace',side_effect=self.write):
                                    target=self.control.refine(self.sm,cc,base,base,0.,tau)
                                self.assertIsNotNone(self.control.trace,self.control.reason)
                                self.assertGreater(side*kind*(target-base),0.)
                                self.assertEqual(self.control.trace['peak'],self.raw['peak_m'])
                                published,_=drive_helpers.clip_curvature(kph/3.6,base,target,0.)
                                event=messaging.new_message('controlsState')
                                self.control.annotate(event.controlsState.turnlabAssist,
                                    self.sm.logMonoTime['modelV2'],True,published)
                                trace=event.controlsState.turnlabAssist
                                self.assertTrue(trace.active)
                                self.assertTrue(trace.directionInferred)
                                self.assertEqual(trace.indicator,0)
                                self.assertEqual(trace.side,side)
                                self.assertFalse(self.sm['carState'].leftBlinker or self.sm['carState'].rightBlinker)


if __name__=='__main__':
    def forbidden(*args,**kwargs):
        raise AssertionError('Live publisher forbidden during native bench')
    with patch.object(messaging,'PubMaster',forbidden),patch.object(messaging,'pub_sock',forbidden):
        result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Pipeline))
    print(json.dumps(dict(success=result.wasSuccessful(),tests=result.testsRun,
                          mode='isolated C3X native pipeline; no physical vehicle validation')))
    raise SystemExit(not result.wasSuccessful())
