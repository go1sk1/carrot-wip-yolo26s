"""Closed-course planner contracts, sign checks and native-state preservation."""
import copy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

from openpilot.selfdrive.turnlab import assist_contract as c, assist as a
from openpilot.selfdrive.turnlab import turn_observer as observer
from openpilot.selfdrive.turnlab.assist_response import _response_aligned, _native_history, _seed_solver


def fixture(side=1,kind=1,speed=5.):
    times=c.TIMES.copy()
    xy=np.column_stack((speed*times,side*.004*(speed*times)**2))
    native=np.column_stack([np.interp(np.arange(1,7)*.5,times,q) for q in xy.T])
    shift=np.arange(1,7)*.18*side*kind
    independent=native.copy(); independent[:,1]+=shift
    paired=native.copy(); paired[:,1]+=.7*shift
    cfg=dict(schema=1,mode='closed_course',sha256='a'*64,left_kph=60,right_kph=40)
    vote=dict(reason='shadow',raw=kind,confirmed=kind,proposal=kind,count=4,
              station=min(12.,1.7*speed),independent_m=.4*kind,joint_m=.3*kind,sustained_m=.3)
    rec=dict(version=1,weight='a'*64,source='cd210',frame=100,wide=103,capture_ns=1_000_000_000,
             model_ns=1_000_000_000,published_ns=1_030_000_000,decision_ns=1_050_000_000,
             v_kph=round(speed*3.6,3),indicator=side,lateral_active=True,measured_deg=-side*65.,guide=1,
             vote=vote,peak_m=.075*kind,native=native.tolist(),independent=independent.tolist(),
             paired=paired.tolist(),shadow=paired.tolist(),sent_to_planner=False,steering_request=False)
    rec['evidence_ns']=400_000_000
    shadow,peak=observer.shadow_path(native,vote,side)
    rec.update(shadow=shadow.tolist(),peak_m=peak)
    md=NS(frameId=100,frameIdExtra=103,timestampEof=1_000_000_000,
          position=NS(t=times.tolist(),x=xy[:,0].tolist(),y=xy[:,1].tolist()))
    return cfg,rec,md,np.column_stack((xy,np.zeros(33)))


class Contracts(unittest.TestCase):
    def test_full_configured_envelope_both_sides_and_hypotheses(self):
        for side,cap in ((-1,60),(1,40)):
            for kph in (10,12,20,30,40,cap):
                for kind in (-1,1):
                    cfg,rec,md,path=fixture(side,kind,kph/3.6)
                    before=path.copy()
                    value=c.request(rec,'boot',cfg)
                    self.assertTrue(value)
                    self.assertIs(c.checked_request(value,cfg,'boot',md,rec['published_ns'],1_060_000_000),rec)
                    changed,peak=c.candidate_path(path,md.position.t,rec)
                    self.assertFalse(np.shares_memory(changed,path))
                    self.assertGreater(kind*peak,0)
                    self.assertEqual(peak,rec['peak_m'])
                    self.assertLessEqual(np.linalg.norm(changed[:,:2]-path[:,:2],axis=1).max(),c.MAX_SHIFT_M+1.e-12)
                    np.testing.assert_array_equal(path,before)
                    rec['v_kph']=cap+.001
                    self.assertFalse(c.request(rec,'boot',cfg))
        cfg,rec,_,_=fixture(speed=8/3.6)
        self.assertFalse(c.request(rec,'boot',cfg))

    def test_frame_session_time_and_numerical_binding(self):
        cfg,rec,md,_=fixture()
        value=c.request(rec,'boot',cfg)
        variants=[]
        for key,bad in (('frame',99),('wide',102),('model_ns',999_000_000),('published_ns',1_031_000_000),
                        ('capture_ns',990_000_000),('decision_ns',1_070_000_000),('weight','b'*64),('frame',True)):
            v=copy.deepcopy(value); v['record'][key]=bad; variants.append(v)
        v=copy.deepcopy(value); v['boot']='other'; variants.append(v)
        v=copy.deepcopy(value); v['record']['native'][2][1]+=.001; variants.append(v)
        v=copy.deepcopy(value); v['record']['native'][2][1]=float('nan'); variants.append(v)
        for v in variants:
            with self.subTest(v=v):
                with self.assertRaises((ValueError,TypeError,KeyError)):
                    c.checked_request(v,cfg,'boot',md,rec['published_ns'],1_060_000_000)
        for now in (1_029_000_000,1_075_000_000):
            with self.assertRaises(ValueError):
                c.checked_request(value,cfg,'boot',md,rec['published_ns'],now)

    def test_current_lane_plan_already_closes_gap_or_disagrees(self):
        cfg,rec,md,path=fixture()
        changed,_=c.candidate_path(path,md.position.t,rec)
        self.assertFalse(np.array_equal(path,changed))
        for key in ('independent','paired'):
            bad=copy.deepcopy(rec); bad[key]=rec['native']
            with self.assertRaises(ValueError):
                c.candidate_path(path,md.position.t,bad)

    def test_disabled_or_other_vehicle_never_constructs_solver(self):
        def forbidden():
            self.fail('disabled profile constructed an auxiliary solver')
        for vehicle in (NS(notCar=True,carFingerprint='KIA_K5_DL3_24'),NS(notCar=False,carFingerprint='other')):
            helper=a.TurnAssist(vehicle,forbidden,None,root=Path('/missing-private-profile'))
            self.assertIsNone(helper.cfg)
            self.assertFalse(helper.publish_if_ready(None,None,None,None))


class Gates(unittest.TestCase):
    def make(self,side=1,kph=18):
        cfg,_,_,_=fixture(side,speed=kph/3.6)
        self.cfg=cfg
        self.sm={
            'carState':NS(latEnabled=True,gearShifter='drive',standstill=False,steeringPressed=False,
                gasPressed=False,brakePressed=False,canValid=True,canTimeout=False,steerFaultTemporary=False,
                steerFaultPermanent=False,rightBlinker=side==1,leftBlinker=side==-1,vEgo=kph/3.6,
                yawRate=-side*.12,steeringAngleDeg=-side*65.),
            'carControl':NS(latActive=True,enabled=True,longActive=True,actuators=NS(parallaxActive=False,curvature=side*.01)),
            'selfdriveState':NS(active=True,enabled=True,state='enabled',alertStatus='normal',alertSound='none'),
            'modelV2':NS(meta=NS(laneChangeState=NS(raw=0))),
            'liveParameters':NS(valid=True,sensorValid=True,posenetValid=True,angleOffsetValid=True,steerRatioValid=True,roll=0.),
            'livePose':NS(inputsOK=True,sensorsOK=True,posenetOK=True),
            'liveDelay':NS(lateralDelay=.3),
            'controlsState':NS(desiredCurvature=side*.01),
        }
        class SM(dict):
            pass
        self.sm=SM(self.sm)
        self.sm['carState'].steeringRateDeg=0.
        self.sm.valid={k:True for k in self.sm}; self.sm.alive=self.sm.valid.copy()
        self.sm.logMonoTime={k:1_000_000_000 for k in self.sm}
        self.params=NS(get_bool=lambda k:False,get_float={'SteerActuatorDelay':0.,'LatSmoothSec':10.}.__getitem__)

    def check(self):
        return a.state(self.sm,self.params,self.cfg,1_010_000_000)

    def test_full_speed_policy_and_driver_priority(self):
        for side,cap in ((-1,60),(1,40)):
            for speed in (8,20,40,cap):
                self.make(side,speed)
                self.assertIsNotNone(self.check())
            self.make(side,cap+.001)
            self.assertIsNone(self.check())
        self.make()
        for service,field,bad in (
                ('carState','steeringPressed',True),('carState','brakePressed',True),('carState','gasPressed',True),
                ('carState','standstill',True),('carState','canValid',False),('carState','canTimeout',True),
                ('carState','steerFaultTemporary',True),('carState','steerFaultPermanent',True),
                ('carState','yawRate',float('nan')),('carState','steeringAngleDeg',float('nan')),
                ('carState','gearShifter','reverse'),('carControl','latActive',False),('carState','latEnabled',False),
                ('selfdriveState','alertStatus','critical'),('selfdriveState','alertSound','warningImmediate'),
                ('livePose','inputsOK',False),('liveParameters','valid',False),('liveDelay','lateralDelay',float('nan'))):
            obj=self.sm[service]; old=getattr(obj,field); setattr(obj,field,bad)
            with self.subTest(service=service,field=field): self.assertIsNone(self.check())
            setattr(obj,field,old)
        for key in ('espActive','espDisabled','stockAeb','stockFcw','vehicleSensorsInvalid','parkingBrake','regenBraking'):
            setattr(self.sm['carState'],key,True)
            self.assertIsNone(self.check())
            delattr(self.sm['carState'],key)

    def test_all_required_samples_expire_and_never_grant_authority(self):
        self.make()
        self.assertIsNotNone(self.check())
        for key in self.sm:
            old=self.sm.logMonoTime[key]; self.sm.logMonoTime[key]=1
            self.assertIsNone(self.check(),key)
            self.sm.logMonoTime[key]=old
        self.sm['carControl'].enabled=self.sm['carControl'].longActive=False
        self.sm['selfdriveState'].enabled=self.sm['selfdriveState'].active=False
        self.sm['selfdriveState'].state='disabled'
        self.assertIsNone(self.check())
        self.params.get_bool=lambda k:k=='AlwaysLateral'
        self.assertEqual(self.check()[0],'always_lateral')
        self.sm['carControl'].longActive=True
        self.assertIsNone(self.check())


if __name__ == '__main__':
    unittest.main()
