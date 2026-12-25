import unittest
from dataclasses import replace

import numpy as np

from yolop.config import Config
from yolop.consumer import Consumer
from yolop.cutin import CutInDetector
from yolop.data import CutIn, Detection
from yolop.planning import Longitudinal, TurnCorrector
from yolop.tracking import Track, Tracker
from tests.helpers import lane, model, result


class CutInTests(unittest.TestCase):
    def run_sequence(self, margins, side='left', **changes):
        detector = CutInDetector(Config())
        events = []
        for i, margin in enumerate(margins):
            m = model(timestamp_ns=1_000_000_000+i*50_000_000, **changes)
            y = 1.8 + .85 + margin
            if side == 'right': y = -y
            m=replace(m, radar=((9,18.,y),), radar_motion=((9,7.-m.speed_mps,0.),),radar_stamp_ns=m.timestamp_ns)
            t=Track(1,18,y,7,0,m.timestamp_ns,i+1,.95)
            events.extend(detector.update([t],lane(),m))
        return events

    def test_left_and_right_crossing(self):
        for side in ('left','right'):
            events=self.run_sequence([1,.8,.5,.25,0,-.15,-.25],side)
            self.assertTrue(events)
            self.assertEqual(events[-1].side,side)

    def test_parallel_car_and_car_first_seen_inside(self):
        self.assertFalse(self.run_sequence([.4]*10))
        self.assertFalse(self.run_sequence([-.2]*10))

    def test_speed_limit_and_ego_lane_change(self):
        self.assertFalse(self.run_sequence([1,.8,.5,.25,0,-.15],speed_mps=51/3.6))
        self.assertFalse(self.run_sequence([1,.8,.5,.25,0,-.15],lane_change=True))

    def test_tracker_ego_compensation_and_expiry(self):
        tracker=Tracker()
        first=Detection((0,0,1,1),.9,'road',20,3)
        a=tracker.update([first],1_000_000_000,10,0)[0]
        b=tracker.update([replace(first,x=19.5)],1_050_000_000,10,0)[0]
        self.assertEqual(a.id,b.id)
        self.assertLess(b.vx,10)
        self.assertEqual(tracker.update([],1_400_000_000,10,0),[])


class PlanningTests(unittest.TestCase):
    def test_jerk_and_deceleration_bounds(self):
        planner=Longitudinal(Config())
        m=model()
        event=CutIn(1,'left',8,8,.9,True)
        last=0
        for i in range(60):
            value=planner.update([event],m,.05,True)
            self.assertLessEqual(abs(value-last),.0500001)
            self.assertGreaterEqual(value,-1.5)
            last=value
        self.assertEqual(value,-1.5)

    def test_absence_and_overspeed_release_to_native(self):
        p=Longitudinal(Config())
        e=CutIn(1,'left',10,3,.9,True)
        self.assertIsNone(p.update([e],model(speed_mps=51/3.6),.05,True))
        self.assertIsNone(p.update([],model(),.05,True))

    def test_turn_bounded_and_directional(self):
        cfg=Config()
        turn=TurnCorrector(cfg)
        l=lane()
        center=.004*l.x**2
        l.left=center+1.8;l.right=center-1.8
        m=model(turn='left',route_confidence=.95,speed_mps=5,path_y=tuple(.003*np.asarray(model().path_x)**2))
        out=None
        for _ in range(20):out=turn.update(l,m,.05,True)
        self.assertIsNotNone(out)
        self.assertLessEqual(max(map(abs,out['delta_y'])),.35)
        self.assertIsNone(turn.update(l,replace(m,turn='right'),.05,True))
        self.assertIsNone(turn.update(l,replace(m,route_confidence=.5),.05,True))


class ConsumerTests(unittest.TestCase):
    def consumer(self,cfg=None):
        return Consumer(cfg or Config(),application_path=None)

    def test_can_only_reduce_acceleration(self):
        m=model(); c=self.consumer()
        a,_,app=c.apply(.5,m.path_y,m,1_010_000_000,result(m))
        self.assertLess(a,.5)
        a,_,_=self.consumer().apply(-2,m.path_y,m,1_010_000_000,result(m))
        self.assertEqual(a,-2)

    def test_override_inactive_speed_and_invalid_results(self):
        changes=[{'gas_pressed':True},{'brake_pressed':True},{'steering_pressed':True},{'active':False},
                 {'can_valid':False},{'calibrated':False},{'speed_mps':51/3.6},{'long_active':False}]
        for change in changes:
            m=model(**change)
            a,_,_=self.consumer().apply(.5,m.path_y,m,1_010_000_000,result(m))
            self.assertEqual(a,.5,change)
        m=model()
        for bad in [result(m,accel_limit_mps2=-9),result(m,timestamp_ns=900_000_000),result(m,model_id='other'),
                    result(m,accel_limit_mps2=float('nan')), result(m,max_cutin_speed_kph=45)]:
            a,_,_=self.consumer().apply(.5,m.path_y,m,1_010_000_000,bad)
            self.assertEqual(a,.5)

    def test_result_expiry_and_frame_mismatch(self):
        m=model();r=result(m)
        for now,current in [(1_210_000_000,m),(1_010_000_000,replace(m,model_frame_id=12))]:
            a,_,_=self.consumer().apply(.5,current.path_y,current,now,r)
            self.assertEqual(a,.5)

