"""End-to-end bounded turn corrections for every supported source of guidance."""
import copy
import unittest
from dataclasses import replace

import numpy as np

from tests.helpers import candidate, FakePerception, pair, turn_model
from yolop.config import Config
from yolop.consumer import Consumer, validate_result
from yolop.core import Pipeline
from yolop.planning import MODES, control_hold


class TurnTests(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.consumer = Consumer(self.cfg, application_path=None)

    def test_every_mode_and_direction_has_separate_confirmation_and_bounds(self):
        for mode,(cap,_,extra,_,_) in MODES.items():
            for direction in ("left","right"):
                for sign in (-1,1):
                    with self.subTest(mode=mode,direction=direction,offset_sign=sign):
                        vision = FakePerception(self.cfg, mode=mode, offset=.25*sign)
                        pipeline = Pipeline(self.cfg,vision)
                        last = np.zeros(33)
                        for i in range(10):
                            m = turn_model(direction,i)
                            r,views = pipeline.process(pair(m),m.timestamp_ns+40_000_000)
                            self.assertEqual({"wide"},set(views))
                            validate_result(r,m,self.cfg,m.timestamp_ns+50_000_000)
                            a,path,app = self.consumer.apply(-.3,m.path_y,m,m.timestamp_ns+55_000_000,r)
                            self.assertEqual(a,-.3)
                            self.assertFalse(app["longitudinal_applied"])
                            self.assertEqual(app["lateral_applied"], i+1>=3+extra)
                            dy = path - m.path_y
                            self.assertLessEqual(np.max(abs(dy)),cap+1e-9)
                            self.assertLessEqual(np.max(abs(dy-last)),.012501)
                            self.assertFalse(np.any(dy[:5]) or np.any(dy[25:]))
                            last = dy
                        self.assertGreater(max(last*sign),0.)
                        self.assertEqual(vision.calls,["wide"]*10)

    def test_driver_authority_route_and_engagement(self):
        for key,value in (("steering_pressed",True),("gas_pressed",True),("brake_pressed",True),
                          ("lane_change",True),("active",False),("lateral_active",False),
                          ("can_valid",False),("gear","reverse"),("turn","none"),
                          ("route_confidence",.79),("speed_mps",1.999),("speed_mps",50/3.6+.001),
                          ("yaw_rate",-.12),("calibrated",False),("mount",()),("camera_motion",())):
            with self.subTest(key=key,value=value):
                m = replace(turn_model(),**{key:value})
                a,path,app = self.consumer.apply(.3,m.path_y,m,m.timestamp_ns+40_000_000,candidate(m))
                np.testing.assert_array_equal(path,m.path_y)
                self.assertEqual(a,.3)
                self.assertFalse(app["lateral_applied"])

    def test_confirmation_resets_on_missing_frame_change_of_side_source_or_model(self):
        for change in ("gap","source","direction","session","driver","model","reboot"):
            vision = FakePerception(self.cfg)
            pipeline = Pipeline(self.cfg,vision)
            for i in range(4):
                m=turn_model(i=i)
                out,_=pipeline.process(pair(m),m.timestamp_ns+45_000_000)
            self.assertIsNotNone(out["path_correction"])
            if change=="source":
                vision.mode="left"
            if change=="reboot":
                pipeline.reset()
            sample=turn_model("right" if change=="direction" else "left", 5 if change=="gap" else 4)
            if change=="model":sample=replace(sample,model_id="b"*64)
            if change=="session":sample=replace(sample,session="other")
            if change=="driver":sample=replace(sample,steering_pressed=True)
            out,_=pipeline.process(pair(sample),sample.timestamp_ns+45_000_000)
            self.assertIsNone(out["path_correction"],change)

    def test_hard_caps_cannot_be_raised(self):
        for item in (dict(max_turn_blend=.251),dict(max_turn_correction_m=.351),
                     dict(max_turn_speed_kph=51),dict(turn_confirm_frames=2)):
            with self.assertRaises(ValueError):
                Config(**item)

    def test_turn_limit_is_lateral_only_and_preserves_lower_configs(self):
        for direction in ('left','right'):
            for cap in (25,30,49,50):
                cfg=Config(max_turn_speed_kph=cap)
                model=turn_model(direction,speed_mps=cap/3.6)
                self.assertIsNone(control_hold(model,cfg,True))
                self.assertEqual(control_hold(replace(model,speed_mps=cap/3.6+.001),cfg,True),'turn_speed')
                self.assertEqual(control_hold(replace(model,steering_pressed=True),cfg,True),'driver_override')
                self.assertEqual(control_hold(replace(model,gas_pressed=True),cfg,True),'driver_override')
                self.assertEqual(control_hold(replace(model,brake_pressed=True),cfg,True),'driver_override')

    def test_invalid_or_unbounded_proposal_is_never_applied(self):
        m=turn_model()
        for mode in MODES:
            base=candidate(m,mode)
            for target,key,bad in (("path_correction","confirmed",1),("path_correction","turn","right"),
                                   ("path_correction","mode","unknown"),("path_correction","x",[1.]*33),
                                   ("guide","confidence",.5),("guide","offset",.85),("guide","end",6.),
                                   ("guide","bands",1),("alignment","approved",False),
                                   ("alignment","checks",1),("alignment","radius",1.01),
                                   ("alignment","residual_px",float("nan"))):
                r=copy.deepcopy(base)
                r[target][key]=bad
                with self.subTest(mode=mode,key=key),self.assertRaises(ValueError):
                    validate_result(r,m,self.cfg,m.timestamp_ns+40_000_000)
            for value in (float("inf"),MODES[mode][0]+.01):
                r=candidate(m,mode)
                r["path_correction"]["delta_y"][14]=value
                with self.assertRaises(ValueError):
                    validate_result(r,m,self.cfg,m.timestamp_ns+40_000_000)

    def test_no_offset_into_unobserved_road(self):
        m=turn_model()
        r=candidate(m)
        r["path_correction"]["delta_y"][1]=.01
        with self.assertRaises(ValueError):
            validate_result(r,m,self.cfg,m.timestamp_ns+40_000_000)

    def test_straight_native_path_overrules_visual_turn_and_route(self):
        m=turn_model(path_y=(0.,)*33)
        with self.assertRaises(ValueError):
            validate_result(candidate(m),m,self.cfg,m.timestamp_ns+40_000_000)

    def test_bad_or_expired_model_never_reuses_last_correction(self):
        m=turn_model()
        for key in ("model_frame_id","wide_frame_id","road_frame_id","timestamp_ns"):
            r=candidate(m)
            r[key]+=1
            self.assertFalse(self.consumer.apply(1.,m.path_y,m,m.timestamp_ns+40_000_000,r)[2]["lateral_applied"])
        self.assertFalse(self.consumer.apply(1.,m.path_y,m,m.timestamp_ns+201_000_000,candidate(m))[2]["lateral_applied"])

    def test_diagonal_path_does_not_establish_a_turn(self):
        for direction, sign in (("left",1),("right",-1)):
            m=turn_model(direction,path_y=tuple(sign*.2*i for i in range(33)))
            with self.assertRaises(ValueError):
                validate_result(candidate(m),m,self.cfg,m.timestamp_ns+40_000_000)

    def test_native_time_spacing_and_both_joins(self):
        for direction, sign in (("left",1),("right",-1)):
            arc=60.*(np.arange(33)/32.)**2
            angle=np.minimum(arc/22.,.92)
            x=22.*np.sin(angle)+np.maximum(arc-22.*.92,0.)*np.cos(angle)+1.28*(np.cos(angle)-1.)
            y=sign*(22.*(1.-np.cos(angle))+np.maximum(arc-22.*.92,0.)*np.sin(angle)+1.28*np.sin(angle))
            for mode in MODES:
                pipeline=Pipeline(self.cfg,FakePerception(self.cfg,mode=mode,offset=sign*.25))
                for i in range(7):
                    m=turn_model(direction,i,path_x=tuple(x),path_y=tuple(y),
                                 yaw_rate=sign*6./22.,camera_motion=(6.,0.,0.,0.,0.,sign*6./22.))
                    out,_=pipeline.process(pair(m),m.timestamp_ns+54_000_000)
                    validate_result(out,m,self.cfg,m.timestamp_ns+60_000_000)
                with self.subTest(mode=mode,direction=direction):
                    self.assertIsNotNone(out['path_correction'])
                    g=out["guide"]
                    d=np.array(out["path_correction"]["delta_y"])
                    self.assertFalse(np.any(d[(x<max(5.,g["start"]))|(x>g["end"])]))
                    self.assertTrue(np.any(sign*d>0.))

    def test_steering_only_permission_requires_new_confirmation_in_each_direction(self):
        for direction in ("left", "right"):
            pipeline = Pipeline(self.cfg, FakePerception(self.cfg))
            for i in range(9):
                only = 3 <= i < 6
                m = turn_model(direction, i, active=not only, long_active=not only, always_lateral=only)
                r, _ = pipeline.process(pair(m), m.timestamp_ns+45_000_000)
                self.assertIs(r["always_lateral"], only)
                self.assertEqual(r["path_correction"] is not None, i % 3 == 2)
                validate_result(r, m, self.cfg, m.timestamp_ns+50_000_000)
                with self.assertRaises(ValueError):
                    validate_result(dict(r, always_lateral=not only), m, self.cfg, m.timestamp_ns+50_000_000)
                if only:
                    del r["always_lateral"]
                    with self.assertRaises(ValueError):
                        validate_result(r, m, self.cfg, m.timestamp_ns+50_000_000)

    def test_contradictory_steering_only_signals_are_rejected(self):
        for bad in (dict(active=True), dict(long_active=True), dict(lateral_active=False),
                    dict(always_lateral="1"), dict(always_lateral=1), dict(always_lateral=None)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                turn_model(**dict(dict(active=False, long_active=False, always_lateral=True), **bad))
