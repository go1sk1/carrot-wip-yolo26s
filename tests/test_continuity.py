"""No hardware I/O. Real pipeline, source validation and planner boundary on synthetic pairs."""
import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from tests.helpers import FakePerception, lane, model, pair
from tests.test_alignment import MOUNT, profile
from tests.test_c3x import signals
from yolop.adjacent import verified_cutins
from yolop.comma_source import CommaSource
from yolop.config import Config
from yolop.consumer import Consumer
from yolop.continuity import context, observations
from yolop.core import Pipeline
from yolop.cutin import select_requests
from yolop.data import CutIn, Detection
from yolop.openpilot_hooks import OpenpilotHooks
from yolop.planning import Longitudinal
from yolop.protocol import decode, encode
from yolop.relay import Relay


CENTERS = [3.7,3.65,3.55,3.45,3.35,3.2,3.05,2.92,2.8,2.68,2.55,2.4,2.3,2.2,2.1,2.0]


def stream(source="camera", at=(10,11), side=1, cfg=None, change=None, centers=CENTERS,
           delay=15, speed=10., mode=None, continuity=True, relative=-3.):
    cfg = cfg or Config()
    vision = FakePerception(cfg)
    pipeline = Pipeline(cfg,vision,continuity=continuity)
    infer = vision.infer
    vision.infer = lambda *args: dict(infer(*args),lane=lines)
    for i,center in enumerate(centers):
        now = 1_000_000_000 + i*50_000_000
        x,y = 19.+relative*i*.05,side*center
        m = model(model_frame_id=10+i,road_frame_id=10+i,wide_frame_id=11+i,timestamp_ns=now,
                  speed_mps=speed, radar=((5,x,y),),radar_motion=((5,relative,-side*1.8),),
                  radar_stamp_ns=now-10_000_000, sensor="ox03c10",mount=MOUNT)
        box = Detection((2,5,50,60),.97,"road",x,y)
        missing = mode.get(i) if mode is not None else source if i in at else None
        if missing in ("camera","neither"):
            m = replace(m,radar=(),radar_motion=())
        boxes = [] if missing in ("radar","neither") else [box]
        lines = lane()
        if change and i in at:
            m,boxes,lines = change(m,boxes,lines,i)
        vision.detections = boxes
        result,_ = pipeline.process(pair(m),m.timestamp_ns+delay*1_000_000)
        result.update(alignment={"approved":True,"ready":True},calibration=profile()["approval_revisions"])
        yield m,decode(encode(result))


def output(*args,**kwargs):
    return [v for _,v in stream(*args,**kwargs)]


class IntermittentObject(unittest.TestCase):
    def assert_native(self, r):
        self.assertIsNone(r["accel_limit_mps2"])
        self.assertFalse(r["control_cutins"])
        self.assertIsNone(r["cutin_source"])

    def test_each_sensor_both_sides_and_two_fresh_joint_frames_to_rearm(self):
        for side in (-1,1):
            for source in ("camera","radar"):
                rows = list(stream(source,side=side,at=(10,11,14)))
                for i in (10,11,14):
                    m,r = rows[i]
                    self.assertEqual(r["cutin_source"],source)
                    self.assertFalse(verified_cutins(r,m))
                    self.assertTrue(-.30 <= r["accel_limit_mps2"] < 0)
                    event, = r["control_cutins"]
                    self.assertEqual(event["side"],"left" if side==1 else "right")
                    self.assertEqual(event["evidence"]["anchor_frame_id"],19 if i<14 else 23)
                    self.assertTrue(event["observed_entry"])
                    self.assertEqual(bool(r["tracks"]),source=="camera")
                self.assertEqual(rows[12][1]["cutin_source"],"dual")
                self.assert_native(output(source,at=(10,12))[12])

    def test_cannot_bootstrap_cross_lanes_or_chain_observations(self):
        for source in ("camera","radar","neither"):
            for r in output(source,at=range(len(CENTERS))):
                self.assert_native(r)
            rows = output(source,at=(10,11,12,13))
            self.assert_native(rows[12])
            self.assert_native(rows[13])
            for r in output(source,centers=[6.3]*9+[3.4,2.55,2.4,2.2]):
                self.assert_native(r)
            self.assert_native(output(source,at=(6,),centers=[3.7,3.6,3.5,3.4,3.3,3.1,2.95])[6])
        self.assert_native(output(mode={10:"camera",11:"radar"})[11])
        self.assert_native(output(mode={10:"radar",11:"camera"})[11])
        self.assert_native(output("neither")[10])

    def test_older_relay_never_receives_limited_control(self):
        for source in ("camera","radar"):
            rows = output(source,continuity=False)
            self.assertEqual(rows[9]["cutin_source"],"dual")
            self.assertNotIn("cutin_context",rows[9])
            self.assert_native(rows[10])
            self.assert_native(rows[11])

    def test_no_inward_history_no_new_request_or_forced_entry(self):
        for source in ("camera","radar"):
            self.assert_native(output(source,centers=[3.0]*10+[2.75,2.55])[11])
            self.assert_native(output(source,centers=CENTERS[:10]+[2.72])[10])
            self.assert_native(output(source,centers=CENTERS[:10]+[2.68])[10])
            self.assert_native(output(source,centers=CENTERS[:10]+[2.45,2.50])[11])
            # One actual prior approach, no earlier request. Only a measured crossing may confirm it.
            early = output(source,at=(5,),centers=[3.52,3.40,3.20,3.00,2.81,2.56])
            self.assert_native(early[4])
            self.assertEqual(early[5]["cutin_source"],source)

    def test_timing_limits_and_configuration_do_not_extend(self):
        for source in ("camera","radar"):
            rows = output(source,delay=91)
            self.assertEqual(rows[10]["cutin_source"],source)
            self.assert_native(rows[11])
            self.assert_native(output(source,at=(10,),change=lambda m,b,l,i:(
                replace(m,model_frame_id=22,road_frame_id=22),b,l))[10])
            self.assert_native(output(source,at=(10,),centers=CENTERS[:11],change=lambda m,b,l,i:(
                replace(m,timestamp_ns=m.timestamp_ns+75_000_000,radar_stamp_ns=m.timestamp_ns+65_000_000),b,l))[10])
            self.assert_native(output(source,cfg=Config(max_cutin_speed_kph=35))[10])
            self.assert_native(output(source,cfg=Config(cutin_enabled=False))[10])
            self.assert_native(output(source,cfg=Config(control_enabled=False))[10])
            self.assert_native(output(source,cfg=Config(max_source_age_ms=70))[10])
            self.assertEqual(output(source,speed=50/3.6)[10]["cutin_source"],source)
            self.assert_native(output(source,speed=50.01/3.6)[10])

    def test_all_ten_inclusive_caps_with_a_forward_moving_target(self):
        for kph in range(5,51,5):
            cfg = Config(max_cutin_speed_kph=kph)
            speed = kph/3.6
            above = float(np.nextafter(speed,np.inf))
            for source in ("camera","radar"):
                # Hold target speed fixed to isolate this boundary from direction checks.
                v=output(source,speed=speed,cfg=cfg,relative=7.-speed)
                self.assertEqual(v[9]["cutin_source"],"dual")
                self.assertEqual(v[10]["cutin_source"],source)
                for r in output(source,speed=above,cfg=cfg,relative=7.-above):
                    self.assert_native(r)

    def test_driver_vehicle_lane_and_calibration_veto(self):
        for source in ("camera","radar"):
            for fields in (dict(steering_pressed=True), dict(gas_pressed=True), dict(brake_pressed=True),
                           dict(calibrated=False),dict(gear="reverse"),dict(active=False),dict(long_active=False),
                           dict(can_valid=False),dict(turn="left"),dict(yaw_rate=.2),dict(lane_change=True),
                           dict(radar_fault=True),dict(model_id="b"*64),dict(session="another")):
                with self.subTest(source=source,fields=fields):
                    self.assert_native(output(source,at=(10,),change=lambda m,b,l,i:(replace(m,**fields),b,l))[10])
            for change in (lambda l:None,lambda l:replace(l,confidence=.65),lambda l:replace(l,left_outer=None),
                           lambda l:replace(l,left=l.left+.25),lambda l:replace(l,left_outer=l.left_outer+.35)):
                self.assert_native(output(source,change=lambda m,b,l,i:(m,b,change(l)))[10])

    def test_ambiguous_reversed_reassigned_stale_or_noisy_returns(self):
        def alter(m,b,l,i):
            x,y = 19.-.15*i,CENTERS[i]
            return replace(m,radar=((tid,x+dx,y+dy),),radar_motion=((tid,v,vy),)),b,l
        for tid,dx,dy,v,vy in ((5,0,0,-17.,-1.),(5,0,0,-3.,1.8),(6,0,0,-3.,-1.),
                               (5,5.,0,-3.,0.),(5,0,1.5,-3.,0.)):
            self.assert_native(output("camera",change=alter)[10])
            self.assert_native(output("radar",change=alter)[10])
        for source in ("camera","radar"):
            self.assert_native(output(source,at=(10,),change=lambda m,b,l,i:(
                replace(m,radar_stamp_ns=1_440_000_000),b,l))[10])
            self.assert_native(output(source,change=lambda m,b,l,i:(replace(m,
                radar=(*m.radar,(8,17.45,2.52)),radar_motion=(*m.radar_motion,(8,-16.,.1))),b,l))[10])
        self.assert_native(output("camera",change=lambda m,b,l,i:(m,[replace(b[0],confidence=.55)],l))[10])
        self.assert_native(output("camera",change=lambda m,b,l,i:(m,[replace(b[0],x=b[0].x-1.4)],l))[10])
        self.assert_native(output("radar",change=lambda m,b,l,i:(
            m,[Detection((1,2,50,65),.97,"wide",17.6,3.51)],l))[10])
        self.assertEqual(output("camera",change=lambda m,b,l,i:(
            replace(m,radar_stamp_ns=0),b,l))[10]["cutin_source"],"camera")

    def test_explicit_sensor_error_is_not_a_missed_vehicle(self):
        src = CommaSource(NS(cfg=Config()),"boot")
        good = NS(points=[],errors=NS(to_dict=lambda:{}))
        bad = NS(points=[],errors=NS(to_dict=lambda:{"canError":True}))
        src.radar_sample(good,100)
        self.assertFalse(src.radar_at(101).get("radar_fault",False))
        src.radar_sample(bad,200)
        self.assertTrue(src.radar_at(201)["radar_fault"])
        src.radar_sample(good,300)
        src.radar_sample(good,299)
        self.assertTrue(src.radar_at(301)["radar_fault"])
        src.radar_sample(good,400)
        self.assertFalse(src.radar_at(401).get("radar_fault",False))
        bad_velocity = NS(trackId=3,measured=True,radarSource="frontRadar",dRel=20.,yRel=2.8,
                          vRel=80.,yvRel=0.)
        src.radar_sample(NS(points=[bad_velocity],errors=good.errors),500)
        self.assertTrue(src.radar_at(501)["radar_fault"])
        for stamp in (True,1_000_000_001,900_000_000,-1):
            with self.assertRaises(ValueError):
                model(radar_stamp_ns=stamp)

    def test_early_camera_velocity_filter_cannot_hide_instant_reverse_motion(self):
        # The filtered longitudinal speed is still positive. The new displacement
        # would require the other vehicle to have reversed direction.
        self.assert_native(output("camera",at=(10,),change=lambda m,b,l,i:(
            m,[replace(b[0],x=b[0].x-.36)],l))[10])
        self.assert_native(output("radar",at=(10,),change=lambda m,b,l,i:(
            replace(m,radar=((5,17.14,2.55),)),b,l))[10])

    def test_single_sensor_closes_both_confirmation_and_application_deadlines(self):
        for source in ("camera","radar"):
            self.assertEqual(output(source,delay=90)[11]["cutin_source"],source)
            self.assert_native(output(source,delay=91)[11])
            def delayed(m,b,l,i):
                return replace(m,timestamp_ns=m.timestamp_ns+21_000_000,
                               radar_stamp_ns=m.radar_stamp_ns+21_000_000),b,l
            self.assert_native(output(source,change=delayed)[11])

    def test_same_scan_is_not_new_evidence_but_current_box_can_continue(self):
        def repeat(m,b,l,i):
            return replace(m, radar_stamp_ns=1_440_000_000,radar=((5,17.50,2.59),),
                           radar_motion=((5,-3.,-1.8),)),b,l
        r=output("camera",at=(10,),change=repeat)
        self.assertEqual(r[10]["cutin_source"],"camera")
        self.assertEqual(r[10]["control_cutins"][0]["evidence"]["scans"],10)
        self.assertEqual(r[11]["cutin_source"],"dual")
        self.assert_native(output("radar",at=(10,),change=repeat)[10])
        def inconsistent(m,b,l,i):
            m,_,_=repeat(m,b,l,i)
            return replace(m,radar=((5,17.5,2.52),)),b,l
        self.assert_native(output("camera",at=(10,),change=inconsistent)[10])

    def test_prior_strong_braking_and_multiple_candidates(self):
        p=Longitudinal(Config())
        p.previous=-1.
        one=CutIn(1,"left",8.,8.,.9,True,{"source":"camera"})
        other=replace(one,track_id=2,side="right",evidence={"source":"radar"})
        full=replace(other,evidence={"source":"dual"})
        self.assertEqual(p.update([one],model(),.05,True),-.3)
        self.assertEqual(select_requests([one,other]),[])
        self.assertEqual(select_requests([one,full]),[full])

    def test_conflict_preserved_in_strict_wire_format(self):
        l=lane()
        l.left_outer[3:5]=[np.nan,np.inf]
        out,tracks=observations(decode(encode(context(l,[]))),model())
        self.assertFalse(tracks)
        self.assertTrue(np.isnan(out.left_outer[3]))
        self.assertTrue(np.isinf(out.left_outer[4]))
        self.assertIsNone(context(None,[]))


class RelayVerification(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = Config()
        self.clock = 0

    def run_relay(self, rows, change=None, delay=55, last=10):
        r = Relay(self.cfg,self.root/"yolop-result.json",owner_path=self.root/"yolop-owner.json",
                  approved_profile=profile(),clock_ns=lambda:self.clock)
        r.path.unlink(missing_ok=True)
        for i,(m,result) in enumerate(rows):
            if i > last:
                break
            if i == last and change:
                m,result = change(m,copy.deepcopy(result))
            self.clock = m.timestamp_ns+delay*1_000_000
            r.publish(pair(m))
            result["sequence"] = r.exchange({"request_id":f"{2*i:032x}"})["sequence"]
            accepted = r.exchange({"request_id":f"{2*i+1:032x}","result_only":True,
                                   "relay_id":r.relay_id,"result":decode(encode(result))})["accepted"]
            if not accepted:
                self.assertEqual(i,last)
                self.assertFalse(r.path.exists())
                return None
        return json.loads(r.path.read_bytes())

    def test_independent_verification_consumer_and_expiry(self):
        for source in ("camera","radar"):
            rows = list(stream(source))
            m,v = rows[11]
            result = self.run_relay(rows,last=11)
            self.assertTrue(result["adjacent_verified"])
            self.assertEqual(result["cutin_source"],source)
            self.assertNotIn("cutin_context",result)
            self.assertEqual(result["single_sensor_until_ns"],rows[9][0].radar_stamp_ns+200_000_000)
            c=Consumer(self.cfg,application_path=None)
            native=.4
            def apply(r,clock=self.clock,base=native,model=m):
                return c.apply(base,m.path_y,model,clock,r)[0]
            self.assertLess(apply(result),native)
            c.last_at,c.last_limit=self.clock-50_000_000,-1.4
            self.assertEqual(apply(result),-.3)
            self.assertEqual(apply(result,base=-1.2),-1.2)
            self.assertEqual(apply(v),native)
            self.assertEqual(apply(dict(result,adjacent_verified=False)),native)
            self.assertEqual(apply(dict(result,accel_limit_mps2=-.31)),native)
            self.assertEqual(apply(dict(result,single_sensor_until_ns=self.clock+10**9)),native)
            self.assertEqual(apply(result,model=replace(m,brake_pressed=True)),native)
            self.assertEqual(apply(result,clock=result["single_sensor_until_ns"]+1),native)

    def test_no_cold_start_or_holes_in_comma_history(self):
        for source in ("camera","radar"):
            rows=list(stream(source))
            self.assertIsNone(self.run_relay(rows[10:],last=0))
            self.assertIsNone(self.run_relay(rows[:9]+rows[10:],last=9))
            rows[8][1].pop("cutin_context")
            self.assertIsNone(self.run_relay(rows))

    def test_omitted_or_inconsistent_wire_evidence(self):
        for source in ("camera","radar"):
            rows=list(stream(source))
            def corrupt(m,v):
                ev = v["control_cutins"][0]
                if case=="fake_anchor":
                    ev["evidence"]["anchor_stamp_ns"]+=1
                if case=="wrong_track":
                    ev["track_id"]+=1
                if case=="wrong_id":
                    ev["evidence"]["radar_id"]+=1
                if case=="missing_source":
                    del v["cutin_source"]
                if case=="masquerade":
                    v["cutin_source"]="dual"
                if case=="override_decel":
                    v["accel_limit_mps2"]=-.31
                if case=="fake_ttl":
                    v["single_sensor_until_ns"]=self.clock+10**9
                if case=="missing_lane":
                    del v["cutin_context"]
                if case=="wrong_direction":
                    m=replace(m,radar=((5,17.5,2.55),),radar_motion=((5,-18.,0.),))
                if case=="bad_lane":
                    v["cutin_context"]["left_outer"]=[7.]*20
                if case=="extra_track":
                    v["cutin_context"]["tracks"].append(dict(id=95,x=17.5,y=2.55,vx=8.,vy=0.,
                                                timestamp_ns=m.timestamp_ns,confidence=.95,hits=1))
                if case=="driver_override":
                    m=replace(m,steering_pressed=True)
                v["adjacent_verified"]=True
                return m,v
            for case in ("fake_anchor","wrong_track","wrong_id","missing_source","masquerade",
                         "override_decel","fake_ttl","missing_lane","wrong_direction","bad_lane",
                         "extra_track","driver_override"):
                with self.subTest(source=source,case=case):
                    self.assertIsNone(self.run_relay(rows,corrupt))
            self.assertIsNone(self.run_relay(rows,delay=91,last=11))

    def test_planner_alias_and_recheck_immediately_before_application(self):
        for source in ("camera","radar"):
            rows=list(stream(source))
            m=rows[11][0]
            r=self.run_relay(rows,last=11)
            for mode in ("ok","expired","blinker","native_brake"):
                commit=r["single_sensor_until_ns"]+1 if mode=="expired" else self.clock
                times=iter([self.clock,self.clock,commit])
                hook=OpenpilotHooks("longitudinal",self.root,lambda:next(times),m.session)
                hook.source.model_from_sm=lambda *args:replace(m,radar=(),radar_motion=(),radar_stamp_ns=0)
                sm=signals()
                sm.logMonoTime.update(dict.fromkeys(sm, self.clock))
                sm["carState"].leftBlinker = mode=="blinker"
                before=-1. if mode=="native_brake" else .3
                planner=NS(CP=NS(openpilotLongitudinalControl=True),output_a_target=before,dt=.05,
                           output_j_target_now=0.,output_v_target_now=10.,a_desired=before,
                           coasting_target=0.,coasting=NS(reset=lambda:None))
                self.assertTrue(hook.longitudinal(planner,sm))
                if mode=="ok":
                    self.assertTrue(-.3<=planner.output_a_target<0.)
                else:
                    self.assertEqual(planner.output_a_target,before)
