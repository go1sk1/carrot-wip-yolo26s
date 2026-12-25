import copy
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from tests.helpers import FakePerception, lane, model, pair
from tests.test_alignment import MOUNT, profile
from yolop.adjacent import boundaries, verified_cutins
from yolop.comma_source import lane_lines
from yolop.config import Config
from yolop.core import Pipeline
from yolop.data import Detection
from yolop.protocol import decode,encode,pack_pair,unpack_pair
from yolop.relay import Relay
from yolop.vision import fuse_lanes


def scenario(sign=1, forward=7., speed=10., *, cfg=None, change=None, corridor=None, centers=None,
             visual_forward=7., lateral=-1.8, start=0):
    cfg = cfg or Config()
    camera = FakePerception(cfg)
    pipeline = Pipeline(cfg,camera)
    infer = camera.infer
    camera.infer = lambda *a:dict(infer(*a),lane=corridor or lane())
    if centers is None:
        centers = [3.7,3.65,3.55,3.45,3.35,3.2,3.05,2.92,2.8,2.68,2.55,2.4,2.3]
    for i,center in enumerate(centers):
        now = 1_000_000_000+i*50_000_000
        x,y = 19.+(visual_forward-speed)*i*.05,sign*center
        m = model(model_frame_id=10+i,road_frame_id=10+i,wide_frame_id=11+i,timestamp_ns=now,
                  speed_mps=speed, radar=((5,x,y),),radar_motion=((5,forward-speed,sign*lateral),),
                  radar_stamp_ns=now-10_000_000, sensor="ox03c10", mount=MOUNT)
        if change:
            m = change(m,i)
        camera.detections = [Detection((2,5,50,60),.97,"road",x,y)]
        out,images = pipeline.process(pair(m),now+15_000_000)
        if i>=start:
            yield m,out,images


class AdjacentTraffic(unittest.TestCase):
    def rejected(self,rows,clear=True):
        seen = 0
        for m,out,images in rows:
            seen += 1
            self.assertFalse(out["cutins"])
            self.assertIsNone(out["accel_limit_mps2"])
            self.assertFalse(out["control_cutins"])
            if clear:
                self.assertFalse(out["tracks"])
                self.assertFalse(images["road"]["adjacent_detections"])
        self.assertGreater(seen,0)

    def test_same_direction_slower_neighbour_on_both_sides(self):
        for sign in (-1,1):
            active = [(m,v) for m,v,_ in scenario(sign) if v["accel_limit_mps2"] is not None]
            self.assertTrue(active)
            for m,out in active:
                self.assertTrue(verified_cutins(out,m))
                self.assertEqual(out["cutins"][0]["side"],"left" if sign==1 else "right")
                self.assertEqual(out["cutins"][0]["closing_mps"],3.)

    def test_oncoming_even_if_camera_mistakenly_reports_forward(self):
        for sign in (-1,1):
            for vx in (-19.,-1.,0.,.2):
                self.rejected(scenario(sign,forward=vx))
            self.rejected(scenario(sign,forward=3.,lateral=6.))
            self.rejected(scenario(sign,forward=7.,visual_forward=-9.))

    def test_second_lane_or_crossing_into_first_is_not_ego_cut_in(self):
        for sign in (-1,1):
            self.rejected(scenario(sign,centers=np.linspace(7.2,4.8,20)))
            self.rejected(scenario(sign,centers=np.linspace(7.2,3.55,25)),clear=False)
            narrow = lane()
            narrow.left_outer[:],narrow.right_outer[:] = 4.4,-4.4
            self.rejected(scenario(sign,corridor=narrow,centers=np.linspace(5.15,4.3,20)))

    def test_no_skipping_a_lane_with_one_tracking_jump(self):
        self.rejected(scenario(centers=[6.8]*7+[3.3,3.05,2.75,2.5,2.3]),clear=False)
        self.rejected(scenario(centers=[3.6]*6+[6.8,2.6,2.4,2.3]),clear=False)

    def test_missing_ambiguous_or_reversed_current_radar(self):
        self.rejected(scenario(change=lambda m,i:replace(m,radar=(),radar_motion=(),radar_stamp_ns=0)))
        def duplicate(m,i):
            _,x,y=m.radar[0]
            return replace(m,radar=m.radar+((6,x,y+.1),),radar_motion=m.radar_motion+((6,-2.,0.),))
        self.rejected(scenario(change=duplicate))
        self.rejected(scenario(change=lambda m,i: replace(m,radar_motion=((5,-17.,0.),)) if i>=6 else m,start=6))
        self.rejected(scenario(change=lambda m,i:replace(m,radar=((i,*m.radar[0][1:]),),radar_motion=((i,-3.,0.),))))
        with self.assertRaises(ValueError):
            replace(next(scenario())[0],radar_stamp_ns=910_000_000)

    def test_lane_evidence_required_and_disagreement_vetoes(self):
        missing = lane()
        missing.left_outer = None
        self.rejected(scenario(corridor=missing))
        mismatch = lane()
        mismatch.left_outer[:] = 4.5
        self.rejected(scenario(corridor=fuse_lanes(mismatch,lane())))
        self.rejected(scenario(change=lambda m,i:replace(m,lane_change=True)))
        self.rejected(scenario(change=lambda m,i:replace(m,turn="right",route_confidence=.95)))
        self.rejected(scenario(change=lambda m,i:replace(m,yaw_rate=.4)))
        self.rejected(scenario(speed=50.01/3.6))
        self.rejected(scenario(cfg=Config(max_cutin_speed_kph=35)))

    def test_current_model_outer_line_if_only_inner_yolop_visible(self):
        from types import SimpleNamespace as NS
        missing=lane()
        missing.left_outer=None
        xs = [0.,10.,20.,30.,40.]
        md=NS(laneLines=[NS(x=xs,y=[y]*5) for y in (-5.4,-1.8,1.8,5.4)],laneLineProbs=[.9]*4)
        changed=lambda m,i:replace(m,**lane_lines(md))
        active = list(scenario(corridor=missing,change=changed))
        m,v,_=active[-1]
        self.assertTrue(v["cutins"])
        self.assertEqual(m,unpack_pair(decode(encode(pack_pair(pair(m))))).model)
        md.laneLineProbs[0]=.25
        self.rejected(scenario(corridor=missing,change=changed))
        md.laneLines[0].y=[-7.2]*5
        md.laneLineProbs[0]=.95
        self.assertIsNone(boundaries(lane(),changed(m,0),18.,3.5))

    def test_physical_relay_rechecks_direction_independently(self):
        m,out,_=next((m,o,i) for m,o,i in scenario() if o["accel_limit_mps2"] is not None)
        out.update(alignment={"approved":True,"ready":True},calibration=profile()["approval_revisions"])
        for case in ("valid","oncoming","no_proof","other_lane","old_radar","wrong_id"):
            with tempfile.TemporaryDirectory() as root:
                r=copy.deepcopy(out)
                proof=r["control_cutins"][0]["evidence"]
                current=m
                if case=="oncoming":
                    current=replace(m,radar_motion=((5,-17.,0.),))
                elif case=="no_proof":
                    del r["control_cutins"]
                elif case=="other_lane":
                    proof["origin"]=7.2
                elif case=="old_radar":
                    proof["stamp_ns"]-=1
                elif case=="wrong_id":
                    proof["radar_id"]=55
                relay=Relay(Config(),Path(root)/"result",owner_path=Path(root)/"lease",
                            approved_profile=profile(),clock_ns=lambda:m.timestamp_ns+12_000_000)
                relay.publish(pair(current))
                r["sequence"]=relay.exchange({"request_id":"a"*32})["sequence"]
                r["adjacent_verified"]=True
                ok=relay.exchange({"request_id":"b"*32,"result":r})["accepted"]
                self.assertEqual(ok,case=="valid",case)
                self.assertEqual(relay.path.exists(),case=="valid")
