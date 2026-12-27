"""Indicator, driver authority, observed corridor and launch regressions."""

from dataclasses import replace
from types import SimpleNamespace as NS
import unittest

import cv2
import numpy as np

from tests.helpers import FakePerception, model, pair, profile, synthetic_view, turn_model
from tests.test_c3x import signals
from yolop.comma_source import _guidance, model_turn_intent, approaching_turn
from yolop.config import Config
from yolop.consumer import Consumer, validate_result
from yolop.core import Pipeline
from yolop.guides import extract_guide
from yolop.planning import candidate_hold, native_bend
from yolop.wide_pose import WidePose, live_projection


def sample(side="left", i=0, **kwargs):
    evidence = dict(indicator=side, turn_intent=side, steering_torque=0., active=False,
                    always_lateral=True, long_active=False, gas_pressed=True,
                    turn="none", route_confidence=0.)
    evidence.update(kwargs)
    return turn_model(side, i, **evidence)


def predict(pipe, m):
    r, _ = pipe.process(pair(m), m.timestamp_ns+40_000_000)
    validate_result(r, m, pipe.cfg, m.timestamp_ns+50_000_000)
    return r


class TurnEvidence(unittest.TestCase):
    def setUp(self):
        self.cfg = Config()
        self.pipe = Pipeline(self.cfg, FakePerception(self.cfg, mode="virtual"))

    def test_both_directions_guided_and_unguided_always_lateral(self):
        for side in ("left", "right"):
            for gas in (False, True):
                for guided in (False, True):
                    for speed in (1., 1.95, 5., 41/3.6, 50/3.6):
                        pipe = Pipeline(self.cfg, FakePerception(self.cfg, mode="virtual"))
                        prior = np.zeros(33)
                        for i in range(12):
                            m = sample(side, i, turn=side if guided else "none", gas_pressed=gas,
                                       route_confidence=.95 if guided else 0., speed_mps=speed,
                                       camera_motion=(speed, 0., 0., 0., 0., .12 if side=="left" else -.12))
                            r = predict(pipe, m)
                            self.assertEqual(r["turn"], side)
                            correction = r["path_correction"]
                            self.assertEqual(i >= 4, bool(correction))
                            if correction:
                                dy = np.asarray(correction["delta_y"])
                                self.assertLessEqual(max(abs(dy)), .05 if m.evaluation_only else .10)
                                self.assertLessEqual(max(abs(dy-prior)), (.005 if m.evaluation_only else .0125)+1e-9)
                                prior = dy

    def test_direct_consumer_cannot_apply_an_evaluation(self):
        consumer = Consumer(self.cfg, application_path=None)
        for i in range(7):
            m = sample(i=i)
            r = predict(self.pipe, m)
        self.assertTrue(r["path_correction"])
        a, path, receipt = consumer.apply(.25, m.path_y, m, m.timestamp_ns+50_000_000, r)
        np.testing.assert_array_equal(path, m.path_y)
        self.assertEqual(a, .25)
        self.assertFalse(receipt["lateral_applied"] or receipt["longitudinal_applied"])

    def test_manual_input_cancels_and_requires_new_confirmation(self):
        for change in (dict(brake_pressed=True), dict(steering_pressed=True), dict(steering_torque=105.),
                       dict(steering_torque=-160.), dict(steering_torque=None), dict(lane_change=True),
                       dict(turn_intent="conflict"), dict(turn_intent="unknown"), dict(indicator="right"),
                       dict(indicator="none"), dict(active=True, always_lateral=False),
                       dict(lateral_active=False, always_lateral=False), dict(gear="reverse"),
                       dict(yaw_rate=-.08), dict(speed_mps=.99), dict(speed_mps=0.), dict(speed_mps=50/3.6+.001),
                       dict(a_ego=3.), dict(camera_motion=()), dict(turn_intent="lane_change")):
            with self.subTest(change=change):
                self.pipe.reset()
                for i in range(5):
                    r = predict(self.pipe, sample(i=i))
                self.assertIsNotNone(r["path_correction"])
                self.assertIsNone(predict(self.pipe, sample(i=5, **change))["path_correction"])
                for i in range(6, 10):
                    self.assertIsNone(predict(self.pipe, sample(i=i))["path_correction"])

    def test_confirmation_does_not_carry_across_pedal_navigation_or_speed_transition(self):
        for new in (dict(gas_pressed=False), dict(turn="left", route_confidence=.95),
                    dict(speed_mps=1.5, camera_motion=(1.5,0.,0.,0.,0.,.12))):
            self.pipe.reset()
            for i in range(6):
                r = predict(self.pipe, sample(i=i))
            self.assertIsNotNone(r["path_correction"])
            with self.assertRaises(ValueError):
                validate_result(r, sample(i=5, **new), self.cfg, 1_300_000_000)
            self.assertIsNone(predict(self.pipe, sample(i=6, **new))["path_correction"])

    def test_reject_forged_or_missing_context_and_overlarge_offset(self):
        for i in range(6):
            m = sample(i=i)
            r = predict(self.pipe, m)
        self.assertIsNotNone(r["path_correction"])
        for ctx in ([True, 1, False], None, [], [False]*3):
            with self.assertRaises(ValueError):
                validate_result(dict(r, context=ctx), m, self.cfg, m.timestamp_ns+50_000_000)
        bad = dict(r)
        del bad["context"]
        with self.assertRaises(ValueError):
            validate_result(bad, m, self.cfg, m.timestamp_ns+50_000_000)
        r["path_correction"]["delta_y"][8] = .051
        with self.assertRaises(ValueError):
            validate_result(r, m, self.cfg, m.timestamp_ns+50_000_000)

    def test_disallow_return_bend_and_parallel_lane_change(self):
        x = np.arange(33)
        for side, sign in (("left", 1.), ("right", -1.)):
            for width in (2.7, 3.5, 4.1):
                for length in (7, 10, 14, 18, 21, 26):
                    s = np.clip((x-2.)/length, 0., 1.)
                    y = sign*width*s*s*(3.-2.*s)
                    self.assertFalse(native_bend(sample(side, path_y=tuple(y)), side))
            for y in (np.zeros(33), .11*x, .002*x*x, -.012*x*x):
                self.assertFalse(native_bend(sample(side, path_y=tuple(sign*y)), side))

    def test_conflicting_navigation_cannot_fall_back_to_the_lamp(self):
        sm = signals()
        cs = sm["carState"]
        cs.leftBlinker = True
        sm.put("carrotMan", externalRouteActive=False, vehicleNaviAtcActive=False)
        now = 1_010_000_000
        self.assertEqual(_guidance(sm, cs, now), ("none", 0., "left", False))
        for kind, direction in (("turn", "right"), ("fork", "left"), ("straight", "straight")):
            sm.put("navInstruction", maneuverType=kind, maneuverDistance=14., maneuverModifier=direction)
            self.assertTrue(_guidance(sm, cs, now)[3])
        cs.rightBlinker = True
        self.assertEqual(_guidance(sm, cs, now)[2], "none")

    def test_lane_change_state_desire_probabilities_and_auto_lamps(self):
        for side in ("left", "right"):
            fields = dict(desire="turn"+side.title(), laneChangeState="off",
                          desireState=[.2, .8, 0., 0., 0.] if side=="left" else [.2, 0., .8, 0., 0.])
            def check(**extra):
                return model_turn_intent(NS(meta=NS(**dict(fields, **extra))), side, False)
            self.assertEqual(check(), side)
            for state in ("preLaneChange", "laneChangeStarting", "laneChangeFinishing"):
                self.assertEqual(check(laneChangeState=state), "lane_change")
            for extra in (dict(desire="laneChangeLeft"), dict(desire="laneChangeRight"),
                          dict(desireState=[.1, .3, .3, .2, .1]), dict(atcLaneChange=True),
                          dict(autoTurnSignalLaneChange=True), dict(laneChangeBlinkerHold=side)):
                self.assertEqual(check(**extra), "lane_change")
            for extra in (dict(observedIndicator=side), dict(desireState=[]),
                          dict(desireState=[float("nan")]*5), dict(desire="none"),
                          dict(indicatorIsolationMask=1), dict(hardBrakePredicted=True)):
                self.assertNotEqual(check(**extra), side)

    def test_edge_is_mandatory_for_unguided_turns(self):
        cam = WidePose(profile()).base
        for side in ("left", "right"):
            m = sample(side)
            for mode in ("virtual", "both", "left", "right"):
                v = synthetic_view(m, mode)
                g, reason = extract_guide(v, cam, m, require_edges=True)
                self.assertIsNone(reason)
                self.assertGreaterEqual(g.bands, 8)
                v["drive_mask"][:] = 1
                self.assertIsNone(extract_guide(v, cam, m, require_edges=True)[0])
            for case in ("branch", "crosswalk", "occluded", "outside", "unmarked_open"):
                v = synthetic_view(m, "virtual")
                if case == "branch":
                    v["drive_mask"][:, 280:345] = 0
                if case == "crosswalk":
                    v["lane_mask"][:] = 1
                if case == "occluded":
                    v["drive_mask"][:] = 0
                if case == "outside":
                    v["roi"] = (300,140,50,100)
                if case == "unmarked_open":
                    v["drive_mask"][:, :320] = 1
                self.assertIsNone(extract_guide(v, cam, m, require_edges=True)[0])

    def test_launch_previews_without_authority_at_rest(self):
        sm = signals()
        cs = sm["carState"]
        cs.leftBlinker = cs.standstill = True
        cs.vEgoRaw, cs.vEgo = 0., -.0001
        self.assertTrue(approaching_turn(sm, 1_010_000_000))
        cs.vEgo = -.01
        self.assertFalse(approaching_turn(sm, 1_010_000_000))
        self.assertIsNotNone(candidate_hold(sample(speed_mps=0.), self.cfg, True))

    def test_two_independent_checks_on_accelerating_textured_ground(self):
        # 20 Hz. Stop one second, then accelerate at 1 m/s².
        rng = np.random.default_rng(35)
        texture = cv2.GaussianBlur(rng.integers(0,256,(400,640),dtype=np.uint8), (3,3), .75)
        mask = np.zeros((400,640), np.uint8)
        mask[200:234,200:440] = 1
        for cap in (1/3.6, 1., 2.):
            pose = WidePose(profile())
            camera = live_projection(pose.base, model())
            def corners(distance):
                g = np.array([[5.,1.5],[5.,-1.5],[13.,-3.],[13.,3.]])
                return camera.pixels(g+[distance,0.], (640,400)).astype(np.float32)
            v = distance = 0.
            for i in range(65):
                previous, v = v, min(max(0., i*.05-1.), cap)
                distance += .025*(previous+v)
                h = cv2.getPerspectiveTransform(corners(distance), corners(0.))
                frame = cv2.cvtColor(cv2.warpPerspective(texture,h,(640,400)),cv2.COLOR_GRAY2BGR)
                m = model(model_frame_id=10+i, road_frame_id=10+i, wide_frame_id=11+i,
                          timestamp_ns=1_000_000_000+i*50_000_000, speed_mps=v,
                          camera_motion=(v,0.,0.,0.,0.,0.))
                pose.update(pair(m,frame).wide, m, mask)
                if pose.ready:
                    self.assertGreaterEqual(pose.count, 2)
                    self.assertGreaterEqual(distance, .8)
                    break
            self.assertEqual(pose.ready, cap >= 1.)
