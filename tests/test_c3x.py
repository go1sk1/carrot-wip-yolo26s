import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np

from yolop.comma_source import CommaSource, nv12_preview, route_turn
from yolop.config import Config
from yolop.consumer import validate_result
from yolop.core import Pipeline
from yolop.openpilot_hooks import OpenpilotHooks
from yolop.protocol import atomic_json, unpack_images, unpack_pair
from yolop.relay import Relay
from yolop.sync import validate_pair
from yolop.transport import Worker
from yolop.viewer import ViewerState
from tests.helpers import FakePerception, model, pair, result


class Signals(dict):
    def __init__(self):
        super().__init__()
        self.alive, self.valid, self.logMonoTime = {}, {}, {}

    def put(self, name, **fields):
        self[name] = NS(**fields)
        self.alive[name] = self.valid[name] = True
        self.logMonoTime[name] = 1_000_000_000

    def all_checks(self, names):
        return all(self.valid.get(n, False) and self.alive.get(n, False) for n in names)


def signals():
    sm = Signals()
    sm.put("modelV2", frameId=10, frameIdExtra=11, timestampEof=1_000_000_000, frameAge=0,
           frameDropPerc=0, modelExecutionTime=.026,
           meta=NS(cutinModelSha256="a"*64, laneChangeState="off"),
           position=NS(x=list(range(21)), y=[.4]*21))
    sm.put("carState", leftBlinker=False, rightBlinker=False, vEgo=6., aEgo=0., canValid=True, canTimeout=False,
           gasPressed=False, brakePressed=False, steeringPressed=False, gearShifter="drive")
    sm.put("carControl", longActive=True, latActive=True)
    sm.put("selfdriveState", enabled=True, active=True, alertStatus="normal", state="enabled", alertSound="none")
    sm.put("controlsState", forceDecel=False)
    sm.put("cameraOdometry")
    sm.put("roadCameraState", sensor="ox03c10")
    sm.put("wideRoadCameraState", sensor="ox03c10")
    sm.put("livePose", inputsOK=True, posenetOK=True, sensorsOK=True, angularVelocityDevice=NS(valid=True, z=.03))
    sm.put("liveCalibration", calStatus="calibrated", height=[1.22], rpyCalib=[0., .02, -.01],
           wideFromDeviceEuler=[0., .03, -.015])
    return sm


class SourceTests(unittest.TestCase):
    def test_offline_truncated_tail_is_not_fabricated(self):
        import importlib.util
        import struct
        from contextlib import redirect_stderr
        from io import StringIO
        path = Path(__file__).resolve().parents[1]/"tools"/"replay_c3x.py"
        spec = importlib.util.spec_from_file_location("front_replay",path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        one = struct.pack("<IIQ",0,1,123)
        two = struct.pack("<IIIIQQ",1,1,1,0,456,789)
        self.assertEqual(mod.complete_prefix(one+two),one+two)
        with redirect_stderr(StringIO()):
            self.assertEqual(mod.complete_prefix(one+two[:-1]),one)
        with self.assertRaises(ValueError):
            mod.complete_prefix(struct.pack("<II",600,0))

    def test_padded_nv12_reads_uv_offset_not_luma_padding(self):
        y = np.full((8, 12), 100, np.uint8)
        uv = np.full((4, 12), 130, np.uint8)
        raw = np.vstack((y, np.zeros((4, 12), np.uint8), uv))
        buf = NS(width=8, height=8, stride=12, uv_offset=144, data=raw)
        expected = cv2.cvtColor(np.vstack((y[:, :8], uv[:, :8])), cv2.COLOR_YUV2BGR_NV12)
        np.testing.assert_array_equal(nv12_preview(buf, 8), expected)
        buf.uv_offset = 92
        with self.assertRaises(ValueError):
            nv12_preview(buf, 8)

    def test_openpilot_right_positive_and_cardinal_ids(self):
        sm = signals()
        src = CommaSource(NS(cfg=Config()), "test")
        m = src.model_from_sm(sm, 1_010_000_000)
        self.assertEqual((10, 11, "ox03c10"), (m.road_frame_id, m.wide_frame_id, m.sensor))
        self.assertEqual(len(m.mount), 7)
        self.assertAlmostEqual(m.path_y[3], -.4)
        self.assertAlmostEqual(m.yaw_rate, -.03)
        sm["modelV2"].meta.cutinModelSha256 = ""
        with self.assertRaises(ValueError):
            src.model_from_sm(sm, 1_010_000_000)

    def test_no_route_without_matching_single_indicator(self):
        sm = signals()
        sm.put("navInstruction", maneuverType="turn", maneuverDistance=12, maneuverModifier="left")
        turn = lambda: route_turn(sm, sm["carState"], 1_010_000_000)[0]
        self.assertEqual(turn(), "none")
        sm["carState"].leftBlinker = True
        self.assertEqual(turn(), "left")
        sm.put("carrotMan", externalRouteActive=True, vehicleNaviAtcActive=False, xTurnInfo=2, xDistToTurn=10)
        self.assertEqual(turn(), "none")
        sm.valid["navInstruction"] = False
        sm["carState"].rightBlinker = True
        self.assertEqual(turn(), "none")
        sm["carState"].leftBlinker = False
        self.assertEqual(turn(), "right")

    def test_only_pre_exposure_measured_front_scans(self):
        src = CommaSource(NS(cfg=Config()), "test")
        pts = [NS(trackId=i, measured=measured, radarSource=source, dRel=18., yRel=1., vRel=-2., yvRel=0.)
               for i, measured, source in ((1, True, "frontRadar"), (2, False, "frontRadar"), (3, True, "cornerRadar"))]
        scan = NS(points=pts, errors=NS(to_dict=lambda: {"canError": False}))
        src.radar_sample(scan, 1_000_000_000)
        self.assertFalse(src.ranges(999_000_000))
        self.assertFalse(src.ranges(1_090_000_000))
        self.assertEqual(len(src.ranges(1_050_000_000)), 1)
        self.assertAlmostEqual(src.ranges(1_050_000_000)[0][1], 19.42)

    def test_nonmonotone_path_keeps_masks_holds_requests(self):
        m = model(path_x=(1., 2., 2., 3.), path_y=(0.,)*4)
        out, obs = Pipeline(Config(), FakePerception(Config())).process(pair(m), m.timestamp_ns+10_000_000)
        self.assertIn("wide", obs)
        self.assertEqual(out["hold"], "model_path_invalid")
        self.assertIsNone(out["accel_limit_mps2"])


class EarlyImagesTests(unittest.TestCase):
    def test_reuse_only_after_exact_model_ids_and_times(self):
        with tempfile.TemporaryDirectory() as root:
            relay = Relay(Config(), Path(root)/"result", clock_ns=lambda: 1_015_000_000)
            p = pair(model(wide_frame_id=10))
            relay.frame_seen(p.road)
            relay.frame_seen(p.wide)
            e = relay.exchange({"request_id": "a"*32, "prefetch": True})
            self.assertIsNone(e["pair"])
            self.assertFalse(relay.issued)
            early = e["early"]
            imgs = unpack_images(early["session"], early["cameras"])
            relay.publish(p)
            r = relay.exchange({"request_id": "b"*32, "prefetch": True, "early_token": early["token"]})
            self.assertNotIn("cameras", r["pair"])
            validate_pair(unpack_pair(r["pair"], imgs), 1_015_000_000, Config())
            evil = result(p.model, sequence=r["sequence"], wide_capture_ns=p.wide.capture_ns+1)
            self.assertFalse(relay.exchange({"request_id":"c"*32,"result":evil})["accepted"])
            self.assertFalse(relay.path.exists())

    def test_unpaired_extra_id_never_assumes_main_id(self):
        with tempfile.TemporaryDirectory() as root:
            relay = Relay(Config(), Path(root)/"result", clock_ns=lambda: 1_015_000_000)
            p = pair()
            relay.frame_seen(p.road)
            relay.frame_seen(p.wide)
            self.assertNotIn("early", relay.exchange({"request_id":"a"*32,"prefetch":True}))
            relay.publish(p)
            response = relay.exchange({"request_id":"b"*32,"early_token":"stale"})
            self.assertIn("cameras", response["pair"])

    def test_reconnected_no_model_clears_stale_error_and_image(self):
        state = ViewerState(Config())
        state.update(connected=True, heartbeat=time.monotonic(), source={"reason": "waiting_model"})
        self.assertEqual(state.snapshot()["hold"], "waiting_model")
        p = pair()
        out, obs = Pipeline(Config(), FakePerception(Config())).process(p, 1_010_000_000)
        state.observation(p, out, obs, {})
        state.update(application={"model_frame_id":p.model.model_frame_id-1,"lateral_applied":True})
        self.assertIsNone(state.snapshot()["application"])
        self.assertTrue(state.image("road").startswith(b"\xff\xd8"))
        state.update(connected=False)
        self.assertNotIn("result", state.snapshot())
        self.assertIsNone(state.image("road"))

    def test_jetson_persists_control_settings_on_restart(self):
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"settings.json"
            worker = Worker(Config(), None, None, ViewerState(Config()), settings_path=p)
            worker.configure({"max_cutin_speed_kph": 25, "turn_enabled": False})
            self.assertEqual(Config.load(p), Config(max_cutin_speed_kph=25, turn_enabled=False))
            with self.assertRaises(ValueError):
                worker.configure({"max_cutin_speed_kph": 54})
            self.assertEqual(Config.load(p).max_cutin_speed_kph, 25)


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.sm = signals()
        self.clock = 1_010_000_000
        self.hooks = {axis: OpenpilotHooks(axis, self.root, lambda: self.clock, "test") for axis in ("lateral", "longitudinal")}
        self.planner = NS(CP=NS(openpilotLongitudinalControl=True), output_a_target=.3, dt=.05, output_j_target_now=0.,
                          output_v_target_now=8., a_desired=.3, coasting_target=0., coasting=NS(reset=lambda: None),
                          path_xyz=np.column_stack((np.arange(21), np.full(21,.4), np.zeros(21))))
        self.owner = {"relay_id": "q"*32, "at": self.clock, "cfg": Config().to_dict()}

    def install(self, **kwargs):
        atomic_json(self.root/"yolop-owner.json", self.owner)
        m = self.hooks["longitudinal"].source.model_from_sm(self.sm,self.clock)
        r = result(m, relay_id=self.owner["relay_id"], **{"adjacent_verified":True,**kwargs})
        atomic_json(self.root/"yolop-result.json",r)

    def test_legacy_fallback_and_lease_expiry(self):
        hook = self.hooks["longitudinal"]
        self.assertFalse(hook.longitudinal(self.planner,self.sm))
        self.install()
        self.assertTrue(hook.longitudinal(self.planner,self.sm))
        self.assertLess(self.planner.output_a_target, .3)
        self.clock += 1_001_000_000
        self.assertFalse(hook.longitudinal(self.planner,self.sm))

    def test_never_apply_to_next_planner_frame_or_driver_override(self):
        hook = self.hooks["longitudinal"]
        self.install()
        self.sm["modelV2"].frameId += 1
        self.assertTrue(hook.longitudinal(self.planner,self.sm))
        self.assertEqual(self.planner.output_a_target, .3)
        self.sm["modelV2"].frameId -= 1
        self.sm["carState"].steeringPressed = True
        self.assertTrue(hook.longitudinal(self.planner,self.sm))
        self.assertEqual(self.planner.output_a_target, .3)
        self.assertFalse(json.loads(hook.receipt.read_bytes())["longitudinal_applied"])

    def test_native_pause_overrides_an_existing_exact_file(self):
        self.install()
        hook = self.hooks["longitudinal"]
        for name, bad in (("state", "softDisabling"), ("alertSound", "warningImmediate"),
                          ("alertSound", "warningSoft"), ("alertStatus", "critical")):
            state = self.sm["selfdriveState"]
            prev = getattr(state, name)
            setattr(state, name, bad)
            self.assertTrue(hook.longitudinal(self.planner, self.sm))
            self.assertEqual(self.planner.output_a_target, .3)
            setattr(state, name, prev)
        self.sm["modelV2"].modelExecutionTime = .045
        self.assertTrue(hook.longitudinal(self.planner, self.sm))
        self.assertEqual(self.planner.output_a_target, .3)
        self.sm["modelV2"].modelExecutionTime = .037
        self.clock = self.sm.logMonoTime["modelV2"] + 80_000_000
        self.assertTrue(hook.longitudinal(self.planner, self.sm))
        self.assertEqual(self.planner.output_a_target, .3)
        self.assertTrue(hook.consumer.path.is_file())
        with self.assertRaisesRegex(ValueError, "native driving model unavailable"):
            self.hooks["lateral"]._current(self.sm)

    def test_withdrawal_or_timeout_during_plan_preserves_native_acceleration(self):
        from unittest.mock import patch
        hook = self.hooks["longitudinal"]
        original = hook.consumer.apply
        for event in ("withdraw", "timeout", "replace"):
            self.install()
            proposed = []

            def interrupt(*args):
                result = original(*args)
                proposed.append(result[2]["longitudinal_applied"])
                if event == "withdraw":
                    hook.consumer.path.unlink()
                elif event == "replace":
                    self.install(adjacent_verified=False)
                else:
                    self.clock = self.sm.logMonoTime["modelV2"] + 80_000_000
                return result

            with patch.object(hook.consumer, "apply", side_effect=interrupt) as apply:
                self.assertTrue(hook.longitudinal(self.planner, self.sm))
                apply.assert_called_once()
            self.assertEqual(proposed, [True])
            self.assertEqual(self.planner.output_a_target, .3)
            self.assertEqual(self.planner.a_desired, .3)
            self.assertFalse(hook.receipt.exists())
            self.clock = 1_010_000_000

    def test_left_positive_correction_converts_back_to_right_positive_mpc(self):
        self.sm["carState"].leftBlinker = True
        self.sm.put("navInstruction", maneuverType="turn", maneuverDistance=12, maneuverModifier="left")
        correction = dict(turn="left", x=list(range(21)), delta_y=[0.]*7+[.02]*14)
        self.install(accel_limit_mps2=None,path_correction=correction)
        self.assertTrue(self.hooks["lateral"].lateral_candidate(self.planner,self.sm))
        self.assertAlmostEqual(self.planner.path_xyz[12,1],.38)
        self.assertAlmostEqual(self.planner.path_xyz[3,1],.4)

    def test_profile_without_live_verification_denies_unheld_result(self):
        m = model()
        for kw in ({"calibrated_projection":False}, {"road_frame_id":11}, {"timestamp_ns":float(m.timestamp_ns)}):
            with self.assertRaises(ValueError):
                validate_result(result(m,**kw),m,Config(),1_010_000_000)

    def test_planner_rejects_unverified_direction(self):
        self.install(adjacent_verified=False)
        self.assertTrue(self.hooks["longitudinal"].longitudinal(self.planner,self.sm))
        self.assertEqual(self.planner.output_a_target,.3)
