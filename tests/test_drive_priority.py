"""A native driving or localization problem must shed auxiliary work."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from tests.helpers import model, pair
from yolop.comma_source import CommaSource
from yolop.config import Config, N16_NAV
from yolop.relay import Relay, write_reply


class NativePriority(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.now = 1_000_000_000
        self.frame = 0
        self.r = Relay(Config(), Path(root.name)/"result.json", clock_ns=lambda: self.now)
        self.r.enable_drive_priority()

    def observe(self, issue=None, cost=.038, gap=1, age_ms=41, lag_ms=None, **changes):
        self.frame += gap
        self.now += gap * 50_000_000
        md = NS(frameId=self.frame, frameAge=0, frameDropPerc=0., timestampEof=self.now-age_ms*1_000_000,
                modelExecutionTime=cost, meta=NS(cutinModelSha256=N16_NAV))
        vars(md).update(changes)
        produced = 0 if lag_ms is None else self.now - lag_ms * 1_000_000
        return self.r.observe_drive(md, self.now, issue, produced)

    def ready(self, count=5):
        for _ in range(count-1):
            self.assertFalse(self.observe())
            self.assertFalse(self.r.allow_camera())
        self.assertTrue(self.observe())
        self.assertTrue(self.r.allow_camera())

    def test_pose_loss_withdraws_old_work_and_waits_for_consecutive_recovery(self):
        self.assertFalse(self.r.allow_camera())
        self.ready()
        p = pair(model(model_id=N16_NAV,model_frame_id=self.frame,road_frame_id=self.frame,
                       wide_frame_id=self.frame,timestamp_ns=self.now-41_000_000))
        self.r.frame_seen(replace(p.road,image=b"one"))
        self.r.frame_seen(replace(p.wide,image=b"two"))
        self.assertTrue(self.r.early)
        self.r.publish(p)
        self.assertTrue(self.r.latest)
        self.r.path.write_bytes(b"old")
        self.assertFalse(self.observe("pose_unhealthy"))
        self.assertFalse(self.r.path.exists())
        self.assertFalse(self.r.latest or self.r.early or self.r.cameras or self.r.issued)
        self.r.frame_seen(replace(p.road,image=b"later"))
        self.r.publish(p)
        self.assertFalse(self.r.latest or self.r.cameras)
        reply = self.r.exchange(dict(version=2, request_id="1"*32,prefetch=True))
        self.assertIsNone(reply["pair"])
        self.assertNotIn("early",reply)
        self.assertEqual(reply["source"]["priority"]["reason"],"pose_unhealthy")
        self.assertEqual(reply["source"]["priority"]["epoch"],1)
        for _ in range(4):
            self.assertFalse(self.observe())
        self.assertFalse(self.observe(cost=.043))
        self.ready(10)

    def test_overload_drops_and_missing_frames_pause_camera_work(self):
        self.ready()
        for kwargs in (dict(cost=.045),dict(cost=.051),dict(cost=float('nan')),dict(gap=2),
                       dict(frameAge=1),dict(frameDropPerc=1.),dict(issue="takeover"),
                       dict(issue="cameraOdometry_unhealthy"),dict(issue="selfdriveState_unhealthy")):
            self.assertFalse(self.observe(**kwargs))
            self.assertFalse(self.r.allow_camera())
            self.ready(10)
        self.now += 80_000_000
        self.assertFalse(self.r.allow_camera())
        state = self.r.exchange(dict(version=2, request_id="2"*32))["source"]["priority"]
        self.assertFalse(state["ready"])
        self.assertEqual(state["reason"],"model_stale")

    def test_camera_to_model_deadline_is_independent_of_reported_execution(self):
        self.ready()
        self.assertTrue(self.observe(cost=.040, age_ms=51, lag_ms=2))
        self.assertFalse(self.observe(cost=.040, age_ms=51, lag_ms=1))
        self.assertEqual(self.r.priority.reason, "model_busy")
        self.assertFalse(self.r.allow_camera())
        self.ready(10)
        self.assertFalse(self.observe(age_ms=41,lag_ms=-1))
        self.ready(10)
        self.assertFalse(self.observe(age_ms=41,lag_ms=42))

    def test_timing_separates_inference_and_camera_backlog(self):
        stamp = self.now
        md = NS(timestampEof=stamp, modelExecutionTime=.040,meta=NS(cutinModelSha256=N16_NAV))
        for age in [49_999_999, 50_000_000, None]:
            self.r.record_timing(md,md.timestampEof+55_000_000,md.timestampEof+age if age else 0)
            md.timestampEof+=50_000_000
        report=self.r.timing_report
        self.assertEqual((report["samples"], report["overrun"]), (3,0))
        self.assertEqual((report["publications"],report["publication_overrun"],report["publication_p95_ms"]),(2,1,50.))
        md.meta.cutinModelSha256="a"*64
        self.r.record_timing(md,md.timestampEof+40_000_000,md.timestampEof+40_000_000)
        self.assertEqual(self.r.timing_report["publication_overrun"],0)
        self.assertEqual(self.r.timing_report["publications"],1)

    def test_prefetch_has_no_authority_or_launch_notice(self):
        self.ready()
        p = self.camera_pair()
        early = self.r.exchange(dict(version=2, request_id="1"*32, prefetch=True))["early"]
        self.assertEqual(set(early["cameras"]), {"wide"})
        self.assertFalse(self.r.latest or self.r.issued)
        self.r.publish(p)
        full = self.r.exchange(dict(version=2, request_id="2"*32, early_token=early["token"], wait=True,
                                    prefetch=True, launch_notice=True, relay_id=self.r.relay_id))
        self.assertNotIn("launch_notice", full)
        self.assertEqual(full["pair"]["early_token"],early["token"])
        self.assertIn(full["sequence"],self.r.issued)
        self.r.pause_drive("native_fault")
        self.assertFalse(self.r.issued)

    def camera_pair(self):
        p = pair(model(model_id=N16_NAV, model_frame_id=self.frame, road_frame_id=self.frame,
                       wide_frame_id=self.frame, timestamp_ns=self.now-41_000_000))
        p = replace(p, road=replace(p.road, image=b"road"), wide=replace(p.wide, image=b"wide"))
        self.r.frame_seen(p.road)
        self.r.frame_seen(p.wide)
        return p

    def test_late_capture_prevents_notice_and_complete_pair_for_exact_frame(self):
        self.ready()
        self.r.publish(self.camera_pair())
        previous = self.r.exchange(dict(version=2, request_id="1"*32))
        self.assertIn(previous["sequence"], self.r.issued)
        self.r.path.write_bytes(b"old")
        self.r.last_result_stamp = self.r.priority.last
        self.now += 7_930_000
        self.assertTrue(self.observe())
        self.assertTrue(self.r.allow_camera())
        p = self.camera_pair()
        early = self.r.exchange(dict(version=2, request_id="2"*32, prefetch=True))["early"]
        self.r.publish(p)
        self.r.publish(p)
        req = dict(early_token=early["token"], prefetch=True, launch_notice=True,
                   relay_id=self.r.relay_id, after_sequence=previous["sequence"])
        reply = self.r.exchange(dict(req, version=2, request_id="3"*32))
        self.assertNotIn("launch_notice", reply)
        self.assertIsNone(reply["pair"])
        self.assertIsNone(self.r.latest)
        self.assertIsNone(self.r.early)
        self.assertFalse(self.r.issued)
        self.assertFalse(self.r.path.exists())
        status = reply["source"]["priority"]
        self.assertTrue(status["ready"])
        self.assertTrue(status["phase_held"])
        self.assertEqual(status["phase_skips"], 1)
        self.assertEqual(status["held"], 5)
        self.assertEqual(status["epoch"], 0)
        self.now -= 8_711_000  # 41.289 ms until the next capture in the recording.
        self.assertTrue(self.observe())
        self.r.publish(self.camera_pair())
        following = self.r.exchange(dict(version=2, request_id="4"*32, after_sequence=previous["sequence"]))
        self.assertEqual(following["pair"]["model"]["model_frame_id"], self.frame)
        self.assertFalse(following["source"]["priority"]["phase_held"])
        self.assertEqual(following["sequence"], previous["sequence"]+1)

    def test_phase_threshold_and_reanchoring_do_not_disable_a_shifted_clock(self):
        self.ready()
        self.now += 5_999_999
        self.assertTrue(self.observe())
        g = self.r.priority
        self.assertFalse(g.phase_held)
        self.now += 1
        self.assertTrue(self.observe())
        self.assertTrue(g.phase_held)
        self.assertTrue(self.observe())
        self.assertTrue(g.phase_held)
        self.assertEqual(len(g.capture_phases), 1)
        for _ in range(9):
            self.assertTrue(self.observe())
            self.assertFalse(g.phase_held)
        self.assertEqual(g.phase_skips, 2)
        self.assertEqual(g.epoch, 0)
        # A persistent slower cadence cannot latch the soft skip.
        run = 0
        for _ in range(14):
            self.now += 6_000_000
            self.assertTrue(self.observe())
            run = run+1 if g.phase_held else 0
            self.assertLessEqual(run, 2)

    def test_phase_baseline_uses_capture_time_and_forgets_old_offsets(self):
        self.ready()
        g = self.r.priority
        for age in (48, 41, 49, 41, 46, 45, 42, 41):
            self.now += (age-41)*1_000_000
            self.assertTrue(self.observe(age_ms=age))
            self.now -= (age-41)*1_000_000
            self.assertFalse(g.phase_held)
        self.assertEqual(len(g.capture_phases), 6)
        for _ in range(6):
            self.now += 900_000
            self.assertTrue(self.observe())
            self.assertFalse(g.phase_held)
        self.now += 900_000
        self.assertTrue(self.observe())
        self.assertFalse(g.phase_held)
        self.now += 3_000_000
        self.assertTrue(self.observe())
        self.assertTrue(g.phase_held)

    def test_phase_skip_cannot_bypass_hard_fault_or_model_change(self):
        self.ready()
        g = self.r.priority
        self.now += 7_000_000
        self.assertTrue(self.observe())
        self.assertTrue(g.phase_held)
        self.assertFalse(self.observe(issue="takeover"))
        self.assertFalse(g.phase_held)
        self.assertFalse(g.capture_phases)
        self.assertEqual(g.epoch, 1)
        self.ready(10)
        self.assertFalse(self.observe(gap=2))
        self.assertFalse(g.capture_phases)
        self.ready(10)
        self.assertFalse(self.observe(meta=NS(cutinModelSha256="b"*64)))
        for i in range(13):
            self.now += 7_000_000 if i == 10 else 0
            self.assertEqual(self.observe(meta=NS(cutinModelSha256="b"*64)), i>=9)
            self.assertFalse(g.phase_held)
            self.assertFalse(g.capture_phases)
        self.assertEqual(g.phase_skips, 1)

    def test_phase_skip_discards_stale_viewer_receipt_and_overlay(self):
        import time
        from yolop.viewer import ViewerState
        v = ViewerState(Config(), self.r.path.with_name("unused"))
        v.update(connected=True, hold=None, heartbeat=time.monotonic(), last_frame_at=time.monotonic(),
                 result={"timestamp_ns":1}, control_requested=True)
        v.images["road"] = b"old"
        v.update(source={"priority":{"ready": True, "phase_held": True}},
                 application={"longitudinal_applied":True})
        v.observation(None, {}, {}, {})
        status = v.snapshot()
        self.assertEqual(status["hold"], "gpu_budget")
        self.assertNotIn("result", status)
        self.assertFalse(status["control_requested"])
        self.assertIsNone(status["application"])
        self.assertIsNone(v.image("road"))
        v.update(source={"priority":{"ready": False, "reason":"pose_unhealthy"}})
        self.assertEqual(v.snapshot()["hold"], "drive_priority")

    def test_isolated_slow_delivery_does_not_extend_the_next_slot(self):
        self.ready()
        for i in range(7):
            self.assertTrue(self.observe(age_ms=48, lag_ms=10))
            self.assertEqual(self.r.priority.extra_ns, 0)
        for i in range(6):
            self.assertTrue(self.observe(age_ms=47,lag_ms=3))
            self.assertEqual(self.r.priority.extra_ns, 0 if i < 5 else 5_000_000)
        self.assertTrue(self.observe(age_ms=49,lag_ms=11))
        self.assertEqual(self.r.priority.extra_ns, 0)
        self.r.pause_drive("model_busy")
        self.assertFalse(self.r.priority.offsets)

    def test_withdrawal_completes_an_outstanding_network_wait_without_images(self):
        self.ready()
        self.r.exchange(dict(version=2, request_id="1"*32))
        def stop_during_wait(predicate, timeout):
            self.assertFalse(predicate())
            self.r.pause_drive("takeover")
            self.assertTrue(predicate())
            return True
        self.r.arrival.wait_for = stop_during_wait
        response = self.r.exchange(dict(version=2, request_id="2"*32, relay_id=self.r.relay_id,
                                        wait=True, prefetch=True, priority_epoch=0))
        self.assertIsNone(response["pair"])
        self.assertNotIn("launch_notice",response)
        gate = response["source"]["priority"]
        self.assertEqual(gate["epoch"],1)
        self.assertEqual(gate["last_pause"],"takeover")
        self.ready(10)
        self.assertEqual(self.r.priority.report(self.now)["last_pause"],"takeover")

    def test_health_alert_between_models_prevents_an_immediate_restart(self):
        self.ready()
        self.r.pause_drive("native_fault")
        self.assertFalse(self.r.allow_camera())
        self.ready(10)
        self.assertEqual(self.r.priority.epoch,1)

    def test_superseded_feedback_rejected_before_next_camera_pair(self):
        from tests.helpers import result
        self.ready()
        m = model(model_id=N16_NAV, model_frame_id=self.frame, road_frame_id=self.frame,
                  wide_frame_id=self.frame, timestamp_ns=self.now-41_000_000)
        p = pair(m)
        self.r.publish(replace(p, road=replace(p.road, image=b"one"), wide=replace(p.wide, image=b"two")))
        self.r.exchange(dict(version=2, request_id="2"*32))
        self.assertTrue(self.r.issued)
        self.assertTrue(self.observe())
        self.assertFalse(self.r._accept(result(m, sequence=self.r.sequence), self.now))
        self.assertFalse(self.r.path.exists())

    def test_native_advance_retires_packet_without_losing_newer_images(self):
        from tests.helpers import result
        self.ready()
        m = model(model_id=N16_NAV, model_frame_id=self.frame, road_frame_id=self.frame,
                  wide_frame_id=self.frame, timestamp_ns=self.now-41_000_000)
        p = pair(m)
        self.r.publish(replace(p, road=replace(p.road,image=b"one"), wide=replace(p.wide,image=b"two")))
        self.r.exchange(dict(version=2, request_id="6"*32))
        self.assertTrue(self.r._accept(result(m, sequence=self.r.sequence), self.now))
        self.assertFalse(self.r.path.exists())  # held telemetry stays off the planner path
        self.r.path.write_bytes(b"previous plan")
        for f in (p.road,p.wide):
            self.r.frame_seen(replace(f,image=b"next",frame_id=f.frame_id+1,capture_ns=f.capture_ns+50_000_000))
        preview = self.r.early
        self.assertIsNotNone(preview)
        self.assertTrue(self.observe())
        self.assertFalse(self.r.path.exists())
        self.assertFalse(self.r.latest or self.r.issued)
        self.assertIs(self.r.early,preview)
        self.assertEqual(self.r.priority.epoch,0)

    def test_model_vector_fast_path_preserves_strict_finite_checks(self):
        import math
        from fractions import Fraction
        from numbers import Real

        import numpy as np
        from yolop.data import finite
        for x in (0, 1.5, -1, 0., True, False, None, '3', 1j, Fraction(3, 5),
                  np.float32(3), np.int32(2), np.bool_(True), np.float32('nan'),
                  float('nan'), float('inf'), float('-inf')):
            expected = isinstance(x, Real) and not isinstance(x, bool) and math.isfinite(x)
            self.assertEqual(finite(0., 1, x, 2.), expected)
        self.assertTrue(finite())
        self.assertFalse(finite(*([1.] * 260), True))

    def stopped(self):
        from tests.test_c3x import signals
        sm = signals()
        car = sm["carState"]
        car.vEgo, car.vEgoRaw, car.standstill = -.00086, 0., True
        sm["livePose"].angularVelocityDevice.z = 0.
        return sm, CommaSource(self.r, "offline")

    def test_stationary_filter_undershoot_is_for_calibration_only(self):
        from tests.helpers import FakePerception
        from yolop.consumer import validate_result
        from yolop.core import Pipeline
        from yolop.protocol import pack_pair, unpack_pair
        sm, source = self.stopped()
        m = source.model_from_sm(sm, self.now)
        self.assertTrue(m.standstill_reference and m.can_valid)
        self.assertFalse(m.active or m.long_active or m.lateral_active)
        self.assertEqual(m.speed_mps, 0.)
        self.assertLess(sm["carState"].vEgo, 0.)
        p = unpack_pair(pack_pair(pair(m)))
        self.assertEqual(p.model,m)
        output,_ = Pipeline(self.r.cfg,FakePerception(self.r.cfg)).process(p,self.now+10_000_000)
        self.assertEqual(output["hold"], "standstill_reference")
        self.assertNotIn("accel_limit_mps2", output)
        self.assertIsNone(output["path_correction"])
        self.assertFalse({"tracks", "control_cutins"}.intersection(output))
        def validate(**changes):
            return validate_result(dict(output,**changes), m, self.r.cfg, self.now+10_000_000)
        validate()
        for bad in (dict(hold=None),dict(accel_limit_mps2=-.1),dict(path_correction={})):
            with self.assertRaises(ValueError):
                validate(**bad)
        for bad in (dict(active=True),dict(long_active=True),dict(lateral_active=True),
                    dict(speed_mps=.01),dict(standstill_reference=1),dict(can_valid=False)):
            with self.assertRaises(ValueError):
                replace(m,**bad)

    def test_reverse_motion_or_unconfirmed_stop_never_becomes_a_reference(self):
        for key, bad in (("vEgo",-.00101),("standstill",False),("canValid",False),("vEgoRaw",.001),
                         ("canTimeout",True),("gearShifter","reverse"),("aEgo",.21)):
            sm,source = self.stopped()
            setattr(sm["carState"], key, bad)
            with self.assertRaises(ValueError):
                source.model_from_sm(sm,self.now)
        sm,source = self.stopped()
        sm["livePose"].angularVelocityDevice.z = .03
        with self.assertRaises(ValueError):
            source.model_from_sm(sm,self.now)
        sm["carState"].vEgo = 0.
        self.assertFalse(source.model_from_sm(sm,self.now).standstill_reference)

    def test_absent_result_skips_planner_model_copy(self):
        from unittest.mock import Mock
        from yolop.openpilot_hooks import OpenpilotHooks
        for axis in ("longitudinal", "lateral"):
            hooks = OpenpilotHooks(axis, root=self.r.path.parent, session="offline")
            hooks.source.model_from_sm = Mock()
            with self.assertRaisesRegex(ValueError, "no auxiliary result"):
                hooks._current(None)
            hooks.source.model_from_sm.assert_not_called()

    def test_viewer_drops_cached_control_and_stale_overlay_on_pause(self):
        import time
        from yolop.viewer import ViewerState
        v = ViewerState(Config(), self.r.path.with_name("unused"))
        v.update(connected=True, hold=None, last_frame_at=time.monotonic(), heartbeat=time.monotonic(),
                 control_requested=True, application={"longitudinal_applied": True}, result={"timestamp_ns": 1})
        v.images["road"] = b"old"
        v.update(source={"priority":{"ready": False, "reason": "waiting_model"}})
        v.observation(None, {}, {}, {})
        state = v.snapshot()
        self.assertEqual(state["hold"], "waiting_model")
        self.assertFalse(state["control_requested"])
        self.assertNotIn("result", state)
        self.assertIsNone(state["application"])
        self.assertIsNone(v.image("road"))
        v.update(source={"priority":{"ready": False, "reason": "native_fault"}})
        self.assertEqual(v.snapshot()["hold"], "drive_priority")

    def test_usb_pacing_keeps_every_byte_and_does_not_sleep_on_small_feedback(self):
        from io import BytesIO
        from unittest.mock import patch

        data = bytes(range(256))*256
        for usb,request,expected in ((False,data,0),(True,data[:900],0),(True,data,9)):
            output = BytesIO()
            with patch("yolop.relay.time.sleep") as wait:
                write_reply(output,request,usb)
            self.assertEqual(output.getvalue(),request)
            self.assertEqual(wait.call_count,expected)

    def test_healthy_inputs_are_all_required(self):
        class Signals(dict):
            pass
        sm = Signals(onroadEvents=[],modelV2=NS(),roadCameraState=NS(),wideRoadCameraState=NS(),cameraOdometry=NS(),
                     livePose=NS(inputsOK=True,sensorsOK=True,posenetOK=True,angularVelocityDevice=NS(valid=True)),
                     selfdriveState=NS(active=True,state="enabled",alertStatus="normal",alertSound="none"))
        sm.freq_ok,sm.valid,sm.alive = (dict.fromkeys(sm,True) for _ in range(3))
        sm.logMonoTime = dict.fromkeys(sm,self.now)
        def reason():
            return CommaSource.drive_health(sm,self.now)
        self.assertIsNone(reason())
        for mapping in (sm.freq_ok,sm.valid,sm.alive):
            for name in sm:
                if name == "onroadEvents" and mapping is sm.freq_ok:
                    continue
                mapping[name] = False
                self.assertEqual(reason(),name+"_unhealthy")
                mapping[name] = True
        sm.freq_ok["onroadEvents"] = False
        sm.logMonoTime["onroadEvents"] -= 1_400_000_000
        self.assertIsNone(reason())
        sm.logMonoTime["onroadEvents"] -= 101_000_000
        self.assertEqual(reason(), "onroadEvents_unhealthy")
        sm.logMonoTime["onroadEvents"] = self.now
        for name in ("locationdTemporaryError", "cameraFrameRate", "modeldLagging", "commIssue"):
            sm["onroadEvents"] = [NS(name=name, softDisable=False, immediateDisable=False)]
            self.assertEqual(reason(), "native_fault")
        sm["onroadEvents"] = [NS(name="other", softDisable=True, immediateDisable=False)]
        self.assertEqual(reason(), "takeover")
        sm["onroadEvents"] = []
        for prop in ("inputsOK","sensorsOK","posenetOK"):
            setattr(sm["livePose"],prop,False)
            self.assertEqual(reason(),"pose_unhealthy")
            setattr(sm["livePose"],prop,True)
        for prop, value in (("alertStatus","critical"),("state","softDisabling"),
                            ("alertSound","warningSoft"),("alertSound","warningImmediate")):
            sd = sm["selfdriveState"]
            old = getattr(sd,prop)
            setattr(sd,prop,value)
            self.assertEqual(reason(),"takeover")
            setattr(sd,prop,old)
        self.assertIsNone(reason())
