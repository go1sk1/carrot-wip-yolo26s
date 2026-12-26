import base64
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace as NS

import cv2
import numpy as np

from tests.helpers import pair, candidate, synthetic_view, turn_model
from tests.test_c3x import signals
from tools.review_turn_records import review, daytime
from yolop.comma_source import motion_sample
from yolop.config import Config
from yolop.protocol import atomic_json
from yolop.relay import Relay
from yolop.turn_records import RecordStore, TurnRecorder, frame_record, read_records, recordings


DAY = 1_700_006_400_000_000_000  # 00:00 UTC, 09:00 KST


class TestRecords(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "records"
        self.relay = "r"*32
        self.m = turn_model(active=False, long_active=False, always_lateral=True)
        self.r = candidate(self.m, sequence=5)
        self.sample = dict(session=self.m.session, model_id=self.m.model_id,
                           model_frame_id=self.m.model_frame_id, timestamp_ns=self.m.timestamp_ns)
        self.receipt = self.app()
        self.assertTrue(daytime(DAY))

    def app(self, **changes):
        app = dict(session=self.m.session, model_id=self.m.model_id, model_frame_id=self.m.model_frame_id,
                   source_timestamp_ns=self.m.timestamp_ns, candidate_sequence=5,
                   timestamp_ns=self.m.timestamp_ns+75_000_000, stage="lateralPlan",
                   mode="both", always_lateral=True)
        app.update(changes)
        return app

    def rows(self, ack=True, app=True):
        p = pair(self.m)
        rec = frame_record(p, self.r, None)
        rows = [("frame", rec)]
        if ack:
            rows.append(("ack", dict(self.sample, sequence=5, accepted=True)))
        traces = []
        for i in range(50):
            stamp = self.m.timestamp_ns+i*50_000_000
            traces.append(dict(self.sample, timestamp_ns=stamp, model_frame_id=self.m.model_frame_id+i,
                               motion=[6., 0., 0., 0., 0., .12], pose_ns=stamp, valid=True,
                               gear="drive", model_ms=36., priority=None))
        rows.append(("trace", dict(samples=traces, receipt=self.receipt if app else None)))
        return [dict(kind=kind, at_ns=DAY, relay_id=self.relay, data=data) for kind, data in rows]

    def save(self, rows):
        store = RecordStore(self.path, reserve=0)
        try:
            for row in rows:
                self.assertIsNone(store.write(row))
        finally:
            store.close()

    def test_exterior_strip_and_lane_mask_only(self):
        sample = pair(self.m)
        sample.wide.image[245:, :, :] = 255
        rec = frame_record(sample, self.r, synthetic_view(self.m))
        for key in ("road_strip", "mask"):
            raw = base64.b64decode(rec[key], validate=True)
            a = cv2.imdecode(np.frombuffer(raw, np.uint8), 0)
            if key == "road_strip":
                self.assertEqual(a.shape, (80,480))
                self.assertEqual(a.max(), 0)
            else:
                self.assertEqual(a.shape, (400,640))
                self.assertGreater(a.max(), 1)
        self.assertNotIn("camera", rec)

    def test_complete_records_survive_restart_and_preceding_tail_is_preserved(self):
        self.save(self.rows())
        self.assertEqual(review(self.path)["published"], 1)
        part = next(recordings(self.path))
        with part.open("ab") as f:
            f.write(b"YTR")
        before = part.read_bytes()
        self.save(self.rows())
        self.assertEqual(len(list(recordings(self.path))), 2)
        self.assertEqual(part.read_bytes(), before)
        result = review(self.path)
        self.assertEqual(result["issues"]["partial_tail"], 1)
        self.assertEqual(result["motion_samples"], 50)
        self.assertEqual(result["published_by_authority"]["always_lateral"], 1)
        self.assertEqual(result["local_error_10m"]["published"]["n"], 1)

    def test_late_or_unmatched_receipts_are_not_counted(self):
        for bad in (dict(source_timestamp_ns=self.m.timestamp_ns+1), dict(model_id="b"*64),
                    dict(candidate_sequence=6), dict(session="old"), dict(always_lateral=False),
                    dict(timestamp_ns=self.m.timestamp_ns+210_000_000), dict(model_frame_id=9),
                    dict(stage="other"), dict(mode="virtual")):
            with self.subTest(bad=bad):
                self.receipt = self.app(**bad)
                self.save(self.rows())
                self.assertEqual(review(self.path)["published"], 0)
        self.assertEqual(review(self.path)["unconfirmed"], 1)

    def test_missing_ack_or_receipt_is_unknown(self):
        self.save(self.rows(ack=False,app=False))
        report = review(self.path)
        self.assertEqual(report["counts"]["relay_unknown"], 1)
        self.assertEqual(report["unconfirmed"], 1)
        self.assertEqual(report["published"], 0)

    def test_corruption_stops_at_bad_block(self):
        self.save(self.rows())
        p = next(recordings(self.path))
        raw = bytearray(p.read_bytes())
        raw[60] ^= 1
        p.write_bytes(raw)
        self.assertRaises(ValueError, list, read_records(p))
        self.assertEqual(review(self.path)["issues"]["damaged_part"], 1)

    def test_capacity_free_space_and_hour_boundaries_never_delete(self):
        store = RecordStore(self.path, limit=1, reserve=0)
        row = self.rows()[0]
        self.assertEqual(store.write(row), "quota")
        store = RecordStore(self.path, reserve=10**20)
        self.assertEqual(store.write(row), "space")
        self.assertFalse(list(recordings(self.path)))
        self.save([row, dict(row, at_ns=DAY+12*3600*10**9)])
        self.assertEqual(len(list(recordings(self.path))), 2)
        self.assertEqual(review(self.path)["files"], 1)
        self.assertEqual(review(self.path, after_ns=DAY+1)["frames"], 0)

    @unittest.skipIf(os.name != "posix", "POSIX permissions")
    def test_symlinks_and_public_directories_are_refused(self):
        other = self.path.with_name("other")
        other.mkdir(mode=0o700)
        self.path.symlink_to(other, target_is_directory=True)
        with self.assertRaises(ValueError):
            RecordStore(self.path)
        other.chmod(0o755)
        with self.assertRaises(ValueError):
            RecordStore(other)

    def test_nonblocking_queue_and_shutdown(self):
        rec = TurnRecorder(self.path, capacity=1, factory=lambda d: RecordStore(d, reserve=0))
        self.assertTrue(rec.put("frame", self.relay, pair(self.m), self.r, None))
        self.assertFalse(rec.put("frame", self.relay, pair(self.m), self.r, None))
        rec.start().close()
        self.assertEqual(rec.report()["dropped"], 1)
        self.assertEqual(rec.report()["frames"], 1)
        part = next(recordings(self.path))
        self.assertEqual(len(list(read_records(part))), 1)
        if os.name == "posix":
            self.assertFalse(part.stat().st_mode & 0o077)

    def test_writer_failure_is_local(self):
        def failure(directory):
            raise OSError("no disk")
        rec = TurnRecorder(self.path, factory=failure)
        rec.start().close()
        self.assertEqual(rec.status, "unavailable")
        self.assertFalse(rec.put("ack", self.relay, self.r, True, 1))

    def test_receipt_survives_next_frame_without_live_reuse(self):
        folder = self.path.parent
        now = self.m.timestamp_ns + 90_000_000
        relay = Relay(Config(), folder/"out", clock_ns=lambda:now, application_path=folder/"app")
        relay.trace_enabled = True
        relay.sequence = 2
        for i in range(3):
            m = turn_model(i=i, active=False, long_active=False, always_lateral=True)
            p = pair(m)
            now = m.timestamp_ns+53_000_000
            relay.publish(p)
            relay.issued[relay.sequence] = p
            r = candidate(m, sequence=relay.sequence)
            self.assertEqual(i==2, relay._accept(r, now))
        app = dict(self.app(), source_timestamp_ns=m.timestamp_ns, model_frame_id=m.model_frame_id,
                   timestamp_ns=now+2_000_000, lateral_applied=True, longitudinal_applied=False, relay_id=relay.relay_id)
        path = folder/"yolop-lateral-application.json"
        atomic_json(path, app)
        now += 50_000_000
        relay.publish(pair(turn_model(i=3)))
        self.assertIsNone(relay._receipt(now))
        self.assertEqual(relay._trace(0, now)["receipt"]["candidate_sequence"], 5)
        self.assertNotIn("receipt", relay._trace(0, now+2_000_000_000))
        atomic_json(path, dict(app, relay_id="x"*32))
        self.assertNotIn("receipt", relay._trace(0, now))
        held = dict(app,stage="lateralHold",lateral_applied=False,hold="response_mismatch")
        hold_path = folder/"yolop-lateral-hold.json"
        atomic_json(hold_path,held)
        self.assertNotIn("receipt",relay._trace(0, now))
        self.assertEqual(relay._trace(0, now)["veto"]["hold"],"response_mismatch")
        self.assertIsNone(relay._receipt(now))
        for bad in (dict(lateral_applied=True),dict(longitudinal_applied=True),dict(relay_id="y"*32),
                    dict(mode="left"),dict(always_lateral=1),dict(model_id="0"*64),dict(hold="unknown")):
            atomic_json(hold_path,dict(held,**bad))
            self.assertNotIn("veto",relay._trace(0, now))

    def test_sample_reports_steering_only_without_requiring_output(self):
        sm = signals()
        cs, cc, sd = sm["carState"], sm["carControl"], sm["selfdriveState"]
        sd.enabled = sd.active = cc.enabled = cc.longActive = False
        sd.state = "disabled"
        cc.actuators = NS(torque=0., curvature=.02)
        cs.steeringAngleDeg, cs.steeringRateDeg, cs.yawRate = -45., -5., -.03
        sm["modelV2"].action = NS(desiredCurvature=.023)
        sm["livePose"].timestamp = 999_000_000
        sm.put("wideRoadCameraState", measuredGreyFraction=.3, gain=3., integLines=100, frameId=11)
        r = motion_sample(sm, 1_010_000_000, "s", NS(get_bool=lambda key:True))
        self.assertEqual(r["authority"], "always_lateral")
        self.assertEqual(r["wheel"], -45.)
        self.assertEqual(r["pose_ns"], 999_000_000)
        self.assertNotIn("output", r)
        self.assertIsNone(motion_sample(sm, 1_400_000_000, "s", None))

    def test_late_motion_is_carried_off_the_model_reply(self):
        now = self.m.timestamp_ns+52_000_000
        relay = Relay(Config(), self.path.parent/"out", clock_ns=lambda:now)
        def ask(key, cursor):
            return relay.exchange(dict(version=2, request_id=key*32, relay_id=relay.relay_id,
                                       after_sequence=0, trace_after_ns=cursor))
        self.assertEqual(ask("a", 0)["trace"]["samples"], [])
        relay.record_motion(self.sample)
        relay.publish(pair(self.m))
        self.assertNotIn("trace", ask("b", 0))
        relay.standby()
        report = ask("c", 0)
        self.assertEqual(len(report["trace"]["samples"]), 1)
        self.assertEqual(ask("d", self.m.timestamp_ns)["trace"]["samples"], [])
        for i in range(60):
            relay.record_motion(dict(self.sample, timestamp_ns=now-59+i))
        self.assertEqual(len(relay.motion), 40)
        self.assertEqual(len(ask("e", 0)["trace"]["samples"]), 12)
        self.assertNotIn("trace", ask("f", None))

    def test_only_measurements_after_the_matching_publication_are_counted(self):
        rows = self.rows()
        trace = rows[-1]["data"]
        samples = trace["samples"]
        ref = self.receipt["timestamp_ns"]
        trace["errors"] = 2
        samples[1].update(output=.10, output_ns=ref-1)
        samples[2].update(wheel=10., car_ns=ref+1, lat_active=True,
                          requested=.01, control_ns=ref+2, pressed=True)
        samples[3].update(wheel=20., car_ns=ref+3, lat_active=False, control_ns=ref+4)
        samples[4].update(wheel=22., car_ns=ref+5)
        samples[9].update(output=.12, output_ns=ref+300_000_000)
        self.save(rows)
        result = review(self.path)
        self.assertEqual(result["diagnostics"]["source_errors"], 2)
        self.assertEqual(result["observations_within_250ms"], dict(
            wheel_angle=1, driver_input=1, lateral_command=1, lateral_inactive=1))
        self.path = self.path.with_name("with_output")
        samples[3].update(output=.11, output_ns=ref+60_000_000)
        self.save(rows)
        self.assertEqual(review(self.path)["observations_within_250ms"]["car_output"], 1)

    def test_observations_do_not_imply_publication_or_physical_steering(self):
        rows = self.rows(app=False)
        s = rows[-1]["data"]["samples"][4]
        s.update(car_ns=self.receipt["timestamp_ns"]+1, wheel=50., lat_active=True)
        self.save(rows)
        self.assertEqual(review(self.path)["observations_within_250ms"], {})
        self.path = self.path.with_name("no_samples")
        self.save(self.rows())
        self.assertEqual(review(self.path)["observations_within_250ms"], {"no_followup":1})

    def test_evaluation_and_real_publication_are_reported_separately(self):
        self.r["context"] = [True, True, False]
        rows = self.rows(app=False)
        rows[-1]["data"]["veto"] = self.app(stage="lateralHold",hold="turn_evaluation")
        self.save(rows)
        data = review(self.path)
        self.assertEqual(data["planner_holds"], {"turn_evaluation":1})
        self.assertEqual(data["counts"]["evaluation_requests"], 1)
        self.assertEqual(data["counts"]["evaluation_unguided"], 1)
        self.assertEqual(data["counts"]["evaluation_pedal"], 1)
        self.assertEqual(data["published"], 0)
        self.assertEqual(data["unconfirmed"], 0)
        self.path = self.path.with_name("unexpected")
        self.save(self.rows())
        self.assertEqual(review(self.path)["issues"], {"unexpected_evaluation_publication":1})

    def test_verified_planner_hold_is_not_a_receipt(self):
        rows = self.rows(app=False)
        rows[-1]["data"]["veto"] = self.app(stage="lateralHold",hold="response_mismatch")
        self.save(rows)
        result = review(self.path)
        self.assertEqual(result["planner_holds"], {"response_mismatch":1})
        self.assertEqual(result["requests_by_authority"], {"always_lateral":1})
        self.assertEqual(result["published"], 0)
        self.assertEqual(result["unconfirmed"], 0)
        self.assertFalse(result["observations_within_250ms"])
        self.assertNotIn("published",result["local_error_10m"])
        for key, changes in enumerate((dict(always_lateral=False),dict(candidate_sequence=6),
                                        dict(mode="other"),dict(timestamp_ns=self.m.timestamp_ns+200_000_001),
                                        dict(stage="lateralPlan"),dict(hold="invalid"))):
            self.path = self.path.with_name(f"rejected{key}")
            rows[-1]["data"]["veto"] = dict(self.app(stage="lateralHold",hold="native_bounds"),**changes)
            self.save(rows)
            result = review(self.path)
            self.assertEqual(result["planner_holds"], {})
            self.assertEqual(result["published"], 0)
            self.assertEqual(result["unconfirmed"], 1)
        self.path = self.path.with_name("conflict")
        rows = self.rows()
        rows[-1]["data"]["veto"] = self.app(stage="lateralHold",hold="response_unavailable")
        self.save(rows)
        result = review(self.path)
        self.assertEqual(result["published"],0)
        self.assertEqual(result["unconfirmed"],1)
        self.assertEqual(result["issues"],{"conflicting_decisions":1})

    def test_distinct_hold_and_publication_last_seen_across_restarts(self):
        r = TurnRecorder(self.path)
        veto = self.app(stage="lateralHold",hold="native_bounds")
        receipt = self.app(timestamp_ns=veto["timestamp_ns"]-1)
        data = r._build(DAY,"trace",self.relay,[dict(veto=veto)])["data"]
        self.assertNotIn("receipt",data)
        self.assertEqual(data["veto"],veto)
        r.last_veto = veto["timestamp_ns"]
        self.assertIsNone(r._build(DAY,"trace",self.relay,[dict(veto=veto)]))
        data = r._build(DAY,"trace",self.relay,[dict(veto=veto,receipt=receipt)])["data"]
        self.assertNotIn("veto",data)
        self.assertEqual(data["receipt"],receipt)
        data = r._build(DAY,"trace","x"*32,[dict(veto=veto)])["data"]
        self.assertEqual(data["veto"],veto)
