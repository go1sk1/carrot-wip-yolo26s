"""Camera approval is permanent for the selected profile. Measurement validity is per session."""
import json
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from tests.helpers import model, pair, result
from yolop.alignment import AutoAlignment, RangeCheck, matched_points, pose, revision
from yolop.config import Config
from yolop.geometry import load_calibrations
from yolop.relay import Relay
from yolop.viewer import ViewerState
from yolop.vision import ContactBox


MOUNT = (0., 0., 0., 0., 0., 0., 1.2)


def profile():
    p = dict(device="tizi", sensor="ox03c10", control_approved=True, approval_revisions={})
    for name in ("road", "wide"):
        camera = dict(camera=name, image_size=[640, 400], K=[[300., 0., 320.], [0., 300., 200.], [0., 0., 1.]],
                      distortion=[0.] * 5, distortion_model="pinhole", R_camera_to_vehicle=pose(MOUNT, name).tolist(),
                      translation_m=[0., 0., 1.2], validated=False)
        camera["revision"] = revision(camera, p["device"], p["sensor"])
        p[name] = camera
        p["approval_revisions"][name] = camera["revision"]
    return p


def box(distance=12., lateral=0., offset=2., k1=0.):
    x, y = -lateral/distance, MOUNT[-1]/distance
    scale = 300 * (1 + k1*(x*x + y*y))
    u, v = x*scale + 320, y*scale + 200 - offset
    return ContactBox((u-12, v-40, u+12, v), .95)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.path = self.root / "profile.json"
        self.start(profile())

    def start(self, p):
        self.path.write_text(json.dumps(p))
        self.c = load_calibrations(self.path)
        self.a = AutoAlignment(self.path, self.c)

    def feed(self, count, reference=True, road=True, wide=True, **kwargs):
        obs = {key: {"detections": [box()] if enabled else []} for key, enabled in (("road",road), ("wide",wide))}
        m = model(timestamp_ns=1_000_000_000 + count*50_000_000, radar=((1, 12., 0.),) if reference else (),
                  sensor="ox03c10", mount=MOUNT)
        return self.a.observe(pair(replace(m, **kwargs)), obs)

    def test_approval_requires_exact_pair_of_revisions(self):
        self.assertTrue(self.a.approved)
        for change in ("control_approved", "device", "sensor", "approval_revisions", "lens"):
            p = profile()
            if change == "lens":
                p["wide"]["K"][0][0] += 1.
            else:
                p.pop(change)
            self.start(p)
            self.assertFalse(self.a.approved)
            self.assertFalse(self.feed(0))

    def test_approval_alone_never_marks_measurements_passed(self):
        for i in range(36):
            self.assertFalse(self.feed(i, reference=False))
        self.assertEqual(self.a.report()["reason"], "waiting_radar_reference")
        for i in range(36, 75):
            self.assertFalse(self.feed(i, wide=False))
        self.assertTrue(self.a.report()["road"]["ready"])
        self.assertFalse(self.a.report()["wide"]["ready"])

    def test_range_bias_only_affects_contacts_and_next_pair(self):
        for i in range(21):
            self.assertFalse(self.feed(i))
        self.assertTrue(self.feed(21))
        c = self.c["wide"]
        self.assertAlmostEqual(c.contact_bias, 2./400)
        self.assertAlmostEqual(c.contacts([[320,228]],(640,400))[0,0], 12.)
        self.assertAlmostEqual(c.ground([[320,228]],(640,400))[0,0], 360./28)
        self.assertFalse(self.a.report()["wide"]["radial_adjusted"])
        self.assertTrue(np.isnan(c.ground([[530,230]],(640,400))).all())
        self.assertFalse(self.feed(22, session="reconnected"))
        self.assertFalse(self.a.report()["ready"])
        self.assertEqual(self.c["wide"].contact_bias, 0.)

    def test_change_or_gap_withdraws_both(self):
        for k in (dict(sensor="ar0231"), dict(mount=(.06,)+MOUNT[1:]), dict(calibrated=False),
                  dict(model_id="b"*64), dict(timestamp_ns=3_500_000_000)):
            self.start(profile())
            for i in range(23):
                self.feed(i)
            self.assertTrue(self.a.report()["ready"])
            self.assertFalse(self.feed(23, **k))
            self.assertFalse(self.a.report()["ready"])

    def test_model_switch_resets_camera_contacts_and_range_without_revoking_approval(self):
        lead = (12.8, 0., .97, .9, .3)
        for i in range(24):
            self.feed(i, native_lead=lead)
        self.assertTrue(self.a.report()["model_range"]["ready"])
        self.assertTrue(self.a.report()["ready"])
        self.assertFalse(self.feed(24, native_lead=lead, model_id="f"*64))
        state = self.a.report()
        self.assertTrue(state["approved"])
        self.assertEqual(state["model_range"]["model_id"],"f"*64)
        self.assertFalse(state["model_range"]["ready"])
        for camera in ("road","wide"):
            self.assertEqual(state[camera]["frames"],1)
            self.assertEqual(self.c[camera].contact_bias,0.)
            self.assertFalse(self.c[camera].distortion.any())

    def test_ambiguous_matches_are_excluded(self):
        c = self.c["road"]
        self.assertFalse(matched_points([box(),box()], [(1,12.,0.)], c,(640,400)))
        self.assertFalse(matched_points([box()], [(1,12.,0.),(2,12.1,.3)],c,(640,400)))
        self.assertFalse(matched_points([replace(box(),confidence=.1)], [(1,12.,0.)], c,(640,400)))

    def test_drift_loss_and_out_of_limit_offsets(self):
        c = self.c["road"]
        def rows(offset):
            return matched_points([box(offset=offset)], [(1,12.,0.)], c,(640,400))
        chk = RangeCheck(c)
        for i in range(1,31):
            chk.observe(rows(6.),i*50_000_000)
        self.assertFalse(chk.ready)
        chk = RangeCheck(c)
        for i in range(1,25):
            chk.observe(rows(2.),i*50_000_000)
        self.assertTrue(chk.ready)
        for i in range(25,28):
            chk.observe(rows(-7.),i*50_000_000)
        self.assertFalse(chk.ready)
        self.assertEqual(chk.last_issue,"range_drift")
        for i in range(30,55):
            chk.observe(rows(2.),i*50_000_000)
        self.assertTrue(chk.ready)
        chk.observe([],25_000_000_000)
        self.assertFalse(chk.ready)
        self.assertEqual(chk.last_issue,"no_recent_reference")

    def test_lens_needs_independent_bearings_and_later_frames(self):
        c = self.c["wide"]
        def observations(k):
            radar = [(1, 7., -3.), (2, 7., 4.5)]
            return matched_points([box(d,y,0.,k) for _,d,y in radar],radar,c,(640,400))
        chk = RangeCheck(c)
        for i in range(1,23):
            chk.observe(observations(.08), i*50_000_000)
        self.assertTrue(chk.ready)
        self.assertAlmostEqual(chk.k1,.08)
        self.assertLess(chk.p90, .001)
        chk = RangeCheck(c)
        for i in range(1,23):
            chk.observe(observations(.08 if i<14 else 0.),i*50_000_000)
        self.assertEqual(chk.k1,0.)

    def test_lens_can_be_refined_after_first_range_check(self):
        c = self.c["wide"]
        chk = RangeCheck(c)
        for i in range(1,24):
            chk.observe(matched_points([box(offset=0.)], [(3,12.,0.)], c,(640,400)), i*50_000_000)
        self.assertTrue(chk.ready)
        self.assertEqual(chk.k1,0.)
        for i in range(24,70):
            radar = [(1,7.,-3.),(2,7.,4.5)]
            chk.observe(matched_points([box(d,y,0.,-.06) for _,d,y in radar],radar,c,(640,400)),i*50_000_000)
        self.assertAlmostEqual(chk.k1,-.06)

    def test_viewer_never_keeps_stale_ready_state(self):
        state = ViewerState(Config())
        state.update(alignment={"approved": True, "ready": True}, connected=True, heartbeat=time.monotonic(),
                     result={}, last_frame_at=time.monotonic()-.30, application={"longitudinal_applied":True})
        self.assertFalse(state.snapshot()["alignment"]["ready"])
        self.assertTrue(state.snapshot()["alignment"]["approved"])
        self.assertIsNone(state.snapshot()["application"])

    def test_split_return_checks_lease_epoch_and_both_revisions(self):
        for failure in ("other_epoch","expired","wrong_profile","no_check","success"):
            m = model(sensor="ox03c10",mount=MOUNT)
            clock = [m.timestamp_ns + 12_000_000]
            relay = Relay(Config(), self.root/failure, clock_ns=lambda: clock[0],
                          owner_path=self.root/"lease", approved_profile=profile())
            relay.publish(pair(m))
            start = relay.exchange({"request_id":"a"*32})
            r = result(m, sequence=start["sequence"], calibration=profile()["approval_revisions"],accel_limit_mps2=None,
                       alignment={"approved":True,"ready":failure!="no_check"})
            if failure=="expired":
                clock[0] += 1_100_000_000
            if failure=="wrong_profile":
                r["calibration"]["wide"] = "different"
            ack = relay.exchange({"request_id":"b"*32,"result_only":True,"result":r,
                                  "relay_id":"x"*32 if failure=="other_epoch" else start["relay_id"]})
            self.assertEqual(ack["accepted"],failure=="success")
            self.assertEqual(relay.path.exists(),failure=="success")
