"""Range qualification and real cut-in pipeline on deterministic, offline pairs."""
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from tests.helpers import lane, model, pair
from tests.test_alignment import MOUNT, box, profile
from tests.test_continuity import CENTERS
from yolop.adjacent import verified_cutins
from yolop.alignment import AutoAlignment, matched_points, RangeCheck
from yolop.config import Config
from yolop.core import Pipeline
from yolop.data import Detection
from yolop.geometry import load_calibrations
from yolop.sync import SyncError


def observation(index, distance=12., lateral=0., *, stamp=None, **fields):
    t = 1_000_000_000 + index * 50_000_000
    m = model(model_frame_id=100+index, road_frame_id=100+index, wide_frame_id=100+index,
              timestamp_ns=t, radar=((5, distance, lateral),), radar_motion=((5, -3., -1.8),),
              radar_stamp_ns=t-10_000_000 if stamp is None else stamp, sensor="ox03c10", mount=MOUNT)
    return pair(replace(m, **fields))


class Cameras:
    def __init__(self, path):
        self.calibrations = load_calibrations(path)
        self.alignment = AutoAlignment(path, self.calibrations)
        self.missing = None
        self.offset = 2.

    def infer(self, frame, m):
        c = self.calibrations[frame.camera]
        boxes, vehicles = [], []
        for _, x, y in m.radar:
            if frame.camera == self.missing:
                continue
            contact = box(x, y, self.offset)
            boxes.append(contact)
            l, _, r, b = contact.box
            xy, = c.contacts([[(l+r)/2., b]], (640, 400))
            if np.isfinite(xy).all():
                vehicles.append(Detection(contact.box, contact.confidence, frame.camera, *xy))
        return dict(detections=vehicles, alignment_contacts=boxes, lane=lane())


class PairedRanges(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)/"cameras.json"
        self.path.write_text(json.dumps(profile()))
        self.start()

    def start(self):
        self.cameras = Cameras(self.path)
        self.pipe = Pipeline(Config(), self.cameras)

    def push(self, index, *args, **kwargs):
        p = observation(index, *args, **kwargs)
        out, _ = self.pipe.process(p, p.model.timestamp_ns + 65_000_000)
        return p.model, out

    def test_distinct_later_scans_and_next_pair_required(self):
        for i in range(12):
            _, result = self.push(i)
            self.assertFalse(result["calibrated_projection"])
            self.assertIsNone(result["accel_limit_mps2"])
        self.assertEqual(result["alignment"]["reason"], "reprojecting")
        _, result = self.push(12)
        self.assertTrue(result["calibrated_projection"])
        for cam in ("road", "wide"):
            check = result["alignment"][cam]
            self.assertEqual(check["scans"], 13)
            self.assertEqual(check["mode"], "center")
            self.assertLess(check["p90_relative_error"], 1.e-6)

    def test_repeated_scan_is_not_new_evidence_or_new_drift(self):
        for i in range(22):
            _, r = self.push(i, stamp=990_000_000 + (i//2)*100_000_000)
        self.assertEqual(r["alignment"]["road"]["scans"], 11)
        self.assertFalse(r["calibrated_projection"])
        self.push(22)
        self.assertTrue(self.push(23)[1]["calibrated_projection"])
        self.cameras.offset = -7.
        for i in range(24,28):
            _, r = self.push(i, stamp=990_000_000 + (i//2)*100_000_000)
        self.assertEqual(r["alignment"]["wide"]["drift_count"], 2)
        self.assertFalse(self.push(28)[1]["calibrated_projection"])

    def test_held_out_disagreement_and_bias_limits(self):
        for offset in (-7., 7.):
            self.start()
            for i in range(12):
                self.cameras.offset = 2. if i < 6 else offset
                _, r = self.push(i)
            self.assertEqual(r["alignment"]["wide"]["issue"], "range_disagreement")
            self.assertFalse(r["alignment"]["wide"]["ready"])
        self.start()
        self.cameras.offset = 6.
        for i in range(40):
            _, r = self.push(i)
        self.assertEqual(r["alignment"]["road"]["issue"], "bias_limit")
        self.assertFalse(r["calibrated_projection"])

    def test_incomplete_measurements_cannot_trigger_shortcut(self):
        for changes in (dict(radar_fault=True), dict(can_valid=False), dict(radar_motion=())):
            self.start()
            for i in range(16):
                _, r = self.push(i, **changes)
            self.assertEqual(r["alignment"]["wide"]["scans"], 0)
            self.assertFalse(r["calibrated_projection"])
        self.start()
        self.cameras.missing = "wide"
        for i in range(25):
            _, r = self.push(i)
        self.assertTrue(r["alignment"]["road"]["ready"])
        self.assertFalse(r["alignment"]["wide"]["ready"])
        self.assertFalse(r["calibrated_projection"])

    def test_short_expiry_keeps_geometry_only_and_model_change_clears_it(self):
        for i in range(13):
            self.push(i)
        p = observation(13)
        with self.assertRaisesRegex(SyncError, "source_expired"):
            self.pipe.process(p, p.model.timestamp_ns+210_000_000)
        self.pipe.reset(keep_alignment=True)
        self.assertTrue(self.push(14)[1]["calibrated_projection"])
        self.assertFalse(self.push(15, model_id="b"*64)[1]["calibrated_projection"])
        self.assertEqual(self.cameras.alignment.report()["wide"]["scans"], 1)
        self.assertEqual(self.cameras.calibrations["wide"].contact_bias, 0.)

    def test_reprojection_needs_unique_same_radar_and_two_cameras(self):
        c = self.cameras.calibrations["wide"]
        candidate = replace(box(24., 1., 4.5), confidence=.50)
        def matched(ids, radar=((8,24.,1.),), objects=(candidate,)):
            return matched_points(objects, radar, c, (640,400), ids)
        self.assertFalse(matched(set()))
        self.assertFalse(matched({9}))
        self.assertEqual(matched({8})[0][0], 8)
        self.assertFalse(matched({8}, ((8,24.,1.),(9,23.9,.95))))
        self.assertFalse(matched({8}, objects=(candidate,candidate)))
        self.assertFalse(matched({8}, objects=(replace(candidate,confidence=.44),)))
        self.assertFalse(matched_points([candidate], [(8,24.,1.)], self.cameras.calibrations["road"],
                                        (640,400), {8}))

    def test_stop_pause_keeps_only_training_and_needs_six_new_checks(self):
        for i in range(13):
            self.push(i, speed_mps=0.)
        for i in range(19,25):
            _, r = self.push(i, speed_mps=0.)
            self.assertFalse(r["calibrated_projection"])
            self.assertIsNone(r["accel_limit_mps2"])
            if i == 19:
                self.assertEqual(r["alignment"]["wide"]["scans"], 7)
                self.assertEqual(r["alignment"]["wide"]["frames"], 1)
                self.assertEqual(self.cameras.calibrations["wide"].contact_bias, 0.)
        self.assertTrue(self.push(25)[1]["calibrated_projection"])

    def test_no_resume_across_motion_fault_identity_or_long_gap(self):
        for speed, index, changes in ((1.,19,{}), (0.,23,{}), (0.,19,dict(session="new")),
                                      (0.,19,dict(model_id="c"*64)), (0.,19,dict(speed_mps=4.)),
                                      (0.,19,dict(radar_fault=True)), (0.,19,dict(yaw_rate=.1))):
            self.start()
            for i in range(13):
                self.push(i,speed_mps=speed)
            _, r = self.push(index, **{"speed_mps":0.,**changes})
            self.assertLessEqual(r["alignment"]["wide"]["scans"], 1)
            self.assertFalse(r["calibrated_projection"])

    def test_standstill_gap_exactly_three_tenths_starts_new_validation(self):
        for i in range(13):
            self.push(i,speed_mps=0.)
        _, r = self.push(18,speed_mps=0.)
        self.assertFalse(r["calibrated_projection"])
        self.assertEqual(r["alignment"]["road"]["scans"],7)
        self.assertEqual(r["alignment"]["wide"]["frames"],1)

    def test_near_fit_restricts_distance_only_and_expires_without_support(self):
        c = self.cameras.calibrations["wide"]
        check = RangeCheck(c)
        rows = matched_points([box()], [(5,12.,0.)], c,(640,400))
        for i in range(1,13):
            check.observe(rows, i*50_000_000, i*50_000_000, True)
        self.assertTrue(check.ready)
        projection = check.calibration()
        self.assertAlmostEqual(projection.max_contact_m, 36.)
        self.assertTrue(np.isnan(projection.contacts([[320.,207.]], (640,400))).all())
        self.assertTrue(np.isfinite(projection.ground([[320.,207.]], (640,400))).all())
        edge = matched_points([box(7.,4.)], [(8,7.,4.)], c,(640,400))
        self.assertTrue(edge)
        for i in range(13,416):
            check.observe(edge, i*50_000_000, i*50_000_000, True)
        self.assertFalse(check.ready)
        self.assertEqual(check.last_issue, "no_recent_reference")

    def test_two_sides_from_unready_to_verified_request_without_simulated_approval(self):
        for sign in (1,-1):
            self.start()
            for i in range(13):
                self.push(i)
            hits = []
            for i, y in enumerate(CENTERS):
                m, r = self.push(i+13, 19.-.15*i, sign*y, radar_motion=((5,-3.,-sign*1.8),))
                if r["accel_limit_mps2"] is not None:
                    self.assertTrue(verified_cutins(r,m))
                    self.assertLess(r["accel_limit_mps2"], 0.)
                    self.assertEqual(r["control_cutins"][0]["side"], "left" if sign>0 else "right")
                    hits.append(i)
            self.assertTrue(hits)

    def test_far_contact_cannot_move_onto_a_second_radar_id(self):
        for i in range(13):
            self.push(i)
        # The original box agrees with a 37 m return. Applying the
        # learned offset moves it inside the 36 m region, next to ID 6.
        self.cameras.offset = 0.
        p = observation(13, radar=((5,37.,0.),))
        _, views = self.pipe.process(p,p.model.timestamp_ns+65_000_000)
        self.assertEqual(self.cameras.alignment.conflicts,{5})
        for cam in ("road","wide"):
            self.assertTrue(views[cam]["alignment_contacts"])
            self.assertEqual(views[cam]["detections"],[])
        check = self.cameras.alignment.checks["wide"]
        b = box(37.,0.,0.)
        links = {}
        matched_points([b], p.model.radar, check.base, (640,400), links=links)
        candidate = Detection(b.box,.95,"wide",30.7,0.)
        other = Detection((0,1,2,3),.95,"wide",17.,3.)
        kept, blocked = check.filter_contacts([candidate,other],links,((5,37.,0.),(6,30.7,.1)))
        self.assertEqual(kept,[other])
        self.assertEqual(blocked,{5,6})
        self.push(14)
        self.assertFalse(self.cameras.alignment.conflicts)

    def test_range_conflict_does_not_create_a_radar_only_request(self):
        for i in range(13):
            self.push(i)
        for i, y in enumerate(CENTERS[:10]):
            self.push(i+13, 19.-.15*i, y)
        self.assertTrue(any(h.joint for h in self.pipe.control_cutin.history.values()))
        self.cameras.offset = -3.5
        _, r = self.push(23, 17.5, CENTERS[10])
        self.assertTrue(r["calibrated_projection"])
        self.assertEqual(self.cameras.alignment.conflicts,{5})
        self.assertEqual(r["alignment"]["wide"]["excluded_contacts"],1)
        self.assertFalse(self.pipe.control_cutin.history)
        self.assertIsNone(r["accel_limit_mps2"])
        self.assertFalse(r["cutins"])
