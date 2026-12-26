"""The C3X counts received camera frames independently of Jetson."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tests.helpers import candidate, pair, profile, turn_model, result, guide_evidence
from yolop.config import Config
from yolop.planning import MODES
from yolop.relay import Relay


class ReceivedFrameChecks(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "result.json"
        self.relay = Relay(Config(), self.path, owner_path=self.path.with_name("owner.json"),
                           approved_profile=profile(), clock_ns=lambda: self.now)

    def send(self, m, r):
        self.now = m.timestamp_ns+46_000_000
        item = pair(m)
        self.relay.publish(item)
        seq = self.relay.sequence
        self.relay.issued[seq] = item
        return self.relay._accept(dict(r, sequence=seq), self.now)

    def confirm(self, i, mode="both", **changes):
        m = turn_model(i=i)
        r = result(m, hold="confirming_guide", guide=guide_evidence(mode))
        r.update(changes)
        return self.send(m, r)

    def test_jetson_count_never_bypasses_local_count(self):
        for mode, (_, _, extra, _, _) in MODES.items():
            with self.subTest(mode=mode):
                self.relay.invalidate()
                for i in range(3+extra):
                    m = turn_model(i=i)
                    packet = candidate(m, mode)
                    packet["path_correction"]["confirmed"] = 1000
                    self.assertEqual(i == 2+extra, self.send(m, packet))
                    self.assertEqual(i == 2+extra, self.path.exists())
                raw = json.loads(self.path.read_bytes())
                self.assertEqual(self.relay.relay_id, raw["relay_id"])
                self.assertEqual(mode, raw["path_correction"]["mode"])

    def test_every_confirmation_requires_valid_alignment(self):
        for change in (dict(alignment={}), dict(calibration={"wide":"bad"}),
                       dict(guide_reason="fork"), dict(calibrated_projection=False)):
            with self.subTest(change=change):
                self.relay.invalidate()
                self.assertTrue(self.confirm(0))
                self.assertFalse(self.confirm(1, **change))
                m = turn_model(i=2)
                self.assertFalse(self.send(m, candidate(m)))
                self.assertFalse(self.path.exists())

    def test_gap_or_identity_change_restarts(self):
        for m in (turn_model(i=3),turn_model(i=2,wide_frame_id=14),turn_model("right",i=2),
                  turn_model(i=2,model_id="b"*64),turn_model(i=2,session="new")):
            self.relay.invalidate()
            self.assertTrue(self.confirm(0))
            self.assertTrue(self.confirm(1))
            self.assertFalse(self.send(m, candidate(m)))
            self.assertFalse(self.path.exists())

    def test_mode_width_and_rate_must_match_previous(self):
        for action in ("mode","offset","width","rate","override","sensor"):
            with self.subTest(action=action):
                self.relay.invalidate()
                for i in range(3):
                    self.assertTrue(self.confirm(i))
                m = turn_model(i=3)
                if action == "override":
                    m = replace(m, steering_pressed=True)
                if action == "sensor":
                    m = replace(m, sensor="ar0231")
                r = candidate(m, "left" if action == "mode" else "both", .03 if action == "rate" else .01)
                if action == "offset":
                    r["guide"]["offset"] += .2
                if action == "width":
                    r["guide"]["width"] += .4
                self.assertFalse(self.send(m, r))
                self.assertFalse(self.path.exists())

    def test_hold_or_priority_pause_withdraws_existing_result(self):
        for action in ("hold","invalidate","priority"):
            self.relay.invalidate()
            self.assertTrue(self.confirm(0))
            self.assertTrue(self.confirm(1))
            m = turn_model(i=2)
            self.assertTrue(self.send(m, candidate(m)))
            self.assertTrue(self.path.is_file())
            if action == "invalidate":
                self.relay.invalidate("turn_ended")
            elif action == "priority":
                self.relay.enable_drive_priority()
            else:
                m = turn_model(i=3)
                self.assertTrue(self.send(m, result(m)))
            self.assertFalse(self.path.exists())
            self.assertIsNone(self.relay.previous_turn)

    def test_engagement_transition_starts_fresh_at_the_relay(self):
        for i in range(9):
            only = 3 <= i < 6
            m = turn_model(i=i, active=not only, long_active=not only, always_lateral=only)
            self.assertEqual(i % 3 == 2, self.send(m, candidate(m)))
            self.assertEqual(i % 3 == 2, self.path.exists())
