import unittest
from dataclasses import replace

from yolop.config import Config
from yolop.data import Frame, Pair
from yolop.sync import ExactSynchronizer, SyncError, validate_pair
from tests.helpers import model, pair


class ConfigTests(unittest.TestCase):
    def test_defaults_enable_actual_control(self):
        cfg = Config.load('config/default.json')
        self.assertEqual(cfg, Config())
        self.assertEqual(cfg.max_turn_speed_kph, 50)
        self.assertTrue(cfg.control_enabled and cfg.turn_enabled)

    def test_legacy_disk_settings_migrate_without_enabling_old_features(self):
        import tempfile, json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"old.json"
            path.write_text(json.dumps(dict(control_enabled=False, cutin_enabled=True, max_cutin_speed_kph=40)))
            self.assertEqual(Config.load(path), Config(control_enabled=False))
            self.assertNotIn("cutin_enabled", Config.load(path).to_dict())
            self.assertTrue(json.loads(path.read_bytes())["cutin_enabled"])

    def test_invalid_caps(self):
        for value in (0, 1, 51, 55, 50., True, '50'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                Config(max_turn_speed_kph=value)

    def test_invalid_policy_values(self):
        for change in ({'control_enabled':1}, {'max_source_age_ms':201}, {'max_turn_blend':float('nan')},
                       {'turn_confirm_frames':2.5}, {'model_main_camera':'auto'}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Config(**change)


class SyncTests(unittest.TestCase):
    def test_exact_different_ids_are_allowed(self):
        p = pair()
        validate_pair(p, p.model.timestamp_ns + 10_000_000, Config())

    def test_reject_wrong_frame(self):
        p = pair()
        with self.assertRaises(SyncError):
            validate_pair(Pair(p.road, replace(p.wide, frame_id=10), p.model), 1_010_000_000, Config())

    def test_reject_clock_skew_session_and_age(self):
        p = pair()
        cases = [(Pair(p.road, replace(p.wide, capture_ns=1_009_000_000), p.model), 1_020_000_000),
                 (Pair(p.road, replace(p.wide, session='other'), p.model), 1_020_000_000),
                 (p, 1_201_000_000), (p, 999_000_000)]
        for q, now in cases:
            with self.subTest(now=now), self.assertRaises(SyncError):
                validate_pair(q, now, Config())

    def test_duplicate_never_renews_source_timestamp(self):
        p = pair()
        s = ExactSynchronizer(Config())
        s.push(p.road)
        s.push(replace(p.road, capture_ns=p.road.capture_ns + 50_000_000))
        s.push(p.wide)
        self.assertEqual(s.match(p.model, 1_010_000_000).road.capture_ns, p.road.capture_ns)
        self.assertIsNone(s.match(p.model, 1_020_000_000))

    def test_bounded_queues_and_reconnect(self):
        s = ExactSynchronizer(Config(), capacity=3)
        p = pair()
        for i in range(10):
            s.push(replace(p.road, frame_id=i))
        self.assertEqual(len(s.frames['road']), 3)
        s.push(replace(p.wide, session='new'))
        self.assertEqual(len(s.frames['road']), 0)
        self.assertIsNone(s.match(p.model, 1_010_000_000))
