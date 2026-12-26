import json
import secrets
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

from tests.helpers import candidate, pair, turn_model
from yolop.config import Config
from yolop.protocol import atomic_json
from yolop.relay import Relay
from yolop.viewer import ViewerState, make_viewer


def receipt(result, relay):
    return dict(stage="lateralPlan", relay_id=relay, session=result["session"], model_id=result["model_id"],
                model_frame_id=result["model_frame_id"], candidate_sequence=result["sequence"],
                source_timestamp_ns=result["timestamp_ns"], timestamp_ns=result["timestamp_ns"]+64_000_000,
                always_lateral=result["always_lateral"], mode=result["guide"]["mode"],
                lateral_applied=True, longitudinal_applied=False, hold=None)


class TurnBadgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.state = ViewerState(Config(), self.folder/"unused")
        self.relay = "a"*32
        self.m = turn_model()
        self.r = candidate(self.m, sequence=7)

    def update(self, r, **changes):
        always = r["always_lateral"]
        m = turn_model(r["turn"], always_lateral=always, active=not always, long_active=not always)
        self.state.observation(pair(m), r, {"wide":{}}, {})
        gate = dict(ready=True, phase_held=False, timestamp_ns=r["timestamp_ns"], frame_id=r["model_frame_id"])
        data = dict(heartbeat=time.monotonic(), connected=True, source={"priority":gate}, current_relay=self.relay,
                    source_now_ns=r["timestamp_ns"]+70_000_000, source_at_ns=time.monotonic_ns(),
                    application=receipt(r, self.relay))
        self.state.update(**{**data, **changes})
        return self.state.snapshot()["application"]

    def test_turn_direction_is_independent_of_guide_and_authority(self):
        for direction in ("left", "right"):
            for mode in ("left", "right", "both", "virtual"):
                for always in (False, True):
                    m = turn_model(direction, always_lateral=always, active=not always, long_active=not always)
                    app = self.update(candidate(m, mode, sequence=5))
                    self.assertEqual(app["mode"], mode)
                    self.assertEqual(app["always_lateral"], always)
                    self.assertTrue(0 < app["valid_ms"] <= 74)
                    self.assertNotIn("valid_ms", self.state.data["application"])

    def test_no_evaluation_can_light_badge_even_with_a_matching_receipt(self):
        for ctx in ([False, True, False], [True, False, False], [False, False, True], [True]*3):
            result = dict(self.r, context=ctx)
            self.assertIsNone(self.update(result, control_requested=True))

    def test_no_request_ack_hold_or_unmatched_receipt_can_light_badge(self):
        app = receipt(self.r, self.relay)
        bad = dict(stage="lateralHold", lateral_applied=False, longitudinal_applied=True, hold="response_mismatch",
                   relay_id="old", session="old", candidate_sequence=6, model_frame_id=11, model_id="x",
                   always_lateral=True, mode="right", source_timestamp_ns=self.m.timestamp_ns-1,
                   timestamp_ns=self.m.timestamp_ns+71_000_000)
        for name, value in bad.items():
            with self.subTest(name=name):
                self.assertIsNone(self.update(self.r, application={**app, name:value}))
        for fields in (dict(application=None, feedback_accepted=True), dict(control_requested=False),
                       dict(settings_pending=True), dict(hold="driver_override"), dict(current_relay="new"),
                       dict(settings=Config(turn_enabled=False).to_dict()), dict(source={"reason":"waiting_turn"}),
                       dict(connected=False)):
            with self.subTest(fields=fields):
                self.assertIsNone(self.update(self.r, **fields))
                self.state.update(settings=Config().to_dict(), settings_pending=False)
        for changes in (dict(turn="none"), dict(turn="right"), dict(path_correction=None), dict(hold="lane_change")):
            self.assertIsNone(self.update(dict(self.r, **changes)))

    def test_repeat_cannot_restart_expiry_or_cross_frames(self):
        start = 9_000_000_000
        with patch("yolop.viewer.time.monotonic_ns", return_value=start):
            self.assertEqual(self.update(self.r)["valid_ms"], 74)
            self.state.update(source_now_ns=self.m.timestamp_ns+139_000_000)
            self.assertEqual(self.state.snapshot()["application"]["valid_ms"], 5)
            self.state.update(source_at_ns=start-5_000_000)
            self.assertIsNone(self.state.snapshot()["application"])
            self.assertIsNone(self.update(self.r, settings=Config(max_source_age_ms=65).to_dict()))
        self.state.update(settings=Config().to_dict())
        self.assertIsNotNone(self.update(self.r))
        self.state.observation(pair(turn_model(i=1)), candidate(turn_model(i=1), sequence=8), {"wide":{}}, {})
        self.assertIsNone(self.state.snapshot()["application"])

    def test_http_reader_wakes_for_confirmation_and_withdrawal(self):
        server = make_viewer(self.state, ("127.0.0.1", 0))
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}/api/status/"

        def read(after):
            with urllib.request.urlopen(url+str(after), timeout=2) as response:
                return json.load(response)

        self.update(self.r, application=None)
        entered = threading.Event()
        wait = self.state.changed.wait

        def waiting(timeout):
            entered.set()
            return wait(timeout)

        def publish():
            if entered.wait(1):
                self.update(self.r)

        with patch.object(self.state.changed, "wait", waiting):
            writer = threading.Thread(target=publish)
            writer.start()
            data = read(0)
            writer.join()
        self.assertEqual(data["application"]["candidate_sequence"], 7)
        self.assertIn("wait_ms", data)
        self.state.update(hold="driver_override", control_requested=False)
        self.assertIsNone(read(7)["application"])

    def test_split_reply_after_prefetch_reaches_viewer_before_next_model(self):
        now = 0
        relay = Relay(Config(), self.folder/"result", clock_ns=lambda:now, application_path=self.folder/"app")

        def exchange(**kw):
            return relay.exchange(dict(version=2, request_id=secrets.token_hex(16), relay_id=relay.relay_id, **kw))

        for i in range(3):
            m = turn_model(i=i)
            now = m.timestamp_ns+45_000_000
            relay.publish(pair(m))
            seq = exchange()["sequence"]
            r = candidate(m, sequence=seq)
            ack = exchange(result_only=True, result=r)
            self.assertEqual(ack["accepted"], i == 2)
            self.assertNotIn("application", ack)
        now += 20_000_000
        file = self.folder/"yolop-lateral-application.json"
        app = receipt(r, relay.relay_id)
        for changes in (dict(stage="lateralHold"), dict(lateral_applied=False), dict(model_id="old"),
                        dict(candidate_sequence=seq-1), dict(timestamp_ns=now+1)):
            atomic_json(file, dict(app, **changes))
            self.assertIsNone(relay._receipt(now))
        with patch.object(relay.arrival, "wait", side_effect=lambda seconds:atomic_json(file, app)) as wait:
            answer = exchange(after_sequence=seq, wait=True)
        wait.assert_called_once()
        self.assertIsNone(answer["pair"])
        self.assertEqual(answer["application"], app)
        self.assertIsNone(relay.awaiting_receipt)
        self.assertIsNotNone(self.update(r, current_relay=relay.relay_id, application=answer["application"]))
        relay.publish(pair(turn_model(i=3)))
        self.assertIsNone(relay._receipt(now))
