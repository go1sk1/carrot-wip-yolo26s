"""The stopped YOLO observer and C3X turn standby still have real wide video."""
import base64
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from tests.helpers import Aligned, candidate, guide_evidence, pair, result, synthetic_view, turn_model
from tests.test_c3x import signals
from yolop.comma_source import approaching_turn
from yolop.config import Config
from yolop.viewer import ViewerState, make_viewer
from yolop.protocol import encode
from yolop.wide_preview import MAX_JPEG, projected_paths


class WidePreviewTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.state = ViewerState(Config(), reflection_path=None, receiver=self.root)

    def publish(self, size=(384, 240), *, frame=None, link=None, **changes):
        width, height = size
        img = np.full((height, width, 3), (135, 50, 22), np.uint8)
        blob = cv2.imencode(".jpg", img)[1].tobytes()
        item = dict(width=width, height=height, frame=566, capture_ns=192_000_000_000,
                    jpeg=base64.b64encode(blob).decode())
        item.update(frame or {})
        now = time.monotonic()
        session = "a" * 32
        video = dict(camera="wide", frame=item, received=now, session=session,
                     reply_ns=192_030_000_000, road_video={"jpeg": "not the wide camera"})
        video.update(changes)
        connected = dict(connected=True, updated=now, session=session)
        connected.update(link or {})
        for name, record in (("video", video), ("link", connected)):
            (self.root / (name + ".json")).write_text(json.dumps(record))
        return blob

    def overlay(self):
        m = turn_model()
        self.state.update(connected=True, heartbeat=time.monotonic(), source={"priority": {"ready": True}})
        self.state.observation(pair(m), result(m, guide=guide_evidence(), hold=None),
                               {"wide": synthetic_view(m)}, {})

    def test_park_straight_and_speed_limit_affect_only_turn_input(self):
        sm = signals()
        c = sm["carState"]
        for gear, speed, blink, engage in (("park", 0, False, False), ("park", 0, True, False),
                                            ("drive", 20, False, False), ("drive", 51, True, False),
                                            ("drive", 50, True, True), ("drive", 41, True, True),
                                            ("drive", 40, True, True)):
            with self.subTest(gear=gear, speed=speed, blink=blink):
                c.gearShifter, c.vEgo, c.leftBlinker = gear, speed / 3.6, blink
                self.assertEqual(approaching_turn(sm, 1_010_000_000), engage)
                self.state.update(connected=True, heartbeat=time.monotonic(),
                                  source={"reason": "waiting_exact_frames" if engage else "waiting_turn"})
                raw = self.publish()
                self.assertEqual(self.state.image("wide"), raw)
                self.assertFalse(self.state.has_cameras())
                status = self.state.snapshot()
                self.assertNotIn("result", status)
                self.assertIsNone(status["application"])
                self.assertFalse(status["control_requested"])
                self.assertEqual(status["wide_preview"], "camera")
                self.assertFalse(self.state.pending_images)
        self.assertEqual(sorted(x.name for x in self.root.iterdir()), ["link.json", "video.json"])

    def test_valid_turn_overlay_yields_to_raw_on_holds_and_disable(self):
        for update in ({"source":{"reason":"waiting_turn"}}, {"hold":"waiting_model"},
                       {"hold":"gpu_budget"}, {"source":{"priority":{"ready":False}}},
                       {"settings_pending":True}, {"settings":Config(turn_enabled=False).to_dict()},
                       {"connected":False}):
            with self.subTest(update=update):
                self.state.update(settings=Config().to_dict(), settings_pending=False)
                raw = self.publish()
                self.overlay()
                pic = self.state.picture()
                self.assertEqual(pic.source, "turn")
                self.assertEqual(pic.confidence, .96)
                self.assertNotEqual(pic.jpeg, raw)
                self.state.update(**update)
                fallback = self.state.picture()
                self.assertEqual(fallback.jpeg, raw)
                self.assertIsNone(fallback.confidence)
                self.assertFalse(self.state.snapshot()["control_requested"])
                self.assertIsNone(self.state.snapshot()["application"])

    def test_old_overlay_never_attaches_to_a_new_camera_frame(self):
        self.overlay()
        self.assertEqual(self.state.picture().source, "turn")
        self.state.update(last_frame_at=time.monotonic()-.21)
        raw = self.publish((640,400))
        self.assertEqual(self.state.image("wide"), raw)
        self.assertEqual(self.state.snapshot()["hold"], "source_expired")
        self.assertIsNone(self.state.image("road"))

    def test_next_turn_frame_during_encoding_keeps_its_own_pixels_and_confidence(self):
        self.publish()
        self.overlay()
        encode = cv2.imencode

        def advance(*args):
            m = turn_model(i=1)
            guide = dict(guide_evidence(), confidence=.84)
            bright = np.full((400, 640, 3), 190, np.uint8)
            self.state.observation(pair(m, bright), result(m, guide=guide, hold=None),
                                   {"wide": synthetic_view(m)}, {})
            return encode(*args)

        with patch("cv2.imencode", side_effect=advance):
            first = self.state.picture()
        second = self.state.picture()
        self.assertEqual((first.source, second.source), ("turn", "turn"))
        self.assertEqual((first.confidence, second.confidence), (.96, .84))
        self.assertNotEqual(first.jpeg, second.jpeg)

    def test_withdrawal_during_encoding_cannot_resurrect_an_overlay(self):
        raw = self.publish()
        self.overlay()
        encode = cv2.imencode

        def withdraw(*args):
            self.state.update(source={"reason":"waiting_turn"})
            return encode(*args)

        with patch("cv2.imencode", side_effect=withdraw):
            self.assertEqual(self.state.image("wide"), raw)
        self.assertNotIn("result", self.state.snapshot())
        self.assertFalse(self.state.images)

    def test_reusing_one_exposure_does_not_refresh_its_deadline(self):
        raw = self.publish(source_age=.12)
        picture = self.state.picture()
        self.assertEqual(picture.jpeg, raw)
        with patch("time.monotonic", return_value=picture.expires-.05):
            later = self.state.picture()
            self.assertEqual(later.expires, picture.expires)
            self.assertLessEqual(later.response()["valid_ms"], 51)
        with patch("time.monotonic", return_value=picture.expires+.001):
            self.assertEqual(picture.response(), {})
            self.assertIsNone(self.state.image("wide"))
            self.assertIsNone(self.state.snapshot()["wide_preview"])

    def test_unavailable_corrupt_wrong_session_and_stale_frames(self):
        self.assertIsNone(self.state.picture())
        now = time.monotonic()
        for invalid in (dict(camera="road"), dict(session="other"), dict(received=now-1),
                        dict(received=now+3), dict(source_age=-1), dict(source_age=float("nan")),
                        dict(reply_ns=192_600_000_000), dict(reply_ns=191_000_000_000),
                        dict(link={"connected":False}), dict(link={"updated":now-2}),
                        dict(frame={"jpeg":"bad!"}), dict(frame={"jpeg":"A"*27312}),
                        dict(frame={"capture_ns":0}), dict(frame={"frame":False}),
                        dict(frame={"width":640,"height":400}), dict(frame={"width":0})):
            with self.subTest(keys=list(invalid)):
                self.publish(**invalid)
                self.assertIsNone(self.state.picture())
        for bad in (b"{", b"[]", b" " * 131073):
            (self.root / "video.json").write_bytes(bad)
            self.assertIsNone(self.state.picture())
        raw = self.publish()
        self.assertEqual(self.state.image("wide"), raw)

    def test_detailed_overlay_and_paths_fit_first_legacy_proxy_read(self):
        m = turn_model()
        image = np.random.default_rng(104).integers(0, 256, (400,640,3), dtype=np.uint8)
        image.flags.writeable = False
        self.assertGreater(len(cv2.imencode(".jpg",image)[1]), 32768)
        self.state.update(connected=True, heartbeat=time.monotonic())
        self.state.observation(pair(m,image), candidate(m), {"wide":synthetic_view(m)}, {},
                               projector=Aligned().projector)
        response = self.state.wide_response()
        self.assertEqual(set(response["paths"]), {"comma","yolop"})
        self.assertLess(len(encode(response)), 31*1024)
        jpeg = base64.b64decode(response["jpeg"],validate=True)
        self.assertLessEqual(len(jpeg), MAX_JPEG)
        self.assertEqual(cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR).shape, image.shape)

    def test_cursor_suppresses_duplicates_and_wakes_for_next_exposure(self):
        self.publish()
        self.assertEqual(self.state.wide_response()["capture_ms"], 192000)
        with patch("cv2.imdecode", side_effect=AssertionError("duplicate decoded")):
            self.assertEqual(self.state.wide_response(192000), {"unchanged": True})
        next_frame = dict(frame=567, capture_ns=192_050_000_000)
        timer = threading.Timer(.025, self.publish, kwargs=dict(frame=next_frame, reply_ns=192_065_000_000))
        timer.start()
        self.addCleanup(timer.join, 1)
        packet = self.state.wide_response(192000)
        self.assertEqual((packet["capture_ms"],packet["frame_id"]), (192050,567))
        self.assertIsNone(packet["paths"])
        self.assertGreater(packet["wait_ms"], 0)
        self.assertTrue(0 < packet["valid_ms"] <= 485)

    def test_turn_and_plain_feeds_share_one_exposure_cursor(self):
        self.publish()
        m = turn_model(wide_frame_id=567, timestamp_ns=192_049_000_000)
        self.state.update(connected=True, heartbeat=time.monotonic())
        self.state.observation(pair(m), result(m, hold=None), {"wide": synthetic_view(m)}, {})
        overlay = self.state.wide_response(192000)
        self.assertEqual((overlay["source"],overlay["capture_ms"]), ("turn",192050))
        self.state.update(hold="waiting_turn")
        self.assertIsNone(self.state.picture(after=192050))
        self.publish(frame=dict(frame=567, capture_ns=192_050_000_000), reply_ns=192_090_000_000)
        self.assertIsNone(self.state.picture(after=192050))
        self.publish(frame=dict(frame=568, capture_ns=192_100_000_000), reply_ns=192_130_000_000)
        self.assertEqual(self.state.wide_response(192050)["source"], "camera")

    def test_turn_expiry_can_remove_masks_without_losing_the_same_exposure(self):
        stamp = 192_050_000_000
        self.publish(frame=dict(frame=567, capture_ns=stamp), reply_ns=stamp+40_000_000)
        m = turn_model(wide_frame_id=567, timestamp_ns=stamp-1_000_000)
        self.state.update(connected=True, heartbeat=time.monotonic())
        self.state.observation(pair(m), result(m, hold=None), {"wide": synthetic_view(m)}, {})
        overlay = self.state.wide_response(192000)
        self.assertEqual(overlay["source"], "turn")
        clean = self.state.wide_response(overlay["capture_ms"])
        self.assertTrue(clean["fallback"])
        self.assertEqual((clean["source"], clean["frame_id"], clean["capture_ms"]), ("camera", 567, 192050))
        self.assertIsNone(clean["paths"])
        self.assertEqual(clean["path_valid_ms"], 0)
        self.assertIsNone(clean["confidence"])
        self.assertNotEqual(clean["jpeg"], overlay["jpeg"])
        self.assertLessEqual(clean["valid_ms"], 460 - clean["wait_ms"])
        # A difference inside a single millisecond cannot pass the fallback check.
        for i, ns in ((567, stamp+1), (568, stamp)):
            self.publish(frame=dict(frame=i, capture_ns=ns), reply_ns=stamp+40_000_000)
            self.assertEqual(self.state.wide_response(192050), {"unchanged": True})
        self.publish(frame=dict(frame=567, capture_ns=stamp), reply_ns=stamp+40_000_000,
                     link={"connected":False})
        self.assertEqual(self.state.wide_response(192050), {"unchanged": True})

    def test_two_paths_use_the_current_pose_and_exact_model_plus_delta(self):
        for direction, sign in (("left",1.), ("right",-1.)):
            m = turn_model(direction=direction)
            cam = Aligned().projector
            item = pair(m)
            view = synthetic_view(m)
            r = candidate(m, change=sign*.08)
            original = item.wide.image.copy()
            self.state.update(connected=True, heartbeat=time.monotonic())
            self.state.observation(item, r, {"wide":view}, {}, projector=cam)
            with patch.object(cam, "pixels", wraps=cam.pixels) as project:
                with self.subTest(direction=direction):
                    self.assertEqual(project.call_count, 0)
                    packet = self.state.wide_response()
                    self.assertEqual(project.call_count, 2)
                    paths = packet["paths"]
                    self.assertEqual(set(paths), {"comma", "yolop"})
                    self.assertEqual(packet["frame_id"], item.wide.frame_id)
                    self.assertIsNone(self.state.snapshot()["application"])
                    for key, delta in (("comma",0.), ("yolop",sign*.08)):
                        expected = cam.pixels([[14., m.path_y[14]+delta]], (640,400))[0]
                        pixels = np.vstack(paths[key])
                        self.assertTrue(np.isfinite(pixels).all())
                        self.assertLess(np.linalg.norm(pixels-expected,axis=1).min(), .01)
                    np.testing.assert_array_equal(original,item.wide.image)
                    self.assertNotIn("paths",r)
                    self.assertNotIn("model",view)
                    self.assertNotIn("projector",view)

    def test_path_lines_require_matching_projection_and_real_correction(self):
        m = turn_model()
        camera = Aligned().projector
        frame = pair(m).wide
        r = candidate(m)
        def paths(**changes):
            return projected_paths(frame, m, camera, {**r, **changes})
        for change in (dict(wide_capture_ns=1), dict(wide_frame_id=1), dict(model_frame_id=0),
                       dict(timestamp_ns=1), dict(session="old"), dict(calibration={"wide":"other"}),
                       dict(alignment={"approved":True, "ready":False}), dict(calibrated_projection=False)):
            self.assertIsNone(paths(**change))
        for change in (dict(hold="confirming_guide"),dict(path_correction=None),
                       dict(path_correction=dict(r["path_correction"], x=[1])),
                       dict(path_correction=dict(r["path_correction"], delta_y=[np.nan]*33))):
            self.assertEqual(set(paths(**change)), {"comma"})
        self.assertIsNone(projected_paths(frame, m, None, r))
        with patch.object(camera, "pixels", side_effect=cv2.error("bad projection")):
            self.assertIsNone(paths())

    def test_http_preview_jpeg_compatibility_and_recovery(self):
        server = make_viewer(self.state, ("127.0.0.1", 0))
        thread = threading.Thread(target=server.serve_forever, args=(.02,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        base = "http://127.0.0.1:" + str(server.server_port)

        def get(path):
            with urllib.request.urlopen(base + path, timeout=2) as response:
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                return response.read()

        self.assertEqual(json.loads(get("/api/wide")), {})
        with self.assertRaises(urllib.error.HTTPError) as err:
            get("/camera/wide.jpg")
        self.assertEqual(err.exception.code, 404)
        err.exception.close()
        for size in ((384, 240), (640, 400)):
            blob = self.publish(size)
            status = json.loads(get("/api/status"))
            self.assertFalse(status["connected"])
            self.assertNotIn("result", status)
            self.assertEqual(get("/camera/wide.jpg?t=2"), blob)
            packet = json.loads(get("/api/wide"))
            self.assertEqual(packet["source"], "camera")
            self.assertEqual(packet["frame_id"], 566)
            self.assertEqual(packet["capture_ms"], 192000)
            self.assertEqual(json.loads(get("/api/wide/192000")), {"unchanged": True})
            self.assertEqual(base64.b64decode(packet["jpeg"], validate=True), blob)
            self.assertNotIn("session", packet)
            self.assertTrue(0 < packet["valid_ms"] <= 500)
        self.publish(link={"connected":False})
        self.assertEqual(json.loads(get("/api/wide")), {})
