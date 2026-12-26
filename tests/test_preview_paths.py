"""Native screen data never enters the turn or planning pipelines."""
import base64
from contextlib import contextmanager
import json
from pathlib import Path
import struct
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from tests.helpers import MOUNT, pair, result, synthetic_view, turn_model
from yolop.config import Config
from yolop.preview_paths import BINARY, native_line
from yolop.protocol import encode
from yolop.viewer import ViewerState


class Schema:
    """Only replace the external cereal type reader in these mailbox tests."""
    class Event:
        @staticmethod
        @contextmanager
        def from_bytes(data, **bounds):
            assert bounds == dict(traversal_limit_in_words=65536, nesting_limit=32)
            event = json.loads(data, object_hook=lambda fields: SimpleNamespace(**fields))
            event.which = lambda: event.name
            yield event


SESSION, OWNER = "b"*32, "a"*64
FRAME, STAMP = 420, 81_000_000_000


class NativePreviewTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.state = ViewerState(Config(turn_enabled=False), reflection_path=None, receiver=self.root)
        self.reader = self.state.comma_paths
        self.reader.schema = Schema
        self.video()

    def video(self, size=(384,240), *, index=FRAME, stamp=STAMP, **changes):
        white = np.full((size[1],size[0],3), 175, np.uint8)
        self.jpeg = cv2.imencode(".jpg", white)[1].tobytes()
        item = dict(width=size[0], height=size[1], frame=index, capture_ns=stamp,
                    source_width=1928, source_height=1208, jpeg=base64.b64encode(self.jpeg).decode())
        item.update(changes)
        now = time.monotonic()
        video = dict(frame=item, session=SESSION, camera="wide", received=now, reply_ns=stamp+32_000_000)
        link = dict(session=SESSION, connected=True, updated=now, driving_model=OWNER)
        for name, record in (("video.json",video), ("link.json",link)):
            (self.root/name).write_bytes(encode(record))

    def publish(self, binary=True, *, index=FRAME, stamp=STAMP, age=0., model=None, cal=None,
                link=None, corrupt=None, **changes):
        values = dict(frameId=index-1, frameIdExtra=index, timestampEof=stamp-1_000_000, frameAge=0,
                      meta={"cutinModelSha256":OWNER}, position=dict(x=list(range(33)),y=[i*.02 for i in range(33)]))
        values.update(model or {})
        mount = dict(calStatus="calibrated", rpyCalib=MOUNT[:3], wideFromDeviceEuler=MOUNT[3:6], height=MOUNT[6:])
        mount.update(cal or {})
        fields = dict(carState={}, modelV2=values, liveCalibration=mount,
                      wideRoadCameraState=dict(frameId=index, timestampEof=stamp, sensor="ox03c10"))
        mono = {name:stamp+10_000_000 for name in fields}
        events = {}
        for name, field in fields.items():
            events[name] = encode(dict(name=name, logMonoTime=mono[name], valid=name!=corrupt, **{name:field}))
        now = time.monotonic()-age
        peer = dict(session=SESSION, model=OWNER, received=now, now_ns=stamp+30_000_000, roundtrip_ms=2.)
        peer.update(link or {})
        packet = dict(version=1, sent=(stamp+28_000_000)*1e-9, preview_only=False,
                      n16_ready=True, driving_model=OWNER, cutin_link=peer, mono=mono,
                      alive=dict.fromkeys(fields,True), valid=dict.fromkeys(fields,True))
        packet.update(changes)
        if binary:
            packet["events"] = {k:len(v) for k,v in events.items()}
            head = encode(dict(snapshot=packet))
            data = BINARY + struct.pack("!I",len(head)) + head + b"".join(events.values())
        else:
            packet["events"] = {k:base64.b64encode(v).decode() for k,v in events.items()}
            data = encode(packet)
        (self.root/"input.packet").write_bytes(struct.pack("<d",now)+data)

    def check(self, expected=True):
        packet = self.state.wide_response()
        self.assertEqual(packet["source"],"camera")
        self.assertEqual(base64.b64decode(packet["jpeg"]),self.jpeg)
        self.assertIsNone(packet["confidence"])
        self.assertNotIn("session",packet)
        self.assertLess(len(encode(packet)),31*1024)
        if expected:
            self.assertEqual(set(packet["paths"]),{"comma"})
            self.assertTrue(0 < packet["path_valid_ms"] < packet["valid_ms"])
        else:
            self.assertIsNone(packet["paths"])
            self.assertEqual(packet["path_valid_ms"],0)
        self.assertFalse(self.state.pending_images)
        self.assertFalse(self.state.snapshot()["control_requested"])
        self.assertIsNone(self.state.snapshot()["application"])
        return packet

    def test_both_formats_and_sizes_ignore_turn_standby_settings_and_priority(self):
        for binary, size in ((True,(384,240)), (False,(640,400))):
            for update in (dict(connected=False), dict(connected=True, hold="waiting_turn"),
                           dict(hold="drive_priority"), dict(hold="gpu_budget"), dict(settings_pending=True)):
                with self.subTest(binary=binary, update=update):
                    self.state.update(heartbeat=time.monotonic(),**update)
                    self.video(size)
                    self.publish(binary,model={"frameAge":1})
                    before = (self.root/"input.packet").read_bytes()
                    packet = self.check()
                    self.assertEqual((self.root/"input.packet").read_bytes(),before)
                    path = np.vstack(packet["paths"]["comma"])
                    self.assertTrue(np.isfinite(path).all())
                    self.assertTrue((path>=1.).all() and (path < size).all())
                    self.assertLessEqual(path[:,1].max(), .60*size[1])
                    self.assertEqual(sorted(f.name for f in self.root.iterdir()),["input.packet","link.json","video.json"])

    def test_right_positive_model_and_native_pose_are_scaled_once(self):
        x = tuple(range(33))
        def points(sign, size):
            return np.vstack(native_line("ox03c10",(0.,)*6+(1.22,),x,[sign*.05*v for v in x],size))
        right = points(-1,(384,240))
        self.assertTrue((right[:,0] > 192).all())
        self.assertTrue((points(1,(384,240))[:,0]<192).all())
        np.testing.assert_allclose(right,points(-1,(640,400))*.6,atol=.01)
        self.assertFalse(native_line("ox03c10",MOUNT,(0.,)*33,x,(640,400)))

    def test_starting_from_rest_and_folding_outside_the_visible_run(self):
        x = (0., .002, -.001, .04, .5, 2., 5., 7., 10., 9., 22.)
        actual = native_line("ox03c10", MOUNT, x, [0.]*len(x), (640,400))
        self.assertTrue(actual)
        expected = native_line("ox03c10", MOUNT, x[4:9], [0.]*5, (640,400))
        self.assertEqual(actual, expected)
        self.assertFalse(native_line("ox03c10", MOUNT, x[:6], [0.]*6, (640,400)))

    def test_inconsistent_or_cut_binary_packet_does_not_draw(self):
        self.publish(cameras={"wide":{"jpeg":3}}, center_v1={"jpeg":1})
        p = self.root/"input.packet"
        original = p.read_bytes()
        self.check(False)
        p.write_bytes(original+b"1234")
        self.check()
        p.write_bytes(original+b"12345")
        self.check(False)

    def test_reject_wrong_stale_and_unavailable_events_without_losing_video(self):
        for change in (dict(preview_only=True),dict(n16_ready=False),dict(age=.19),
                       dict(stamp=STAMP+10_000_000),dict(index=FRAME+2),
                       dict(link={"session":"z"*32}),dict(link={"model":"f"*64}),
                       dict(link={"now_ns":STAMP-5_000_000}),dict(link={"roundtrip_ms":80}),
                       dict(driving_model="b"*64),dict(cal={"calStatus":"uncalibrated"}),
                       dict(cal={"height":[]}),dict(cal={"height":[.1]}),dict(cal={"rpyCalib":[1.,0.,0.]}),
                       dict(corrupt="modelV2"),dict(corrupt="wideRoadCameraState"),dict(alive={}),
                       dict(model={"meta":{"cutinModelSha256":"f"*64}}),
                       dict(model={"position":{"x":[0,1,2,3],"y":[1,2]}})):
            with self.subTest(change=change):
                self.video()
                self.publish(**change)
                self.check(False)
        self.video(source_width=1280)
        self.publish()
        self.check(False)

    def test_no_model_or_decoder_is_a_plain_view_and_does_not_renew_deadline(self):
        self.check(False)
        for blob in (b"", b"bad!", BINARY, BINARY+b"\xff"*10, b"x"*524289):
            (self.root/"input.packet").write_bytes(struct.pack("<d",time.monotonic())+blob)
            self.check(False)
        self.publish()
        self.reader.schema = None
        with patch("yolop.preview_paths.load_schema",side_effect=ImportError()):
            self.check(False)
        self.reader.schema = Schema
        first = self.check()
        later = time.monotonic()+.050
        with patch("time.monotonic",return_value=later):
            self.assertLess(self.check()["path_valid_ms"], first["path_valid_ms"])
        with patch("time.monotonic",return_value=later+.160):
            self.check(False)

    def test_one_frame_late_or_early_never_shifts_the_path(self):
        self.publish(index=FRAME-1,stamp=STAMP-50_000_000)
        def arrive(_):
            self.publish()
        with patch("yolop.preview_paths.time.sleep",side_effect=arrive) as wait:
            self.check()
            wait.assert_called_once()
        self.publish(index=FRAME+1,stamp=STAMP+50_000_000)
        self.check(False)
        self.video(index=FRAME+1,stamp=STAMP+50_000_000)
        self.publish(index=FRAME+2,stamp=STAMP+100_000_000)
        self.check()

    def test_camera_moves_twice_before_its_model_arrives(self):
        # Different dimensions make attaching the correct line to the
        # latest (incorrect) JPEG detectable even without inspecting pixels.
        expected = self.jpeg
        self.publish(index=FRAME-2, stamp=STAMP-100_000_000)
        offsets = iter((1, 2))

        def advance(_):
            offset = next(offsets)
            self.video((640, 400), index=FRAME+offset, stamp=STAMP+offset*50_000_000)
            self.publish(index=FRAME+offset-2, stamp=STAMP+(offset-2)*50_000_000)

        with patch("time.sleep", side_effect=advance) as wait:
            packet = self.state.wide_response(STAMP//1_000_000-50)
        self.assertEqual(wait.call_count, 2)
        self.assertEqual((packet["frame_id"], base64.b64decode(packet["jpeg"])), (FRAME, expected))
        self.assertEqual(set(packet["paths"]), {"comma"})
        self.assertLess(np.vstack(packet["paths"]["comma"])[:, 1].max(), 145)
        self.video((640, 400), index=FRAME+3, stamp=STAMP+150_000_000)
        self.publish(index=FRAME+1, stamp=STAMP+50_000_000)
        following = self.state.wide_response(packet["capture_ms"])
        self.assertEqual(following["frame_id"], FRAME+1)
        self.assertTrue(following["paths"]["comma"])
        self.assertLessEqual(len(self.reader.pictures), 3)

    def test_two_models_ahead_retain_only_the_exact_exposure(self):
        for i in range(6):
            self.video(index=FRAME+i, stamp=STAMP+i*50_000_000)
            self.publish(index=FRAME+i+2, stamp=STAMP+(i+2)*50_000_000)
            self.check(i >= 2)
        self.assertLessEqual(len(self.reader.ahead), 3)
        self.video(index=FRAME+6, stamp=STAMP+300_000_000)
        self.publish(index=FRAME+8, stamp=STAMP+400_000_000, corrupt="modelV2")
        self.check(False)
        self.assertFalse(self.reader.ahead)
        self.publish(index=FRAME+8, stamp=STAMP+400_000_000)
        self.check(False)

    def test_matched_history_cannot_rewind_or_cross_owners(self):
        self.publish()
        displayed = self.check()
        self.video(index=FRAME+1, stamp=STAMP+50_000_000)
        # A previous match must neither bypass the cursor nor outlive
        # receiver withdrawal when the next model is late.
        def withdraw(_):
            (self.root/"input.packet").unlink()
        with patch("time.sleep", side_effect=withdraw):
            frame = self.state.wide_response(displayed["capture_ms"])
        self.assertEqual(frame["frame_id"], FRAME+1)
        self.assertIsNone(frame["paths"])
        self.assertFalse(self.reader.pictures)
        self.publish(index=FRAME+2, stamp=STAMP+100_000_000)
        self.check(False)
        self.video(index=FRAME+2, stamp=STAMP+100_000_000)
        self.publish(index=FRAME+3, stamp=STAMP+150_000_000, link={"model": "c"*64})
        self.check(False)

    def test_older_picture_bounds_a_recent_prediction(self):
        self.publish()
        path = self.check()
        video = json.loads((self.root/"video.json").read_bytes())
        video["source_age"] = .18
        (self.root/"video.json").write_bytes(encode(video))
        newer = self.state.wide_response()
        self.assertLessEqual(newer["path_valid_ms"], 20)
        self.assertLess(newer["path_valid_ms"], path["path_valid_ms"])
        video["source_age"] = .21
        (self.root/"video.json").write_bytes(encode(video))
        self.check(False)

    def test_turn_waiting_for_projection_has_comma_only(self):
        self.state.update(settings=Config().to_dict(),connected=True,heartbeat=time.monotonic())
        model = turn_model()
        item = result(model, calibrated_projection=False, hold="checking_wide_motion")
        self.state.observation(pair(model),item,{"wide":synthetic_view(model)}, {})
        frame = self.state.wide_response()
        self.assertEqual(frame["source"],"turn")
        self.assertEqual(set(frame["paths"]),{"comma"})
        self.assertFalse(self.state.snapshot()["control_requested"])
