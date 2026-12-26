from __future__ import annotations

import json
import re
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from .config import DRIVE_SILENCE_NS
from .planning import MODES
from .preview_paths import PAIR_NS, CommaPaths, native_line
from .protocol import encode
from .reflection import FILENAME, WidePreview
from .wide_preview import Picture, RECEIVER, preview_jpeg, projected_paths, read_preview
from . import __version__

NO_OVERLAY = ("drive_priority", "gpu_budget", "waiting_model", "waiting_turn", "source_expired")


def live_application(data, relay, source_now, source_at):
    """Only a current, published correction can light the turn indicator."""
    app, result = data.get("application"), data.get("result")
    settings = data["settings"]
    source = data.get("source") or {}
    if (not isinstance(app, dict) or not result or not relay or not data.get("control_requested") or
            data.get("hold") or data.get("settings_pending") or source.get("reason") or
            not settings["control_enabled"] or not settings["turn_enabled"]):
        return None
    change = result.get("path_correction") or {}
    priority = source.get("priority") or {}
    stamp, published = result.get("timestamp_ns"), app.get("timestamp_ns")
    if (result.get("context", [False]*3) != [False]*3 or
            result.get("hold") or result.get("turn") not in ("left", "right") or
            change.get("turn") != result["turn"] or change.get("mode") not in MODES or
            app.get("mode") != change["mode"] or app["mode"] != (result.get("guide") or {}).get("mode") or
            app.get("stage") != "lateralPlan" or app.get("hold") is not None or
            app.get("lateral_applied") is not True or app.get("longitudinal_applied") is not False):
        return None
    if (app.get("relay_id") != relay or
            type(app.get("candidate_sequence")) is not int or app["candidate_sequence"] != result.get("sequence") or
            type(app.get("always_lateral")) is not bool or app["always_lateral"] is not result.get("always_lateral") or
            any(result.get(k) is None or result[k] != app.get(k) for k in ("session", "model_id", "model_frame_id")) or
            app.get("source_timestamp_ns") != stamp or priority.get("timestamp_ns") != stamp or
            priority.get("frame_id") != result["model_frame_id"] or priority.get("ready") is not True or
            priority.get("phase_held") is not False):
        return None
    if (not all(type(n) is int for n in (stamp, published, source_now, source_at)) or
            not 0 < stamp <= published <= source_now):
        return None
    # Subtract durations on each clock separately. A repeated reply cannot
    # renew a stale receipt, even if the camera or the network stalls.
    elapsed = time.monotonic_ns() - source_at
    remaining = min(settings["max_source_age_ms"] * 1_000_000 - (source_now - stamp),
                    DRIVE_SILENCE_NS - (source_now - published)) - elapsed
    if elapsed >= 0 and remaining >= 1_000_000:
        return dict(app, valid_ms=remaining // 1_000_000)
    return None


class ViewerState:
    def __init__(self, cfg, reflection_path=Path("/run/carrot-data/yolop-project") / FILENAME,
                 *, receiver=RECEIVER):
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.data = {"project": "yolop", "version": __version__, "connected": False,
                     "hold": "comma_disconnected", "settings": cfg.to_dict(), "application": None}
        self.images, self.set_config = {}, None
        self.pending_images = {}
        self.overlay_epoch = 0
        self.render_lock = threading.Lock()
        self.receiver = receiver
        self.comma_paths = CommaPaths(receiver) if receiver is not None else None
        self.preview_source, self.preview_until, self.preview_corrected = None, 0., False
        self.last_turn_capture = None
        self.reflection = WidePreview(reflection_path)
        self.data["wide_reflection_ready"] = self.reflection.ready

    def update(self, **fields):
        with self.lock:
            priority = (fields.get("source") or {}).get("priority") or {}
            if (fields.get("source") or {}).get("reason") == "waiting_turn":
                fields["hold"] = "waiting_turn"
            if priority.get("ready") is False:
                fields["hold"] = "drive_priority"
            elif priority.get("phase_held") is True:
                fields["hold"] = "gpu_budget"
            elif priority.get("ready") is True and self.data.get("hold") == "drive_priority":
                fields.setdefault("hold", "waiting_exact_frames")
            if (fields.get("connected") is False or fields.get("hold") in NO_OVERLAY or
                    fields.get("settings_pending") or (fields.get("settings") or {}).get("turn_enabled") is False):
                self.overlay_epoch += 1
                self.images.clear()
                self.pending_images.clear()
                if self.preview_source == "turn":
                    self.preview_until = 0.
                for k in ("result", "profile", "last_frame_at"):
                    self.data.pop(k, None)
                fields.update(application=None, control_requested=False)
            if fields.get("connected") is False:
                self.data.pop("source", None)
                self.data.pop("relay_version", None)
                self.data.pop("current_relay", None)
                self.data.pop("comparison", None)
            self.data.update(fields)
            if (fields.get("application") or fields.get("hold") or fields.get("settings_pending") or
                    fields.get("connected") is False):
                self.changed.notify_all()

    def has_cameras(self):
        with self.lock:
            return bool(self.data.get("source", {}).get("cameras"))

    def snapshot(self):
        with self.lock:
            data = dict(self.data)
            showing = time.monotonic() < self.preview_until
            data["wide_preview"] = self.preview_source if showing else None
            data["wide_reflection_active"] = showing and self.preview_corrected
        now = time.monotonic()
        age = now - data.pop("heartbeat", 0.)
        live = data.get("connected") and 0 <= age <= 1.
        relay = data.pop("current_relay", None)
        source = data.pop("comparison_relay", None)
        compared = data.pop("comparison_at", -1.)
        if not live or not relay or relay != source or not 0 <= now-compared <= .5:
            data.pop("comparison", None)
        frame_age = now - data.pop("last_frame_at", -1.)
        priority = data.get("source", {}).get("priority") or {}
        if live and priority.get("ready") is False:
            data.pop("comparison", None)
            data["hold"] = "waiting_model" if priority.get("reason") == "waiting_model" else "drive_priority"
        elif live and priority.get("phase_held") is True:
            data["hold"] = "gpu_budget"
        if live and data.get("hold") in ("drive_priority", "gpu_budget", "waiting_model", "waiting_turn"):
            data.pop("result", None)
            data.update(application=None, control_requested=False)
        elif not live or not 0 <= frame_age <= .5:
            data.pop("result", None)
            data.update(application=None, control_requested=False)
            if live:
                data["hold"] = data.get("source", {}).get("reason") or "waiting_exact_frames"
        elif frame_age > .20:
            data.update(application=None, control_requested=False, hold="source_expired")
        if not live:
            data.update(connected=False, hold="comma_disconnected", application=None, control_requested=False)
        data["application"] = live_application(data, relay, data.pop("source_now_ns", None),
                                               data.pop("source_at_ns", None))
        if data.get("alignment") and (not live or not 0 <= frame_age <= .20 or data.get("hold") == "drive_priority"):
            approved = data["alignment"].get("approved") is True
            data["alignment"] = dict(approved=approved, ready=False,
                                     reason="waiting_live_pose" if approved else "profile_unapproved")
        return data

    def next_status(self, after):
        # The normal 4 Hz refresh can skip an entire 20 Hz plan. Wake the
        # HTTP reader on a new receipt or withdrawal, never the control loop.
        def ready():
            if after and (not self.data.get("connected") or self.data.get("hold") or
                          self.data.get("settings_pending") or not self.data.get("control_requested")):
                return True
            if self.data.get("application"):
                app = self.snapshot()["application"]
                return app and app["candidate_sequence"] != after
            return False

        start = time.monotonic()
        with self.changed:
            self.changed.wait_for(ready, timeout=.060 if after else .245)
            waited = time.monotonic() - start
            return dict(self.snapshot(), wait_ms=int(waited * 1000))

    def observation(self, pair, result, observations, profile, *, projector=None):
        # Only render overlays at viewer cadence, outside the feedback loop.
        with self.lock:
            priority = self.data.get("source", {}).get("priority") or {}
            if (priority.get("ready") is False or priority.get("phase_held") is True or
                    self.data.get("source", {}).get("reason") == "waiting_turn" or
                    not self.data["settings"]["turn_enabled"] or self.data.get("settings_pending")):
                return
            self.images.clear()
            # Capture this frame's validated camera, never the next live pose.
            view = dict(observations["wide"], model=pair.model, projector=projector)
            self.pending_images = {"wide": (pair.wide, view)}
            if "alignment" in result:
                self.data["alignment"] = result["alignment"]
            self.data.update(result=result, hold=result["hold"], profile=profile,
                              control_requested=result.get("path_correction") is not None and not pair.model.evaluation_only,
                             last_frame_at=time.monotonic())
            if result["hold"] or not self.data["control_requested"] or self.data.get("application"):
                self.changed.notify_all()

    def image(self, name):
        picture = self.picture(name)
        return picture.jpeg if picture else None

    def wide_response(self, after=-1):
        """Watch both mailboxes during one bounded HTTP request, never the control loop."""
        start = time.monotonic()
        previous = waiting = checked_fallback = None
        floor = after

        def reply(picture, native=None):
            response = picture.response(native)
            if response:
                response["wait_ms"] = int((time.monotonic() - start)*1000)
            return response

        def tag(path):
            try:
                st = path.stat()
                return st.st_ino, st.st_mtime_ns, st.st_size
            except OSError:
                return None

        while True:
            with self.lock:
                pending = self.pending_images.get("wide")
                observed = self.data.get("last_frame_at", -1.)
                last_turn = self.last_turn_capture
            # Both sources use the same C3X camera EOF clock. While the
            # overlay is keeping up, let its next frame arrive first.
            turn = pending is not None and pending[0].capture_ns // 1_000_000 > after
            allow_plain = pending is None or time.monotonic() - observed >= .075
            stamp = tag(self.receiver / "video.json") if self.receiver and allow_plain else None
            model_tag = tag(self.comma_paths.path) if self.comma_paths and allow_plain else None
            key = (observed, stamp, allow_plain, model_tag)
            if (after < 0 or turn or allow_plain) and key != previous:
                same_image = previous and key[:3] == previous[:3]
                previous = key
                picture = waiting if same_image and waiting else self.picture(after=after)
                waiting = None
                if picture:
                    native, lagging = None, False
                    if picture.exposure and self.comma_paths:
                        if floor < 0:
                            floor = picture.capture_ms - 1
                        picture, native, lagging = self.comma_paths.match(picture, floor)
                    if lagging:
                        waiting = picture
                    else:
                        result = reply(picture, native)
                        if result:
                            return result
            if after < 0 and not waiting:
                return {}
            elapsed = time.monotonic() - start
            if (not waiting and elapsed >= .085 and self.receiver and last_turn and stamp != checked_fallback and
                    last_turn[1] // 1_000_000 == after):
                # No new turn frame. Supply the unpainted camera copy of this
                # exact exposure before the masks expire. Never renew its age.
                checked_fallback = stamp
                raw = read_preview(self.receiver, self.reflection, after - 1, exact=last_turn)
                if raw:
                    result = reply(raw)
                    if result:
                        result["fallback"] = True
                        return result
            if elapsed >= .115:
                return (reply(waiting) if waiting else None) or {"unchanged": True}
            # No decoder, render lock or inference worker is held while waiting.
            time.sleep(.004)

    def picture(self, name="wide", *, after=-1):
        # HTTP only. No shared model locks during JPEG/file I/O and no work
        # when the viewer is closed. A raw preview never becomes an observation.
        with self.render_lock:
            try:
                picture = self._overlay(name, after)
            except cv2.error:
                picture = None
            if name == "wide":
                if picture is None and self.receiver is not None:
                    picture = read_preview(self.receiver, self.reflection, after)
                if picture or after < 0:
                    with self.lock:
                        self.preview_source = picture.source if picture else None
                        self.preview_until = picture.expires if picture else 0.
                        self.preview_corrected = bool(picture and picture.corrected)
            return picture

    def _overlay(self, name, after):
        with self.lock:
            now = time.monotonic()
            pending = self.pending_images.get(name)
            if (not pending or pending[0].capture_ns // 1_000_000 <= after or not self.data.get("connected") or
                    not 0 <= now - self.data.get("heartbeat", 0.) <= 1. or
                    self.data.get("hold") in NO_OVERLAY or self.data.get("settings_pending") or
                    not self.data["settings"]["turn_enabled"]):
                return None
            result = self.data.get("result") or {}
            epoch = self.overlay_epoch
            observed = self.data.get("last_frame_at", -1.)
            expires = observed + .20
            if not observed <= now < expires:
                return None
            if name in self.images:
                return self.images[name]
        frame, item = pending
        corrected = None
        if name == "wide" and frame.camera == "wide":
            corrected = self.reflection.render(frame.image)
        image = frame.image.copy() if corrected is None else corrected
        mask = item["drive_mask"]
        blend = cv2.addWeighted(image, .65, np.full_like(image, (40, 170, 40)), .35, 0)
        cv2.copyTo(blend, mask, image)
        image[item["lane_mask"] > 0] = [0, 230, 255]
        model = item.get("model")
        paths = projected_paths(frame, model, item.get("projector"), result)
        # While YOLOP verifies the ground, the paired native path is already
        # displayable from comma's live camera calibration. No proposal here.
        if (not paths and model and model.calibrated and frame.camera == "wide" and
                frame.session == model.session and frame.frame_id == model.wide_frame_id and
                abs(frame.capture_ns-model.timestamp_ns) <= PAIR_NS):
            line = native_line(model.sensor, model.mount, model.path_x, model.path_y, image.shape[1::-1])
            if line:
                paths = {"comma": line}
        guide = item.get("guide")
        if guide is not None and not paths:
            points = np.rint(guide.pixels).astype(np.int32)
            if guide.mode == "virtual":
                for a, b in zip(points[::2], points[1::2]):
                    cv2.line(image, tuple(a), tuple(b), (245, 172, 255), 2, cv2.LINE_AA)
            else:
                # Unconfirmed guide geometry must not look like the blue model path.
                cv2.polylines(image, [points], False, (245, 172, 255), 2, cv2.LINE_AA)
        jpeg = preview_jpeg(image)
        if not jpeg:
            return None
        score = (result.get("guide") or {}).get("confidence")
        picture = Picture(jpeg, expires, "turn", frame.capture_ns // 1_000_000,
                          frame.frame_id, confidence=score, corrected=corrected is not None, paths=paths)
        with self.lock:
            # A newer observation can arrive during JPEG encoding. Its masks
            # stay with its pixels. Only a withdrawal invalidates this epoch.
            current = self.pending_images.get(name)
            if (not current or current[0].session != frame.session or self.overlay_epoch != epoch or
                    not self.data.get("connected") or
                    self.data.get("hold") in NO_OVERLAY or self.data.get("settings_pending") or
                    time.monotonic() >= expires):
                return None
            if current is pending:
                self.images[name] = picture
            self.last_turn_capture = (frame.frame_id, frame.capture_ns)
        return picture


def make_viewer(state, address):
    token = secrets.token_hex(24)

    class Handler(BaseHTTPRequestHandler):
        # The installed proxy reads the first local chunk. Send headers and
        # body together, including for the initial HTML and script requests.
        wbufsize = 64 * 1024

        def log_message(self, *_):
            pass

        def reply(self, body, content_type="application/json", status=200):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            try:
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
            except ConnectionError:
                # A page change can cancel the outstanding status request.
                self.close_connection = True

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                html = (Path(__file__).parent / "web/index.html").read_text(encoding="utf-8")
                self.reply(html.replace("__TOKEN__", token).encode(), "text/html; charset=utf-8")
            elif path in ("/viewer.js", "/camera.js"):
                self.reply((Path(__file__).parent / "web" / path[1:]).read_bytes(), "text/javascript; charset=utf-8")
            elif path == "/api/status":
                self.reply(encode(state.snapshot()))
            elif path == "/api/wide":
                self.reply(encode(state.wide_response()))
            elif match := re.fullmatch(r"/api/wide/([0-9]{1,16})", path):
                self.reply(encode(state.wide_response(int(match[1]))))
            elif match := re.fullmatch(r"/api/status/([0-9]{1,16})", path):
                self.reply(encode(state.next_status(int(match[1]))))
            elif path == "/camera/wide.jpg":
                body = state.image("wide")
                self.reply(body, "image/jpeg") if body else self.reply(b"{}", status=404)
            else:
                self.reply(b"{}", status=404)

        def do_POST(self):
            try:
                self.connection.settimeout(.5)
                size = int(self.headers.get("Content-Length", "0"))
                origin = self.headers.get("Origin")
                if (self.path != "/api/settings" or not 0 < size <= 512 or
                        not secrets.compare_digest(self.headers.get("X-Yolop-Token", ""), token) or
                        self.headers.get("Sec-Fetch-Site") == "cross-site" or
                        (origin is not None and origin != "http://" + self.headers.get("Host", ""))):
                    self.reply(b"{}", status=403)
                    return
                if state.set_config is None:
                    raise ValueError("comma connection required to save settings")
                changes = json.loads(self.rfile.read(size))
                self.reply(encode({"settings": state.set_config(changes), "pending": True}))
            except (ValueError, OSError, TypeError) as e:
                self.reply(encode({"error": str(e)}), status=409)

    server = ThreadingHTTPServer(address, Handler)
    server.daemon_threads = True
    return server
