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
from .protocol import encode
from .reflection import FILENAME, WidePreview
from . import __version__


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
    def __init__(self, cfg, reflection_path=Path("/run/carrot-data/yolop-project") / FILENAME):
        self.lock = threading.RLock()
        self.changed = threading.Condition(self.lock)
        self.data = {"project": "yolop", "version": __version__, "connected": False,
                     "hold": "comma_disconnected", "settings": cfg.to_dict(), "application": None}
        self.images, self.set_config = {}, None
        self.pending_images = {}
        self.render_lock = threading.Lock()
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
            if fields.get("connected") is False or fields.get("hold") in ("drive_priority", "gpu_budget", "waiting_turn"):
                self.images.clear()
                self.pending_images.clear()
                self.data.pop("wide_reflection_at", None)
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
        now = time.monotonic()
        age = now - data.pop("heartbeat", 0.)
        live = data.get("connected") and 0 <= age <= 1.
        relay = data.pop("current_relay", None)
        source = data.pop("comparison_relay", None)
        compared = data.pop("comparison_at", -1.)
        if not live or not relay or relay != source or not 0 <= now-compared <= .5:
            data.pop("comparison", None)
        frame_age = now - data.pop("last_frame_at", -1.)
        applied_at = data.pop("wide_reflection_at", -1.)
        data["wide_reflection_active"] = bool(live and 0 <= now - applied_at < .5 and 0 <= frame_age < .5)
        priority = data.get("source", {}).get("priority") or {}
        if live and priority.get("ready") is False:
            data.pop("comparison", None)
            data["hold"] = "waiting_model" if priority.get("reason") == "waiting_model" else "drive_priority"
        elif live and priority.get("phase_held") is True:
            data["hold"] = "gpu_budget"
        if live and data.get("hold") in ("drive_priority", "gpu_budget", "waiting_model", "waiting_turn"):
            data["wide_reflection_active"] = False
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

    def observation(self, pair, result, observations, profile):
        # Only render overlays at viewer cadence, outside the feedback loop.
        with self.lock:
            priority = self.data.get("source", {}).get("priority") or {}
            if priority.get("ready") is False or priority.get("phase_held") is True:
                return
            self.images.clear()
            self.pending_images = {"wide": (pair.wide, observations["wide"])}
            if "alignment" in result:
                self.data["alignment"] = result["alignment"]
            self.data.update(result=result, hold=result["hold"], profile=profile,
                              control_requested=result.get("path_correction") is not None and not pair.model.evaluation_only,
                             last_frame_at=time.monotonic())
            if result["hold"] or not self.data["control_requested"] or self.data.get("application"):
                self.changed.notify_all()

    def image(self, name):
        with self.render_lock:
            with self.lock:
                if not self.data.get("connected") or time.monotonic() - self.data.get("last_frame_at", -1.) >= .5:
                    return None
                if name in self.images:
                    return self.images[name]
                pending = self.pending_images.get(name)
            if not pending:
                return None
            frame, item = pending
            corrected = None
            if name == "wide" and frame.camera == "wide":
                corrected = self.reflection.render(frame.image)
            image = frame.image.copy() if corrected is None else corrected
            mask = item["drive_mask"]
            blend = cv2.addWeighted(image, .65, np.full_like(image, (40, 170, 40)), .35, 0)
            cv2.copyTo(blend, mask, image)
            image[item["lane_mask"] > 0] = [0, 230, 255]
            guide = item.get("guide")
            if guide is not None:
                points = np.rint(guide.pixels).astype(np.int32)
                if guide.mode == "virtual":
                    for a, b in zip(points[::2], points[1::2]):
                        cv2.line(image, tuple(a), tuple(b), (245, 172, 255), 2, cv2.LINE_AA)
                else:
                    cv2.polylines(image, [points], False, (250, 218, 36), 2, cv2.LINE_AA)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                return None
            body = jpeg.tobytes()
            with self.lock:
                if not self.data.get("connected") or self.data.get("hold") in ("drive_priority", "gpu_budget", "waiting_turn"):
                    return None
                if self.pending_images.get(name) is pending:
                    self.images[name] = body
                if name == "wide" and self.data.get("last_frame_at"):
                    self.data["wide_reflection_at"] = time.monotonic() if corrected is not None else -1.
            return body


def make_viewer(state, address):
    token = secrets.token_hex(24)

    class Handler(BaseHTTPRequestHandler):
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
            except ConnectionError:
                # A page change can cancel the outstanding status request.
                self.close_connection = True

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                html = (Path(__file__).parent / "web/index.html").read_text(encoding="utf-8")
                self.reply(html.replace("__TOKEN__", token).encode(), "text/html; charset=utf-8")
            elif path == "/api/status":
                self.reply(encode(state.snapshot()))
            elif match := re.fullmatch(r"/api/status/([0-9]{1,16})", path):
                self.reply(encode(state.next_status(int(match[1]))))
            elif path == "/camera/wide.jpg":
                camera = path.split("/")[-1].split(".")[0]
                body = state.image(camera)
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
