from __future__ import annotations

import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from .protocol import encode
from . import __version__


class ViewerState:
    def __init__(self, cfg):
        self.lock = threading.RLock()
        self.data = {"project": "yolop", "version": __version__, "connected": False,
                     "hold": "comma_disconnected", "settings": cfg.to_dict(), "application": None}
        self.images, self.set_config = {}, None

    def update(self, **fields):
        with self.lock:
            self.data.update(fields)

    def snapshot(self):
        with self.lock:
            data = dict(self.data)
        age = time.monotonic() - data.pop("heartbeat", 0.)
        if age > 1.:
            data.update(connected=False, hold="comma_disconnected", application=None, control_requested=False)
        return data

    def observation(self, pair, result, observations, profile):
        images = {}
        for camera, frame in (("road", pair.road), ("wide", pair.wide)):
            item, image = observations[camera], frame.image.copy()
            road, lane = item["drive_mask"] > 0, item["lane_mask"] > 0
            image[road] = (image[road] * .65 + np.array([40, 170, 40]) * .35).astype(np.uint8)
            image[lane] = [0, 230, 255]
            for d in item["detections"]:
                x1, y1, x2, y2 = map(int, d.box)
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 150, 255), 2)
            ok, jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                images[camera] = jpeg.tobytes()
        with self.lock:
            self.images = images
            self.data.update(result=result, hold=result["hold"], profile=profile,
                             control_requested=result["accel_limit_mps2"] is not None or result["path_correction"] is not None,
                             last_frame_at=time.monotonic())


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
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                html = (Path(__file__).parent / "web/index.html").read_text(encoding="utf-8")
                self.reply(html.replace("__TOKEN__", token).encode(), "text/html; charset=utf-8")
            elif path == "/api/status":
                self.reply(encode(state.snapshot()))
            elif path in ("/camera/road.jpg", "/camera/wide.jpg"):
                camera = path.split("/")[-1].split(".")[0]
                with state.lock:
                    recent = time.monotonic() - state.data.get("last_frame_at", 0.) < .5
                    body = state.images.get(camera) if recent else None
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

