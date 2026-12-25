from __future__ import annotations

import json
import secrets
import threading
from collections import OrderedDict
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .config import Config
from .consumer import validate_result
from .protocol import MAX_BODY, atomic_json, decode, encode, pack_pair, signature, source_clock_ns, verify
from .sync import validate_pair


class Relay:
    def __init__(self, cfg, result_path, settings_path=None, clock_ns=source_clock_ns, application_path=None):
        self.cfg, self.path, self.clock_ns = cfg, Path(result_path), clock_ns
        self.settings_path = Path(settings_path) if settings_path else None
        self.application_path = Path(application_path) if application_path else None
        self.lock = threading.RLock()
        self.latest = None
        self.sequence = 0
        self.issued = OrderedDict()
        self.requests = OrderedDict()
        self.parked = False
        self.relay_id = secrets.token_hex(16)

    def publish(self, pair):
        validate_pair(pair, self.clock_ns(), self.cfg)
        packed = pack_pair(pair)
        with self.lock:
            if self.latest and (pair.model.session == self.latest[1].model.session and
                                pair.model.timestamp_ns <= self.latest[1].model.timestamp_ns):
                return
            self.sequence += 1
            self.latest = (self.sequence, pair, packed)

    def invalidate(self):
        with self.lock:
            self.latest = None
            self.issued.clear()
        self.path.unlink(missing_ok=True)

    def exchange(self, request):
        with self.lock:
            request_id = request.get("request_id")
            if not isinstance(request_id, str) or len(request_id) != 32 or request_id in self.requests:
                raise ValueError("duplicate/invalid request")
            self.requests[request_id] = True
            while len(self.requests) > 256:
                self.requests.popitem(last=False)
            now = self.clock_ns()
            desired = Config(**request.get("settings", self.cfg.to_dict()))
            settings_error = None
            if desired != self.cfg:
                if self.parked:
                    self.cfg = desired
                    self.invalidate()
                    if self.settings_path:
                        atomic_json(self.settings_path, desired.to_dict())
                else:
                    settings_error = "park_required"
            accepted = False
            result = request.get("result")
            if result is not None:
                item = self.issued.get(result.get("sequence")) if isinstance(result, dict) else None
                if item is not None and self.latest and item.model.timestamp_ns == self.latest[1].model.timestamp_ns:
                    try:
                        validate_result(result, item.model, self.cfg, now)
                        atomic_json(self.path, result)
                        accepted = True
                    except (ValueError, TypeError, KeyError):
                        pass
                if isinstance(result, dict):
                    self.issued.pop(result.get("sequence"), None)
            response = {"version": 1, "request_id": request_id, "source_now_ns": now,
                        "relay_id": self.relay_id,
                        "settings": self.cfg.to_dict(), "settings_error": settings_error,
                        "accepted": accepted, "pair": None, "sequence": self.sequence, "application": None}
            if self.application_path:
                paths = [self.application_path, self.application_path.with_name('yolop-longitudinal-application.json'),
                         self.application_path.with_name('yolop-lateral-application.json')]
                for path in paths:
                    try:
                        app = json.loads(path.read_bytes())
                        if not 0 <= now - app["timestamp_ns"] <= self.cfg.max_source_age_ms * 1_000_000:
                            continue
                        if self.latest and (app.get('session'), app.get('model_frame_id')) != (self.latest[1].model.session, self.latest[1].model.model_frame_id):
                            continue
                        current = response['application']
                        if current is None:
                            response['application'] = app
                        elif app.get('lateral_applied'):
                            current['lateral_applied'] = True
                    except (OSError, ValueError, TypeError, KeyError):
                        pass
            if self.latest:
                seq, pair, packed = self.latest
                try:
                    validate_pair(pair, now, self.cfg)
                    if seq > request.get("after_sequence", 0):
                        response["pair"] = packed
                        self.issued[seq] = pair
                        while len(self.issued) > 4:
                            self.issued.popitem(last=False)
                except ValueError:
                    self.invalidate()
            return response


def make_server(relay, key, address):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def do_POST(self):
            self.connection.settimeout(.3)
            try:
                if self.path != "/exchange":
                    self.send_error(404)
                    return
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= MAX_BODY:
                    raise ValueError("request size")
                body = self.rfile.read(size)
                verify(key, body, self.headers.get("X-Yolop-MAC"))
                response = encode(relay.exchange(decode(body)))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Yolop-MAC", signature(key, response))
                self.end_headers()
                self.wfile.write(response)
            except (ValueError, TypeError, KeyError, OSError):
                self.close_connection = True
                self.send_error(400, "Invalid authenticated exchange")

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 4

    return Server(address, Handler)
