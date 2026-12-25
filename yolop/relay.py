from __future__ import annotations

import json
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__
from .adjacent import LIMITED_SOURCES, verified_cutins
from .config import Config
from .consumer import validate_result
from .continuity import ContinuityGuard
from .protocol import MAX_BODY, atomic_json, decode, encode, pack_camera, pack_pair, signature, source_clock_ns, verify
from .sync import validate_pair


def matches_images(pair, early):
    if not early or pair.model.session != early["session"]:
        return False
    for f in (pair.road, pair.wide):
        item = early["cameras"][f.camera]
        if f.frame_id != item["frame_id"] or f.capture_ns != item["capture_ns"]:
            return False
    return True


class Relay:
    def __init__(self, cfg, result_path, settings_path=None, clock_ns=source_clock_ns, application_path=None,
                 owner_path=None, approved_profile=None):
        self.cfg, self.path, self.clock_ns = cfg, Path(result_path), clock_ns
        self.settings_path = Path(settings_path) if settings_path else None
        self.application_path = Path(application_path) if application_path else None
        self.owner_path = Path(owner_path) if owner_path else None
        self.approved_profile = approved_profile
        self.lock = threading.RLock()
        self.arrival = threading.Condition(self.lock)
        self.latest = None
        self.sequence = 0
        self.issued = OrderedDict()
        self.requests = OrderedDict()
        self.relay_id = secrets.token_hex(16)
        self.last_contact = self.last_owner = 0
        self.reason = "waiting_model"
        self.cameras, self.early = {}, None
        self.accepted_count = self.rejected_count = 0
        self.last_accepted_ms = None
        self.continuity = ContinuityGuard()

    def subscribed(self):
        return bool(self.last_contact and 0 <= self.clock_ns() - self.last_contact < 1_000_000_000)

    def frame_seen(self, frame):
        # Optional GPU head start. There is no planning or authorization before
        # the native model supplies both IDs. Unequal IDs use normal full pairs.
        packed = pack_camera(frame)
        with self.lock:
            prev = self.cameras.get(frame.camera)
            if prev and prev[0] == frame.session and prev[1]["capture_ns"] >= frame.capture_ns:
                return
            self.cameras[frame.camera] = frame.session, packed
            if len(self.cameras) == 2:
                session, road = self.cameras["road"]
                other, wide = self.cameras["wide"]
                if (session == other and road["frame_id"] == wide["frame_id"] and
                        abs(road["capture_ns"] - wide["capture_ns"]) <= self.cfg.max_pair_skew_ms * 1_000_000):
                    self.early = {"token": secrets.token_hex(12), "session": session,
                                  "cameras": {"road": road, "wide": wide}}
                    self.arrival.notify_all()

    def publish(self, pair):
        validate_pair(pair, self.clock_ns(), self.cfg)
        with self.lock:
            early = self.early if matches_images(pair, self.early) else None
        packed = ({"model": asdict(pair.model), "cameras": early["cameras"]} if early else pack_pair(pair))
        if not pair.model.radar_fault:
            packed["model"].pop("radar_fault",None)
        with self.lock:
            if self.latest and (pair.model.session == self.latest[1].model.session and
                                pair.model.timestamp_ns <= self.latest[1].model.timestamp_ns):
                return
            self.sequence += 1
            self.reason = None
            self.latest = (self.sequence, pair, packed, early["token"] if early else None)
            self.arrival.notify_all()

    def invalidate(self, reason="waiting_model"):
        with self.lock:
            self.latest = None
            self.reason = reason
            self.issued.clear()
            self.continuity.reset()
            self.path.unlink(missing_ok=True)

    def _accept(self, result, now):
        if result is None:
            return False
        if not isinstance(result, dict) or type(result.get("sequence")) is not int:
            return False
        item = self.issued.pop(result["sequence"], None)
        if item is not None and self.latest and self.latest[0] == result["sequence"]:
            try:
                if (item.road.capture_ns != result.get("road_capture_ns") or
                        item.wide.capture_ns != result.get("wide_capture_ns")):
                    raise ValueError("capture mismatch")
                validate_result(result, item.model, self.cfg, now)
                verified = False
                if self.owner_path and result.get("hold") is None:
                    profile = self.approved_profile or {}
                    checked = result.get("alignment", {})
                    if (not item.model.mount or not item.model.calibrated or not item.model.can_valid or
                            not item.model.sensor or item.model.sensor != profile.get("sensor") or
                            profile.get("control_approved") is not True or
                            profile.get("approval_revisions") != result.get("calibration") or
                            not isinstance(checked, dict) or checked.get("approved") is not True or
                            checked.get("ready") is not True):
                        raise ValueError("unverified calibration profile")
                limited = result.get("cutin_source") in LIMITED_SOURCES
                until = self.continuity.observe(result,item.model,self.cfg,now) if self.owner_path else None
                if limited and until is None:
                    raise ValueError("missing independent confirmation")
                if self.owner_path and result.get("accel_limit_mps2") is not None:
                    verified = until is not None if limited else verified_cutins(result,item.model)
                    if not verified:
                        raise ValueError("unverified adjacent movement")
                output = {k:v for k,v in result.items() if k not in ("cutin_context","single_sensor_until_ns")}
                if limited:
                    if self.clock_ns() > until:
                        raise ValueError("expired during verification")
                    output["single_sensor_until_ns"] = until
                atomic_json(self.path, {**output, "relay_id": self.relay_id, "adjacent_verified": verified})
                self.accepted_count += 1
                self.last_accepted_ms = (self.clock_ns() - item.model.timestamp_ns) / 1e6
                return True
            except (ValueError, TypeError, KeyError, OverflowError):
                self.continuity.reset()
                self.path.unlink(missing_ok=True)
            except OSError:
                self.continuity.reset()
                raise
        self.rejected_count += 1
        return False

    def _receipt(self, now):
        if not self.application_path or not self.latest:
            return None
        model = self.latest[1].model
        current = None
        for axis in ("longitudinal", "lateral"):
            path = self.application_path.with_name("yolop-" + axis + "-application.json")
            try:
                app = json.loads(path.read_bytes())
                if (not 0 <= now - app["timestamp_ns"] <= self.cfg.max_source_age_ms * 1_000_000 or
                        app.get("source_timestamp_ns") != model.timestamp_ns or
                        app.get("session") != model.session or app.get("model_frame_id") != model.model_frame_id or
                        app.get("relay_id") != self.relay_id):
                    continue
                if current is None:
                    current = dict(app, longitudinal_applied=False, lateral_applied=False)
                current[axis + "_applied"] = app.get(axis + "_applied") is True
            except (OSError, ValueError, TypeError, KeyError):
                pass
        return current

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
            if request.get("result_only") is True:
                accepted = (self.subscribed() and request.get("relay_id") == self.relay_id and
                            desired == self.cfg and self._accept(request.get("result"), now))
                return {"version": 1, "request_id": request_id, "relay_id": self.relay_id,
                        "source_now_ns": now, "accepted": bool(accepted)}
            pause_ns = 0
            if (request.get("wait") is True and desired == self.cfg and request.get("result") is None and
                    self.subscribed() and request.get("relay_id") == self.relay_id):
                def available():
                    return ((self.latest and self.latest[0] > request.get("after_sequence", 0)) or
                            (request.get("prefetch") is True and self.early and
                             self.early["token"] != request.get("early_token") and
                             0 <= self.clock_ns() - self.early["cameras"]["road"]["capture_ns"] < 75_000_000 and
                             (not self.latest or self.early["cameras"]["road"]["capture_ns"] > self.latest[1].model.timestamp_ns)))
                before = time.monotonic_ns()
                self.arrival.wait_for(available, timeout=.105)
                pause_ns = time.monotonic_ns() - before
                now = self.clock_ns()
            if desired != self.cfg:
                self.invalidate("settings_changed")
                if self.settings_path:
                    atomic_json(self.settings_path, desired.to_dict())
                self.cfg = desired
                self.last_owner = 0
            self.last_contact = now
            if self.owner_path and (not self.last_owner or now - self.last_owner >= 250_000_000):
                atomic_json(self.owner_path, {"relay_id": self.relay_id, "at": now, "cfg": self.cfg.to_dict()})
                self.last_owner = now
            accepted = self._accept(request.get("result"), now)
            response = {"version": 1, "request_id": request_id, "source_now_ns": now,
                        "wait_ns": pause_ns, "split_feedback": True,
                        "relay_id": self.relay_id, "relay_version": __version__,
                        "cutin_continuity": bool(self.owner_path and self.approved_profile),
                        "settings": self.cfg.to_dict(), "settings_error": None,
                        "accepted": accepted, "pair": None, "sequence": self.sequence,
                        "application": self._receipt(now)}
            if self.latest:
                seq, pair, packed, token = self.latest
                try:
                    validate_pair(pair, now, self.cfg)
                    if seq > request.get("after_sequence", 0):
                        response["pair"] = ({"model": packed["model"], "early_token": token}
                                            if token and token == request.get("early_token") else packed)
                        self.issued[seq] = pair
                        while len(self.issued) > 4:
                            self.issued.popitem(last=False)
                except ValueError:
                    self.invalidate("source_expired")
            if (request.get("prefetch") is True and self.early and response["pair"] is None and
                    self.early["token"] != request.get("early_token") and
                    0 <= now - self.early["cameras"]["road"]["capture_ns"] < 75_000_000 and
                    (not self.latest or self.early["cameras"]["road"]["capture_ns"] > self.latest[1].model.timestamp_ns)):
                response["early"] = self.early
            response["source"] = {
                "reason": self.reason, "pairs": self.sequence, "accepted": self.accepted_count,
                "rejected": self.rejected_count, "accepted_age_ms": self.last_accepted_ms,
                "cameras": {c: f["frame_id"] for c, (_, f) in self.cameras.items()
                            if 0 <= now - f["capture_ns"] <= 500_000_000}}
            return response


def make_server(relay, key, address):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True
        timeout = 2.
        wbufsize = 131072

        def log_message(self, *_):
            pass

        def do_POST(self):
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
            except (ValueError, TypeError, KeyError, OSError, AttributeError):
                self.close_connection = True
                try:
                    self.send_error(400, "Invalid authenticated exchange")
                except OSError:
                    pass

    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 4

        def verify_request(self, request, client_address):
            return self.server_address[0] != "192.168.60.1" or client_address[0] == "192.168.60.2"

    return Server(address, Handler)
