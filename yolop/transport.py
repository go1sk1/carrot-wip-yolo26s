from __future__ import annotations

import http.client
import ipaddress
import secrets
import threading
import time

from .config import Config
from .core import Pipeline
from .protocol import MAX_BODY, atomic_json, decode, encode, signature, unpack_images, unpack_pair, verify


class LatestSlot:
    def __init__(self):
        self.condition, self.item = threading.Condition(), None
        self.replaced = 0

    def put(self, item):
        with self.condition:
            if self.item is not None:
                self.replaced += 1
            self.item = item
            self.condition.notify()

    def take(self, timeout=.1):
        with self.condition:
            if self.item is None:
                self.condition.wait(timeout)
            item, self.item = self.item, None
            return item

    def clear(self):
        with self.condition:
            self.item = None


class Client:
    def __init__(self, host, port, key):
        if not ipaddress.ip_address(host).is_private:
            raise ValueError("comma address must be private")
        self.host, self.port, self.key = host, port, key
        self.connection = None

    def exchange(self, after_sequence, settings, result=None, *, prefetch=False, early_token=None,
                 wait=False, result_only=False, relay_id=None):
        request_id = secrets.token_hex(16)
        body = encode({"version": 1, "request_id": request_id, "after_sequence": after_sequence,
                       "settings": settings.to_dict(), "result": result,
                       "prefetch": prefetch, "early_token": early_token, "relay_id": relay_id,
                       "wait": wait, "result_only": result_only})
        if self.connection is None:
            self.connection = http.client.HTTPConnection(self.host, self.port, timeout=.25)
        start = time.monotonic_ns()
        try:
            self.connection.request("POST", "/exchange", body,
                                    {"Content-Type": "application/json", "X-Yolop-MAC": signature(self.key, body)})
            response = self.connection.getresponse()
            value = response.read(MAX_BODY + 1)
            if response.status != 200:
                raise ValueError("comma HTTP status " + str(response.status))
            verify(self.key, value, response.getheader("X-Yolop-MAC"))
            result = decode(value)
            if result.get("request_id") != request_id or result.get("version") != 1:
                raise ValueError("reply binding mismatch")
            return result, start
        except Exception:
            self.close()
            raise

    def close(self):
        if self.connection:
            self.connection.close()
            self.connection = None


class Worker:
    def __init__(self, cfg, perception, client, viewer, settings_path=None):
        self.desired, self.active = cfg, cfg
        self.perception, self.client, self.viewer = perception, client, viewer
        self.incoming, self.outgoing = LatestSlot(), LatestSlot()
        self.preview = LatestSlot()
        self.settings_path = settings_path
        self.settings_lock = threading.Lock()
        self.stop = threading.Event()
        self.reset_generation = 0
        self.thread = None
        self.return_thread = None
        self.relay_id = None
        self.split = False
        self.ready = threading.Event()
        self.viewer.set_config = self.configure

    def configure(self, changes):
        allowed = {"control_enabled", "cutin_enabled", "turn_enabled", "max_cutin_speed_kph"}
        if not isinstance(changes, dict) or not set(changes) <= allowed:
            raise ValueError("unsupported setting")
        with self.settings_lock:
            desired = Config(**{**self.desired.to_dict(), **changes})
            if self.settings_path:
                atomic_json(self.settings_path, desired.to_dict())
            self.desired = desired
            self.reset_generation += 1
            self.incoming.clear()
            self.outgoing.clear()
            self.preview.clear()
            self.viewer.update(settings_pending=True, desired_settings=desired.to_dict(), application=None)
            return desired.to_dict()

    def receive_loop(self):
        sequence, pending, relay_id = 0, None, None
        early_token, images, interval = None, None, .005
        while not self.stop.is_set():
            try:
                if not self.split:
                    pending = self.outgoing.take(interval)
                desired = self.desired
                response, started = self.client.exchange(sequence, desired, pending, prefetch=True, early_token=early_token,
                                                        wait=self.split, relay_id=relay_id)
                waited = response.get("wait_ns", 0)
                if type(waited) is not int or not 0 <= waited <= time.monotonic_ns() - started:
                    raise ValueError("invalid source wait")
                started += waited
                pending = None  # A failed/stale request is never replayed as a fresh result.
                if desired != self.desired:
                    early_token, images = None, None
                    continue
                if response.get("relay_id") != relay_id:
                    relay_id, sequence = response.get("relay_id"), 0
                    self.reset_generation += 1
                    self.preview.clear()
                    self.incoming.clear()
                    self.outgoing.clear()
                    early_token, images = None, None
                self.split = response.get("split_feedback") is True
                self.relay_id = relay_id
                settings = Config(**response["settings"])
                self.active = settings
                source = response.get("source") or {}
                interval = .002 if source.get("cameras") or response.get("pair") else .15
                self.viewer.update(connected=True, heartbeat=time.monotonic(), settings=settings.to_dict(),
                                   source=source, error=None, relay_version=response.get("relay_version"),
                                   prefetched_frames=getattr(self.perception, "cache_hits", 0) // 2,
                                   settings_pending=settings != self.desired, settings_error=response.get("settings_error"),
                                   application=response.get("application"), roundtrip_ms=(time.monotonic_ns() - started) / 1e6)
                if response.get("early"):
                    early = response["early"]
                    images = unpack_images(early["session"], early["cameras"])
                    early_token = early["token"]
                    self.preview.put((images, settings, self.reset_generation))
                    self.ready.set()
                if response.get("pair") is not None:
                    sequence = response["sequence"]
                    payload = response["pair"]
                    if "early_token" in payload:
                        if images is None or payload["early_token"] != early_token:
                            raise ValueError("unknown_camera_prefetch")
                        pair = unpack_pair(payload, images)
                    else:
                        pair = unpack_pair(payload)
                    # An older C3X cannot independently replay a single-sensor request.
                    continuity = response.get("cutin_continuity") is True
                    self.incoming.put((pair, response["source_now_ns"], started, sequence, settings,
                                       self.reset_generation, continuity))
                    self.ready.set()
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                pending, sequence = None, 0
                early_token, images = None, None
                self.reset_generation += 1
                self.incoming.clear()
                self.outgoing.clear()
                self.preview.clear()
                self.viewer.update(connected=False, hold="comma_disconnected", error=str(e)[:150], application=None)
                self.stop.wait(.2)

    def feedback_loop(self):
        # A pending input read must not delay a completed result by another
        # network round trip. Never retry a result across an epoch or setting.
        client = type(self.client)(self.client.host, self.client.port, self.client.key)
        try:
            while not self.stop.is_set():
                if not self.split:
                    self.stop.wait(.02)
                    continue
                item = self.outgoing.take(.05)
                if not isinstance(item, tuple):
                    continue
                result, epoch, settings, relay = item
                if epoch != self.reset_generation or settings != self.desired or relay != self.relay_id:
                    continue
                try:
                    ack, started = client.exchange(0, settings, result, result_only=True, relay_id=relay)
                    self.viewer.update(feedback_accepted=bool(ack.get("accepted")),
                                       feedback_roundtrip_ms=(time.monotonic_ns() - started) / 1e6)
                except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
                    self.viewer.update(feedback_accepted=False)
        finally:
            client.close()

    def run(self):
        self.thread = threading.Thread(target=self.receive_loop, daemon=True)
        self.return_thread = threading.Thread(target=self.feedback_loop, daemon=True)
        self.return_thread.start()
        self.thread.start()
        pipeline, previous_cfg, generation, report, reported = None, None, -1, {}, 0.
        try:
            while not self.stop.is_set():
                self.ready.wait(.1)
                self.ready.clear()
                item = self.incoming.take(0)
                if item is None:
                    early = self.preview.take(0)
                    if early is not None:
                        frames, cfg, gen = early
                        if gen == self.reset_generation and cfg == self.active:
                            self.perception.cfg = cfg
                            try:
                                self.perception.prefetch(frames)
                            except (ValueError, RuntimeError) as exc:
                                self.viewer.update(hold=str(exc)[:150], control_requested=False)
                    continue
                pair, source_now, started, sequence, settings, current_generation, continuity = item
                if current_generation != self.reset_generation or settings != self.desired:
                    continue
                self.preview.clear()
                if (settings != previous_cfg or current_generation != generation or
                        pipeline.control_cutin.continuity != continuity):
                    self.perception.cfg = settings
                    pipeline = Pipeline(settings, self.perception, continuity=continuity)
                    previous_cfg, generation = settings, current_generation
                try:
                    result, observations = pipeline.process(pair, source_now, lambda: time.monotonic_ns() - started)
                    if current_generation != self.reset_generation or settings != self.active:
                        continue
                    result["sequence"] = sequence
                    prep = getattr(self.perception, "last_preparation", None)
                    if prep and prep[0] is pair.road and prep[1] is pair.wide:
                        result["prefetch_ms"] = prep[2]
                        result["processing_ms"] += prep[2]
                    self.outgoing.put((result, generation, settings, self.relay_id) if self.split else result)
                    if time.monotonic() - reported > 1.:
                        report = pipeline.profiler.report()
                        reported = time.monotonic()
                    self.viewer.observation(pair, result, observations, report)
                except (ValueError, RuntimeError) as e:
                    pipeline.reset()
                    self.viewer.update(hold=str(e)[:150], control_requested=False)
        finally:
            self.stop.set()
            self.thread.join(timeout=1)
            self.return_thread.join(timeout=1)
            self.client.close()

