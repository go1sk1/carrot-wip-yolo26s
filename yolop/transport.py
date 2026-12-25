from __future__ import annotations

import http.client
import ipaddress
import secrets
import threading
import time

from .config import Config
from .core import Pipeline
from .protocol import MAX_BODY, decode, encode, signature, unpack_pair, verify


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

    def exchange(self, after_sequence, settings, result=None):
        request_id = secrets.token_hex(16)
        body = encode({"version": 1, "request_id": request_id, "after_sequence": after_sequence,
                       "settings": settings.to_dict(), "result": result})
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
    def __init__(self, cfg, perception, client, viewer):
        self.desired, self.active = cfg, cfg
        self.perception, self.client, self.viewer = perception, client, viewer
        self.incoming, self.outgoing = LatestSlot(), LatestSlot()
        self.stop = threading.Event()
        self.reset_generation = 0
        self.thread = None
        self.viewer.set_config = self.configure

    def configure(self, changes):
        allowed = {"control_enabled", "cutin_enabled", "turn_enabled", "max_cutin_speed_kph"}
        if not isinstance(changes, dict) or not set(changes) <= allowed:
            raise ValueError("unsupported setting")
        self.desired = Config(**{**self.desired.to_dict(), **changes})
        self.viewer.update(settings_pending=True, desired_settings=self.desired.to_dict())
        return self.desired.to_dict()

    def receive_loop(self):
        sequence, pending, relay_id = 0, None, None
        while not self.stop.is_set():
            try:
                newest = self.outgoing.take(.005)
                if newest is not None:
                    pending = newest
                response, started = self.client.exchange(sequence, self.desired, pending)
                pending = None  # A failed/stale request is never replayed as a fresh result.
                if response.get("relay_id") != relay_id:
                    relay_id, sequence = response.get("relay_id"), 0
                    self.reset_generation += 1
                settings = Config(**response["settings"])
                self.active = settings
                self.viewer.update(connected=True, heartbeat=time.monotonic(), settings=settings.to_dict(),
                                   settings_pending=settings != self.desired, settings_error=response.get("settings_error"),
                                   application=response.get("application"), roundtrip_ms=(time.monotonic_ns() - started) / 1e6)
                if response.get("pair") is not None:
                    sequence = response["sequence"]
                    pair = unpack_pair(response["pair"])
                    self.incoming.put((pair, response["source_now_ns"], started, sequence, settings, self.reset_generation))
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                pending, sequence = None, 0
                self.reset_generation += 1
                self.incoming.clear()
                self.outgoing.clear()
                self.viewer.update(connected=False, hold="comma_disconnected", error=str(e)[:150], application=None)
                self.stop.wait(.2)

    def run(self):
        self.thread = threading.Thread(target=self.receive_loop, daemon=True)
        self.thread.start()
        pipeline, previous_cfg, generation = None, None, -1
        try:
            while not self.stop.is_set():
                item = self.incoming.take()
                if item is None:
                    continue
                pair, source_now, started, sequence, settings, current_generation = item
                if current_generation != self.reset_generation:
                    continue
                if settings != previous_cfg or current_generation != generation:
                    self.perception.cfg = settings
                    pipeline = Pipeline(settings, self.perception)
                    previous_cfg, generation = settings, current_generation
                try:
                    result, observations = pipeline.process(pair, source_now, lambda: time.monotonic_ns() - started)
                    if current_generation != self.reset_generation or settings != self.active:
                        continue
                    result["sequence"] = sequence
                    self.outgoing.put(result)
                    self.viewer.observation(pair, result, observations, pipeline.profiler.report())
                except (ValueError, RuntimeError) as e:
                    pipeline.reset()
                    self.viewer.update(hold=str(e)[:150], control_requested=False)
        finally:
            self.stop.set()
            self.thread.join(timeout=1)
            self.client.close()

