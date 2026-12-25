from __future__ import annotations

import http.client
import ipaddress
import secrets
import threading
import time

from .config import Config, N16_NAV
from .core import Pipeline
from .protocol import MAX_BODY, atomic_json, decode, encode, signature, unpack_images, unpack_pair, verify
from .sync import SyncError


# N16 Nav is served by the same Orin GPU. Identify the model that actually
# produced the pair, never the pending choice in the viewer.
N16_SLOT_NS = 41_000_000


def preview_start(road, source_now, started, received, previous):
    """None requires an exact pair. Compare intervals only within one clock."""
    if previous is None:
        return None
    model_id, stamp, release_age = previous
    if model_id != N16_NAV:
        return started
    age = source_now - road.capture_ns
    if not (45_000_000 <= road.capture_ns - stamp <= 55_000_000 and
            0 < release_age < 53_000_000 and 0 <= age < 16_000_000):
        return None
    # The local receive time limits how far an unusually slow request
    # can move the estimated start into the native model's GPU work.
    slot = max(N16_SLOT_NS, min(47_000_000, release_age - 1_500_000))
    return max(started + slot - age, received + 21_000_000)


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
        self.last_reply = 0

    def exchange(self, after_sequence, settings, result=None, *, prefetch=False, early_token=None,
                 wait=False, result_only=False, relay_id=None):
        request_id = secrets.token_hex(16)
        body = encode({"version": 1, "request_id": request_id, "after_sequence": after_sequence,
                       "settings": settings.to_dict(), "result": result,
                       "prefetch": prefetch, "early_token": early_token, "relay_id": relay_id,
                       "wait": wait, "result_only": result_only})
        # The relay closes idle connections after 2 s. Open a new one
        # before the first result after a pause, without retrying a command.
        if self.connection is not None and time.monotonic_ns()-self.last_reply > 1_500_000_000:
            self.close()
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
            self.last_reply = time.monotonic_ns()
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
        previous_model = None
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
                    previous_model = None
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
                    start_at = preview_start(images["road"], response["source_now_ns"], started,
                                             time.monotonic_ns(), previous_model)
                    self.preview.put((images, settings, self.reset_generation, start_at))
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
                    previous_model = (pair.model.model_id, pair.model.timestamp_ns,
                                      response["source_now_ns"]-pair.model.timestamp_ns)
                    # An older C3X cannot independently replay a single-sensor request.
                    continuity = response.get("cutin_continuity") is True
                    self.incoming.put((pair, response["source_now_ns"], started, sequence, settings,
                                       self.reset_generation, continuity))
                    self.ready.set()
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                pending, sequence = None, 0
                previous_model = None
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

    def _preview_current(self, frames, cfg, generation, start_at):
        # Preprocess while N16 is running. Its reply can wake us early.
        # Only this inference worker waits, never the receiver or the planner.
        remaining = .060 if start_at is None else (start_at - time.monotonic_ns()) / 1e9
        if remaining > 0:
            self.ready.wait(remaining)
        if self.stop.is_set() or generation != self.reset_generation or cfg != self.active:
            return False
        with self.incoming.condition:
            latest = self.incoming.item
            if latest is not None:
                return latest[0].road is frames["road"] and latest[0].wide is frames["wide"]
        return start_at is not None and not self.ready.is_set()

    def _retire_preview(self, pair, generation):
        # The receiver may already have delivered the next images while
        # this pair was on the GPU. Keep them and re-arm the shared wakeup.
        with self.preview.condition:
            entry = self.preview.item
            if entry is None:
                return
            frames, _, epoch, _ = entry
            road = frames["road"]
            if (epoch > generation or
                    (epoch == generation and road.session == pair.road.session and
                     road.capture_ns > pair.road.capture_ns)):
                self.ready.set()
            else:
                self.preview.item = None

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
                        frames, cfg, gen, start_at = early
                        if gen == self.reset_generation and cfg == self.active:
                            self.perception.cfg = cfg
                            try:
                                self.perception.prefetch(frames, lambda: self._preview_current(frames, cfg, gen, start_at))
                            except (ValueError, RuntimeError) as exc:
                                self.viewer.update(hold=str(exc)[:150], control_requested=False)
                    continue
                pair, source_now, started, sequence, settings, current_generation, continuity = item
                if current_generation != self.reset_generation or settings != self.desired:
                    continue
                self._retire_preview(pair, current_generation)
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
                    # Drop motion history even for one late packet. Only the
                    # independent, time-bounded geometry can survive this gap.
                    pipeline.reset(keep_alignment=isinstance(e, SyncError) and str(e) == "source_expired")
                    self.viewer.update(hold=str(e)[:150], control_requested=False)
        finally:
            self.stop.set()
            self.thread.join(timeout=1)
            self.return_thread.join(timeout=1)
            self.client.close()

