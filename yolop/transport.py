from __future__ import annotations

import http.client
import ipaddress
import secrets
import threading
import time

from .config import Config, N16_NAV, N16_PHASE_LIMIT_NS
from .core import Pipeline
from .protocol import MAX_BODY, atomic_json, decode, encode, signature, unpack_images, unpack_pair, verify
from .sync import SyncError


# Timestamp comparisons use intervals on one device only. Reserve both
# camera launches, then recheck the remaining budget before the second.
GPU_PAIR_NS = 13_000_000
GPU_WIDE_NS = 6_500_000
GPU_WINDOW_NS = 59_000_000


def local_origin(road, source_now, started):
    age = source_now - road.capture_ns
    if not 0 <= age <= 75_000_000:
        return None
    return started - age


def gpu_deadline(pair, source_now, started, origin, priority):
    """Bound the slot between native executions. Never use a predicted model reply."""
    model = pair.model
    anchor = local_origin(pair.road, source_now, started)
    if anchor is None or origin is None:
        return 0
    extra = 0
    if priority is not None:
        if (not isinstance(priority, dict) or priority.get("ready") is not True or
                priority.get("frame_id") != model.model_frame_id or
                priority.get("timestamp_ns") != model.timestamp_ns):
            return 0
        extra = priority.get("extra_ns")
        if type(extra) is not int or not 0 <= extra <= N16_PHASE_LIMIT_NS:
            return 0
    # Both requests started before the relay timestamped its reply. The
    # tighter lower bound limits how late a long USB transfer can run.
    window = GPU_WINDOW_NS + extra if model.model_id == N16_NAV else 50_000_000
    return max(origin, anchor) + window


def notice_deadline(reply, frames, expected_token, epoch, started, origin):
    """Allow inference only for the exact images already matched on C3X."""
    if (not expected_token or not frames or reply.get("launch_notice") != expected_token or
            reply.get("epoch") != epoch or reply.get("model_id") != N16_NAV or
            reply.get("frame_id") != frames["road"].frame_id or
            reply.get("wide_id") != frames["wide"].frame_id or
            reply.get("timestamp_ns") != frames["road"].capture_ns):
        return 0
    anchor = local_origin(frames["road"], reply["source_now_ns"], started)
    extra = reply.get("extra_ns")
    if anchor is None or origin is None or type(extra) is not int or not 0 <= extra <= N16_PHASE_LIMIT_NS:
        return 0
    return max(anchor, origin) + GPU_WINDOW_NS + extra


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
                 wait=False, result_only=False, relay_id=None, launch_notice=False, priority_epoch=None):
        request_id = secrets.token_hex(16)
        body = encode({"version": 1, "request_id": request_id, "after_sequence": after_sequence,
                       "settings": settings.to_dict(), "result": result,
                       "prefetch": prefetch, "early_token": early_token, "relay_id": relay_id,
                       "launch_notice": launch_notice, "priority_epoch": priority_epoch,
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
        self.gpu_skipped = 0
        self.launch = None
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
            self.launch = None
            self.reset_generation += 1
            self.incoming.clear()
            self.outgoing.clear()
            self.preview.clear()
            self.viewer.update(settings_pending=True, desired_settings=desired.to_dict(), application=None)
            return desired.to_dict()

    def receive_loop(self):
        sequence, pending, relay_id = 0, None, None
        priority_epoch = None
        early_token, images, interval = None, None, .005
        want_notice, origin = False, None
        while not self.stop.is_set():
            try:
                if not self.split:
                    pending = self.outgoing.take(interval)
                desired = self.desired
                requested, want_notice = want_notice and early_token is not None, False
                response, started = self.client.exchange(sequence, desired, pending, prefetch=True, early_token=early_token,
                                                        wait=self.split, relay_id=relay_id, launch_notice=requested,
                                                        priority_epoch=priority_epoch)
                waited = response.get("wait_ns", 0)
                if type(waited) is not int or not 0 <= waited <= time.monotonic_ns() - started:
                    raise ValueError("invalid source wait")
                started += waited
                pending = None  # A failed/stale request is never replayed as a fresh result.
                if desired != self.desired:
                    early_token, images = None, None
                    continue
                if response.get("relay_id") != relay_id:
                    self.launch = None
                    relay_id, sequence = response.get("relay_id"), 0
                    priority_epoch = None
                    self.reset_generation += 1
                    self.preview.clear()
                    self.incoming.clear()
                    self.outgoing.clear()
                    early_token, images = None, None
                if "launch_notice" in response:
                    if not requested or images is None or priority_epoch is None:
                        raise ValueError("unexpected launch notice")
                    due = notice_deadline(response, images, early_token, priority_epoch, started, origin)
                    if due and self.active == desired:
                        self.launch = (images, self.reset_generation, due)
                        self.ready.set()
                    continue
                self.split = response.get("split_feedback") is True
                self.relay_id = relay_id
                settings = Config(**response["settings"])
                self.active = settings
                source = response.get("source") or {}
                priority = source.get("priority")
                paused = False
                if priority is not None:
                    if not isinstance(priority, dict) or type(priority.get("epoch")) is not int:
                        raise ValueError("invalid drive priority")
                    paused = priority.get("ready") is not True
                    if priority_epoch != priority["epoch"]:
                        self.launch = None
                        priority_epoch = priority["epoch"]
                        self.reset_generation += 1
                        self.incoming.clear()
                        self.outgoing.clear()
                        self.preview.clear()
                        early_token, images = None, None
                        self.ready.set()
                interval = .002 if source.get("cameras") or response.get("pair") else .15
                self.viewer.update(connected=True, heartbeat=time.monotonic(), settings=settings.to_dict(),
                                   source=source, error=None, relay_version=response.get("relay_version"),
                                   prefetched_frames=getattr(self.perception, "cache_hits", 0) // 2,
                                   settings_pending=settings != self.desired, settings_error=response.get("settings_error"),
                                   application=response.get("application"), roundtrip_ms=(time.monotonic_ns() - started) / 1e6)
                if paused:
                    self.viewer.update(hold="drive_priority", application=None, control_requested=False)
                    continue
                if response.get("early"):
                    early = response["early"]
                    images = unpack_images(early["session"], early["cameras"])
                    early_token = early["token"]
                    origin = local_origin(images["road"], response["source_now_ns"], started)
                    self.launch = None
                    want_notice = self.split and priority is not None and settings == desired
                    self.preview.put((images, settings, self.reset_generation, origin))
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
                        # The two exact IDs can differ, so some models only
                        # provide complete images after publishing the pair.
                        frames = {"road": pair.road, "wide": pair.wide}
                        origin = local_origin(pair.road, response["source_now_ns"], started)
                        self.preview.put((frames, settings, self.reset_generation, origin))
                    # An older C3X cannot independently replay a single-sensor request.
                    continuity = response.get("cutin_continuity") is True
                    self.incoming.put((pair, response["source_now_ns"], started, sequence, settings,
                                       self.reset_generation, continuity, priority))
                    self.ready.set()
            except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException) as e:
                pending, sequence = None, 0
                self.launch = None
                priority_epoch = None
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

    def _preview_current(self, frames, cfg, generation, origin, *, wide=False, complete=None):
        # The CPU may prepare pixels early. Neither GPU launch is speculative.
        def launch_deadline():
            notice = self.launch
            return notice[2] if notice and notice[0] is frames and notice[1] == generation else 0

        if complete is None and not wide and not launch_deadline() and not self.ready.is_set():
            self.ready.wait(.060)
        if self.stop.is_set() or generation != self.reset_generation or cfg != self.active or cfg != self.desired:
            return False
        with self.incoming.condition:
            if complete is not None and self.incoming.item is not None:
                return False
            latest = complete if complete is not None else self.incoming.item
            reserve = GPU_WIDE_NS if wide else GPU_PAIR_NS
            if latest is None:
                # The small notice can start only the road image. A slow or
                # lost full-model reply cancels the wide image and all output.
                return not wide and time.monotonic_ns() + reserve <= launch_deadline()
            pair, source_now, started, _, settings, epoch, _, priority = latest
            if (pair.road is not frames["road"] or pair.wide is not frames["wide"] or
                    generation != epoch or cfg != settings):
                return False
            deadline = gpu_deadline(pair, source_now, started, origin, priority)
            return time.monotonic_ns() + reserve <= deadline

    def _prepare(self, entry, complete=None):
        frames, cfg, gen, origin = entry
        if gen != self.reset_generation or cfg != self.active or cfg != self.desired:
            return

        def current(wide=False):
            return self._preview_current(frames, cfg, gen, origin, wide=wide, complete=complete)

        if complete is not None and not current():
            return
        self.perception.cfg = cfg
        try:
            self.perception.prefetch(frames, current, before_wide=lambda: current(wide=True))
        except (ValueError, RuntimeError) as exc:
            self.viewer.update(hold=str(exc)[:150], control_requested=False)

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
                if epoch == generation and road is pair.road and frames["wide"] is pair.wide:
                    return entry

    def run(self):
        self.perception.require_prepared = True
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
                        self._prepare(early)
                    continue
                pair, source_now, started, sequence, settings, current_generation, continuity, _ = item
                if current_generation != self.reset_generation or settings != self.desired:
                    continue
                unconsumed = self._retire_preview(pair, current_generation)
                if unconsumed is not None:
                    self._prepare(unconsumed, item)
                if not self.perception.prepared(pair):
                    self.gpu_skipped += 1
                    self.viewer.update(hold="gpu_budget", gpu_skipped=self.gpu_skipped,
                                       control_requested=False, application=None)
                    continue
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
