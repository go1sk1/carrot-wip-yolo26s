from __future__ import annotations

import math
import secrets
import statistics
import threading
import time
from collections import OrderedDict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__
from .config import Config, DRIVE_BUSY_S, DRIVE_PUBLISH_NS, DRIVE_SILENCE_NS, N16_NAV, N16_PHASE_LIMIT_NS, WIRE_VERSION
from .consumer import validate_result
from .wide_pose import approved_wide, live_projection
from .planning import MODES, candidate_hold, limits
from .protocol import MAX_BODY, atomic_json, decode, encode, pack_camera, pack_model, pack_pair, signature, source_clock_ns, verify
from .sync import validate_pair


def matches_images(pair, early):
    if not early or pair.model.session != early["session"]:
        return False
    item = early["cameras"]["wide"]
    return pair.wide.frame_id == item["frame_id"] and pair.wide.capture_ns == item["capture_ns"]


class DrivePriority:
    """Live-only admission for auxiliary work. Owned by the relay lock."""

    def __init__(self):
        self.reason = "waiting_model"
        self.last_pause = None
        self.streak, self.required = 0, 5
        self.last = self.last_seen = self.frame_id = 0
        self.model = None
        self.epoch = self.held = 0
        self.offsets = deque(maxlen=6)
        self.extra_ns = 0
        self.capture_phases = deque(maxlen=6)
        self.phase_held = False
        self.phase_skips = 0

    def stop(self, reason, required=10):
        if self.reason is None:
            self.epoch += 1
            self.last_pause = reason
        self.reason = reason
        self.streak = 0
        self.required = required
        self.offsets.clear()
        self.extra_ns = 0
        self.capture_phases.clear()
        self.phase_held = False

    def ready(self, now):
        return self.reason is None and 0 <= now - self.last_seen < DRIVE_SILENCE_NS

    def _check_capture_phase(self, stamp, fid, model):
        # At 20 Hz a late capture can be followed by a compressed interval.
        # Use only actual N16 capture timestamps, never USB arrival times.
        if model != N16_NAV or (self.reason is not None and not self.streak):
            self.capture_phases.clear()
            self.phase_held = False
            return
        phase = stamp - fid * 50_000_000
        late = (self.reason is None and len(self.capture_phases) >= 3 and
                phase - min(self.capture_phases) >= 6_000_000)
        if late and self.phase_held:
            # Rebuild a baseline after two skips, including this sample.
            self.capture_phases.clear()
        self.capture_phases.append(phase)
        self.phase_held = late
        if late:
            self.phase_skips += 1

    def observe(self, md, now, health=None, produced_ns=0):
        try:
            stamp, fid = int(md.timestampEof), int(md.frameId)
            model = str(md.meta.cutinModelSha256)
            duration = float(md.modelExecutionTime) * 1e3
            consecutive = (not self.last or
                           (self.model == model and fid == self.frame_id + 1 and
                            38_000_000 <= stamp - self.last <= 62_000_000))
            stale = bool(self.last_seen and not 0 <= now - self.last_seen < DRIVE_SILENCE_NS)
            self.last, self.frame_id, self.model, self.last_seen = stamp, fid, model, now
            if health:
                self.stop(health)
            elif (len(model) != 64 or any(c not in "0123456789abcdef" for c in model) or
                  not 0. < duration < DRIVE_BUSY_S * 1e3 or not 0 <= now - stamp < 53_000_000):
                self.stop("model_busy")
            elif produced_ns != 0 and (type(produced_ns) is not int or produced_ns > now or
                    not 0 <= produced_ns - stamp < DRIVE_PUBLISH_NS):
                # Include camera-to-start backlog even when inference alone
                # is below budget. USB receive time is not a model timestamp.
                self.stop("model_busy")
            elif not consecutive or md.frameAge != 0 or not 0 <= md.frameDropPerc < 1:
                self.stop("model_gap")
            elif stale:
                self.stop("model_stale")
            elif self.reason is not None:
                self.streak = self.streak + 1 if duration < 42. and now - stamp < 50_000_000 else 0
                if self.streak >= self.required:
                    self.reason = None
            self._check_capture_phase(stamp, fid, model)
            if self.reason is None or self.streak:
                # This fork timestamps modelV2 immediately after inference.
                # Receive delay must never extend the GPU slot. Account only
                # for a persistent offset observed on six consecutive frames.
                offset = 0
                if model == N16_NAV and type(produced_ns) is int and stamp <= produced_ns <= now:
                    offset = max(0, produced_ns - stamp - int(duration * 1e6) - 200_000)
                self.offsets.append(min(N16_PHASE_LIMIT_NS, offset))
                if self.reason is None and len(self.offsets) == self.offsets.maxlen:
                    self.extra_ns = min(self.offsets)
            else:
                self.offsets.clear()
        except (AttributeError, TypeError, ValueError, OverflowError):
            self.stop("model_invalid")
        if self.reason is not None or self.phase_held:
            self.held += 1
        return self.reason is None

    def report(self, now):
        return dict(ready=self.ready(now), reason=self.reason or (None if self.ready(now) else "model_stale"),
                    streak=self.streak, required=self.required, held=self.held, epoch=self.epoch,
                    frame_id=self.frame_id, timestamp_ns=self.last, extra_ns=self.extra_ns,
                    phase_held=self.phase_held, phase_skips=self.phase_skips, last_pause=self.last_pause)


class Relay:
    def __init__(self, cfg, result_path, settings_path=None, clock_ns=source_clock_ns, application_path=None,
                 owner_path=None, approved_profile=None):
        self.cfg, self.path, self.clock_ns = cfg, Path(result_path), clock_ns
        self.settings_path = Path(settings_path) if settings_path else None
        self.application_path = Path(application_path) if application_path else None
        self.owner_path = Path(owner_path) if owner_path else None
        self.approved_profile = approved_profile
        self.lock = threading.RLock()
        self.priority = None
        self.arrival = threading.Condition(self.lock)
        self.latest = None
        self.awaiting_receipt = None
        self.sequence = 0
        self.issued = OrderedDict()
        self.requests = OrderedDict()
        self.relay_id = secrets.token_hex(16)
        self.last_contact = self.last_owner = 0
        self.reason = "waiting_model"
        self.cameras, self.early = {}, None
        self.accepted_count = self.rejected_count = 0
        self.last_accepted_ms = None
        self.profile_camera = approved_wide(approved_profile or {})
        self.previous_turn = None
        self.trace_enabled = False
        self.last_trace_ns = 0
        self.motion = deque(maxlen=40)
        self.motion_errors = 0
        self.audit_candidates = OrderedDict()
        self.model_times = deque(maxlen=200)
        self.publish_times = deque(maxlen=200)
        self.model_publications = OrderedDict()
        self.result_arrivals = OrderedDict()
        self.plan_checks = deque(maxlen=200)
        self.last_plan_stamp = 0
        self.last_model_stamp = self.last_result_stamp = 0
        self.timing_model = None
        self.timing_report = None

    def enable_drive_priority(self):
        with self.lock:
            self.priority = DrivePriority()
            self._pause_auxiliary()

    def _pause_auxiliary(self):
        self.cameras.clear()
        self.early = None
        self.invalidate("drive_priority")
        self.arrival.notify_all()

    def allow_camera(self):
        with self.lock:
            return self.priority is None or self.priority.ready(self.clock_ns())

    def observe_drive(self, md, now, health=None, produced_ns=0):
        with self.lock:
            if self.priority is None:
                return True
            if self.priority.observe(md, now, health, produced_ns):
                if self.latest and self.latest[1].model.timestamp_ns < self.priority.last:
                    # The planner cannot consume a previous-frame packet.
                    # Retire it before packing the new model so a missing
                    # reply costs only a file check on the native path.
                    if self.last_result_stamp == self.latest[1].model.timestamp_ns:
                        self.path.unlink(missing_ok=True)
                    if self.early and self.early["token"] == self.latest[3]:
                        self.early = None
                    self.latest = None
                    self.issued.clear()
                return True
            if self.latest or self.early or self.cameras or self.reason != "drive_priority":
                self._pause_auxiliary()
            return False

    def pause_drive(self, reason):
        with self.lock:
            if self.priority is not None:
                self.priority.stop(reason)
                if self.latest or self.early or self.cameras or self.reason != "drive_priority":
                    self._pause_auxiliary()

    def record_motion(self, sample):
        with self.lock:
            if self.motion and sample["timestamp_ns"] <= self.motion[-1]["timestamp_ns"]:
                return
            priority = self.priority
            current = ((priority.reason or ("gpu_budget" if priority.phase_held else None))
                       if priority is not None else None)
            self.motion.append(dict(sample, priority=sample.get("priority", current)))

    def _trace(self, after, now):
        # Diagnostic only. A planner receipt can arrive after the model
        # that it belongs to has been retired from the live viewer.
        recent = []
        for sample in reversed(self.motion):
            if sample["timestamp_ns"] <= after or now-sample["timestamp_ns"] > 2_000_000_000:
                break
            recent.append(sample)
            if len(recent) >= 12:
                break
        report = dict(samples=recent[::-1], errors=self.motion_errors)
        if not self.application_path or not self.audit_candidates:
            return report
        for token, suffix, stage, applied in (
                ("receipt", "application", "lateralPlan", True),
                ("veto", "hold", "lateralHold", False)):
            try:
                path = self.application_path.with_name("yolop-lateral-" + suffix + ".json")
                with path.open("rb") as handle:
                    app = decode(handle.read(4097))
                seq = app["candidate_sequence"]
                if type(seq) is not int or type(app["timestamp_ns"]) is not int:
                    continue
                identity = self.audit_candidates.get(seq)
                if (not identity or app.get("relay_id") != self.relay_id or app["stage"] != stage or
                        app["lateral_applied"] is not applied or app["longitudinal_applied"] is not False or
                        type(app["always_lateral"]) is not bool or
                        (app["session"], app["model_id"], app["model_frame_id"], app["source_timestamp_ns"],
                         app["always_lateral"], app["mode"]) != identity or
                        not identity[3] <= app["timestamp_ns"] <= now or now-identity[3] > 2_000_000_000):
                    continue
                fields = ("session", "model_id", "model_frame_id", "source_timestamp_ns", "candidate_sequence",
                          "timestamp_ns", "always_lateral", "mode", "stage")
                if not applied:
                    if app["hold"] not in ("response_mismatch", "response_unavailable", "native_bounds",
                                           "vehicle_intervention", "vehicle_inconsistent", "turn_evaluation"):
                        continue
                    fields += ("hold",)
                report[token] = {k: app[k] for k in fields}
            except (OSError, ValueError, KeyError, TypeError, OverflowError):
                pass
        return report

    def record_timing(self, md, now, published_ns=0):
        """Observe native timing before the model health gate, including overruns."""
        try:
            stamp = int(md.timestampEof)
            seconds = float(md.modelExecutionTime)
            identity = str(md.meta.cutinModelSha256)
        except (AttributeError, TypeError, ValueError, OverflowError):
            return
        if (len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity) or
                not math.isfinite(seconds) or seconds <= 0 or not 0 <= now-stamp < 1_000_000_000):
            return
        with self.lock:
            if identity != self.timing_model or stamp-self.last_model_stamp > 1_000_000_000:
                self.model_times.clear()
                self.publish_times.clear()
                self.model_publications.clear()
                self.result_arrivals.clear()
                self.plan_checks.clear()
                self.last_plan_stamp = 0
                self.timing_model = identity
                self.last_model_stamp = 0
                self.last_result_stamp = 0
            if stamp <= self.last_model_stamp:
                return
            self.last_model_stamp = stamp
            if stamp <= published_ns <= now:
                self.model_publications[published_ns] = stamp
                if len(self.model_publications) > 32:
                    self.model_publications.popitem(last=False)
            self.publish_times.append(published_ns-stamp if stamp <= published_ns <= now else None)
            self.model_times.append(seconds*1000)
            values = sorted(self.model_times)
            self.timing_report = dict(model="N16 Nav" if identity == N16_NAV else identity[:8],
                                      samples=len(values), overrun=sum(x >= 50. for x in values),
                                      median_ms=statistics.median(values),
                                      p95_ms=values[math.ceil(len(values)*.95)-1])
            measured = sorted(t for t in self.publish_times if t is not None)
            if measured:
                self.timing_report.update(publications=len(measured),
                    publication_overrun=sum(t>=DRIVE_PUBLISH_NS for t in measured),
                    publication_p95_ms=round(measured[math.ceil(len(measured)*.95)-1]*1.e-6,3))

    def record_plan(self, model_ns, plan_ns, now):
        """Read-only comparison with published plans. Arrival does not imply use."""
        with self.lock:
            stamp = self.model_publications.get(model_ns)
            if (stamp is None or plan_ns <= self.last_plan_stamp or
                    not model_ns <= plan_ns <= now or now-stamp >= 1_000_000_000):
                return
            arrival = self.result_arrivals.get(stamp)
            self.plan_checks.append(arrival is not None and arrival <= plan_ns)
            self.last_plan_stamp = plan_ns

    def _plan_timing(self, now):
        if not self.plan_checks or not 0 <= now-self.last_plan_stamp < 1_000_000_000:
            return None
        return dict(samples=len(self.plan_checks), accepted_by_publication=sum(self.plan_checks))

    def subscribed(self):
        return bool(self.last_contact and 0 <= self.clock_ns() - self.last_contact < 1_000_000_000)

    def standby(self):
        with self.lock:
            if self.reason != "waiting_turn" or self.latest or self.early or self.cameras:
                self.cameras.clear()
                self.early = None
                self.invalidate("waiting_turn")
                self.arrival.notify_all()

    def frame_seen(self, frame):
        if frame.camera != "wide":
            return
        packed = pack_camera(frame)
        with self.lock:
            if not self.allow_camera():
                return
            prev = self.cameras.get("wide")
            if prev and prev[0] == frame.session and prev[1]["capture_ns"] >= frame.capture_ns:
                return
            self.cameras["wide"] = frame.session, packed
            self.early = {"token": secrets.token_hex(12), "session": frame.session, "cameras": {"wide": packed}}
            self.arrival.notify_all()

    def publish(self, pair):
        if not self.allow_camera():
            return
        validate_pair(pair, self.clock_ns(), self.cfg)
        with self.lock:
            early = self.early if matches_images(pair, self.early) else None
        packed = {**pack_model(pair), "cameras": early["cameras"]} if early else pack_pair(pair)
        with self.lock:
            if self.priority is not None and (not self.allow_camera() or
                    (pair.model.model_frame_id, pair.model.timestamp_ns) != (self.priority.frame_id, self.priority.last)):
                return
            if self.priority is not None and self.priority.phase_held:
                # Keep the next camera prefetch alive, but issue no
                # wide turn packet for this model timestamp.
                if matches_images(pair, self.early):
                    self.early = None
                self.invalidate("gpu_budget")
                return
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
            self.previous_turn = None
            self.path.unlink(missing_ok=True)

    def _confirm_turn(self, result, m):
        """Re-count messages that actually arrived on the C3X, including rate."""
        guide, correction = result.get("guide"), result["path_correction"]
        if (result["hold"] not in (None, "confirming_guide", "native_centered") or
                not isinstance(guide, dict) or guide.get("mode") not in MODES or
                candidate_hold(m, self.cfg, result.get("calibrated_projection") is True)):
            self.previous_turn = None
            return False
        profile = self.approved_profile or {}
        camera = self.profile_camera
        if self.owner_path and (camera is None or m.sensor != profile.get("sensor") or
                                live_projection(camera, m) is None or
                                result.get("calibration") != {"wide": camera.revision}):
            raise ValueError("unverified calibration profile")
        mode = guide["mode"]
        _, _, extra, bands, confidence = limits(m, mode)
        if (guide["bands"] < bands or not confidence <= guide["confidence"] <= 1. or
                not 2.6 <= guide["width"] <= 4.25 or not abs(guide["offset"]) <= .7):
            raise ValueError("unverified guide")
        key = (m.session, m.model_id, m.always_lateral, m.direction, mode, m.context)
        count, dt = 1, .05
        previous = [0.] * len(m.path_x)
        if self.previous_turn:
            old, prev, seen, prior, delta = self.previous_turn
            dt = (m.timestamp_ns-prev.timestamp_ns)*1e-9
            if (key == old and m.model_frame_id == prev.model_frame_id+1 and
                    m.wide_frame_id == prev.wide_frame_id+1 and .03 <= dt <= .08 and
                    abs(guide["offset"]-prior["offset"]) <= .16 and abs(guide["width"]-prior["width"]) <= .35):
                count, previous = seen+1, delta
        values = correction["delta_y"] if correction else [0.] * len(m.path_x)
        ready = (correction and count >= self.cfg.turn_confirm_frames+extra and
                 len(previous) == len(values) and
                 all(abs(x-y) <= (.10 if m.evaluation_only else .25)*dt+1e-8 for x,y in zip(previous, values)))
        # A lost message cannot give a remote count or a large offset a head start.
        self.previous_turn = key, m, count, guide.copy(), values if ready else [0.] * len(values)
        return bool(ready)

    def _accept(self, result, now):
        if result is None or (self.priority is not None and not self.priority.ready(now)):
            return False
        if not isinstance(result, dict) or type(result.get("sequence")) is not int:
            return False
        item = self.issued.pop(result["sequence"], None)
        if item is not None and self.latest and self.latest[0] == result["sequence"]:
            try:
                if self.priority is not None and (item.model.model_frame_id, item.model.timestamp_ns) != (
                        self.priority.frame_id, self.priority.last):
                    raise ValueError("superseded model")
                if (item.road.capture_ns != result.get("road_capture_ns") or
                        item.wide.capture_ns != result.get("wide_capture_ns")):
                    raise ValueError("capture mismatch")
                validate_result(result, item.model, self.cfg, now)
                confirmed = self._confirm_turn(result, item.model)
                if result.get("path_correction") is not None:
                    if not confirmed:
                        self.path.unlink(missing_ok=True)
                        self.rejected_count += 1
                        return False
                    atomic_json(self.path, {**result, "relay_id": self.relay_id})
                    if self.trace_enabled:
                        m = item.model
                        self.audit_candidates[result["sequence"]] = (m.session, m.model_id, m.model_frame_id,
                                                                   m.timestamp_ns, m.always_lateral,
                                                                   result["path_correction"]["mode"])
                        if len(self.audit_candidates) > 48:
                            self.audit_candidates.popitem(last=False)
                else:
                    self.path.unlink(missing_ok=True)
                self.accepted_count += 1
                arrived = self.clock_ns()
                self.last_accepted_ms = (arrived - item.model.timestamp_ns) / 1e6
                self.last_result_stamp = item.model.timestamp_ns
                self.result_arrivals[self.last_result_stamp] = arrived
                if len(self.result_arrivals) > 32:
                    self.result_arrivals.popitem(last=False)
                return True
            except (ValueError, TypeError, KeyError, OverflowError):
                self.previous_turn = None
                self.path.unlink(missing_ok=True)
            except OSError:
                self.previous_turn = None
                raise
        self.rejected_count += 1
        return False

    def _receipt(self, now):
        if not self.application_path or not self.latest:
            return None
        model = self.latest[1].model
        if model.evaluation_only:
            return None
        try:
            with self.application_path.with_name("yolop-lateral-application.json").open("rb") as handle:
                app = decode(handle.read(4097))
            if (type(app["timestamp_ns"]) is int and model.timestamp_ns <= app["timestamp_ns"] <= now and
                    now - model.timestamp_ns < self.cfg.max_source_age_ms * 1_000_000 and
                    app.get("stage") == "lateralPlan" and app.get("lateral_applied") is True and
                    app.get("longitudinal_applied") is False and app.get("hold") is None and
                    app.get("candidate_sequence") == self.latest[0] and app.get("model_id") == model.model_id and
                    app.get("always_lateral") is model.always_lateral and
                    app.get("source_timestamp_ns") == model.timestamp_ns and app.get("session") == model.session and
                    app.get("model_frame_id") == model.model_frame_id and app.get("relay_id") == self.relay_id):
                return app
        except (OSError, ValueError, TypeError, KeyError):
            pass
        return None

    def exchange(self, request):
        with self.lock:
            if request.get("version") != WIRE_VERSION:
                raise ValueError("wide-only relay required")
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
                if (accepted and self.application_path and request["result"].get("path_correction") is not None
                        and not any(request["result"].get("context", ()))):
                    self.awaiting_receipt = request["result"]["sequence"]
                    self.arrival.notify_all()
                return {"version": WIRE_VERSION, "request_id": request_id, "relay_id": self.relay_id,
                        "source_now_ns": now, "accepted": bool(accepted)}
            pause_ns = 0
            if (request.get("wait") is True and desired == self.cfg and request.get("result") is None and
                    self.subscribed() and request.get("relay_id") == self.relay_id):
                def available():
                    # A priority withdrawal has no image or model payload.
                    # Wake the waiting Jetson immediately on the epoch change.
                    if self.priority is not None and request.get("priority_epoch") is not None:
                        if request["priority_epoch"] != self.priority.epoch:
                            return True
                    return ((self.latest and self.latest[0] > request.get("after_sequence", 0)) or
                            (request.get("prefetch") is True and self.early and
                             self.early["token"] != request.get("early_token") and
                             0 <= self.clock_ns() - self.early["cameras"]["wide"]["capture_ns"] < 75_000_000 and
                             (not self.latest or self.early["cameras"]["wide"]["capture_ns"] > self.latest[1].wide.capture_ns)))

                def watching():
                    return self.latest and self.awaiting_receipt == self.latest[0]

                # A plan may be published after the next camera prefetch but
                # before the next model retires this frame. Only the waiting
                # HTTP reader checks the receipt. A camera/model wake wins.
                before = time.monotonic_ns()
                self.arrival.wait_for(lambda: available() or watching(), timeout=.105)
                while watching() and not available():
                    remaining = (before + 105_000_000 - time.monotonic_ns()) / 1e9
                    if remaining <= 0 or self._receipt(self.clock_ns()):
                        break
                    self.arrival.wait(min(.005, remaining))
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
            if self.priority is not None and not self.priority.ready(now) and self.priority.reason is None:
                self.pause_drive("model_stale")
            accepted = self._accept(request.get("result"), now)
            response = {"version": WIRE_VERSION, "request_id": request_id, "source_now_ns": now,
                        "wait_ns": pause_ns, "split_feedback": True,
                        "relay_id": self.relay_id, "relay_version": __version__,
                        "wide_only": True,
                        "settings": self.cfg.to_dict(), "settings_error": None,
                        "accepted": accepted, "pair": None, "sequence": self.sequence,
                        "application": self._receipt(now)}
            if response["application"]:
                self.awaiting_receipt = None
            if self.latest:
                seq, pair, packed, token = self.latest
                try:
                    validate_pair(pair, now, self.cfg)
                    if seq > request.get("after_sequence", 0):
                        response["pair"] = ({**pack_model(pair), "early_token": token}
                                            if token and token == request.get("early_token") else packed)
                        self.issued[seq] = pair
                        while len(self.issued) > 4:
                            self.issued.popitem(last=False)
                except ValueError:
                    self.invalidate("source_expired")
            if (request.get("prefetch") is True and self.early and response["pair"] is None and
                    self.early["token"] != request.get("early_token") and
                    0 <= now - self.early["cameras"]["wide"]["capture_ns"] < 75_000_000 and
                    (not self.latest or self.early["cameras"]["wide"]["capture_ns"] > self.latest[1].wide.capture_ns)):
                response["early"] = self.early
            after = request.get("trace_after_ns")
            self.trace_enabled = type(after) is int and after >= 0
            # Prefer early camera or idle replies for diagnostic data. Keep
            # the model -> GPU packet small. A missing prefetch can defer
            # samples only briefly before a bounded catch-up batch.
            if self.trace_enabled and (response["pair"] is None or now-self.last_trace_ns >= 150_000_000):
                self.last_trace_ns = now
                while self.audit_candidates and now-next(iter(self.audit_candidates.values()))[3] > 2_000_000_000:
                    self.audit_candidates.popitem(last=False)
                response["trace"] = self._trace(after if request.get("relay_id") == self.relay_id else 0, now)
            response["source"] = {
                "priority": self.priority.report(now) if self.priority is not None else None,
                "reason": self.reason, "pairs": self.sequence, "accepted": self.accepted_count,
                "rejected": self.rejected_count,
                "accepted_age_ms": (self.last_accepted_ms if self.latest and
                                    0 <= now-self.last_result_stamp <= self.cfg.max_source_age_ms*1_000_000 else None),
                "model_timing": self.timing_report if 0 <= now-self.last_model_stamp < 1_000_000_000 else None,
                "plan_timing": self._plan_timing(now),
                "cameras": {c: f["frame_id"] for c, (_, f) in self.cameras.items()
                            if 0 <= now - f["capture_ns"] <= 500_000_000}}
            return response


def write_reply(stream, data, usb):
    # Only the auxiliary HTTP thread paces large USB image transfers.
    # The relay lock is already released. Model and result replies stay small.
    if not usb or len(data) < 16_000:
        stream.write(data)
        return
    chunk = 7_240
    for offset in range(0, len(data), chunk):
        if offset:
            time.sleep(.0009)
        stream.write(data[offset:offset + chunk])
        stream.flush()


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
                received = relay.clock_ns()
                body = self.rfile.read(size)
                verify(key, body, self.headers.get("X-Yolop-MAC"))
                reply = relay.exchange(decode(body))
                if "wait_ns" in reply:
                    # Only remove time known to have elapsed inside this POST,
                    # up through the exact source timestamp in this reply.
                    reply["wait_ns"] = max(0, reply["source_now_ns"] - received)
                response = encode(reply)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(response)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Yolop-MAC", signature(key, response))
                self.end_headers()
                write_reply(self.wfile, response, self.server.server_address[0] == "192.168.60.1")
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
