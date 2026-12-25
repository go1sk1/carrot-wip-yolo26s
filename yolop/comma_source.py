"""C3X VisionIPC and modelV2 adapter. Never starts cameras or publishes driving messages."""
from __future__ import annotations

import threading
from collections import deque
from pathlib import Path

from .data import Frame, Model, finite
from .protocol import source_clock_ns
from .sync import ExactSynchronizer


# onroadEvents is emitted on changes and once per second. Its frequency
# can be bursty, so check the latest report's age, never its mean rate.
NATIVE_FAULTS = frozenset((
    "locationdTemporaryError", "locationdPermanentError", "posenetInvalid", "sensorDataInvalid",
    "modeldLagging", "cameraMalfunction", "cameraFrameRate", "commIssue", "commIssueAvgFreq",
    "processNotRunning", "controlsdLagging", "selfdrivedLagging", "controlsMismatch",
))


def nv12_preview(buffer, width=640):
    """Read actual UV offset (Qualcomm aligns Y separately), scale before color conversion."""
    import cv2
    import numpy as np

    w, h, stride, uv = (int(getattr(buffer, k)) for k in ("width", "height", "stride", "uv_offset"))
    raw = np.frombuffer(buffer.data, np.uint8)
    if (not 0 < w <= stride or h < 2 or w % 2 or h % 2 or stride % 2 or width % 2 or
            uv < stride * h or uv + stride * (h // 2) > raw.size):
        raise ValueError("unsupported_nv12_layout")
    height = max(2, round(h * width / w / 2) * 2)
    y = raw[:stride * h].reshape(h, stride)[:, :w]
    chroma = raw[uv:uv + stride * (h // 2)].reshape(h // 2, stride // 2, 2)[:, :w // 2, :]
    y = cv2.resize(y, (width, height), interpolation=cv2.INTER_LINEAR)
    chroma = cv2.resize(chroma, (width // 2, height // 2), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColorTwoPlane(y, chroma, cv2.COLOR_YUV2BGR_NV12)


def route_turn(sm, cs, now):
    if cs.leftBlinker == cs.rightBlinker:
        return "none", 0.
    intent = "left" if cs.leftBlinker else "right"
    turns = set()
    if CommaSource.fresh(sm, "navInstruction", now, 2500):
        nav = sm["navInstruction"]
        if (str(nav.maneuverType) == "turn" and -3 < nav.maneuverDistance < 45 and
                str(nav.maneuverModifier) in ("left", "right")):
            turns.add(str(nav.maneuverModifier))
    if CommaSource.fresh(sm, "carrotMan", now, 500):
        man = sm["carrotMan"]
        if (man.externalRouteActive or man.vehicleNaviAtcActive) and 0 < man.xDistToTurn < 45:
            if man.xTurnInfo in (1, 2):
                turns.add("left" if man.xTurnInfo == 1 else "right")
    return (intent, .95) if turns == {intent} else ("none", 0.)


def native_lead(md):
    """Only the lead at t=0 is an observation. Other hypotheses are future offsets."""
    try:
        lead = md.leadsV3[0]
        if abs(float(lead.probTime)) > 1e-4 or abs(float(lead.t[0])) > 1e-4:
            return ()
        x, y, p = float(lead.x[0]), -float(lead.y[0]), float(lead.prob)
        sx, sy = float(lead.xStd[0]), float(lead.yStd[0])
        if 2 <= x <= 65 and abs(y) <= 8 and 0 <= p <= 1 and 0 < sx <= 30 and 0 < sy <= 8:
            return (x, y, p, sx, sy)
    except (IndexError, AttributeError, ValueError, TypeError, OverflowError):
        pass
    return ()


def lane_lines(md):
    try:
        lines = md.laneLines
        xs = tuple(lines[0].x)
        if len(lines) == 4 and len(md.laneLineProbs) == 4 and all(tuple(line.x) == xs for line in lines):
            return dict(lane_x=xs, lane_ys=tuple(tuple(-y for y in line.y) for line in lines),
                        lane_probs=tuple(md.laneLineProbs))
    except (IndexError, AttributeError, ValueError, TypeError):
        pass
    return {}


class CommaSource:
    def __init__(self, relay, session=None):
        self.relay = relay
        self.session = session or Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.sync = ExactSynchronizer(relay.cfg)
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.threads = []
        self.radar_scans = deque(maxlen=5)
        self.radar_fault = False

    def radar_sample(self, data, stamp):
        # Only original front radar measurements, never model leads or predictions.
        try:
            if type(stamp) is not int or stamp <= 0 or any(data.errors.to_dict().values()) or len(data.points) > 128:
                raise ValueError("invalid radar")
            rows = []
            for p in data.points:
                if not p.measured or str(p.radarSource) != "frontRadar":
                    continue
                if not finite(p.dRel, p.yRel, p.vRel, p.yvRel) or not 0 <= int(p.trackId) <= 65535:
                    raise ValueError("invalid measured point")
                if 1. < p.dRel < 60 and abs(p.yRel) < 7:
                    if abs(p.vRel) >= 75 or abs(p.yvRel) >= 20:
                        raise ValueError("invalid radar velocity")
                    rows.append((int(p.trackId), p.dRel, p.yRel, p.vRel, p.yvRel))
            if len(rows) > 32 or len(set(row[0] for row in rows)) != len(rows):
                raise ValueError("ambiguous radar")
            if self.radar_scans and stamp <= self.radar_scans[-1][0]:
                raise ValueError("radar time reversal")
            self.radar_scans.append((stamp, rows))
            self.radar_fault = False
        except (AttributeError, TypeError, ValueError, OverflowError):
            self.radar_scans.clear()
            self.radar_fault = True

    def radar_at(self, eof):
        if self.radar_fault:
            return dict(radar=(), radar_fault=True)
        for stamp, rows in reversed(self.radar_scans):
            if 0 <= eof - stamp < 90_000_000:
                dt = (eof - stamp) * 1e-9
                # K5 bumper to camera offset from controls/radar_constants.py
                points = tuple((t, x, y, v, vy) for t, d, lat, v, vy in rows
                               if 2. <= (x := d + 1.52 + v * dt) <= 60 and abs(y := lat + vy * dt) < 7)
                return dict(radar=tuple(row[:3] for row in points),
                            radar_motion=tuple((t,v,vy) for t,_,_,v,vy in points), radar_stamp_ns=stamp)
        return dict(radar=())

    def ranges(self, eof):
        return self.radar_at(eof)["radar"]

    def camera_loop(self, camera, vision, stream):
        client = None
        while not self.stop.is_set():
            try:
                if not self.relay.subscribed():
                    client = None
                    self.stop.wait(.2)
                    continue
                if not self.relay.allow_camera():
                    self.stop.wait(.015)
                    continue
                if client is None:
                    client = vision("camerad", stream, True)
                if not client.is_connected() and not client.connect(False):
                    self.stop.wait(.25)
                    continue
                buf = client.recv(0)
                if buf is None:
                    self.stop.wait(.0015)
                    continue
                frame_id, eof = int(client.frame_id), int(client.timestamp_eof)
                # This fork initializes only ID/SOF/EOF in VisionIpcBufExtra.
                # Cross-check the shared buffer itself on both sides of the copy.
                if not 0 < int(client.timestamp_sof) <= eof or int(buf.frame_id) != frame_id:
                    raise ValueError("invalid_vision_frame")
                if not self.relay.allow_camera():
                    continue
                image = nv12_preview(buf)
                if int(buf.frame_id) != frame_id:
                    raise ValueError("recycled_vision_frame")
                import cv2
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if not ok:
                    raise ValueError("jpeg_encode_failed")
                frame = Frame(camera, frame_id, eof, self.session, encoded.tobytes())
                with self.lock:
                    if not self.relay.allow_camera():
                        continue
                    self.sync.push(frame)
                self.relay.frame_seen(frame)
            except Exception as exc:
                self.relay.invalidate(camera + "_" + type(exc).__name__)
                client = None
                self.stop.wait(.1)

    @staticmethod
    def fresh(sm, name, now, max_age_ms=150):
        try:
            return (sm.alive[name] and sm.valid[name] and
                    0 <= now - int(sm.logMonoTime[name]) <= max_age_ms * 1_000_000)
        except KeyError:
            return False

    @classmethod
    def event_health(cls, sm, now):
        if not cls.fresh(sm, "onroadEvents", now, 1500):
            return "onroadEvents_unhealthy"
        for event in sm["onroadEvents"]:
            if str(event.name) in NATIVE_FAULTS:
                return "native_fault"
            if sm["selfdriveState"].active and (event.immediateDisable or event.softDisable):
                return "takeover"
        return None

    @staticmethod
    def takeover_alert(sd):
        return (str(sd.state) == "softDisabling" or str(sd.alertStatus) == "critical" or
                str(sd.alertSound) in ("warningSoft", "warningImmediate"))

    @classmethod
    def drive_health(cls, sm, now):
        """Yield optional cameras before adding work to an unhealthy native stack."""
        for name in ("modelV2", "livePose", "cameraOdometry", "selfdriveState",
                     "roadCameraState", "wideRoadCameraState"):
            if not cls.fresh(sm, name, now, 110) or not sm.freq_ok.get(name, False):
                return name + "_unhealthy"
        issue = cls.event_health(sm, now)
        if issue:
            return issue
        pose = sm["livePose"]
        if not (pose.inputsOK and pose.sensorsOK and pose.posenetOK and pose.angularVelocityDevice.valid):
            return "pose_unhealthy"
        if cls.takeover_alert(sm["selfdriveState"]):
            return "takeover"
        return None

    def model_from_sm(self, sm, now):
        cfg = self.relay.cfg
        for name in ("modelV2", "carState", "carControl", "selfdriveState"):
            if not self.fresh(sm, name, now):
                raise ValueError(name + "_stale")
        md, cs, cc, sd = (sm[n] for n in ("modelV2", "carState", "carControl", "selfdriveState"))
        if md.frameAge != 0 or not 0 <= md.frameDropPerc < 1 or not 0 < md.modelExecutionTime < .05:
            raise ValueError("model_timing_unhealthy")
        main_id, extra_id = int(md.frameId), int(md.frameIdExtra)
        road_id, wide_id = (main_id, extra_id) if cfg.model_main_camera == "road" else (extra_id, main_id)
        fingerprint = str(md.meta.cutinModelSha256)
        if len(fingerprint) != 64 or any(c not in '0123456789abcdef' for c in fingerprint):
            raise ValueError("unknown_model")
        turn, route_confidence = route_turn(sm, cs, now)
        pose_ok = (self.fresh(sm, "livePose", now) and sm["livePose"].inputsOK and
                   sm["livePose"].posenetOK and sm["livePose"].sensorsOK and
                   sm["livePose"].angularVelocityDevice.valid)
        # Native model/device axes are forward, right, down. Tracking uses forward, left, up.
        yaw_rate = -float(sm["livePose"].angularVelocityDevice.z) if pose_ok else 0.
        speed = float(cs.vEgo)
        # K5's filtered speed may undershoot zero at a full stop. This
        # observation may help calibration but cannot carry a control request.
        reference = bool(-.001 <= speed < 0. and getattr(cs, "standstill", False) and
                         getattr(cs, "vEgoRaw", None) == 0. and str(cs.gearShifter) == "drive" and
                         cs.canValid and not cs.canTimeout and pose_ok and abs(yaw_rate) <= .02 and
                         abs(float(cs.aEgo)) <= .2)
        calibrated = (self.fresh(sm, "liveCalibration", now, 1500) and
                      str(sm["liveCalibration"].calStatus) == "calibrated")
        mount, sensor = (), ""
        if calibrated:
            cal = sm["liveCalibration"]
            if len(cal.rpyCalib) == len(cal.wideFromDeviceEuler) == 3 and len(cal.height) == 1:
                mount = (*cal.rpyCalib, *cal.wideFromDeviceEuler, cal.height[0])
        if (self.fresh(sm, "roadCameraState", now) and self.fresh(sm, "wideRoadCameraState", now) and
                str(sm["roadCameraState"].sensor) == str(sm["wideRoadCameraState"].sensor)):
            sensor = str(sm["roadCameraState"].sensor)
        return Model(
            session=self.session, model_frame_id=main_id, road_frame_id=road_id, wide_frame_id=wide_id,
            timestamp_ns=int(md.timestampEof), main_camera=cfg.model_main_camera, model_id=fingerprint,
            path_x=tuple(md.position.x), path_y=tuple(-v for v in md.position.y),
            speed_mps=0. if reference else speed, standstill_reference=reference,
            a_ego=float(cs.aEgo), yaw_rate=yaw_rate,
            active=bool(not reference and sd.active and sd.enabled and str(sd.alertStatus) == "normal"),
            long_active=bool(not reference and cc.longActive), lateral_active=bool(not reference and cc.latActive),
            can_valid=bool(cs.canValid and not cs.canTimeout and pose_ok), calibrated=bool(calibrated),
            gas_pressed=bool(cs.gasPressed), brake_pressed=bool(cs.brakePressed),
            steering_pressed=bool(cs.steeringPressed),
            lane_change=str(md.meta.laneChangeState) != "off", gear=str(cs.gearShifter),
            turn=turn, route_confidence=route_confidence, sensor=sensor, mount=mount, native_lead=native_lead(md),
            **self.radar_at(int(md.timestampEof)), **lane_lines(md),
        )

    def run(self):
        import cv2
        from openpilot.cereal import messaging, car
        from openpilot.common.params import Params
        from msgq.visionipc import VisionIpcClient, VisionStreamType

        cv2.setNumThreads(1)
        self.relay.enable_drive_priority()
        params = Params()
        names = ["modelV2", "carState", "carControl", "selfdriveState", "liveCalibration",
                 "navInstruction", "carrotMan", "livePose", "roadCameraState", "wideRoadCameraState", "liveTracks",
                 "longitudinalPlan", "cameraOdometry", "onroadEvents"]
        sm = messaging.SubMaster(names, poll=["modelV2", "onroadEvents"],
                                 ignore_avg_freq=["liveCalibration", "navInstruction", "onroadEvents"])
        for camera, stream in (("road", VisionStreamType.VISION_STREAM_ROAD),
                               ("wide", VisionStreamType.VISION_STREAM_WIDE_ROAD)):
            thread = threading.Thread(target=self.camera_loop, args=(camera, VisionIpcClient, stream),
                                      name="yolop-" + camera, daemon=True)
            thread.start()
            self.threads.append(thread)
        pending, check_at, dual, radar_ok = None, 0, False, False
        while not self.stop.is_set():
            if not self.relay.subscribed():
                pending = None
                self.stop.wait(.2)
                continue
            sm.update(5 if pending else 100)
            now = source_clock_ns()
            try:
                if now >= check_at:
                    dual = bool(params.get("UseWideCamera", return_default=True))
                    radar_ok = False
                    raw = params.get("CarParams")
                    if raw and params.get_int("EnableRadarTracks") > 0 and not params.get_bool("RadarTrackFlip"):
                        with car.CarParams.from_bytes(raw) as cp:
                            radar_ok = (cp.carFingerprint == "KIA_K5_DL3_24" and not cp.radarUnavailable and cp.radarDelay == 0.)
                    check_at = now + 1_000_000_000
                if radar_ok and sm.updated["liveTracks"] and self.fresh(sm, "liveTracks", now):
                    self.radar_sample(sm["liveTracks"], int(sm.logMonoTime["liveTracks"]))
                elif not radar_ok or not sm.valid["liveTracks"] or not sm.alive["liveTracks"] or sm.updated["liveTracks"]:
                    self.radar_scans.clear()
                    self.radar_fault = True
                if not dual or self.relay.cfg.model_main_camera != "road":
                    raise ValueError("dual_model_required")
                if sm.updated["modelV2"] and sm.valid["modelV2"]:
                    self.relay.record_timing(sm["modelV2"], now, int(sm.logMonoTime["modelV2"]))
                if sm.updated["longitudinalPlan"] and sm.valid["longitudinalPlan"]:
                    self.relay.record_plan(int(sm["longitudinalPlan"].modelMonoTime),
                                           int(sm.logMonoTime["longitudinalPlan"]), now)
                # A fault can be reported and cleared between model frames.
                # Revoke outstanding auxiliary work as soon as we receive it.
                if sm.updated["onroadEvents"] and not sm.updated["modelV2"]:
                    issue = self.event_health(sm, now)
                    if issue:
                        self.relay.pause_drive(issue)
                        pending = None
                        with self.lock:
                            self.sync.reset(self.session)
                        self.radar_scans.clear()
                        continue
                if sm.updated["modelV2"]:
                    observed = source_clock_ns()
                    if not self.relay.observe_drive(sm["modelV2"], observed, self.drive_health(sm, observed),
                                                    int(sm.logMonoTime["modelV2"])):
                        pending = None
                        with self.lock:
                            self.sync.reset(self.session)
                        self.radar_scans.clear()
                        continue
                    pending = self.model_from_sm(sm, observed)
                    now = source_clock_ns()
                if pending is None:
                    if not self.fresh(sm, "modelV2", now):
                        self.relay.pause_drive("waiting_model")
                    continue
                if now - pending.timestamp_ns > self.relay.cfg.max_source_age_ms * 1_000_000:
                    raise ValueError("model_expired")
                with self.lock:
                    self.sync.cfg = self.relay.cfg
                    pair = self.sync.match(pending, now)
                if pair:
                    self.relay.publish(pair)
                    pending = None
                else:
                    self.relay.reason = "waiting_exact_frames"
            except (ValueError, AttributeError, OSError, IndexError, KeyError) as exc:
                pending = None
                self.relay.pause_drive(str(exc)[:90] if isinstance(exc, ValueError) else type(exc).__name__)
