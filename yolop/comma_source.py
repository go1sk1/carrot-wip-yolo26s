"""C3X VisionIPC and modelV2 adapter. Never starts cameras or publishes driving messages."""
from __future__ import annotations

import threading
from pathlib import Path

from .data import Frame, Model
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


def approaching_turn(sm, now):
    """Pre-roll only the wide stream. This is never permission to steer."""
    if not CommaSource.fresh(sm, "carState", now, 110):
        return False
    cs = sm["carState"]
    if not 0. <= cs.vEgo <= 40. / 3.6 or str(cs.gearShifter) != "drive" or not cs.canValid or cs.canTimeout:
        return False
    if cs.leftBlinker != cs.rightBlinker:
        return True
    if CommaSource.fresh(sm, "navInstruction", now, 2500):
        nav = sm["navInstruction"]
        if (str(nav.maneuverType) == "turn" and -3 < nav.maneuverDistance < 75 and
                str(nav.maneuverModifier) in ("left", "right")):
            return True
    if CommaSource.fresh(sm, "carrotMan", now, 500):
        man = sm["carrotMan"]
        if (man.externalRouteActive or man.vehicleNaviAtcActive) and 0 < man.xDistToTurn < 75 and man.xTurnInfo in (1, 2):
            return True
    return False


def camera_motion(sm, mount):
    try:
        from .wide_pose import rotation
        v, w = sm["livePose"].velocityDevice, sm["livePose"].angularVelocityDevice
        if not mount or not (v.valid and w.valid):
            return ()
        axes = rotation(mount[:3]).T
        linear = axes @ [v.x, v.y, v.z]
        angular = axes @ [w.x, w.y, w.z]
        return tuple(map(float, (linear[0], -linear[1], -linear[2], angular[0], -angular[1], -angular[2])))
    except (TypeError, ValueError, AttributeError, KeyError):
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
        self.wide_requested = threading.Event()

    def camera_loop(self, vision, stream):
        camera = "wide"
        client = None
        while not self.stop.is_set():
            try:
                if not self.relay.subscribed() or not self.wide_requested.is_set():
                    client = None
                    self.stop.wait(.025)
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
                    if not self.relay.allow_camera() or not self.wide_requested.is_set():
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
        # Native model/device axes are forward, right, down. Turn geometry uses forward, left, up.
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
        if self.fresh(sm, "wideRoadCameraState", now):
            sensor = str(sm["wideRoadCameraState"].sensor)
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
            turn=turn, route_confidence=route_confidence, sensor=sensor, mount=mount, camera_motion=camera_motion(sm, mount) if pose_ok else (),
            **lane_lines(md),
        )

    def run(self):
        import cv2
        from openpilot.cereal import messaging
        from openpilot.common.params import Params
        from msgq.visionipc import VisionIpcClient, VisionStreamType

        cv2.setNumThreads(1)
        self.relay.enable_drive_priority()
        params = Params()
        names = ["modelV2", "carState", "carControl", "selfdriveState", "liveCalibration",
                 "navInstruction", "carrotMan", "livePose", "roadCameraState", "wideRoadCameraState",
                 "lateralPlan", "cameraOdometry", "onroadEvents"]
        sm = messaging.SubMaster(names, poll=["modelV2", "onroadEvents", "roadCameraState"],
                                 ignore_avg_freq=["liveCalibration", "navInstruction", "onroadEvents"])
        thread = threading.Thread(target=self.camera_loop,
                                  args=(VisionIpcClient, VisionStreamType.VISION_STREAM_WIDE_ROAD),
                                  name="yolop-wide", daemon=True)
        thread.start()
        self.threads.append(thread)
        pending, check_at, dual = None, 0, False
        while not self.stop.is_set():
            if not self.relay.subscribed():
                pending = None
                self.wide_requested.clear()
                self.stop.wait(.2)
                continue
            sm.update(5 if pending else 100)
            now = source_clock_ns()
            try:
                if now >= check_at:
                    dual = bool(params.get("UseWideCamera", return_default=True))
                    check_at = now + 1_000_000_000
                # The native primary stream contributes only a hardware time and ID.
                # Do not subscribe to its VisionIPC queue or touch its image buffer.
                if sm.updated["roadCameraState"] and self.fresh(sm, "roadCameraState", now, 110):
                    ref = sm["roadCameraState"]
                    with self.lock:
                        self.sync.push(Frame("road", int(ref.frameId), int(ref.timestampEof), self.session, None))
                if not dual or self.relay.cfg.model_main_camera != "road":
                    raise ValueError("dual_model_required")
                if sm.updated["modelV2"] and sm.valid["modelV2"]:
                    self.relay.record_timing(sm["modelV2"], now, int(sm.logMonoTime["modelV2"]))
                if sm.updated["lateralPlan"] and sm.valid["lateralPlan"]:
                    self.relay.record_plan(int(sm["lateralPlan"].modelMonoTime),
                                           int(sm.logMonoTime["lateralPlan"]), now)
                # A fault can be reported and cleared between model frames.
                # Revoke outstanding auxiliary work as soon as we receive it.
                if sm.updated["onroadEvents"] and not sm.updated["modelV2"]:
                    issue = self.event_health(sm, now)
                    if issue:
                        self.relay.pause_drive(issue)
                        pending = None
                        with self.lock:
                            self.sync.reset(self.session)
                        self.wide_requested.clear()
                        continue
                if sm.updated["modelV2"]:
                    observed = source_clock_ns()
                    if not self.relay.observe_drive(sm["modelV2"], observed, self.drive_health(sm, observed),
                                                    int(sm.logMonoTime["modelV2"])):
                        pending = None
                        with self.lock:
                            self.sync.reset(self.session)
                        self.wide_requested.clear()
                        continue
                    if not self.relay.cfg.turn_enabled or not approaching_turn(sm, observed):
                        if self.wide_requested.is_set():
                            self.wide_requested.clear()
                            with self.lock:
                                self.sync.reset(self.session)
                        self.relay.standby()
                        pending = None
                        continue
                    self.wide_requested.set()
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
                self.wide_requested.clear()
                self.relay.pause_drive(str(exc)[:90] if isinstance(exc, ValueError) else type(exc).__name__)
