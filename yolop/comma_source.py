"""C3X VisionIPC and modelV2 adapter. Never starts cameras or publishes driving messages."""
from __future__ import annotations

import threading
import math
from pathlib import Path

from .config import MAX_TURN_SPEED_KPH
from .data import Frame, Model
from .protocol import source_clock_ns
from .sync import ExactSynchronizer
from .vehicle import AngleModel, SignalSampler, SignalWindow, live, vehicle_hold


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


def _guidance(sm, cs, now):
    if cs.leftBlinker == cs.rightBlinker:
        return "none", 0., "none", False
    intent = "left" if cs.leftBlinker else "right"
    turns = set()
    other = False
    if CommaSource.fresh(sm, "navInstruction", now, 2500):
        nav = sm["navInstruction"]
        if (str(nav.maneuverType) == "turn" and -3 < nav.maneuverDistance < 45 and
                str(nav.maneuverModifier) in ("left", "right")):
            turns.add(str(nav.maneuverModifier))
        elif str(nav.maneuverType):
            other = True
    elif sm.valid.get("navInstruction", False):
        other = True
    if CommaSource.fresh(sm, "carrotMan", now, 500):
        man = sm["carrotMan"]
        if man.externalRouteActive or man.vehicleNaviAtcActive:
            if 0 < man.xDistToTurn < 45 and man.xTurnInfo in (1, 2):
                turns.add("left" if man.xTurnInfo == 1 else "right")
            elif man.xTurnInfo > 0 or man.xDistToTurn > 0 or man.vehicleNaviAtcActive:
                other = True
    else:
        other = True
    matching = turns == {intent}
    return (intent if matching else "none", .95 if matching else 0., intent, other or bool(turns and not matching))


def route_turn(sm, cs, now):
    """A blinker alone never supplies navigation evidence."""
    return _guidance(sm, cs, now)[:2]


def model_turn_intent(md, indicator, conflict):
    """Read the native maneuver and its probabilities, independent of the lamps."""
    meta = md.meta
    desire = str(getattr(meta, "desire", "none"))
    if (str(meta.laneChangeState) != "off" or desire in ("laneChangeLeft", "laneChangeRight") or
            getattr(meta, "atcLaneChange", False) or getattr(meta, "autoTurnSignalLaneChange", False) or
            str(getattr(meta, "laneChangeBlinkerHold", "none")) != "none"):
        return "lane_change"
    if indicator == "none":
        return "none"
    if conflict:
        return "conflict"
    state = getattr(meta, "desireState", ())
    if len(state) < 5 or not all(math.isfinite(state[i]) and 0 <= state[i] <= 1 for i in range(5)):
        return "unknown"
    if not .95 <= sum(state) <= 1.05:
        return "unknown"
    if state[3] + state[4] >= .05:
        return "lane_change"
    if (getattr(meta, "hardBrakePredicted", False) or getattr(meta, "indicatorIsolationMask", 0) or
            str(getattr(meta, "observedIndicator", "none")) != "none" or
            str(getattr(meta, "manualLaneIndicator", "none")) != "none"):
        return "conflict"
    side = "left" if desire == "turnLeft" else "right" if desire == "turnRight" else "none"
    if side != indicator:
        return "conflict" if side != "none" else "unknown"
    same, opposite = (1, 2) if side == "left" else (2, 1)
    if state[opposite] >= .05 or state[same] < .10:
        return "unknown"
    return side


def approaching_turn(sm, now, cap_kph=MAX_TURN_SPEED_KPH):
    """Pre-roll only the wide stream. This is never permission to steer."""
    if not CommaSource.fresh(sm, "carState", now, 110):
        return False
    cs = sm["carState"]
    # Preserve the pre-roll margin of installations with a lower local cap.
    limit = min(MAX_TURN_SPEED_KPH, cap_kph + 10)
    if not -.001 <= cs.vEgo <= limit / 3.6 or str(cs.gearShifter) != "drive" or not cs.canValid or cs.canTimeout:
        return False
    if cs.vEgo < 0 and not (cs.standstill and getattr(cs, "vEgoRaw", None) == 0.):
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


def lateral_authority(cs, cc, sd, params):
    """Identify an existing steering permission. Never enable steering here."""
    if (cc.latActive is not True or cs.latEnabled is not True or cs.steerFaultTemporary is not False or
            cs.steerFaultPermanent is not False or cs.standstill is not False or
            str(cs.gearShifter) != "drive" or str(sd.alertStatus) != "normal" or
            CommaSource.takeover_alert(sd)):
        return None
    if sd.active is True and sd.enabled is True and cc.enabled is True:
        return "active"
    if (sd.active is not False or sd.enabled is not False or str(sd.state) != "disabled" or
            cc.enabled is not False or cc.longActive is not False or params is None):
        return None
    try:
        if params.get_bool("AlwaysLateral") is True:
            return "always_lateral"
    except (OSError, KeyError, AttributeError, TypeError, ValueError, RuntimeError):
        pass
    return None


def motion_sample(sm, now, session, params):
    """Local diagnostic sample, never a control input. All times are C3X boot ns."""
    import math

    def number(value):
        value = float(value)
        return round(value, 7) if math.isfinite(value) else None

    md, cs, cc, sd = (sm[k] for k in ("modelV2", "carState", "carControl", "selfdriveState"))
    if not all(CommaSource.fresh(sm, n, now) for n in ("modelV2", "carState", "carControl", "selfdriveState")):
        return None
    stamp, published = int(md.timestampEof), int(sm.logMonoTime["modelV2"])
    if not 0 < stamp <= published <= now or now-stamp > 250_000_000:
        return None
    model_id = str(md.meta.cutinModelSha256)
    if len(model_id) != 64 or any(ch not in "0123456789abcdef" for ch in model_id):
        return None
    trace = dict(session=session, model_id=model_id, model_frame_id=int(md.frameId),
                 wide_frame_id=int(md.frameIdExtra), timestamp_ns=stamp, published_ns=published,
                 car_ns=int(sm.logMonoTime["carState"]), control_ns=int(sm.logMonoTime["carControl"]),
                 model_ms=number(md.modelExecutionTime*1000), speed=number(cs.vEgo),
                 yaw=number(cs.yawRate), wheel=number(cs.steeringAngleDeg), rate=number(cs.steeringRateDeg),
                 valid=bool(cs.canValid and not cs.canTimeout), gear=str(cs.gearShifter),
                 pressed=bool(cs.steeringPressed), gas=bool(cs.gasPressed), brake=bool(cs.brakePressed),
                 enabled=bool(sd.enabled), active=bool(sd.active), lat_enabled=bool(cs.latEnabled),
                 lat_active=bool(cc.latActive), long_active=bool(cc.longActive),
                 authority=lateral_authority(cs, cc, sd, params),
                 turn=route_turn(sm, cs, now)[0], indicator=int(cs.leftBlinker)-int(cs.rightBlinker),
                 model_curvature=number(md.action.desiredCurvature), requested=number(cc.actuators.curvature),
                 torque=number(cc.actuators.torque))
    if CommaSource.fresh(sm, "livePose", now) and CommaSource.fresh(sm, "liveCalibration", now, 1500):
        pose, cal = sm["livePose"], sm["liveCalibration"]
        if (pose.inputsOK and pose.sensorsOK and pose.posenetOK and str(cal.calStatus) == "calibrated" and
                len(cal.rpyCalib) == 3):
            motion = camera_motion(sm, tuple(cal.rpyCalib))
            if motion and all(math.isfinite(x) for x in motion):
                stamp_pose = int(pose.timestamp)
                if 0 < stamp_pose <= now and now-stamp_pose <= 150_000_000:
                    trace.update(motion=list(map(number, motion)), pose_ns=stamp_pose)
    if CommaSource.fresh(sm, "carOutput", now):
        trace.update(output=number(sm["carOutput"].actuatorsOutput.torque),
                     output_ns=int(sm.logMonoTime["carOutput"]))
    if CommaSource.fresh(sm, "wideRoadCameraState", now):
        sensor = sm["wideRoadCameraState"]
        trace.update(grey=number(sensor.measuredGreyFraction), gain=number(sensor.gain),
                     exposure=int(sensor.integLines), exposure_frame=int(sensor.frameId))
    return trace


class CommaSource:
    def __init__(self, relay, session=None):
        self.relay = relay
        self.params = None
        self.trace_until = 0
        self.signals = SignalWindow()
        self.angle_model = AngleModel()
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
            if ((sm["selfdriveState"].active or ("carControl" in sm.alive and sm["carControl"].latActive)) and
                    (event.immediateDisable or event.softDisable)):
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
        turn, route_confidence, indicator, conflict = _guidance(sm, cs, now)
        intent = model_turn_intent(md, indicator, conflict)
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
        authority = None if reference else lateral_authority(cs, cc, sd, self.params)
        return Model(
            session=self.session, model_frame_id=main_id, road_frame_id=road_id, wide_frame_id=wide_id,
            timestamp_ns=int(md.timestampEof), main_camera=cfg.model_main_camera, model_id=fingerprint,
            path_x=tuple(md.position.x), path_y=tuple(-v for v in md.position.y),
            speed_mps=0. if reference else speed, standstill_reference=reference,
            a_ego=float(cs.aEgo), yaw_rate=yaw_rate,
            active=authority == "active", always_lateral=authority == "always_lateral",
            long_active=bool(not reference and cc.longActive), lateral_active=bool(not reference and cc.latActive),
            can_valid=bool(cs.canValid and not cs.canTimeout and pose_ok), calibrated=bool(calibrated),
            gas_pressed=bool(cs.gasPressed), brake_pressed=bool(cs.brakePressed),
            steering_pressed=bool(cs.steeringPressed),
            lane_change=str(md.meta.laneChangeState) != "off", gear=str(cs.gearShifter),
            indicator=indicator, turn_intent=intent, steering_torque=getattr(cs, "steeringTorque", None),
            turn=turn, route_confidence=route_confidence, sensor=sensor, mount=mount, camera_motion=camera_motion(sm, mount) if pose_ok else (),
            **lane_lines(md),
        )

    def trace_motion(self, sm, now, approaching):
        # Keep driver overrides, exits and aborted turns for later analysis.
        # Never open a camera solely for logging or suppress the native stack.
        if not self.relay.trace_enabled:
            self.signals.clear()
            return
        try:
            cs = sm["carState"]
            capture = sm.updated["modelV2"] and sm.valid["modelV2"]
            if (capture and self.fresh(sm, "carState", now) and cs.canValid and not cs.canTimeout and
                    str(cs.gearShifter) == "drive" and 0. <= cs.vEgo <= 65./3.6 and
                    (approaching or (cs.vEgo >= 1. and (abs(cs.yawRate) >= .075 or
                     abs(cs.steeringAngleDeg) >= 45. or getattr(cs, "vehicleNaviCurveIsRamp", False))))):
                self.trace_until = now + 4_000_000_000
            sample = None
            if capture and now <= self.trace_until:
                sample = motion_sample(sm, now, self.session, self.params)
                if sample is not None:
                    priority = self.relay.priority
                    sample["priority"] = ((priority.reason or ("gpu_budget" if priority.phase_held else None))
                                          if priority is not None else None)
                    if (live(sm, "controlsState", now, 50) and live(sm, "livePose", now, 110) and
                            sm["livePose"].angularVelocityDevice.valid):
                        sample["vehicle_hold"] = vehicle_hold(sm, now)
                    else:
                        sample["vehicle_hold"] = "vehicle_inconsistent"
                    self.angle_model.update(self.params, now)
            errors = self.signals.errors
            for completed in self.signals.update(sm, now, sample, self.angle_model):
                self.relay.record_motion(completed)
            self.relay.motion_errors += self.signals.errors - errors
        except Exception:
            self.relay.motion_errors += 1

    def run(self):
        import cv2
        from openpilot.cereal import messaging
        from openpilot.common.params import Params
        from msgq.visionipc import VisionIpcClient, VisionStreamType

        cv2.setNumThreads(1)
        self.relay.enable_drive_priority()
        self.params = params = Params()
        self.angle_model.update(params, source_clock_ns())
        names = ["modelV2", "carState", "carControl", "selfdriveState", "liveCalibration",
                 "navInstruction", "carrotMan", "livePose", "roadCameraState", "wideRoadCameraState",
                 "lateralPlan", "cameraOdometry", "onroadEvents", "carOutput", "controlsState",
                 "radarState", "liveTracks", "longitudinalPlan", "liveParameters", "liveDelay", "liveTorqueParameters"]
        sm = messaging.SubMaster(names, poll=["modelV2", "onroadEvents", "roadCameraState"],
                                 ignore_avg_freq=["liveCalibration", "navInstruction", "onroadEvents", "radarState"])
        thread = threading.Thread(target=self.camera_loop,
                                  args=(VisionIpcClient, VisionStreamType.VISION_STREAM_WIDE_ROAD),
                                  name="yolop-wide", daemon=True)
        thread.start()
        self.threads.append(thread)
        sampler = SignalSampler(self)
        sampler.thread.start()
        self.threads.append(sampler.thread)
        pending, check_at, dual = None, 0, False
        while not self.stop.is_set():
            if not self.relay.subscribed():
                sampler.generation += 1
                pending = None
                self.wide_requested.clear()
                self.stop.wait(.2)
                continue
            sm.update(5 if pending else 100)
            approaching = False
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
                    healthy = self.relay.observe_drive(sm["modelV2"], observed, self.drive_health(sm, observed),
                                                       int(sm.logMonoTime["modelV2"]))
                    approaching = approaching_turn(sm, observed, self.relay.cfg.max_turn_speed_kph)
                    if not healthy:
                        pending = None
                        with self.lock:
                            self.sync.reset(self.session)
                        self.wide_requested.clear()
                        continue
                    if not self.relay.cfg.turn_enabled or not approaching:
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
            finally:
                # Capture after matching and handing the frame to the relay. Never wait for a plan.
                sampler.post(sm, source_clock_ns(), approaching)
