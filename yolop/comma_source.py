"""C3X adapter. Imports cereal/VisionIPC only when run on comma."""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

from .data import Frame, Model
from .protocol import source_clock_ns
from .sync import ExactSynchronizer


class CommaSource:
    def __init__(self, relay):
        self.relay = relay
        self.session = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        self.sync = ExactSynchronizer(relay.cfg)
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.threads = []

    def camera_loop(self, camera):
        import cv2
        import numpy as np
        try:
            from msgq.visionipc import VisionIpcClient, VisionStreamType
        except ImportError:
            from cereal.visionipc import VisionIpcClient, VisionStreamType

        stream = (VisionStreamType.VISION_STREAM_ROAD if camera == "road" else
                  VisionStreamType.VISION_STREAM_WIDE_ROAD)
        client = VisionIpcClient("camerad", stream, True)
        while not self.stop.is_set():
            try:
                if not client.is_connected() and not client.connect(False):
                    self.stop.wait(.1)
                    continue
                buffer = client.recv()
                if buffer is None:
                    continue
                width = int(getattr(buffer, "width", client.width))
                height = int(getattr(buffer, "height", client.height))
                stride = int(getattr(buffer, "stride", getattr(client, "stride", width)))
                raw = np.frombuffer(buffer.data, np.uint8)
                required = stride * height * 3 // 2
                if len(raw) < required or width % 2 or height % 2:
                    raise ValueError("unsupported VisionIPC NV12 layout")
                # Copy before camerad can recycle the shared buffer.
                nv12 = raw[:required].reshape(height * 3 // 2, stride)[:, :width].copy()
                bgr = cv2.cvtColor(nv12, cv2.COLOR_YUV2BGR_NV12)
                bgr = cv2.resize(bgr, (640, round(height * 640 / width)))
                frame = Frame(camera, int(client.frame_id), int(client.timestamp_eof), self.session, bgr)
                with self.lock:
                    self.sync.push(frame)
            except Exception:
                self.relay.invalidate()
                self.stop.wait(.1)

    @staticmethod
    def fresh(sm, name, now, max_age_ms=150):
        try:
            return (sm.alive[name] and sm.valid[name] and
                    0 <= now - int(sm.logMonoTime[name]) <= max_age_ms * 1_000_000)
        except KeyError:
            return False

    def model_from_sm(self, sm, now):
        cfg = self.relay.cfg
        for name in ("modelV2", "carState", "carControl", "selfdriveState"):
            if not self.fresh(sm, name, now):
                raise ValueError(name + " stale")
        if not self.fresh(sm, "liveCalibration", now, 3000):
            raise ValueError("liveCalibration stale")
        md, cs, cc = sm["modelV2"], sm["carState"], sm["carControl"]
        if md.frameAge != 0 or not 0 <= md.frameDropPerc < 1 or not 0 < md.modelExecutionTime < .05:
            raise ValueError("model timing unhealthy")
        main_id, extra_id = int(md.frameId), int(md.frameIdExtra)
        road_id, wide_id = (main_id, extra_id) if cfg.model_main_camera == "road" else (extra_id, main_id)
        fingerprint = str(getattr(md.meta, "cutinModelSha256", ""))
        if not fingerprint:
            # A stable local source identity still separates model/fork revisions.
            source = Path("/data/params/d/GitCommit").read_text().strip()
            model_name_path = Path("/data/params/d/ModelName")
            name = model_name_path.read_text().strip() if model_name_path.exists() else "unknown"
            fingerprint = hashlib.sha256((source + ":" + name).encode()).hexdigest()
        turn, route_confidence = "none", 0.
        if self.fresh(sm, "navInstruction", now, 3000):
            nav = sm["navInstruction"]
            modifier = str(nav.maneuverModifier)
            if (str(nav.maneuverType) == "turn" and -3 < nav.maneuverDistance < 45 and
                    modifier in ("left", "right") and
                    ((modifier == "left" and cs.leftBlinker) or (modifier == "right" and cs.rightBlinker))):
                turn, route_confidence = modifier, .95
        return Model(
            session=self.session, model_frame_id=main_id, road_frame_id=road_id, wide_frame_id=wide_id,
            timestamp_ns=int(md.timestampEof), main_camera=cfg.model_main_camera, model_id=fingerprint,
            path_x=tuple(md.position.x), path_y=tuple(md.position.y), speed_mps=float(cs.vEgo),
            a_ego=float(cs.aEgo), yaw_rate=float(cs.yawRate),
            active=bool(sm["selfdriveState"].active), long_active=bool(cc.longActive),
            lateral_active=bool(cc.latActive), can_valid=bool(cs.canValid and not cs.canTimeout),
            calibrated=str(sm["liveCalibration"].calStatus) == "calibrated",
            gas_pressed=bool(cs.gasPressed), brake_pressed=bool(cs.brakePressed),
            steering_pressed=bool(cs.steeringPressed),
            lane_change=str(md.meta.laneChangeState) != "off", gear=str(cs.gearShifter),
            turn=turn, route_confidence=route_confidence,
        )

    def run(self):
        from cereal import messaging

        names = ["modelV2", "carState", "carControl", "selfdriveState", "liveCalibration", "navInstruction"]
        sm = messaging.SubMaster(names, poll="modelV2", ignore_avg_freq=["liveCalibration", "navInstruction"])
        for camera in ("road", "wide"):
            thread = threading.Thread(target=self.camera_loop, args=(camera,), daemon=True)
            thread.start()
            self.threads.append(thread)
        while not self.stop.is_set():
            sm.update(20)
            now = source_clock_ns()
            if self.fresh(sm, "carState", now) and self.fresh(sm, "selfdriveState", now):
                cs = sm["carState"]
                self.relay.parked = (str(cs.gearShifter) == "park" and cs.vEgo < .01 and
                                     not sm["selfdriveState"].active and not sm["carControl"].longActive and
                                     not sm["carControl"].latActive and self.fresh(sm, "carControl", now))
            else:
                self.relay.parked = False
            try:
                model = self.model_from_sm(sm, now)
                with self.lock:
                    self.sync.cfg = self.relay.cfg
                    pair = self.sync.match(model, now)
                if pair:
                    self.relay.publish(pair)
            except (ValueError, AttributeError, OSError):
                self.relay.invalidate()

