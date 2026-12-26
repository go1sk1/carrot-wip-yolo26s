"""Only wide road/lane segmentation can contribute to a lateral candidate."""
from __future__ import annotations

from collections import deque
import time

import numpy as np

from .config import WIRE_VERSION
from .guides import extract_guide
from .planning import TurnCorrector, candidate_hold
from .profile import Profiler
from .sync import SyncError, validate_pair


_BORDER = np.ones((5, 5), np.uint8)


class Pipeline:
    def __init__(self, cfg, perception):
        self.cfg, self.perception = cfg, perception
        self.turn = TurnCorrector(cfg)
        self.profiler = Profiler()
        self.alignment = perception.alignment
        self.widths = deque(maxlen=8)
        self.last = None

    def reset(self):
        self.turn.reset()
        self.alignment.reset()
        self.widths.clear()
        self.last = None

    def process(self, pair, source_now_ns, elapsed_ns=lambda: 0):
        try:
            return self._process(pair, source_now_ns, elapsed_ns)
        except Exception:
            self.reset()
            raise

    def _process(self, pair, source_now_ns, elapsed_ns):
        m, c = pair.model, self.cfg
        validate_pair(pair, source_now_ns + elapsed_ns(), c)
        if self.last and (m.session, m.model_id) == (self.last.session, self.last.model_id):
            if m.timestamp_ns <= self.last.timestamp_ns:
                raise SyncError("duplicate_or_reordered_model")
            gap = m.model_frame_id-self.last.model_frame_id
            dt_ns = m.timestamp_ns-self.last.timestamp_ns
            if (gap == 2 and m.wide_frame_id == self.last.wide_frame_id+2 and 80_000_000 <= dt_ns <= 120_000_000):
                self.turn.reset()
                self.widths.clear()
                self.last = None
            elif (gap != 1 or m.wide_frame_id != self.last.wide_frame_id+1 or not 30_000_000 <= dt_ns <= 80_000_000):
                self.reset()
        else:
            self.reset()
        dt = (m.timestamp_ns - self.last.timestamp_ns) / 1e9 if self.last else .05
        self.last = m
        start = time.monotonic_ns()
        with self.profiler.stage("wide_segmentation"):
            wide = self.perception.infer(pair.wide, m)
        with self.profiler.stage("wide_projection"):
            import cv2
            road = wide["drive_mask"]
            # Markings often sit on a boundary of the drive-area mask.
            # Isolated paint outside a two-pixel margin cannot verify motion.
            ground = road | (wide["lane_mask"] & cv2.dilate(road, _BORDER))
            preview = self.alignment.update(pair.wide, m, ground)
            camera = self.alignment.projector if self.alignment.ready else preview
        with self.profiler.stage("turn_guide"):
            guide, reason = None, self.alignment.reason
            changing = m.lane_change or m.turn_intent == "lane_change"
            if not self.alignment.ready or changing:
                self.widths.clear()
            while self.widths and m.timestamp_ns-self.widths[0][0] > 3_000_000_000:
                self.widths.popleft()
            prior = None
            if len(self.widths) >= 3:
                values = [width for _, width in self.widths]
                if np.ptp(values) < .4:
                    prior = float(np.median(values))
            if camera is not None:
                edges = m.turn == "none" and m.indicator != "none" and m.turn_intent == m.indicator
                guide, reason = extract_guide(wide, camera, m, prior, require_edges=edges)
            if guide is not None:
                wide["guide"] = guide
                if guide.mode == "both" and self.alignment.ready and not changing:
                    self.widths.append((m.timestamp_ns, guide.width))
            hold = candidate_hold(m, c, self.alignment.ready)
            correction = self.turn.update(guide, m, dt, hold is None)
            if hold == "calibration_or_vehicle_invalid" and self.alignment.reason:
                hold = self.alignment.reason
            hold = hold or reason or self.turn.reason
        validate_pair(pair, source_now_ns + elapsed_ns(), c)
        result = {
            "version": WIRE_VERSION, "session": m.session, "model_id": m.model_id,
            "model_frame_id": m.model_frame_id, "road_frame_id": m.road_frame_id,
            "wide_frame_id": m.wide_frame_id, "timestamp_ns": m.timestamp_ns,
            "road_capture_ns": pair.road.capture_ns, "wide_capture_ns": pair.wide.capture_ns,
            "control_enabled": c.control_enabled, "turn_enabled": c.turn_enabled,
            "always_lateral": m.always_lateral,
            "calibration": {"wide": self.alignment.base.revision},
            "calibrated_projection": self.alignment.ready, "alignment": self.alignment.report(),
            "guide": guide.evidence() if guide is not None else None,
            "guide_reason": reason, "turn": m.direction, "hold": hold, "path_correction": correction,
            "context": list(m.context),
            "processing_ms": (time.monotonic_ns() - start) / 1e6,
        }
        return result, {"wide": wide}
