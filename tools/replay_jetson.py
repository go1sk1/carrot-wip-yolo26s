"""Offline reader for replay_c3x.py. Prints aggregates only and never connects to a controller."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import sys
import time

import cv2
import numpy as np

from yolop.config import Config
from yolop.alignment import AutoAlignment
from yolop.core import Pipeline
from yolop.geometry import load_calibrations
from yolop.protocol import decode, unpack_pair, MAX_BODY
from yolop.tensorrt_backend import TensorRTBackend
from yolop.vision import Perception


def percentiles(seq):
    return {"p50": float(np.median(seq)), "p95": float(np.percentile(seq, 95)), "max": float(np.max(seq))} if seq else {}


class RangeStats:
    """Separate projection availability from tracks, cut-ins and actual application."""
    def __init__(self, cfg):
        self.cfg = cfg
        self.start = self.first = None
        self.pairs = self.ready = self.in_range = self.usable = self.interruptions = 0
        self.previous = False
        self.missing = Counter()

    def observe(self, model, result):
        if self.start is None:
            self.start = model.timestamp_ns
        ready = result["calibrated_projection"]
        allowed = self.cfg.cutin_speed_ok(model.speed_mps)
        if ready and self.first is None:
            self.first = (model.timestamp_ns-self.start)/1e6
        self.pairs += 1
        self.ready += int(ready)
        self.in_range += int(allowed)
        self.usable += int(allowed and ready)
        self.interruptions += int(self.previous and not ready)
        self.previous = ready
        if not ready:
            alignment = result["alignment"]
            cameras = [c for c in ("road", "wide") if not alignment[c]["ready"]]
            self.missing["+".join(cameras) or "reprojecting"] += 1

    def report(self):
        return dict(pairs=self.pairs, ready=self.ready, first_ready_ms=self.first,
                    within_speed_limit=self.in_range, ready_within_speed_limit=self.usable,
                    interruptions=self.interruptions, waiting_for=dict(self.missing))


def replay(source, engine, calibration):
    cv2.setNumThreads(1)
    cfg = Config(control_enabled=False)
    t = TensorRTBackend(engine)
    try:
        per = Perception(t, load_calibrations(calibration), cfg)
        per.alignment = AutoAlignment(calibration, per.calibrations)
        pipeline = Pipeline(cfg, per)
        ranges = RangeStats(cfg)
        timing, skew, age, samples = [], [], [], []
        counts = {name: Counter() for name in ("road", "wide")}
        rejects = Counter()
        requests = 0
        for line in iter(lambda: source.readline(MAX_BODY + 2), b""):
            val = decode(line)
            pair = unpack_pair(val["pair"])
            if pair.model.session != "offline":
                raise ValueError("offline records only")
            start = time.monotonic_ns()
            try:
                out, obs = pipeline.process(pair, val["now"])
            except ValueError as exc:
                rejects[str(exc)] += 1
                continue
            elapsed_ms = (time.monotonic_ns() - start) / 1e6
            if out["accel_limit_mps2"] is not None or out["path_correction"] is not None:
                raise AssertionError("unexpected offline control request")
            timing.append(elapsed_ms)
            skew.append(abs(pair.road.capture_ns - pair.wide.capture_ns) / 1e6)
            age.append((val["now"] - pair.model.timestamp_ns) / 1e6)
            samples.append((len(out["tracks"]), len(out["cutins"])))
            ranges.observe(pair.model, out)
            for name in counts:
                record, entry = obs[name], counts[name]
                entry["range_ready"] += int(out["alignment"][name]["ready"])
                entry["drive_nonempty"] += int(np.any(record["drive_mask"]))
                entry["lanes_nonempty"] += int(np.any(record["lane_mask"]))
                entry["corridor"] += int(record["lane"] is not None)
                entry["detections"] += len(record["detections"])
        if not timing:
            raise ValueError("no matched camera/model input")
        return {"pairs": len(timing), "processing_ms": percentiles(timing), "model_age_ms": percentiles(age),
                "camera_skew_ms": percentiles(skew), "rejected": rejects, "per_camera": counts,
                "frames_with_tracks": sum(1 for n, _ in samples if n),
                "frames_with_cutin_candidate": sum(1 for _, n in samples if n),
                "control_requests": requests, "offline": True, "range_availability": ranges.report(),
                "alignment": per.alignment.report()}
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True)
    p.add_argument("--calibration", required=True)
    args = p.parse_args()
    print(json.dumps(replay(sys.stdin.buffer, args.engine, args.calibration), allow_nan=False))
