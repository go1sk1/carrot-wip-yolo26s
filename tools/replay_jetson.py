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
from yolop.wide_pose import WidePose
from yolop.core import Pipeline
from yolop.protocol import decode, unpack_pair, MAX_BODY
from yolop.tensorrt_backend import TensorRTBackend, select_engine
from yolop.vision import Perception


def percentiles(seq):
    return {"p50": float(np.median(seq)), "p95": float(np.percentile(seq, 95)), "max": float(np.max(seq))} if seq else {}


def replay(source, engine, calibration):
    cv2.setNumThreads(1)
    cfg = Config(control_enabled=False)
    t = TensorRTBackend(select_engine(engine))
    try:
        alignment = WidePose(calibration)
        per = Perception(t, {"wide": alignment.base}, cfg)
        per.alignment = alignment
        pipeline = Pipeline(cfg, per)
        timing, skew, age = [], [], []
        modes, holds, rejects = Counter(), Counter(), Counter()
        ready = 0
        authority = Counter()
        for line in iter(lambda: source.readline(MAX_BODY + 2), b""):
            val = decode(line)
            pair = unpack_pair(val["pair"])
            if pair.model.session != "offline" or pair.road.image is not None:
                raise ValueError("offline wide records only")
            start = time.monotonic_ns()
            try:
                out, obs = pipeline.process(pair, val["now"])
            except ValueError as exc:
                rejects[str(exc)] += 1
                continue
            authority["always_lateral" if pair.model.always_lateral else
                      "active" if pair.model.active else "inactive"] += 1
            timing.append((time.monotonic_ns() - start) / 1e6)
            if "accel_limit_mps2" in out or out["path_correction"] is not None or set(obs) != {"wide"}:
                raise AssertionError("unexpected offline control request")
            skew.append(abs(pair.road.capture_ns - pair.wide.capture_ns) / 1e6)
            age.append((val["now"] - pair.model.timestamp_ns) / 1e6)
            modes[(out["guide"] or {}).get("mode", "none")] += 1
            holds[out["guide_reason"] or "guide"] += 1
            ready += int(alignment.ready)
        if not timing:
            raise ValueError("no matched camera/model input")
        return {"pairs": len(timing), "authority": authority, "processing_ms": percentiles(timing), "model_age_ms": percentiles(age),
                "camera_skew_ms": percentiles(skew), "rejected": rejects, "guide": modes,
                "reasons": holds, "projection_ready": ready, "control_requests": 0, "offline": True}
    finally:
        t.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--engine", required=True)
    p.add_argument("--calibration", required=True)
    args = p.parse_args()
    print(json.dumps(replay(sys.stdin.buffer, args.engine, args.calibration), allow_nan=False))
