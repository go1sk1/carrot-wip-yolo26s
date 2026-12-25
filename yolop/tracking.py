from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import Detection


@dataclass
class Track:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    timestamp_ns: int
    hits: int
    confidence: float
    observed: bool = True


class Tracker:
    """Bounded ground-plane association with ego translation and yaw compensation."""
    def __init__(self, timeout_ms=250):
        self.timeout_ns = timeout_ms * 1_000_000
        self.tracks = {}
        self.next_id = 1
        self.last_ns = 0

    def clear(self):
        self.tracks.clear()
        self.last_ns = 0

    def update(self, detections: list[Detection], timestamp_ns, speed_mps, yaw_rate):
        if self.last_ns and (timestamp_ns <= self.last_ns or timestamp_ns - self.last_ns > self.timeout_ns):
            self.clear()
        self.last_ns = timestamp_ns
        self.tracks = {k: t for k, t in self.tracks.items() if timestamp_ns - t.timestamp_ns <= self.timeout_ns}
        costs = []
        for key, t in self.tracks.items():
            t.observed = False
            dt = (timestamp_ns - t.timestamp_ns) / 1e9
            px = t.x + (t.vx - speed_mps + yaw_rate * t.y) * dt
            py = t.y + (t.vy - yaw_rate * t.x) * dt
            for i, d in enumerate(detections):
                dx, dy = abs(d.x - px), abs(d.y - py)
                if dx < max(2., .15 * d.x) and dy < .9:
                    costs.append((dx / max(2., .15 * d.x) + dy / .9, key, i))
        used_tracks, used_dets = set(), set()
        for _, key, i in sorted(costs):
            if key in used_tracks or i in used_dets:
                continue
            t, d = self.tracks[key], detections[i]
            dt = (timestamp_ns - t.timestamp_ns) / 1e9
            if dt < .01:
                continue
            vx = (d.x - t.x) / dt + speed_mps - yaw_rate * t.y
            vy = (d.y - t.y) / dt + yaw_rate * t.x
            if abs(vx) > 65 or abs(vy) > 8:
                continue
            t.vx, t.vy = .6 * t.vx + .4 * vx, .6 * t.vy + .4 * vy
            t.x, t.y, t.timestamp_ns = d.x, d.y, timestamp_ns
            t.hits += 1
            t.confidence, t.observed = d.confidence, True
            used_tracks.add(key)
            used_dets.add(i)
        for i, d in enumerate(detections):
            if i not in used_dets and len(self.tracks) < 64:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(key, d.x, d.y, speed_mps, 0., timestamp_ns, 1, d.confidence)
        return [t for t in self.tracks.values() if t.observed]

