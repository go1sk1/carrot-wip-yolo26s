"""Extract time-aligned front camera pairs from one local C3X segment, for offline testing only.

Outputs JSON lines to a pipe. No publishers, service sockets, planner files or controls.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

from yolop.comma_source import CommaSource, nv12_preview
from yolop.config import Config
from yolop.data import Frame, Pair
from yolop.protocol import encode, pack_pair
from yolop.sync import validate_pair


class Playback(dict):
    def __init__(self):
        super().__init__()
        self.alive, self.valid, self.logMonoTime = {}, {}, {}

    def feed(self, ev):
        name = ev.which()
        self[name] = getattr(ev, name)
        self.alive[name] = True
        self.valid[name] = bool(ev.valid)
        self.logMonoTime[name] = ev.logMonoTime


def complete_prefix(data):
    """Some final route segments end mid-message. Never synthesize the missing bytes."""
    i = 0
    while i + 8 <= len(data):
        count = struct.unpack_from("<I", data, i)[0] + 1
        if count > 512:
            raise ValueError("invalid Cap'n Proto segment header")
        table = 4 * ((count+2)//2*2)
        if i+table > len(data):
            break
        words = sum(struct.unpack_from("<" + "I"*count, data, i+4))
        end = i + table + 8*words
        if end > len(data):
            break
        i = end
    if i < len(data):
        print(json.dumps({"truncated_tail_bytes":len(data)-i}), file=sys.stderr)
    return data[:i]


def sample_models(directory, first, count):
    import zstandard
    from openpilot.cereal import log

    cfg = Config()
    source = CommaSource(SimpleNamespace(cfg=cfg), "offline")
    wanted = {"carState", "modelV2", "liveCalibration", "livePose", "carControl", "selfdriveState",
              "navInstruction", "carrotMan", "liveTracks", "roadCameraState", "wideRoadCameraState"}
    events, idx, camera = [], {"road": {}, "wide": {}}, {"road": {}, "wide": {}}
    failures = Counter()
    number = int(directory.name.split("--")[-1])
    with (directory / "rlog.zst").open("rb") as f:
        with zstandard.ZstdDecompressor().stream_reader(f) as stream:
            data = stream.read()
    for ev in log.Event.read_multiple_bytes(complete_prefix(data)):
        name = ev.which()
        if name in ("roadEncodeIdx", "wideRoadEncodeIdx") and ev.valid:
            info = getattr(ev, name)
            key = "road" if name == "roadEncodeIdx" else "wide"
            if info.segmentNum == number:
                idx[key][info.frameId] = info.segmentId, info.timestampEof
        elif name in ("roadCameraState", "wideRoadCameraState") and ev.valid:
            info = getattr(ev, name)
            key = "road" if name == "roadCameraState" else "wide"
            camera[key][info.frameId] = (info.timestampEof, str(info.sensor))
            events.append(ev)
        elif name in wanted:
            events.append(ev)
    sm = Playback()
    selected = []
    for ev in sorted(events, key=lambda e: e.logMonoTime):
        sm.feed(ev)
        if ev.which() == "liveTracks" and ev.valid:
            source.radar_sample(ev.liveTracks, int(ev.logMonoTime))
        if ev.which() != "modelV2":
            continue
        try:
            m = source.model_from_sm(sm, ev.logMonoTime)
            r, rt = idx["road"][m.road_frame_id]
            w, wt = idx["wide"][m.wide_frame_id]
            if not first <= r < first + count:
                continue
            for cam, fid, stamp in (("road", m.road_frame_id, rt), ("wide", m.wide_frame_id, wt)):
                observed, sensor = camera[cam][fid]
                if observed != stamp or sensor not in ("ox03c10", "ar0231", "os04c10"):
                    raise ValueError("camera_identity_mismatch")
            selected.append((m, r, w, rt, wt, ev.logMonoTime))
        except (ValueError, KeyError, AttributeError) as exc:
            failures[str(exc)[:60]] += 1
    print(json.dumps({"selected": len(selected), "segment_rejections": failures}), file=sys.stderr)
    return selected


def decode_images(path, indices):
    import av

    if not indices:
        return
    last = max(indices)
    with av.open(str(path)) as vid:
        stream = vid.streams.video[0]
        stream.thread_count = 2
        for i, frame in enumerate(vid.decode(stream)):
            if i in indices:
                raw = frame.to_ndarray(format="nv12")
                buffer = SimpleNamespace(width=frame.width, height=frame.height, stride=frame.width,
                                         uv_offset=frame.width * frame.height, data=raw)
                yield i, nv12_preview(buffer)
            if i >= last:
                return


def samples(directory, first, count):
    import cv2
    cv2.setNumThreads(1)
    selected = sample_models(directory, first, count)
    road = decode_images(directory / "fcamera.hevc", {v[1] for v in selected})
    wide = decode_images(directory / "ecamera.hevc", {v[2] for v in selected})
    ri, wi, a, b = -1, -1, None, None
    for m, r, w, rt, wt, now in selected:
        while ri < r:
            ri, a = next(road)
        while wi < w:
            wi, b = next(wide)
        if ri != r or wi != w:
            raise ValueError("unexpected video order")
        pair = Pair(Frame("road", m.road_frame_id, rt, m.session, a),
                    Frame("wide", m.wide_frame_id, wt, m.session, b), m)
        validate_pair(pair, now, Config())
        yield now, pair


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("directory", type=Path)
    arg.add_argument("--first", type=int, default=40)
    arg.add_argument("--count", type=int, default=40)
    args = arg.parse_args()
    if not 0 <= args.first < 1300 or not 1 <= args.count <= 1200:
        arg.error("invalid segment range")
    for stamp, pair in samples(args.directory, args.first, args.count):
        sys.stdout.buffer.write(encode({"now": stamp, "pair": pack_pair(pair)}) + b"\n")
