"""Read-only K5 replay import. All times refer to the originating comma boot."""
from __future__ import annotations
from collections import defaultdict
from compression import zstd
from contextlib import chdir
from dataclasses import dataclass
from pathlib import Path
import re
import math
import os
import sys
from io import BytesIO

import av
import numpy as np

# Load ORT before the Cap'n Proto extension. On Windows the reverse order can
# abort the interpreter during DLL initialisation. Turn-only use needs no ONNX.
if sys.platform=='win32' and not getattr(sys,'frozen',False):
    _dll_dir=os.add_dll_directory(sys.prefix)
try:
    import onnxruntime as ort
except (ImportError,OSError):
    ort=None

# On Windows the native schema loader cannot resolve paths across drive roots.
# Load once from the packaged schema directory before starting worker threads.
with chdir(Path(__file__).resolve().parent):
    import capnp
    SCHEMA = capnp.load("turn.capnp")
DEFAULTS = (Path("E:/주행영상"), Path("E:/젯슨주행데이터/recordings"))
FINGERPRINT = "KIA_K5_DL3_24"

class Stop(Exception):
    pass


@dataclass(frozen=True)
class Segment:
    route: str
    number: int
    path: Path

    @property
    def video(self):
        return self.path / "ecamera.hevc"

    @property
    def log(self):
        return self.path / "rlog.zst"


def discover(roots, notes, check):
    pairs = {}
    seen = set()
    for root in roots:
        if not root.is_dir():
            notes.append(f"폴더 없음 · {root}")
            continue
        for parent, sub, names in os.walk(root, onerror=lambda e: notes.append(str(e))):
            check()
            folder = Path(parent)
            sub[:] = sorted(d for d in sub if d not in {".git", "_internal", "학습결과"}
                            and not (folder/d).is_junction() and not (folder/d).is_symlink())
            if not {"ecamera.hevc", "rlog.zst"}.intersection(names):
                continue
            if folder.resolve() in seen:
                continue
            seen.add(folder.resolve())
            m = re.fullmatch(r"(.+)--(\d+)", folder.name)
            if not m or not all((folder/x).is_file() and (folder/x).stat().st_size
                                for x in ("ecamera.hevc", "rlog.zst")):
                notes.append(f"{folder.name} · 광각/상세 로그 또는 구간 번호 없음")
                continue
            seg = Segment(m[1], int(m[2]), folder)
            key = (seg.route, seg.number)
            if key in pairs:
                notes.append(f"{folder.name} · 같은 주행 구간 중복 제외")
                if seg.video.stat().st_size <= pairs[key].video.stat().st_size:
                    continue
            pairs[key] = seg
    return [pairs[k] for k in sorted(pairs)]


def events(file, check):
    with file.open('rb') as f:
        yield from read_events(f,check)


def read_events(f, check):
    # A camera stopped mid-segment may leave a partial compressed tail.
    # Retain only complete Cap'n Proto messages before that boundary.
    data = bytearray()
    dec = zstd.ZstdDecompressor()
    while chunk := f.read(256 * 1024):
        check()
        while chunk:
            if dec.eof:
                dec = zstd.ZstdDecompressor()
            data.extend(dec.decompress(chunk, max_length=256*1024*1024-len(data)))
            if len(data) >= 256*1024*1024:
                raise ValueError("한 구간의 로그가 처리 한도 초과")
            chunk = dec.unused_data
    try:
        for i, event in enumerate(SCHEMA.Event.read_multiple_bytes(data, traversal_limit_in_words=1<<24)):
            if i % 2048 == 0:
                check()
            if event.valid:
                try:
                    key = event.which()
                except capnp.KjException:
                    continue
                yield key, event
    except capnp.KjException as e:
        if not any(s in str(e).lower() for s in ("premature", "end of", "truncat")):
            raise


@dataclass
class Turn:
    route: str
    a: float
    b: float
    angle: float
    speed: float
    segs: list
    edge: bool
    prior: Segment | None = None
    margins: tuple = ()

    @property
    def key(self):
        return f"{self.route}--{self.segs[0].number}@{self.a:.3f}"

    @property
    def direction(self):
        return "좌회전" if self.angle > 0 else "우회전"

def detect(route, samples, segments):
    # Record segments as a continuous route when the actual clock is continuous.
    if not samples:
        return []
    t, yaw, speed = np.asarray(sorted(samples), dtype=float).T
    turns = []
    i = 0
    while i < len(t):
        if abs(yaw[i]) < .10:
            i += 1
            continue
        j = i
        sign = 1 if yaw[i] > 0 else -1
        while j+1 < len(t) and yaw[j+1]*sign > .055 and 0 < t[j+1]-t[j] < .25:
            j += 1
        angle = math.degrees(np.sum(yaw[i:j]*np.diff(t[i:j+1])))
        if 54 < abs(angle) < 127 and 1.5 <= t[j]-t[i] <= 18:
            sel = [seg for seg, lo, hi in segments if hi >= t[i]-1.6 and lo <= t[j]+3.2]
            edge = i == 0 or j == len(t)-1 or t[i]-t[i-1] >= .25 or t[j+1]-t[j] >= .25
            turns.append(Turn(route, t[i], t[j], angle, np.mean(speed[i:j+1])*3.6, sel, edge))
        i = j+1
    return turns


def scan(segs, notes, check, progress):
    read = defaultdict(list)
    bounds = defaultdict(list)
    for n, seg in enumerate(segs, 1):
        check()
        progress(n, len(segs), f"회전 찾기   {n} / {len(segs)}")
        f = seg.path / "qlog.zst"
        try:
            rows = []
            vehicle = None
            for name, ev in events(f if f.is_file() and f.stat().st_size else seg.log, check):
                if name == "carState":
                    v = ev.carState
                    if v.canValid and not v.canTimeout and abs(v.yawRate) <= 2 and 0 <= v.vEgo < 75:
                        rows.append((ev.logMonoTime*1e-9, v.yawRate, v.vEgo))
                elif name == "carParams":
                    vehicle = ev.carParams.fingerprint
            if vehicle and vehicle != FINGERPRINT:
                notes.append(f"{seg.path.name} · 다른 차량")
            elif rows:
                read[seg.route].extend(rows)
                bounds[seg.route].append((seg, rows[0][0], rows[-1][0]))
            else:
                notes.append(f"{seg.path.name} · 유효 차량 신호 없음")
        except Stop:
            raise
        except Exception as exc:
            notes.append(f"{seg.path.name} · 읽기 실패 · {exc}")
    result = []
    for r in read:
        # Extra CAN history only. Leave the original turn ID, eligible
        # exposure window and ground-truth coverage unchanged.
        lookup = {s.number:(s,hi) for s,_,hi in bounds[r]}
        for turn in detect(r, read[r], bounds[r]):
            previous = lookup.get(turn.segs[0].number-1) if turn.segs else None
            if previous and previous[1] >= turn.a-16.2:
                turn.prior = previous[0]
            # A separate study needs more history at entry and 3 s of CAN
            # labels after exit. Do not alter the original eligible frames.
            turn.margins = tuple(s for s,lo,hi in bounds[r]
                                 if hi >= turn.a-18.5 and lo <= turn.b+5.2 and s not in turn.segs)
            result.append(turn)
    return result


def motion_row(c, t):
    ok = (c.canValid and not c.canTimeout and not c.aeb and not c.faultTemporary
          and not c.faultPermanent and c.gear in (2, 5, 8, 9) and 0 <= c.vEgo <= 60
          and abs(c.yawRate) <= 2 and abs(c.steeringAngleDeg) < 760)
    if ok:
        # Right positive, vehicle coordinates. Raw CAN wheel uses the opposite sign.
        return (t, c.vEgo, -c.yawRate, -c.steeringAngleDeg, int(c.right)-int(c.left))


def prefix_motion(state, prior, first, check):
    """Complete a bounded causal history across the previous minute boundary."""
    if prior is None or not len(state) or first-state[0, 0] > 15.1:
        return state
    rows = []
    for name, ev in events(prior.log, check):
        if name == 'carParams' and ev.carParams.fingerprint not in ('', FINGERPRINT):
            raise ValueError('이전 구간의 차량 정보 불일치')
        if name == 'carState':
            t = ev.logMonoTime*1.e-9
            if first-15.1 <= t < state[0, 0]:
                row = motion_row(ev.carState, t)
                if row:
                    rows.append(row)
    return np.vstack((sorted(rows), state)) if rows else state


def detail(seg, check, observe=None, *, steering=None):
    states, control, out, frames = [], [], [], []
    model, road = {}, {}
    for name, ev in events(seg.log, check):
        t = ev.logMonoTime*1e-9
        if steering is not None and name in ('initData','carParams','liveParameters','modelV2'):
            steering.observe(name,ev)
        if observe and name in ('liveTracks','liveCalibration','modelV2'):
            observe(name,ev,t)
        if name == "carParams":
            fp = ev.carParams.fingerprint
            if fp and fp != FINGERPRINT:
                raise ValueError("다른 차종")
        elif name == "carState":
            row = motion_row(ev.carState, t)
            if row:
                states.append(row)
                if steering is not None:
                    steering.scene.accel.append((ev.logMonoTime,ev.carState.aEgo))
        elif name == "carControl":
            c = ev.carControl
            control.append((t, c.latActive, c.actuators.torque))
        elif name == "carOutput":
            out.append((t, ev.carOutput.actuators.torque))
        elif name == "wideRoadEncodeIdx":
            e = ev.wideRoadEncodeIdx
            frames.append((e.segmentId, e.frameId, e.timestampEof, e.len, e.flags))
        elif name == "roadEncodeIdx":
            e = ev.roadEncodeIdx
            road[e.frameId] = e.timestampEof
        elif name == "modelV2":
            m = ev.modelV2
            pos = m.position
            if len(pos.x) == len(pos.y) == len(pos.t) == 33:
                model[m.frameIdExtra] = (m.frameId, m.timestampEof, np.array(
                    [list(pos.t), list(pos.x), list(pos.y)]))
    if not frames or not states:
        raise ValueError("촬영 시각 또는 차량 상태 없음")
    if any(i != idx or end <= 0 or size <= 0 or (i and frames[i-1][2] >= end)
           for i, (idx, fid, end, size, flags) in enumerate(frames)):
        raise ValueError("광각 프레임 번호·시각 불연속")
    result = states, control, out, frames, model, road
    if steering is not None:
        steering.finish()
        return (*result, steering)
    return result


def decode(seg, frames, selected, check, size=(320,200), *, hardware=False, preview=None):
    if not selected:
        return
    # Raw HEVC and index must match in packet size (except VPS/SPS/PPS).
    # Reject a reordered stream instead of guessing which image is current.
    offsets = np.r_[0, np.cumsum([f[3] for f in frames])].tolist()
    header = seg.video.stat().st_size - offsets[-1]
    start = max((int(f[0]) for f in frames[:min(selected)+1] if f[4] & 8),default=0)
    source = str(seg.video)
    if start > 0 and 0 < header < 2048:
        with seg.video.open('rb') as stream:
            prefix = stream.read(header)
            stream.seek(header+offsets[start])
            raw = stream.read(offsets[min(len(frames),max(selected)+4)]-offsets[start])
            if prefix.startswith(b'\x00\x00\x00\x01@') and raw[:5] in (
                    b'\x00\x00\x00\x01&',b'\x00\x00\x00\x01('):
                source = BytesIO(prefix + raw)
            else:
                start = 0
    else:
        start = 0
    hw=None
    if hardware:
        from av.codec.hwaccel import HWAccel
        hw=HWAccel('d3d11va',allow_software_fallback=False)
    with av.open(source, format='hevc', hwaccel=hw) as video:
        stream = video.streams.video[0]
        if not hardware:
            stream.codec_context.thread_count = 5
        end = max(selected)
        index = start
        for pid, pkt in enumerate(video.demux(stream),start):
            if pid % 25 == 0:
                check()
            if pkt.size and pid < len(frames):
                delta = pkt.size - frames[pid][3]
                if not (delta == 0 or (pid == start and 0 <= delta <= 2048)):
                    raise ValueError(f"광각 영상과 로그 크기 불일치 #{pid}")
            for frame in pkt.decode():
                if frame.pict_type == av.video.frame.PictureType.B or frame.is_corrupt:
                    raise ValueError("순서가 다른 영상 또는 손상 프레임")
                if hardware and not stream.codec_context.is_hwaccel:
                    raise ValueError('GPU 디코더 비활성')
                if index in selected:
                    rgb=frame.reformat(width=size[0], height=size[1], format="rgb24").to_ndarray()
                    if preview is not None:
                        large=frame.reformat(width=preview[0],height=preview[1],format="rgb24").to_ndarray()
                        yield index,rgb,large
                    else:
                        yield index,rgb
                index += 1
                if index > end:
                    return
    if index <= end:
        raise ValueError("광각 영상이 중간에 끝남")
