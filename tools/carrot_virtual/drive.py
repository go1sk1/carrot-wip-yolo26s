"""Private replay inputs. Never imports the vehicle runtime or publishes messages."""
from __future__ import annotations

import bisect
import bz2
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import zipfile

import av
import capnp
from PIL import Image
import zstandard

SCHEMA = Path(__file__).resolve().parent / "schema"
MAX_FRAMES = 2600
MAX_LOG = 384 << 20
MAX_FRAME = 2 << 20
MAX_IMAGES = 240 << 20
LIMIT_MS = 200
CEREAL = None


def init_schema():
    """Run once in the main thread. Windows KJ resolves imports on the current drive."""
    global CEREAL
    if CEREAL is not None:
        return CEREAL
    old = Path.cwd()
    try:
        os.chdir(SCHEMA)
        CEREAL = capnp.load("log.capnp", imports=["."])
    finally:
        os.chdir(old)
    return CEREAL


def number(x, lo=-1e6, hi=1e6):
    if type(x) in (int, float) and math.isfinite(x) and lo <= x <= hi:
        return round(x, 5)
    return None


def safe_bool(x):
    return x if type(x) is bool else None


def car(v):
    return dict(speed=number(v.get("vEgo"), -30, 120), accel=number(v.get("aEgo"), -40, 40),
                angle=number(v.get("steeringAngleDeg"), -1500, 1500), left=safe_bool(v.get("leftBlinker")),
                right=safe_bool(v.get("rightBlinker")), brake=safe_bool(v.get("brakePressed")),
                gas=safe_bool(v.get("gasPressed")), lights=safe_bool(v.get("brakeLights")),
                gear=str(v.get("gearShifter", "unknown"))[:12])


def track(v, lead=False):
    if lead and v.get("status") is not True:
        return None
    vals = [number(v.get(k), *bounds) for k, bounds in (
        ("dRel", (-20, 240)), ("yRel", (-30, 30)), ("vRel", (-120, 120)))]
    if None in vals or (vals[0] == 0 and vals[1] == 0):
        return None
    idx = number(v.get("radarTrackId" if lead else "trackId"), -1, 2**63)
    return dict(d=vals[0], y=vals[1], dv=vals[2], id=idx, radar=bool(v.get("radar" if lead else "measured")))


def radar(v):
    lead = track(v.get("leadOne") or {}, True)
    risk = track(v.get("leadCutInRisk") or {}, True)
    neighbors = []
    for key in ("leadLeft", "leadRight", "leadTwo"):
        t = track(v.get(key) or {}, True)
        if t and t not in neighbors and t != lead:
            neighbors.append(t)
    return dict(lead=lead, risk=risk, neighbors=neighbors)


def paths(v):
    lines = []
    for ln, prob in zip(v.get("laneLines", [])[:4], v.get("laneLineProbs", [])):
        if (number(prob, 0, 1) or 0) < .35:
            continue
        lines.append(line(ln))
    return dict(lines=lines, path=line(v.get("position", {})))


def line(ln):
    points = zip(ln.get("x", [])[:64], ln.get("y", [])[:64])
    return [(round(x, 2), round(y, 2)) for x, y in points
            if number(x, -5, 150) is not None and number(y, -20, 20) is not None]


@dataclass
class Drive:
    kind: str
    frames: list
    fingerprint: str
    timing: str
    skipped: int = 0

    def __post_init__(self):
        if not 2 <= len(self.frames) <= MAX_FRAMES:
            raise ValueError("한 구간에 2~2,600프레임이 필요합니다.")
        self.times = [f["t"] for f in self.frames]
        gaps = [b-a for a, b in zip(self.times, self.times[1:])]
        if (self.times[0] != 0 or any(not 0 < t <= 10 for t in gaps) or self.times[-1] > 180
                or not all(math.isfinite(t) for t in self.times)):
            raise ValueError("영상 시각이 역전됐거나 비정상적인 공백이 있습니다.")
        self.interval = statistics.median(gaps)
        self.duration = self.times[-1]+self.interval
        self.events = []
        active = set()
        for i, f in enumerate(self.frames):
            current = set(event_names(f))
            if gaps and i and gaps[i-1] > max(self.interval*1.8, .12):
                self.events.append((i, "영상 간격"))
            self.events.extend((i, label) for label in sorted(current-active))
            active = current

    def at(self, t):
        return max(0, bisect.bisect_right(self.times, t)-1)


def event_names(f):
    c = f.get("car", {})
    ctl = f.get("ctl", {})
    if c.get("left") or c.get("right"):
        yield "방향지시등"
    if c.get("brake"):
        yield "브레이크"
    if c.get("accel") is not None and c["accel"] <= -1.5:
        yield "감속"
    if f.get("radar", {}).get("risk") or f.get("cutin"):
        yield "진입 후보"
    if ctl.get("enabled"):
        yield "보조 켜짐"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def log_for(video):
    for name in ("rlog.zst", "rlog.bz2", "rlog"):
        p = video.with_name(name)
        if p.is_file():
            return p
    raise ValueError("영상과 같은 폴더에 rlog.zst 또는 rlog.bz2가 필요합니다.")


def find_drives(root):
    """Only inspect the selected local replay folder. Do not follow linked directories."""
    seen = set()
    result = []
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and
                          not (Path(folder) / d).is_symlink() and not os.path.isjunction(Path(folder) / d))
        for name in ("qcamera.ts", "qcamera.mp4", "fcamera.hevc"):
            if name not in files:
                continue
            p = Path(folder) / name
            try:
                log = log_for(p)
                if p.is_symlink() or log.is_symlink() or p.stat().st_size > 512 << 20:
                    continue
                key = (digest(p), digest(log))
            except (OSError, ValueError):
                continue
            if key not in seen:
                result.append(p)
                seen.add(key)
            break
        if len(result) >= 100:
            break
    return result


def log_data(path, index_name):
    if path.stat().st_size > MAX_LOG:
        raise ValueError("한 구간의 로그가 너무 큽니다.")
    with path.open("rb") as stream:
        prefix = stream.read(4)
        stream.seek(0)
        if prefix == b"\x28\xb5\x2f\xfd":
            with zstandard.ZstdDecompressor().stream_reader(stream) as dec:
                raw = dec.read(MAX_LOG+1)
        elif prefix.startswith(b"BZh"):
            with bz2.open(stream, "rb") as dec:
                raw = dec.read(MAX_LOG+1)
        else:
            raw = stream.read(MAX_LOG+1)
    if len(raw) > MAX_LOG:
        raise ValueError("로그 압축 해제 한도를 초과했습니다.")
    idx, streams, skipped = [], defaultdict(list), 0
    for e in init_schema().Event.read_multiple_bytes(raw):
        try:
            key = e.which()
        except capnp.KjException:  # New, unrelated union arm in a later log.
            skipped += 1
            continue
        if key == index_name:
            x = getattr(e, key)
            idx.append((int(x.segmentId), int(x.timestampSof), int(x.frameId)))
            if len(idx) > MAX_FRAMES:
                raise ValueError("한 번에 한 구간을 선택하세요.")
            continue
        if key not in ("carState", "carControl", "radarState", "modelV2", "liveTracks"):
            continue
        row = {}
        if e.valid:
            if key == "carState":
                x = e.carState
                row["car"] = car({n: getattr(x, n) for n in ("vEgo", "aEgo", "steeringAngleDeg",
                    "gearShifter", "leftBlinker", "rightBlinker", "brakePressed", "gasPressed", "brakeLights")})
            elif key == "carControl":
                x = e.carControl
                row["ctl"] = dict(enabled=x.enabled, lateral=x.latActive, longitudinal=x.longActive,
                    torque=number(x.actuators.torque, -1.1, 1.1), accel=number(x.actuators.accel, -30, 30))
            elif key == "liveTracks":
                if len(e.liveTracks.points) > 512:
                    raise ValueError("레이더 트랙 수가 비정상적입니다.")
                row["tracks"] = [p for x in e.liveTracks.points if (p := track(x.to_dict()))]
            elif key == "radarState":
                x = e.radarState
                row["radar"] = radar({n: getattr(x, n).to_dict() for n in
                                     ("leadOne", "leadTwo", "leadLeft", "leadRight", "leadCutInRisk")})
                row["cutin"] = bool(len(x.leadsCutIn))
            else:
                x = e.modelV2
                row.update(paths(dict(laneLines=[l.to_dict() for l in x.laneLines],
                                      laneLineProbs=list(x.laneLineProbs), position=x.position.to_dict())))
                action = x.sidevisionTrack
                if action.active:
                    row["track_request"] = dict(lateral=action.lateralActive, longitudinal=action.longitudinalActive,
                        delta=number(action.curvatureDelta), limit=number(action.accelerationLimit))
        streams[key].append((int(e.logMonoTime), row))
        if len(streams[key]) > 40000:
            raise ValueError("한 구간의 메시지 수를 초과했습니다.")
    idx.sort()
    if (len(idx) < 2 or idx[0][1] <= 0 or not streams.get("carState") or
            any(n != i or i and (t <= idx[i-1][1] or fid <= idx[i-1][2])
                for i, (n, t, fid) in enumerate(idx))):
        raise ValueError("카메라 인덱스 또는 차량 상태를 확인할 수 없습니다.")
    return synchronize(idx, streams), skipped


def synchronize(idx, streams):
    """Permit only a valid, recent sample at or before shutter start."""
    values = {}
    for k, seq in streams.items():
        seq.sort(key=lambda e: e[0])
        values[k] = ([v[0] for v in seq], seq)
    frames = []
    for _, ts, fid in idx:
        row = dict(t=(ts-idx[0][1])/1e9, fid=fid)
        for key, (stamps, seq) in values.items():
            i = bisect.bisect_right(stamps, ts)-1
            max_ns = 100_000_000 if key in ("carState", "carControl") else 200_000_000
            if i >= 0 and ts-stamps[i] < max_ns:
                row.update(seq[i][1])
        frames.append(row)
    if not any(f.get("car", {}).get("speed") is not None for f in frames):
        raise ValueError("해당 시각에 유효한 차량 상태가 없습니다.")
    return frames


def camera(path):
    source = log_for(path)
    if path.stat().st_size > 512 << 20:
        raise ValueError("영상은 512MB 이내의 한 구간을 선택하세요.")
    raw_hevc = path.name.lower() == "fcamera.hevc"
    frames, skipped = log_data(source, "roadEncodeIdx" if raw_hevc else "qRoadEncodeIdx")
    n = total = 0
    with av.open(str(path), format="hevc" if raw_hevc else ("mpegts" if path.suffix == ".ts" else "mp4")) as cap:
        for frame in cap.decode(video=0):
            if frame.width > 4096 or frame.height > 2160 or n >= len(frames):
                raise ValueError("영상 크기 또는 프레임 수가 로그와 다릅니다.")
            if not raw_hevc:
                if frame.time is None:
                    raise ValueError("영상에 표시 시각이 없습니다.")
                if n == 0:
                    first = frame.time
                if abs((frame.time-first)-frames[n]["t"]) > .025:
                    raise ValueError("영상 시각과 로그가 25ms 넘게 어긋납니다.")
            img = frame.to_image()
            img.thumbnail((1100, 700))
            buf = io.BytesIO()
            img.save(buf, "JPEG", quality=89)
            frames[n]["jpeg"] = buf.getvalue()
            total += len(frames[n]["jpeg"])
            if total > MAX_IMAGES:
                raise ValueError("영상 메모리 한도를 초과했습니다.")
            n += 1
    if n != len(frames):
        raise ValueError(f"영상 {n}장과 로그 {len(frames)}장이 일치하지 않습니다.")
    return Drive("전방 원본 축소" if raw_hevc else "콤마 주행 기록", frames, digest(path)[:12]+"-"+digest(source)[:12],
                 "녹화 순서 · SOF" if raw_hevc else "영상 PTS · SOF", skipped)


def checked_media(data, expected, wh=None):
    with Image.open(io.BytesIO(data), formats=[expected]) as img:
        if not (1 <= img.width <= 2048 and 1 <= img.height <= 1280) or (wh and img.size != wh):
            raise ValueError("저장 영상의 크기가 맞지 않습니다.")
        img.load()
    return data


def boxes(rows, w, h):
    result = []
    for d in rows[:128]:
        b = d.get("box")
        score = number(d.get("confidence"), 0, 1)
        if (not isinstance(b, list) or len(b) != 4 or score is None or
                any(number(v, 0, (w,h)[i % 2]) is None for i, v in enumerate(b)) or
                b[2] <= b[0] or b[3] <= b[1]):
            continue
        result.append(dict(box=b, confidence=score, label=str(d.get("label", ""))[:18]))
    return result


def event_zip(path):
    frames = []
    if path.stat().st_size > 512 << 20:
        raise ValueError("이벤트 묶음이 너무 큽니다.")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if len(names) > 3000 or len(set(names)) != len(names) or "observations.jsonl" not in names:
            raise ValueError("젯슨 이벤트 ZIP을 선택하세요. 진단이나 로그 전용 ZIP은 사용할 수 없습니다.")
        total = 0

        def read(name, size=MAX_FRAME):
            nonlocal total
            entry = z.getinfo(name)
            total += entry.file_size
            if entry.file_size > size or total > MAX_IMAGES:
                raise ValueError("이벤트 압축 해제 한도를 초과했습니다.")
            return z.read(entry)

        rows = [json.loads(line) for line in read("observations.jsonl", 48 << 20).splitlines() if line.strip()]
        if not 2 <= len(rows) <= 600:
            raise ValueError("이벤트에 시간순 영상이 두 장 이상 필요합니다.")
        stamps = [number(v.get("source_timestamp_eof_ns"), 1, 2**63) for v in rows]
        use_eof = all(t is not None for t in stamps)
        if not use_eof:
            stamps = [number(v.get("received_elapsed_s"), 0, 1e8) for v in rows]
        if None in stamps:
            raise ValueError("이벤트에 시간 정보가 없습니다.")
        for i, v in enumerate(rows):
            t = (stamps[i]-stamps[0]) / (1e9 if use_eof else 1)
            w, h = int(v["width"]), int(v["height"])
            f = dict(t=t, fid=v.get("source_frame_id") if type(v.get("source_frame_id")) is int else i,
                     jpeg=checked_media(read(v["image"]), "JPEG", (w, h)),
                     boxes=boxes(v.get("detections", []), w, h), recorded_ms=number(v.get("camera_to_result_ms"), 0, 1e5))
            masks = v.get("masks") or []
            if isinstance(masks, list) and len(masks) == 2:
                f["masks"] = [checked_media(read(p), "PNG") for p in masks]
            for name, fun, out in (("carState", car, "car"), ("radarState", radar, "radar"), ("modelV2", paths, "")):
                part = (v.get("context") or {}).get(name) or {}
                if number(part.get("received_age_ms"), 0, 200) is not None and isinstance(part.get("value"), dict):
                    d = fun(part["value"])
                    f.update({out:d} if out else d)
            frames.append(f)
    return Drive("젯슨 이벤트", frames, digest(path)[:16], "카메라 EOF" if use_eof else "수신 시각 기준")


def load(path):
    path = Path(path)
    return event_zip(path) if path.suffix.lower() == ".zip" else camera(path)
