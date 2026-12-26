"""Bounded, local Jetson turn diagnostics. Never a planner input."""
from __future__ import annotations

import base64
import hashlib
import os
from pathlib import Path
from queue import Empty, Full, Queue
import re
import secrets
import shutil
import struct
import threading
import time
import zlib

from . import __version__
from .fusion import guide_points
from .protocol import decode, encode, MAX_BODY

ROOT = Path("/run/carrot-data/yolop-project/turn-records")
LIMIT = 8 * 1024**3
RESERVE = 4 * 1024**3
PART = 16 * 1024**2
HEADER = struct.Struct(">4sI32s")
MAGIC = b"YTR1"
FILE = re.compile(r"turn-[0-9]{19}-[a-f0-9]{12}\.ytr")


def safe_directory(path):
    path = Path(path).absolute()
    if path.resolve() != path or not path.is_dir() or path.is_symlink():
        raise ValueError("record directory")
    if os.name == "posix" and (path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o077):
        raise ValueError("record permissions")
    return path


def recordings(directory):
    for path in sorted(safe_directory(directory).iterdir()):
        if FILE.fullmatch(path.name):
            if (path.is_symlink() or not path.is_file() or path.resolve() != path or
                    path.stat().st_nlink != 1 or (os.name == "posix" and path.stat().st_uid != os.getuid())):
                raise ValueError("unsafe record")
            yield path


def read_records(path):
    """Read intact blocks. Report a partial tail without modifying it."""
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("record path")
    with path.open("rb") as f:
        while True:
            buf = f.read(HEADER.size)
            if not buf:
                return
            if len(buf) != HEADER.size:
                raise EOFError("partial record header")
            magic, size, digest = HEADER.unpack(buf)
            if magic != MAGIC or not 0 < size <= MAX_BODY:
                raise ValueError("record header")
            blob = f.read(size)
            if len(blob) != size:
                raise EOFError("partial record body")
            if hashlib.sha256(blob).digest() != digest:
                raise ValueError("record digest")
            z = zlib.decompressobj()
            raw = z.decompress(blob, MAX_BODY+1)
            if not z.eof or z.unused_data or len(raw) > MAX_BODY:
                raise ValueError("record size")
            yield decode(raw)


class RecordStore:
    def __init__(self, directory, limit=LIMIT, reserve=RESERVE, part=PART):
        self.path = Path(directory).absolute()
        self.path.mkdir(mode=0o700, exist_ok=True)
        self.total = sum(p.stat().st_size for p in recordings(self.path))
        self.limit, self.reserve, self.part = limit, reserve, part
        self.file = None
        self.last_flush = self.space_check = 0.
        self.free = 0
        self.hour = None

    def write(self, row):
        payload = zlib.compress(encode(row), level=1)
        blob = HEADER.pack(MAGIC, len(payload), hashlib.sha256(payload).digest()) + payload
        if len(payload) > MAX_BODY:
            raise ValueError("oversized recording")
        if self.total + len(blob) > self.limit:
            return "quota"
        now = time.monotonic()
        if not self.space_check or now - self.space_check >= 2.:
            self.free = shutil.disk_usage(self.path).free
            self.space_check = now
        if self.free - len(blob) < self.reserve:
            return "space"
        hour = row["at_ns"] // 3_600_000_000_000
        if self.file and (self.file.tell() + len(blob) > self.part or hour != self.hour):
            self.close()
        if self.file is None:
            self.hour = hour
            path = safe_directory(self.path) / f"turn-{row['at_ns']:019d}-{secrets.token_hex(6)}.ytr"
            self.file = os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY |
                                          getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), 0o600), "wb")
            if os.name == "posix":
                fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
        self.file.write(blob)
        self.total += len(blob)
        self.free -= len(blob)
        if now - self.last_flush >= .5:
            self.sync()
        return None

    def sync(self):
        if self.file:
            self.file.flush()
            os.fsync(self.file.fileno())
            self.last_flush = time.monotonic()

    def close(self):
        if self.file:
            try:
                self.sync()
            finally:
                self.file.close()
                self.file = None


def _image(image, ext):
    import cv2
    settings = [cv2.IMWRITE_JPEG_QUALITY, 82] if ext == ".jpg" else [cv2.IMWRITE_PNG_COMPRESSION, 1]
    ok, encoded = cv2.imencode(ext, image, settings)
    if not ok:
        raise ValueError("image encoding")
    return base64.b64encode(encoded).decode("ascii")


def frame_record(pair, result, view):
    """Use the existing decoded wide image. Never store the cabin, GPS or audio stream."""
    image = pair.wide.image
    h, w = image.shape[:2]
    data = dict(model=vars(pair.model), result=result, image_size=[w, h])
    if view is not None:
        mask = view["drive_mask"] | (view["lane_mask"] << 1)
        data.update(mask=_image(mask, ".png"), roi=view.get("roi"), guide=guide_points(view))
    if pair.model.model_frame_id % 5 == 0 or result.get("path_correction"):
        # Exterior forward road strip only. Exclude the windshield edges,
        # dashboard and lower part of the original wide image.
        x, y, x2, y2 = w//8, h*3//8, w*7//8, h*23//40
        data.update(road_strip=_image(image[y:y2, x:x2], ".jpg"), strip_box=[x,y,x2,y2])
    return data


class TurnRecorder:
    """Use put_nowait for producers. All encoding and file I/O stay in this thread."""
    def __init__(self, directory=ROOT, capacity=32, factory=RecordStore):
        self.directory, self.factory = directory, factory
        self.queue = Queue(maxsize=capacity)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="turn-recorder")
        self.status = "starting"
        self.written = self.frames = self.dropped = self.errors = self.total = 0
        self.last_ns = self.last_receipt = self.last_veto = 0
        self.relay_id = None

    def start(self):
        self.thread.start()
        return self

    def put(self, kind, relay, *args):
        if self.stop.is_set() or self.status in ("quota", "unavailable"):
            return False
        try:
            self.queue.put_nowait((time.time_ns(), kind, relay, args))
            return True
        except Full:
            self.dropped += 1
            return False

    def report(self):
        return dict(status=self.status, written=self.written, frames=self.frames, dropped=self.dropped,
                    errors=self.errors, bytes=self.total, limit=LIMIT, last_ns=self.last_ns)

    def close(self):
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=3.)

    def _build(self, at, kind, relay, args):
        if kind == "frame":
            data = frame_record(*args)
        elif kind == "comparison":
            data = args[0]
        elif kind == "trace":
            trace = args[0]
            data = dict(samples=trace.get("samples", []), errors=trace.get("errors", 0))
            receipt, veto = trace.get("receipt"), trace.get("veto")
            if relay != self.relay_id:
                self.last_receipt, self.last_veto, self.relay_id = 0, 0, relay
            if receipt and receipt["timestamp_ns"] > self.last_receipt:
                data["receipt"] = receipt
            if veto and veto["timestamp_ns"] > self.last_veto:
                data["veto"] = veto
            if not data["samples"] and "receipt" not in data and "veto" not in data:
                return None
        elif kind == "ack":
            result, accepted, stamp = args
            data = {k: result[k] for k in ("sequence", "session", "model_frame_id", "model_id", "timestamp_ns")}
            data.update(accepted=accepted, received_ns=stamp)
        else:
            raise ValueError("unknown record")
        return dict(version=__version__, at_ns=at, relay_id=relay, kind=kind, data=data,
                    dropped=self.dropped, errors=self.errors)

    def _run(self):
        try:
            if hasattr(os, "nice"):
                os.nice(5)
            store = self.factory(self.directory)
        except Exception:
            self.status = "unavailable"
            self.errors += 1
            return
        self.status, self.total = ("quota" if store.total >= store.limit else "ready"), store.total
        try:
            while not self.stop.is_set() or not self.queue.empty():
                try:
                    item = self.queue.get(timeout=.6)
                except Empty:
                    store.close()
                    continue
                try:
                    row = self._build(*item)
                    if not row:
                        continue
                    reason = store.write(row)
                    if reason:
                        self.status = reason
                        self.dropped += 1
                        if reason == "quota":
                            return
                        continue
                    self.status, self.total = "ready", store.total
                    self.written += 1
                    self.last_ns = row["at_ns"]
                    if row["kind"] == "frame":
                        self.frames += 1
                    if row["kind"] == "trace" and "receipt" in row["data"]:
                        self.last_receipt = row["data"]["receipt"]["timestamp_ns"]
                    if row["kind"] == "trace" and "veto" in row["data"]:
                        self.last_veto = row["data"]["veto"]["timestamp_ns"]
                except OSError:
                    raise
                except Exception:
                    self.errors += 1
                finally:
                    self.queue.task_done()
        except Exception:
            self.status = "unavailable"
            self.errors += 1
        finally:
            try:
                store.close()
            except Exception:
                self.status = "unavailable"
                self.errors += 1
