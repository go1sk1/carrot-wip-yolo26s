"""Read the existing Jetlink receiver's modelV2 path for the wide display.

Only the viewer calls this module. No subscriptions, camera leases, inference,
planning inputs, or writes to the receiver. Timestamps on the two hosts have
different origins. Match exposures in the camera clock and expire locally.
"""
from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import struct
import threading
import time

import numpy as np

from .geometry import Calibration
from .wide_pose import pose


HOST = Path("/opt/carrot-jetlink/current")
INPUT_LIMIT = 512 * 1024
BINARY = b"N16B\x01"
EVENTS = ("modelV2", "wideRoadCameraState", "liveCalibration")
MAX_AGE = .20
PAIR_NS = 8_000_000
# Full sensor geometry used by the C3X wide renderer, before JPEG downsampling.
LENSES = {"ox03c10": (1928, 1208, 567.), "ar0231": (1928, 1208, 567.),
          "os04c10": (1344, 760, 425.25)}


@dataclass(frozen=True)
class Exposure:
    session: str
    model_id: str
    frame_id: int
    capture_ns: int
    sensor_size: tuple
    size: tuple


@dataclass(frozen=True)
class Prediction:
    session: str
    model_id: str
    frame_id: int
    stamp: int
    expires: float
    sensor: str
    mount: tuple
    x: tuple
    y: tuple


def segments(camera, size, x, y, start=1., end=30.):
    """No extension outside measured samples or bridging invisible regions."""
    lo, hi = max(x[0], start), min(x[-1], end)
    if not 1 <= lo < hi <= 60:
        return []
    samples = np.linspace(lo, hi, int(np.ceil((hi-lo)*4)) + 1)
    ground = np.column_stack((samples, np.interp(samples, x, y)))
    pixels = camera.pixels(ground, size)
    # The lower part of this K5 wide view shows the bonnet and dashboard.
    # Clip both lines in image space without moving any model points.
    valid = np.flatnonzero(np.isfinite(pixels).all(axis=1) & (pixels[:,1] <= .60 * size[1]))
    runs = np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1)
    return [pixels[run].round(2).tolist() for run in runs if len(run) >= 2]


@lru_cache(maxsize=4)
def _camera(sensor, mount):
    # Use comma's own calibrated pose and measured height. The stricter
    # YOLOP ground registration remains mandatory for all correction proposals.
    if (sensor not in LENSES or len(mount) != 7 or not np.isfinite(mount).all() or
            max(map(abs, mount[:6])) > .30 or not .7 <= mount[6] <= 2.5):
        return None
    w, h, f = LENSES[sensor]
    return Calibration("wide", (w,h), [[f,0.,w/2], [0.,f,h/2], [0.,0.,1.]],
                       [0.]*5, "pinhole", pose(mount, "wide"), [0.,0.,mount[6]],
                       False, "comma-display", max_radius=.85)


def native_line(sensor, mount, x, y, size):
    if (not 4 <= len(x) <= 33 or len(x) != len(y) or not np.isfinite((x,y)).all() or
            abs(x[0]) > 1. or abs(y[0]) > 1.):
        return []
    # At very low speed the first samples can move a few mm backwards
    # under the bonnet. Keep the first forward run crossing the near plane.
    # Never sort, bridge a fold on the road, or extend a stopped path.
    first = next((i for i in range(1, len(x)) if x[i] >= 1.), None)
    if first is None:
        return []
    end = next((i for i in range(first+1, len(x)) if x[i]-x[i-1] <= 1e-5), len(x))
    camera = _camera(sensor, mount)
    return segments(camera, size, x[first-1:end], y[first-1:end]) if camera else []


def _packet(data):
    """Read the receiver's bounded JSON or N16B v1 mailbox. Events come first."""
    if not data.startswith(BINARY):
        raw = json.loads(data)
        events = raw["events"]
        raw["events"] = {name:base64.b64decode(events[name], validate=True) for name in EVENTS}
        return raw
    start = len(BINARY) + 4
    stop = start + struct.unpack_from("!I", data, len(BINARY))[0]
    if not start < stop < len(data):
        raise ValueError("invalid packet header")
    raw = json.loads(data[start:stop])["snapshot"]
    fields = raw["events"]
    # Binary order follows metadata insertion order, then optional crops and
    # camera JPEGs. Only expose the three whitelisted event payloads.
    selected = {}
    offset = stop
    for name, length in fields.items():
        if type(length) is not int or not 0 < length <= 131072 or offset+length > len(data):
            raise ValueError("invalid event length")
        if name in EVENTS:
            selected[name] = data[offset:offset+length]
        offset += length
    # Check the complete payload without decoding or copying any JPEG.
    cameras = raw.get("cameras", {})
    for image in (raw.get("center_v1", {}), *(cameras.get(k, {}) for k in ("wide","road","road_preview"))):
        if "jpeg" in image:
            length = image["jpeg"]
            if type(length) is not int or not 0 < length <= INPUT_LIMIT:
                raise ValueError("invalid image length")
            offset += length
    if offset != len(data):
        raise ValueError("inconsistent packet length")
    raw["events"] = selected
    return raw


def load_schema(host=HOST):
    # Use the same schema as the installed Jetlink receiver. Import lazily
    # so standalone viewing and raw video keep working without pycapnp.
    host = host.resolve(strict=True)
    import capnp
    cereal = host / "openpilot/cereal"
    car = host / "opendbc_repo/opendbc/car"
    return capnp.load(str(cereal / "log.capnp"),
                      imports=[str(p) for p in (cereal, cereal/"include", car, car/"include")])


def _prediction(schema, packet, received, exposure):
    peer = packet["cutin_link"]
    owner = exposure.model_id
    sent, clock, rtt = packet["sent"], peer["now_ns"], peer["roundtrip_ms"]
    if (packet["version"] != 1 or packet["preview_only"] is not False or packet["n16_ready"] is not True or
            len(exposure.session) != 32 or peer["session"] != exposure.session or peer["received"] != received or
            peer["model"] != owner or packet["driving_model"] != owner or
            type(clock) is not int or type(rtt) not in (int,float) or not 0 <= rtt < 70 or
            type(sent) not in (int,float) or not 0 <= clock*1e-9-sent < MAX_AGE):
        return None

    def event(name):
        mono = packet["mono"][name]
        data = packet["events"][name]
        if (packet["alive"][name] is not True or packet["valid"][name] is not True or
                type(mono) is not int or not 0 < mono <= clock or
                not 0 <= sent-mono*1e-9 < (1.5 if name == "liveCalibration" else MAX_AGE) or
                not 0 < len(data) <= 131072):
            raise ValueError("stale camera/model data")
        return schema.Event.from_bytes(data, traversal_limit_in_words=65536, nesting_limit=32)

    def field(message, name):
        if not message.valid or message.which() != name or message.logMonoTime != packet["mono"][name]:
            raise ValueError("event mismatch")
        return getattr(message, name)

    with event("modelV2") as msg:
        model = field(msg, "modelV2")
        stamp, index = model.timestampEof, model.frameIdExtra
        # frameAge compares the road queue with the camera at model start.
        # The actual matching wide exposure can still be current one slot later.
        if (not 0 < stamp <= msg.logMonoTime or index <= 0 or model.frameAge > 1 or
                getattr(model.meta, "cutinModelSha256", owner) != owner or
                not 4 <= len(model.position.x) <= 33 or len(model.position.y) != len(model.position.x)):
            return None
        expires = received + MAX_AGE - (clock-stamp)*1e-9 - rtt*.001
        if time.monotonic() >= expires:
            return None
        x = tuple(model.position.x)
        y = tuple(-v for v in model.position.y)  # right-positive to left-positive
    with event("wideRoadCameraState") as msg:
        wide = field(msg, "wideRoadCameraState")
        sensor = str(wide.sensor)
        if (sensor not in LENSES or LENSES[sensor][:2] != exposure.sensor_size or
                abs(wide.frameId-index) > 2 or abs(wide.timestampEof-stamp) > 106_000_000):
            return None
    with event("liveCalibration") as msg:
        cal = field(msg, "liveCalibration")
        if (str(cal.calStatus) != "calibrated" or len(cal.rpyCalib) != 3 or
                len(cal.wideFromDeviceEuler) != 3 or len(cal.height) != 1):
            return None
        mount = (*cal.rpyCalib, *cal.wideFromDeviceEuler, cal.height[0])
    return Prediction(exposure.session, owner, index, stamp, expires, sensor, mount, x, y)


class CommaPaths:
    """Join the two replace-only mailboxes by exposure, in either arrival order."""
    def __init__(self, root, schema=None):
        self.path = root / "input.packet"
        self.schema = schema
        self.retry_at = 0.
        self.lock = threading.Lock()
        # The camera runs at 20 Hz. A pair displaced by two slots can still
        # be current. Keep compressed pictures only, never an inference queue.
        self.pictures = deque(maxlen=3)
        self.ahead = deque(maxlen=3)

    def _read(self, exposure):
        with self.path.open("rb") as stream:
            data = stream.read(INPUT_LIMIT+9)
        if not 8 < len(data) <= INPUT_LIMIT+8:
            return None
        received = struct.unpack_from("<d", data)[0]
        if not 0 <= time.monotonic()-received < MAX_AGE:
            return None
        with self.lock:
            if self.schema is None:
                if time.monotonic() < self.retry_at:
                    return None
                self.retry_at = time.monotonic()+5.
                self.schema = load_schema()
        return _prediction(self.schema, _packet(data[8:]), received, exposure)

    @staticmethod
    def _matches(model, exposure):
        return (model and model.session == exposure.session and model.model_id == exposure.model_id and
                LENSES[model.sensor][:2] == exposure.sensor_size and
                model.frame_id == exposure.frame_id and abs(model.stamp-exposure.capture_ns) <= PAIR_NS and
                time.monotonic() < model.expires)

    def match(self, picture, after):
        """Return a complete picture, its own line, and whether a pair is pending.

        The newest valid packet is mandatory even on a history hit. If the
        receiver withdraws a packet, do not replay a previously valid model.
        """
        exposure = picture.exposure
        try:
            model = self._read(exposure)
            with self.lock:
                last = self.pictures[-1].exposure if self.pictures else None
                if (not model or (last and (last.session, last.model_id, last.sensor_size) !=
                                  (exposure.session, exposure.model_id, exposure.sensor_size))):
                    self.ahead.clear()
                    self.pictures.clear()
                if not model:
                    return picture, None, False
                if last != exposure:
                    self.pictures.append(picture)
                if 0 < model.frame_id - exposure.frame_id <= 2 and (not self.ahead or self.ahead[-1] != model):
                    self.ahead.append(model)
                # A newer JPEG may have arrived while waiting for modelV2.
                # Return the matching JPEG too, never its path on the newer one.
                older = next((p for p in reversed(self.pictures)
                              if after < p.capture_ms < picture.capture_ms and
                              0 < exposure.frame_id - p.frame_id <= 2 and
                              0 < exposure.capture_ns - p.exposure.capture_ns < 125_000_000 and
                              self._matches(model, p.exposure)), None)
                paired = next((m for m in reversed(self.ahead) if self._matches(m, exposure)), None)
            if self._matches(model, exposure):
                paired = model
            elif model.frame_id == exposure.frame_id:
                return picture, None, False
            elif not paired and older:
                picture, paired = older, model
            if paired:
                line = native_line(paired.sensor, paired.mount, paired.x, paired.y, picture.exposure.size)
                return picture, (line, paired.expires) if line else None, False
            lag = exposure.frame_id - model.frame_id
            wait = (lag in (1, 2) and
                    abs(exposure.capture_ns - model.stamp - lag*50_000_000) <= 25_000_000)
            return picture, None, wait
        except Exception:
            # Decoding the optional native schema can raise a pycapnp-specific
            # exception. A missing, changing or damaged packet never blanks video.
            with self.lock:
                self.ahead.clear()
                self.pictures.clear()
            return picture, None, False
