"""Bounded authenticated transport using standard HMAC-SHA256; no cross-clock age math."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from dataclasses import asdict
from pathlib import Path

MAX_BODY = 2 * 1024 * 1024


def source_clock_ns():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME) if hasattr(time, "CLOCK_BOOTTIME") else time.monotonic_ns()


def encode(value):
    body = json.dumps(value, separators=(",", ":"), allow_nan=False).encode()
    if len(body) > MAX_BODY:
        raise ValueError("message too large")
    return body


def decode(body):
    if not 0 < len(body) <= MAX_BODY:
        raise ValueError("message size")
    return json.loads(body, parse_constant=lambda x: (_ for _ in ()).throw(ValueError("non-finite JSON")))


def signature(key, body):
    return hmac.new(key, body, hashlib.sha256).hexdigest()


def verify(key, body, value):
    if not isinstance(value, str) or not hmac.compare_digest(signature(key, body), value):
        raise ValueError("authentication failed")


def load_key(path):
    p = Path(path)
    if p.is_symlink():
        raise ValueError("key must be a regular file")
    key = p.read_bytes()
    if len(key) != 32:
        raise ValueError("pair key must contain exactly 32 random bytes")
    if os.name != "nt" and p.stat().st_mode & 0o077:
        raise ValueError("pair key permissions must be 0600")
    return key


def create_key(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(secrets.token_bytes(32))


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + secrets.token_hex(6) + ".tmp")
    try:
        with temporary.open("xb") as f:
            f.write(encode(value))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def pack_camera(frame):
    jpeg = frame.image
    if not isinstance(jpeg, bytes):
        import cv2
        ok, jpeg = cv2.imencode(".jpg", jpeg, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            raise ValueError("camera JPEG encoding")
    if not 0 < len(jpeg) <= 500_000:
        raise ValueError("camera JPEG size")
    return {"frame_id": frame.frame_id, "capture_ns": frame.capture_ns,
            "jpeg": base64.b64encode(jpeg).decode()}


def pack_pair(pair):
    return {"model": asdict(pair.model), "cameras": {
        f.camera: pack_camera(f) for f in (pair.road, pair.wide)}}


def unpack_images(session, cameras):
    import cv2
    import numpy as np
    from .data import Frame
    frames = {}
    for name in ("road", "wide"):
        v = cameras[name]
        if not isinstance(v["jpeg"], str) or len(v["jpeg"]) > 700_000:
            raise ValueError("camera JPEG size")
        blob = base64.b64decode(v["jpeg"], validate=True)
        image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if image is None or not 64 <= image.shape[0] <= 720 or not 64 <= image.shape[1] <= 1280:
            raise ValueError("camera image size")
        frames[name] = Frame(name, v["frame_id"], v["capture_ns"], session, image)
    return frames


def unpack_pair(value, images=None):
    from .data import Model, Pair
    m = dict(value["model"])
    m["path_x"], m["path_y"] = tuple(m["path_x"]), tuple(m["path_y"])
    m["mount"] = tuple(m.get("mount", ()))
    m["radar"] = tuple(tuple(row) for row in m.get("radar", ()))
    m["radar_motion"] = tuple(tuple(row) for row in m.get("radar_motion", ()))
    m["lane_x"] = tuple(m.get("lane_x", ()))
    m["lane_probs"] = tuple(m.get("lane_probs", ()))
    m["lane_ys"] = tuple(tuple(y) for y in m.get("lane_ys", ()))
    m["native_lead"] = tuple(m.get("native_lead", ()))
    model = Model(**m)
    frames = images if images is not None else unpack_images(model.session, value["cameras"])
    return Pair(frames["road"], frames["wide"], model)

