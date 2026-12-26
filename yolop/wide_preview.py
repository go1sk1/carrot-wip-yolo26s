"""Read the wide JPEG already published by the Jetson camera receiver.

Display only. Never open VisionIPC, write a viewer lease, or feed a model.
"""
from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .preview_paths import MAX_AGE, Exposure, segments


RECEIVER = Path("/run/n16-cutin")
PREVIEW_LIFETIME = .5
MAX_JPEG = 20 * 1024


def preview_jpeg(image):
    """Fit the display copy in the same budget as the receiver JPEG.

    The deployed proxy may return only the first 32 KiB of a response.
    Reserve room for base64 expansion, path points, metadata and HTTP headers.
    Do not resize, recompress or overwrite the image used by the model.
    """
    quality = 80
    for _ in range(4):
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return None
        if len(encoded) <= MAX_JPEG:
            return encoded.tobytes()
        quality = max(3, int(quality * min(.8, MAX_JPEG / len(encoded))))
    return None


@dataclass(frozen=True)
class Picture:
    jpeg: bytes
    expires: float
    source: str
    capture_ms: int
    frame_id: int
    confidence: float | None = None
    corrected: bool = False
    paths: dict | None = None
    exposure: Exposure | None = None

    def response(self, native=None):
        # The installed same-origin proxy forwards the body, not custom headers.
        # Repeated reads of one exposure must not renew its lifetime.
        now = time.monotonic()
        remaining = int((self.expires - now) * 1000)
        if remaining <= 0:
            return {}
        paths, path_ms = self.paths, remaining
        if self.source == "camera" and native:
            line, expires = native
            path_ms = min(remaining - int((PREVIEW_LIFETIME - MAX_AGE)*1000),
                          int((expires - now)*1000))
            paths = {"comma": line} if path_ms > 0 else None
        return dict(jpeg=base64.b64encode(self.jpeg).decode("ascii"), source=self.source,
                    capture_ms=self.capture_ms, frame_id=self.frame_id,
                    valid_ms=remaining, confidence=self.confidence, paths=paths,
                    path_valid_ms=path_ms if paths else 0)


def projected_paths(frame, model, camera, result):
    """Viewer only. The guide centre is not the model path or its correction."""
    alignment = result.get("alignment") or {}
    if (camera is None or model is None or not model.path_usable or
            frame.camera != "wide" or camera.camera != "wide" or
            frame.session != model.session or result.get("session") != model.session or
            result.get("model_id") != model.model_id or result.get("timestamp_ns") != model.timestamp_ns or
            result.get("model_frame_id") != model.model_frame_id or
            frame.frame_id != model.wide_frame_id or result.get("wide_frame_id") != frame.frame_id or
            result.get("wide_capture_ns") != frame.capture_ns or
            result.get("calibrated_projection") is not True or alignment.get("approved") is not True or
            alignment.get("ready") is not True or alignment.get("reason") or
            alignment.get("camera") != "wide" or (result.get("calibration") or {}).get("wide") != camera.revision):
        return None

    x, y = np.asarray(model.path_x), np.asarray(model.path_y)

    size = frame.image.shape[1::-1]

    paths = {}
    try:
        base = segments(camera, size, x, y)
        if not base:
            return None
        paths["comma"] = base
        change, guide = result.get("path_correction"), result.get("guide")
        if (not result.get("hold") and change and guide and change["turn"] == model.direction and
                change["mode"] == guide["mode"] and tuple(change["x"]) == model.path_x):
            dy = np.asarray(change["delta_y"], dtype=float)
            lo, hi = max(5., guide["start"]), min(30., guide["end"])
            if (dy.shape == x.shape and np.isfinite(dy).all() and 0 < np.max(abs(dy)) <= .35 and
                    not np.any(dy[(x < lo) | (x > hi)])):
                corrected = segments(camera, size, x, y + dy, lo, hi)
                if corrected:
                    paths["yolop"] = corrected
    except (KeyError, ValueError, TypeError, OverflowError, cv2.error):
        # A missing line must not blank a valid video frame.
        pass
    return paths or None


def _read(path):
    with path.open("rb") as f:
        raw = f.read(128 * 1024 + 1)
    if len(raw) > 128 * 1024:
        raise ValueError("oversized receiver record")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError("invalid receiver record")
    return record


def read_preview(root, reflection, after=-1, *, exact=None):
    """Use only matching live receiver records, independently of the YOLOP relay."""
    try:
        video = _read(root / "video.json")
        frame = video["frame"]
        if not isinstance(frame, dict) or type(frame["capture_ns"]) is not int or frame["capture_ns"] <= 0:
            return None
        capture_ms = frame["capture_ns"] // 1_000_000
        if capture_ms <= after or (exact is not None and (frame["frame"], frame["capture_ns"]) != exact):
            return None
        link = _read(root / "link.json")
        now = time.monotonic()
        session, received, updated = video["session"], video["received"], link["updated"]
        if (video["camera"] != "wide" or not isinstance(session, str) or not session or
                link["connected"] is not True or link["session"] != session or
                any(type(t) not in (int, float) or not 0 <= now - t < PREVIEW_LIFETIME
                    for t in (received, updated))):
            return None
        size = frame["width"], frame["height"]
        jpeg = frame["jpeg"]
        if (size not in ((384, 240), (640, 400)) or type(frame["frame"]) is not int or frame["frame"] < 0 or
                not isinstance(jpeg, str) or not 0 < len(jpeg) <= 27308):
            return None
        # Epochs differ between devices. Only subtract times from the same clock.
        age = video.get("source_age", 0.)
        if type(age) not in (int, float) or not 0 <= age < PREVIEW_LIFETIME:
            return None
        if "reply_ns" in video:
            if type(video["reply_ns"]) is not int or video["reply_ns"] < frame["capture_ns"]:
                return None
            age = max(age, (video["reply_ns"] - frame["capture_ns"]) * 1e-9)
        expires = received + PREVIEW_LIFETIME - age
        if now >= expires:
            return None
        blob = base64.b64decode(jpeg, validate=True)
        if not 0 < len(blob) <= MAX_JPEG or not blob.startswith(b"\xff\xd8") or not blob.endswith(b"\xff\xd9"):
            return None
        image = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != size[::-1]:
            return None
    except (OSError, KeyError, ValueError, TypeError, OverflowError, RecursionError, cv2.error):
        return None

    # The reflection profile is calibrated for the 640x400 preview. Keep
    # native JPEG bytes when no correction applies, including 384x240.
    corrected = False
    if reflection.ready and size == (640, 400):
        try:
            clean = reflection.render(image)
            if clean is not None:
                encoded = preview_jpeg(clean)
                if encoded:
                    blob, corrected = encoded, True
        except cv2.error:
            pass
    if time.monotonic() >= expires:
        return None
    exposure = None
    owner = link.get("driving_model")
    if (isinstance(owner, str) and len(owner) == 64 and all(c in "0123456789abcdef" for c in owner)
            and video.get("driving_model", owner) == owner):
        sensor_size = frame.get("source_width"), frame.get("source_height")
        exposure = Exposure(session, owner, frame["frame"], frame["capture_ns"], sensor_size, size)
    return Picture(blob, expires, "camera", capture_ms, frame["frame"], corrected=corrected, exposure=exposure)
