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


RECEIVER = Path("/run/n16-cutin")
PREVIEW_LIFETIME = .5
MAX_JPEG = 20 * 1024


@dataclass(frozen=True)
class Picture:
    jpeg: bytes
    expires: float
    source: str
    confidence: float | None = None
    corrected: bool = False

    def response(self):
        # The installed same-origin proxy forwards the body, not custom headers.
        # Repeated reads of one exposure must not renew its lifetime.
        remaining = int((self.expires - time.monotonic()) * 1000)
        if remaining <= 0:
            return {}
        return dict(jpeg=base64.b64encode(self.jpeg).decode("ascii"), source=self.source,
                    valid_ms=remaining, confidence=self.confidence)


def _read(path):
    with path.open("rb") as f:
        raw = f.read(128 * 1024 + 1)
    if len(raw) > 128 * 1024:
        raise ValueError("oversized receiver record")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError("invalid receiver record")
    return record


def read_preview(root, reflection):
    """Use only matching live receiver records, independently of the YOLOP relay."""
    try:
        video = _read(root / "video.json")
        link = _read(root / "link.json")
        now = time.monotonic()
        session, received, updated = video["session"], video["received"], link["updated"]
        if (video["camera"] != "wide" or not isinstance(session, str) or not session or
                link["connected"] is not True or link["session"] != session or
                any(type(t) not in (int, float) or not 0 <= now - t < PREVIEW_LIFETIME
                    for t in (received, updated))):
            return None
        frame = video["frame"]
        if not isinstance(frame, dict):
            return None
        size = frame["width"], frame["height"]
        jpeg = frame["jpeg"]
        if (size not in ((384, 240), (640, 400)) or type(frame["frame"]) is not int or frame["frame"] < 0 or
                type(frame["capture_ns"]) is not int or frame["capture_ns"] <= 0 or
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
                ok, encoded = cv2.imencode(".jpg", clean, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    blob, corrected = encoded.tobytes(), True
        except cv2.error:
            pass
    if time.monotonic() >= expires:
        return None
    return Picture(blob, expires, "camera", corrected=corrected)
