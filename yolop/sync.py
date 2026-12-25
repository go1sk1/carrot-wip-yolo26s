"""Exact camera IDs; all age comparisons use the comma's clock exclusively."""
from collections import OrderedDict

from .config import Config
from .data import Frame, Model, Pair


class SyncError(ValueError):
    pass


def validate_pair(pair: Pair, source_now_ns: int, cfg: Config):
    m, r, w = pair.model, pair.road, pair.wide
    if not (m.session == r.session == w.session):
        raise SyncError("session_mismatch")
    if r.camera != "road" or w.camera != "wide" or m.main_camera != cfg.model_main_camera:
        raise SyncError("camera_mapping")
    if (r.frame_id, w.frame_id) != (m.road_frame_id, m.wide_frame_id):
        raise SyncError("frame_mismatch")
    if abs(r.capture_ns - w.capture_ns) > cfg.max_pair_skew_ms * 1_000_000:
        raise SyncError("camera_skew")
    main = r if m.main_camera == "road" else w
    if main.frame_id != m.model_frame_id or abs(main.capture_ns - m.timestamp_ns) > cfg.max_model_skew_ms * 1_000_000:
        raise SyncError("model_skew")
    for t in (m.timestamp_ns, r.capture_ns, w.capture_ns):
        if not 0 <= source_now_ns - t <= cfg.max_source_age_ms * 1_000_000:
            raise SyncError("source_expired")


class ExactSynchronizer:
    def __init__(self, cfg: Config, capacity=8):
        self.cfg, self.capacity = cfg, capacity
        self.session = None
        self.frames = {"road": OrderedDict(), "wide": OrderedDict()}
        self.last = -1

    def reset(self, session):
        self.session, self.last = session, -1
        for queue in self.frames.values():
            queue.clear()

    def push(self, frame: Frame):
        if self.session != frame.session:
            self.reset(frame.session)
        queue = self.frames[frame.camera]
        # A duplicate ID may never replace its capture time or pixels.
        if frame.frame_id not in queue:
            queue[frame.frame_id] = frame
        while len(queue) > self.capacity:
            queue.popitem(last=False)

    def match(self, model: Model, source_now_ns: int):
        if self.session != model.session or model.timestamp_ns <= self.last:
            return None
        r = self.frames["road"].get(model.road_frame_id)
        w = self.frames["wide"].get(model.wide_frame_id)
        if r is None or w is None:
            return None
        pair = Pair(r, w, model)
        validate_pair(pair, source_now_ns, self.cfg)
        self.last = model.timestamp_ns
        for queue, frame in ((self.frames["road"], r), (self.frames["wide"], w)):
            for key in list(queue):
                if key <= frame.frame_id:
                    del queue[key]
        return pair

