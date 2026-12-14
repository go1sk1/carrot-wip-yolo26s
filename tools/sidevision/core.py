"""Dependency-free tracking, statistics and reproducible input identity."""
from contextvars import ContextVar
import hashlib
from pathlib import Path
from functools import lru_cache


# Only the USB worker supplies a task-local callback. Standalone inference,
# learning, and Drive readers never inherit its vehicle checks.
io_callback = ContextVar('io_callback', default=None)


def io_checkpoint(*, active=False, fresh=False):
    callback = io_callback.get()
    if callback is not None:
        callback(active=active, fresh=fresh)


def sha256(path):
    io_checkpoint(active=True)
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            io_checkpoint()
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=512)
def _immutable_digest(path, device, inode, size, modified, changed):
    return sha256(path)


def immutable_digest(path):
    """Polling queues only: avoid rereading unchanged immutable artifacts."""
    p=Path(path);s=p.stat()
    return _immutable_digest(str(p.absolute()),s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def percentile(values, q):
    if not values:
        return None
    a = sorted(values)
    p = (len(a) - 1) * q
    lo = int(p)
    return a[lo] + (a[min(lo + 1, len(a) - 1)] - a[lo]) * (p - lo)


def iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - area
    return area / union if union > 0 else 0.0


class Tracker:
    """Class-aware greedy IoU baseline. IDs are not physical identity guarantees."""
    def __init__(self, threshold=0.25, max_gap_s=0.5):
        self.threshold, self.max_gap = threshold, max_gap_s
        self.tracks, self.next_id = {}, 1

    def update(self, detections, timestamp):
        self.tracks = {k: v for k, v in self.tracks.items() if timestamp - v['last'] <= self.max_gap}
        matches = []
        for i, det in enumerate(detections):
            for key, track in self.tracks.items():
                if det['class_id'] == track['class_id']:
                    overlap = iou(det['box'], track['box'])
                    if overlap >= self.threshold:
                        matches.append((overlap, i, key))
        assigned, used = {}, set()
        for _, i, key in sorted(matches, reverse=True):
            if i not in assigned and key not in used:
                assigned[i] = key
                used.add(key)
        result = []
        for i, det in enumerate(detections):
            key = assigned.get(i)
            if key is None:
                key, self.next_id = self.next_id, self.next_id + 1
                history, first = [], timestamp
            else:
                history = self.tracks[key]['history']
                first = self.tracks[key]['first']
            b = det['box']
            center = [(b[0]+b[2])/2, (b[1]+b[3])/2]
            history = (history + [center])[-20:]
            self.tracks[key] = {**det, 'last': timestamp, 'first': first, 'history': history}
            result.append({**det, 'track_id': key, 'first_seen_s': first, 'trail': history})
        return result


def timing_summary(values):
    return {'samples': len(values), 'median_ms': percentile(values, .5), 'p95_ms': percentile(values, .95)}
