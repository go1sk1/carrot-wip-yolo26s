"""Dedicated, serial YOLO execution. This filename is pinned by the SSD updater."""
from collections import deque
import json
import math
import os
from pathlib import Path
import tempfile
import time

MODE = 'comma-local-yolo-v1'
LINK = 'sidevision-companion.json'
# Retain the numerical fields when reading recordings from older releases.
GPU_FIELDS = ('wait_ms', 'run_ms', 'window_ms', 'first_busy', 'first_window_ms',
              'in_reply', 'grant_lag_ms', 'reply_ms')
GPU_TIMINGS = tuple(engine+'_'+field for engine in ('road', 'detector') for field in GPU_FIELDS)


class GpuDeferred(RuntimeError):
    pass


def publish_link(directory, identity, revision, connected):
    # A capability check during mixed-version updates, never a GPU time grant.
    record = dict(mode=MODE, enabled=connected, owner_pid=os.getpid(), schedule_id=identity,
                  host_revision=revision, updated=time.monotonic(), driving_engine=False)
    fd, name = tempfile.mkstemp(dir=directory, prefix='.companion-')
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(record, stream, allow_nan=False)
        os.replace(name, Path(directory)/LINK)
    finally:
        Path(name).unlink(missing_ok=True)


class DedicatedVision:
    """One resident worker owns both engines for the lifetime of the process."""
    def __init__(self, directory, clock=time.monotonic, *, identity):
        self.link = Path(directory)/LINK
        self.identity = identity
        self.clock = clock
        self.frame_deadline = None
        self.records = deque(maxlen=2)

    def read_state(self):
        try:
            with self.link.open('rb') as stream:
                value = json.loads(stream.read(4097))
            if (not isinstance(value, dict) or value.get('mode') != MODE
                    or value.get('schedule_id') != self.identity or value.get('driving_engine') is not False
                    or type(value.get('owner_pid')) is not int or value['owner_pid'] <= 0
                    or type(value.get('updated')) not in (int, float) or not math.isfinite(value['updated'])):
                return {}
            os.kill(value['owner_pid'], 0)
            return value
        except (OSError, ValueError, TypeError, OverflowError):
            return {}

    def available(self):
        status = self.read_state()
        return status.get('enabled') is True and 0 <= self.clock()-status['updated'] < 2.5

    def run(self, operation):
        start = self.clock()
        if self.frame_deadline is not None and start >= self.frame_deadline:
            raise GpuDeferred('Expired camera observation')
        result = operation()
        end = self.clock()
        self.records.append({'run_ms': (end-start)*1000})
        if self.frame_deadline is not None and end >= self.frame_deadline:
            raise GpuDeferred('Expired camera observation')
        return result

    def close(self):
        self.frame_deadline = None
