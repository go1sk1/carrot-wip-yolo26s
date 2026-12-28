"""A single private PC offer. Only the paired SSH user can stage model bytes.

The web API can select an already validated digest, never a filename or upload.
An offer grants no authority and is separate from the registered model history.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile

from . import inference, runtime

PENDING = 'pc-v5.pending'
MAX_BYTES = 8 << 20
HEADER = 2048
PROTOCOL = 'turnlab-pc-v1'


@contextmanager
def exclusive(root):
    # The running observer owns observer.lock. Receiving a private file must
    # neither wait for nor interrupt it. API writers always take this lock last.
    import fcntl
    if not root.is_absolute() or root.resolve() != root:
        raise ValueError('root')
    st = root.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise ValueError('root access')
    flags = os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with os.fdopen(os.open(root/'pc-inbox.lock', flags, 0o600), 'wb') as stream:
        st = os.fstat(stream.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_nlink != 1 or st.st_mode & 0o077:
            raise ValueError('lock')
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def unpack(packet):
    head, sep, data = packet.partition(b'\n')
    if not sep or len(head) > HEADER or not 0 < len(data) <= MAX_BYTES:
        raise ValueError('size')
    info = json.loads(head)
    if (not isinstance(info, dict) or set(info) != {
            'format', 'id', 'bytes', 'ms', 'drives', 'turns', 'paired', 'courses', 'comparison'} or
            not isinstance(info['id'], str) or not re.fullmatch('[0-9a-f]{64}', info['id']) or
            hashlib.sha256(data).hexdigest() != info['id']):
        raise ValueError('model')
    for key, lo, hi in [('format', 5, 5), ('bytes', len(data), len(data)),
                        ('ms', 1, 10**13-1), ('drives', 2, 10**6), ('turns', 1, 10**7),
                        ('paired', 1, 10**8), ('courses', 0, 10**6)]:
        if type(info[key]) is not int or not lo <= info[key] <= hi:
            raise ValueError(key)
    score = info['comparison']
    if score is not None and (not isinstance(score, dict) or set(score) != {'previous', 'before', 'after'} or
                              not isinstance(score['previous'], str) or not re.fullmatch('[a-f0-9]{64}', score['previous']) or
                              any(type(score[k]) not in (int, float) or not math.isfinite(score[k]) or not 0 <= score[k] <= 1e4
                                  for k in ('before', 'after'))):
        raise ValueError('comparison')
    return info, data


def read(root):
    return unpack(inference._private(root/PENDING, HEADER + 1 + MAX_BYTES))


def preview(root, known):
    try:
        info, _ = read(root)
    except FileNotFoundError:
        return None, False
    except (OSError, KeyError, TypeError, OverflowError, ValueError):
        # A damaged offer must not prevent rolling back registered weights.
        return None, True
    return (None if info['id'] in known else info), False


def validate(root, info, data, *, keep=False):
    # Use the exact on-device loader, including private file, archive, shape,
    # numerical and synchronized v5 checks. Never import executable code.
    with tempfile.TemporaryDirectory(dir=root, prefix='.verify-v5-') as folder:
        trial = Path(folder)
        digest = info['id']
        path = trial/(digest+'.npz')
        with path.open('xb') as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        inference.load_model(trial, digest)
        if keep:
            final = root/path.name
            if final.is_symlink():
                raise ValueError('linked file')
            if final.exists():
                if inference._private(final, MAX_BYTES) != data:
                    raise ValueError('stored model')
            else:
                os.replace(path, final)
                sync(root)


def sync(root):
    fd = os.open(root, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def receive(root, packet):
    info, data = unpack(packet)
    digest = info['id']
    with exclusive(root):
        active = inference.settings(root)
        if active['sha256'] == digest:
            return 'current'
        try:
            prev, _ = read(root)
        except FileNotFoundError:
            prev = None
        except (ValueError, TypeError, OverflowError):
            prev = None  # replace a damaged packet only with a fully validated one
        if prev and prev['id'] == digest:
            return 'ready'
        if prev and prev['ms'] >= info['ms']:
            return 'older'
        # Do not turn a restored PC pointer into a new candidate. Reading an
        # atomic history snapshot here is advisory. The API rechecks under both locks.
        try:
            records = json.loads(inference._private(root/'history.json', 256 << 10))['entries']
            if any(row['id'] == digest for row in records):
                return 'registered'
        except FileNotFoundError:
            pass
        validate(root, info, data)
        with tempfile.NamedTemporaryFile(dir=root, prefix='.receive-v5-', delete=False) as f:
            name = Path(f.name)
            try:
                f.write(runtime.encode(info) + data)
                f.flush()
                os.fsync(f.fileno())
                f.close()
                os.replace(name, root/PENDING)
                sync(root)
            finally:
                name.unlink(missing_ok=True)
        if read(root)[0] != info:
            raise ValueError('verification')
        return 'ready'


def main():
    packet = sys.stdin.buffer.read(HEADER + 2 + MAX_BYTES)
    try:
        result = receive(runtime.ROOT, packet)
        response = dict(protocol=PROTOCOL, result=result, packet=hashlib.sha256(packet).hexdigest())
    except BlockingIOError:
        response = dict(protocol=PROTOCOL, error='busy')
    except Exception:
        response = dict(protocol=PROTOCOL, error='invalid')
    sys.stdout.buffer.write(runtime.encode(response))


if __name__ == '__main__':
    main()
