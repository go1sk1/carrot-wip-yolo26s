"""Private v5 offers and durable, hash-bound training descriptions.

SSH can stage one offer. The paired app can present PC-signed sealed data.
Descriptions grant no authority and are separate from registered history.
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
import time

from . import inference, runtime

PENDING = 'pc-v5.pending'
MAX_BYTES = 8 << 20
HEADER = 2048
PROTOCOL = 'turnlab-pc-v1'


@contextmanager
def exclusive(root, *, timeout=0):
    # The running observer owns observer.lock. Receiving a private file must
    # neither wait for nor interrupt it. Only manager startup waits briefly
    # for a PC transfer or a list request already in flight.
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
        deadline = time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(.025)
        # Complete an interrupted removal before any inbox, registration,
        # configuration or startup operation can re-use the same digest.
        from . import profile_history
        if os.path.lexists(root/profile_history.REMOVING):
            profile_history.recover_removal(root)
        yield


def unpack(packet):
    head, sep, data = packet.partition(b'\n')
    if not sep or len(head) > HEADER or not 0 < len(data) <= MAX_BYTES:
        raise ValueError('size')
    info = json.loads(head)
    if not isinstance(info, dict) or hashlib.sha256(data).hexdigest() != info.get('id'):
        raise ValueError('model')
    validate_info(info, len(data))
    return info, data


def validate_info(info, size):
    if (not isinstance(info, dict) or set(info) - {'training', 'commit'} != {
            'format', 'id', 'bytes', 'ms', 'drives', 'turns', 'paired', 'courses', 'comparison'} or
            not isinstance(info['id'], str) or not re.fullmatch('[0-9a-f]{64}', info['id'])):
        raise ValueError('description')
    if 'commit' in info and not re.fullmatch('[0-9a-f]{40}',info['commit']):
        raise ValueError('commit')
    for key, lo, hi in [('format', 5, 5), ('bytes', size, size),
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
    if 'training' in info:
        extra = info['training']
        fields = {'views', 'epochs', 'frames', 'holdout', 'original', 'manual', 'left', 'right'}
        if not isinstance(extra, dict) or not set(extra) <= fields | {'wheel1','lateral3','virtual3'}:
            raise ValueError('training')
        for name, value in extra.items():
            if name in fields:
                if type(value) is not int or not 0 <= value <= 10**9:
                    raise ValueError('count')
            elif (score is None or not isinstance(value, list) or len(value) != 2 or
                  any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1e4 for v in value)):
                raise ValueError('pair')


def describe(root, digest, size):
    try:
        info = json.loads(inference._private(root/(digest+'.training.json'), HEADER))
        validate_info(info, size)
        if info['id'] == digest:
            return info
    except (OSError, KeyError, TypeError, ValueError, OverflowError):
        pass  # missing optional metadata never disables a valid rollback
    return None


def remember(root, info):
    # Keep the first trusted summary with the immutable model, independently
    # of approval, activation time, and the one replaceable incoming packet.
    previous = describe(root, info['id'], info['bytes'])
    if previous and ('training' in previous or 'training' not in info) and ('commit' in previous or 'commit' not in info):
        return
    if previous:
        info = {**previous, **info}
    path = root/(info['id']+'.training.json')
    if path.is_symlink() or len(runtime.encode(info)) > HEADER:
        raise ValueError('training file')
    runtime.replace(path, info)
    with path.open('rb') as stream:
        os.fsync(stream.fileno())
    sync(root)


def restore_info(root, info):
    # Restoring a description never changes the active file or inbox.
    validate_info(info,info['bytes'])
    path = root/(info['id']+'.npz')
    data = inference._private(path, MAX_BYTES)
    if hashlib.sha256(data).hexdigest() != info['id']:
        raise ValueError('stored bytes')
    validate_info(info, len(data))
    remember(root, info)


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
            restore_info(root, info)
            return 'current'
        try:
            prev, _ = read(root)
        except FileNotFoundError:
            prev = None
        except (ValueError, TypeError, OverflowError):
            prev = None  # replace a damaged packet only with a fully validated one
        if (prev and prev['id'] == digest and ('training' in prev or 'training' not in info)
                and ('commit' in prev or 'commit' not in info)):
            return 'ready'
        # Do not turn a restored PC pointer into a new candidate. Reading an
        # atomic history snapshot here is advisory. The API rechecks under both locks.
        try:
            records = json.loads(inference._private(root/'history.json', 256 << 10))['entries']
            if any(row['id'] == digest for row in records):
                restore_info(root, info)
                return 'registered'
        except FileNotFoundError:
            pass
        if prev and prev['id'] != digest and prev['ms'] >= info['ms']:
            return 'older'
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
