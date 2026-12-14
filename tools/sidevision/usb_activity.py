"""Pause removable-storage transfers independently of camera processing."""
from contextlib import ExitStack, contextmanager
from pathlib import Path
import time

from .mobile_manager import parked_sample
from .core import io_callback
from .spool_lock import spool_lock


class BackupPaused(Exception):
    pass


def stationary():
    try:
        return parked_sample() in ('offroad', 'parked_gear')
    except Exception:
        # Lost USB networking, stale facts and engaged assistance all defer work.
        return False


@contextmanager
def backup_window(spool):
    """Re-read current vehicle state during long hash, copy and retirement passes."""
    with ExitStack() as stack:
        next_check = 0.0
        active = False

        def poll(*, active=False, fresh=False):
            nonlocal next_check
            if fresh or time.monotonic() >= next_check:
                if not stationary():
                    raise BackupPaused('P단 정차 또는 주행 종료 후 USB 백업을 다시 눌러 주세요.')
                next_check = time.monotonic() + .5
            if active:
                show()

        def show():
            nonlocal active
            if not active:
                # The kernel releases this on process exit, including power loss.
                active = stack.enter_context(spool_lock(spool, exclusive=True, _name='.usb-active.lock'))
                if not active:
                    raise BackupPaused('다른 USB 백업이 끝나면 다시 시도합니다.')

        poll(fresh=True)
        token = io_callback.set(poll)
        try:
            yield
        finally:
            io_callback.reset(token)


def backup_active(spool):
    """Read the live lease, never a previously saved progress flag."""
    try:
        if not (Path(spool)/'.usb-active.lock').is_file():
            return False
        with spool_lock(spool, _name='.usb-active.lock') as idle:
            return not idle
    except (OSError, ValueError):
        return False


def endpoint(spool):
    # A Linux abstract socket disappears on exit. No queued requests on disk.
    import hashlib
    key = hashlib.sha256(str(Path(spool).resolve()).encode()).hexdigest()[:32]
    return '\0sidevision-usb-' + key


def peer_uid(sock):
    import socket
    import struct
    return struct.unpack('3i', sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]


def manual_backup(spool, *, start=False):
    """Send one local request with no retry or caller-supplied path."""
    import json
    import os
    import socket
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
            client.settimeout(1.)
            client.connect(endpoint(spool))
            if peer_uid(client) not in (0, os.geteuid()):
                raise PermissionError('Unexpected backup service')
            client.sendall(b'start' if start else b'status')
            result = json.loads(client.recv(1024))
            if isinstance(result, dict) and isinstance(result.get('state'), str):
                return result
    except (OSError, ValueError, AttributeError):
        pass
    return {'state': 'unavailable'}
