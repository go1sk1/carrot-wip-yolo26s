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
                    raise BackupPaused('P단 정차 또는 주행 종료를 확인한 뒤 USB 백업을 재개합니다.')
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
