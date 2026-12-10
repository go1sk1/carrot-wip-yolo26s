"""Coordinate archive readers with USB retirement without blocking inference."""
import os
import re
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def spool_lock(spool, exclusive=False, _name='.archive.lock'):
    if _name!='.archive.lock' and not re.fullmatch(r'\.event-[a-f0-9]{64}\.lock',_name):raise ValueError('Invalid archive lock identity')
    path=Path(spool)/_name
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink():raise ValueError('Archive lock is a symlink')
    flags=os.O_CREAT | (os.O_RDWR if os.name=='nt' else os.O_RDONLY) | getattr(os,'O_NOFOLLOW',0)
    fd=os.open(path,flags,0o644);locked=False
    try:
        if os.name=='nt':
            import msvcrt
            if os.fstat(fd).st_size==0:os.write(fd,b'0')
            os.lseek(fd,0,os.SEEK_SET)
            try:msvcrt.locking(fd,msvcrt.LK_NBLCK,1);locked=True
            except OSError:pass
        else:
            import fcntl
            try:fcntl.flock(fd,(fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)|fcntl.LOCK_NB);locked=True
            except BlockingIOError:pass
        yield locked
    finally:
        if locked:
            if os.name=='nt':
                os.lseek(fd,0,os.SEEK_SET);msvcrt.locking(fd,msvcrt.LK_UNLCK,1)
            else:fcntl.flock(fd,fcntl.LOCK_UN)
        os.close(fd)


@contextmanager
def event_lock(spool,digest,exclusive=False):
    with spool_lock(spool,exclusive=exclusive,_name=f'.event-{digest}.lock') as locked:
        yield locked
