"""Coordinate archive readers with USB retirement without blocking inference."""
import hashlib
import os
import re
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def spool_lock(spool, exclusive=False, _name='.archive.lock'):
    if _name not in ('.archive.lock','.transfer.lock','.usb-active.lock') and not re.fullmatch(r'\.(event|source)-[a-f0-9]{64}\.lock',_name):
        raise ValueError('Invalid archive lock identity')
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


@contextmanager
def transfer_lock(spool, exclusive=False):
    """Serialize exporters with each other. Never hold the mutation lock over I/O."""
    with spool_lock(spool, exclusive=exclusive, _name='.transfer.lock') as ready:
        if ready:
            # Respect older clients/retirements already using the archive.
            with spool_lock(spool, exclusive=exclusive) as admitted:
                ready=admitted
        yield ready


def source_lock(spool, source, exclusive=False):
    """Linked rlogs and closed journals have stable names, including shared segments."""
    relative=Path(source).absolute().relative_to(Path(spool).absolute().parent)
    key=hashlib.sha256(relative.as_posix().encode()).hexdigest()
    return spool_lock(spool, exclusive=exclusive, _name=f'.source-{key}.lock')


@contextmanager
def copying(spool, source):
    """Lease just this immutable ZIP until its destination has been verified."""
    from .core import immutable_digest
    source=Path(source)
    if source.is_symlink():
        yield False
        return
    if source.parent==Path(spool):
        try:
            digest=immutable_digest(source)
        except FileNotFoundError:
            yield False
            return
        lease=event_lock(spool,digest)
    else:
        lease=source_lock(spool,source)
    with lease as locked:
        # FIFO may have retired a queued file between listing and admission.
        valid=locked and not source.is_symlink() and source.is_file()
        if valid and source.parent==Path(spool):
            valid=immutable_digest(source)==digest
        yield valid
