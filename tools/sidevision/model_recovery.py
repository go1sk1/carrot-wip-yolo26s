"""Recover an inactive, unmarked R2 factory preload on the protected DATA volume.

Never create a bundle receipt for existing bytes. The original Jetlink updater
must re-extract a signed bundle, check the model and probe the candidate.
"""
import hashlib
import os
from pathlib import Path
import stat
import time

from .driving_models import MODELS
from .mobile_setup import read_json
from . import model_switch

HOST = model_switch.HOST
DATA = Path('/run/carrot-data/runtime')
STORAGE = Path('/run/carrot-storage.json')
BOOT_STATUS = Path('/run/carrot-jetlink-boot-update.json')
# Factory image distributed with CD210. Match both the original ONNX identity
# and the NAS bundle pinned in comma's signed host_release.json.
KEY = 'n16'
_, SHA, COMMIT = MODELS[KEY]
PRELOAD = {'format': 1, 'preloaded_model': {'sha256': SHA, 'bytes': 814591107}}
BUNDLE_SHA = 'ed22268f318a9db35de78049b0bc88ebfb09df00c9c661c558bb32e23cf98ccd'
BUNDLE_BYTES = 67195643
COLLISION = 'Existing release has a different identity'


def unmarked(host):
    release = host/'releases'/COMMIT
    return release.is_dir() and not release.is_symlink() and not os.path.lexists(release/'.bundle-sha256')


def failed_selection(status):
    link = status.get('jetlink')
    return (isinstance(link, dict) and status.get('selected') == status.get('effective') == KEY
            and link.get('state') == 'updating' and link.get('fresh') is True
            and link.get('active') is False and (link.get('update_error') == 'release_identity'
            or ('update_error' not in link and link.get('reason') == 'Jetson 업데이트 실패 · 재시도 대기')))


def boot_conflict():
    # Even with legacy comma software, never act on the generic UI string alone.
    status = read_json(BOOT_STATUS, 4096)
    stamp = status.get('updated')
    return (status.get('state') == 'failed' and status.get('error') == COLLISION
            and type(stamp) in (float, int) and 0 <= time.monotonic() - stamp < 3)


def owned(path, *, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022:
        raise ValueError('젯슨 설치 경로의 소유권을 확인하지 못했습니다.')


def candidate(host):
    if not unmarked(host):
        return None
    if not host.samefile(DATA) or read_json(STORAGE).get('state') != 'protected':
        raise ValueError('젯슨 DATA 보호 상태를 확인할 수 없습니다.')
    release = host/'releases'/COMMIT
    for path in (host, release.parent, release, host/'updates'):
        owned(path, directory=True)
    owned(host/'protected-runtime.json')
    owned(release/'SOURCE_COMMIT')
    current = (host/'current').resolve(strict=True)
    backup = release.with_name('preloaded-' + COMMIT)
    if (current.parent != release.parent or current.samefile(release)
            or current.name not in {m[2] for m in MODELS.values()}
            or (current/'SOURCE_COMMIT').read_text().strip() != current.name
            or read_json(host/'protected-runtime.json') != PRELOAD
            or (release/'SOURCE_COMMIT').read_text().strip() != COMMIT
            or os.path.lexists(backup)
            or any(os.path.lexists(host/'updates'/name) for name in ('pending.json', 'transaction.json'))):
        raise ValueError('기존 모델 또는 진행 중인 업데이트를 보존했습니다.')
    return release, backup


def preserve_preload(host, gate):
    paths = candidate(host)
    if not paths:
        return False
    gate()  # Recheck fresh boot, choice and vehicle facts immediately before the rename.
    if candidate(host) != paths:
        raise ValueError('젯슨 모델 준비 상태가 변경됐습니다.')
    release, backup = paths
    # Same filesystem. An interruption leaves either the original directory
    # or its backup. The boot gate already knows how to stage an absent target.
    release.rename(backup)
    fd = os.open(release.parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return True


def before_reboot(gate):
    """The boot gate owns this lock until handoff. Defer a busy gate to recover()."""
    import fcntl
    with Path('/run/carrot-jetlink-update.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        preserve_preload(HOST, gate)


def recover(root, manager):
    """One fixed signed action. No paths, boot decisions or IDs from a browser."""
    with manager.update_lock(root):
        if manager.state(root).get('transaction') or not boot_conflict() or not candidate(HOST):
            return False
        initial = model_switch.request()
        if not failed_selection(initial):
            return False
        expected = {'boot_id': initial['boot_id'], 'selected': KEY}
        def sample():
            value = model_switch.request()
            model_switch.require_expected(value, expected)
            if not failed_selection(value) or not boot_conflict():
                raise ValueError('모델 업데이트 상태가 변경됐습니다.')
            return value['vehicle_mode']
        gate = manager.MaintenanceGate(sample=sample)
        gate()
        model_switch.compatibility(root, HOST, verify_models=True)
        archive = HOST/'updates'/(COMMIT+'.tar.gz')
        owned(archive)
        if archive.stat().st_size != BUNDLE_BYTES:
            raise ValueError('주행 모델 설치 파일의 크기가 다릅니다.')
        digest = hashlib.sha256()
        with archive.open('rb') as stream:
            while block := stream.read(1 << 20):
                digest.update(block)
        if digest.hexdigest() != BUNDLE_SHA:
            raise ValueError('주행 모델 설치 파일을 검증하지 못했습니다.')
        return preserve_preload(HOST, gate)
