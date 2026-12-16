"""Register one local JetLink profile on explicit request from the parked viewer.

The owner-signed application pins the complete inputs and recipe. The upstream
archive is a source for this local profile, never published as an upstream
Springbok release. The original signed host updater, keys, current, pending
and all installed model caches remain exclusively under boot-gate control.
"""
from contextlib import ExitStack
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import tarfile
import tempfile
import time
import urllib.parse
import urllib.request

from .driving_models import MODELS, SPRINGBOK, SPRINGBOK_SHA256

HOST = Path('/opt/carrot-jetlink')
PROFILE = 'springbok-32768-v1'
COMMIT = MODELS[SPRINGBOK][2]  # hybrid source revision containing the new contract
CHECKPOINT = 'f22e06e5-3b3f-48d2-a6b9-2f32dc20e707/56320/96459b27-133d-440c-9c50-3eb0f95bcb58/32768'
RUNTIME = dict(arch='aarch64', l4t='36.4.7', tensorrt='10.3.0')
MODEL = dict(sha256=SPRINGBOK_SHA256, size=766137036)
SELECTION = dict(format=1, delivery='local', profile=PROFILE, model=MODEL)
MODEL_URL = ('https://huggingface.co/commaai/openpilot_driving_models/resolve/'
             'a9684c71d33ab16a6ecb235be05543cce29fc985/96459b27-133d-440c-9c50-3eb0f95bcb58/32768/big_driving_supercombo.onnx')
# The SHA-256 and size in the original signed light-speed-2-release.json.
BASE = '7c6be06a5b67b49f48b4a68a5a73336ff199c529'
BASE_URL = f'https://upload.shind0.synology.me/models/jetlink-host-{BASE}/precompiled-runtime.tar.gz'
ARCHIVE = dict(sha256='026453481bdfa271ff9cd4d96067f49ba4e95a7b4bfb8f131c351556113bf5b2', size=64925178)
DOWNLOAD_BYTES = ARCHIVE['size'] + MODEL['size']
PIN = 'openpilot/selfdrive/modeld/jetlink/jetson_model.json'
BUILDER = 'third_party/jetlink/jetlink/server/backends/trt/build.py'


def _digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(2 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def _owned(path, directory=False):
    info = path.lstat()
    kind = stat.S_ISDIR if directory else stat.S_ISREG
    if not kind(info.st_mode) or info.st_uid != 0 or info.st_mode & 0o022 or (not directory and info.st_nlink != 1):
        raise ValueError('젯슨 모델 저장소의 소유권과 권한을 확인하세요.')
    return info


def record(bundle):
    return dict(selection=SELECTION, source_commit=COMMIT, runtime=RUNTIME, storage_format=1, bundle=bundle)


def registered(host, *, verify=False):
    target = host/'local-releases'/PROFILE
    for directory in (host, target.parent, target):
        _owned(directory, True)
    receipt = target/'record.json'
    stamp = _owned(receipt)
    if not 0 < stamp.st_size < 65536:
        return False
    value = json.loads(receipt.read_bytes())
    bundle = value.get('bundle') if isinstance(value, dict) else None
    if (not isinstance(bundle, dict) or set(bundle) != {'size', 'sha256'} or value != record(bundle)
            or type(bundle['size']) is not int or not 0 < bundle['size'] <= 128 << 20
            or not isinstance(bundle['sha256'], str) or len(bundle['sha256']) != 64):
        return False
    # Cheap status polling. Verify full digests during registration and in
    # the existing root-owned JetLink boot updater before engine preparation.
    for name, item in (('model.onnx', MODEL), ('host.tar.gz', bundle)):
        path = target/name
        info = _owned(path)
        if info.st_size != item['size'] or info.st_mtime_ns > stamp.st_mtime_ns:
            return False
        if verify and _digest(path) != item['sha256']:
            return False
    return True


def helpers_ready(root):
    for name in ('cooperative_host.py', 'gpu_schedule.py'):
        installed = root/'tools/sidevision'/name
        if installed.is_symlink() or installed.read_bytes() != Path(__file__).with_name(name).read_bytes():
            return False
    return True


def ready():
    from .mobile_setup import ROOT
    try:
        return helpers_ready(ROOT) and registered(HOST)
    except (OSError, ValueError, TypeError):
        return False


class _Redirects(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        dest = urllib.parse.urlsplit(newurl)
        host = dest.hostname or ''
        if (dest.scheme != 'https' or dest.username is not None or dest.password is not None
                or dest.port not in (443, None) or dest.fragment or req.full_url == BASE_URL
                or not (host == 'huggingface.co' or host.endswith(('.hf.co', '.huggingface.co')))):
            raise ValueError('허용되지 않은 모델 다운로드 주소입니다.')
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download(url, item, path, check, progress, stage, offset):
    progress(stage, offset)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _Redirects())
    count = 0
    with opener.open(url, timeout=25) as source, path.open('xb') as dest:
        if source.status != 200:
            raise ValueError('모델 다운로드를 시작할 수 없습니다.')
        for chunk in iter(lambda: source.read(1 << 20), b''):
            check()
            count += len(chunk)
            if count > item['size']:
                raise ValueError('모델 다운로드 크기를 확인하세요.')
            dest.write(chunk)
            progress(stage, offset + count)
        dest.flush()
        os.fsync(dest.fileno())
    progress('verify', offset + count)
    if count != item['size'] or _digest(path) != item['sha256']:
        raise ValueError('다운로드한 파일의 크기 또는 SHA-256이 일치하지 않습니다.')


def _replacement(name, data):
    if name == 'SOURCE_COMMIT':
        if data != (BASE+'\n').encode():
            raise ValueError('Unexpected base revision')
        return (COMMIT+'\n').encode()
    if name == PIN:
        spec = json.loads(data)
        spec.update(sha256=SPRINGBOK_SHA256, nbytes=MODEL['size'], checkpoint=CHECKPOINT)
        pin = (json.dumps(spec, indent=2)+'\n').encode()
        if hashlib.sha256(pin).hexdigest() != '93feae98a455a6e0ed8a7ed9b145f35e425c46da2739756a44b7894d777ead8a':
            raise ValueError('Springbok input/output contract changed')
        return pin
    if name != BUILDER or hashlib.sha256(data).hexdigest() != '45d7080bf85c897e0cf92980ae1006e4db9205b27ae2e335244f3a4ec657c8c1':
        raise ValueError('Unexpected TensorRT builder')
    # Keep the exported weights, but disable TensorRT's weak FP16 and TF32
    # optimizations for this local release only. A fresh TRT 10.3 mixed build
    # failed the finite-output check even on the initial zero frame.
    original = b'    precision = configure_precision(config, fp16)'
    if data.count(original) != 1:
        raise ValueError('Unexpected precision block')
    return data.replace(original, b"    fp16 = False\n    config.clear_flag(trt.BuilderFlag.TF32)\n"
                        b"    precision = configure_precision(config, fp16)")


def compose(source, target):
    """Stream the pinned archive without extracting or executing it."""
    if source.stat().st_size != ARCHIVE['size'] or _digest(source) != ARCHIVE['sha256']:
        raise ValueError('Invalid base runtime')
    remaining = {'SOURCE_COMMIT', PIN, BUILDER}
    with tarfile.open(source, 'r:gz') as base, tarfile.open(target, 'x:gz', compresslevel=1) as local:
        for member in base:
            stream = base.extractfile(member) if member.isfile() else None
            if member.name in remaining:
                content = _replacement(member.name, stream.read())
                remaining.remove(member.name)
                stream = io.BytesIO(content)
                member.size = len(content)
            local.addfile(member, stream)
    if remaining:
        raise ValueError('Incomplete JetLink runtime')
    with target.open('rb') as stream:
        os.fsync(stream.fileno())
    return dict(size=target.stat().st_size, sha256=_digest(target))


def _sync(directory):
    fd = os.open(directory, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def register(host, gate, progress=None):
    if progress is None:
        def progress(stage, received):
            pass
    _owned(host, True)
    parent = host/'local-releases'
    parent.mkdir(exist_ok=True, mode=0o755)
    _owned(parent, True)
    target = parent/PROFILE
    if target.is_symlink() or target.exists():
        progress('existing', 0)
        if not registered(host, verify=True):
            raise ValueError('기존 Springbok 파일을 확인하세요. 덮어쓰지 않았습니다.')
        return
    if shutil.disk_usage(host).free < (2 * DOWNLOAD_BYTES + (4 << 30)):
        raise ValueError('젯슨 저장 공간을 6GB 이상 확보하세요.')
    last = time.monotonic()

    def check():
        nonlocal last
        if time.monotonic() - last >= 0.75:
            gate()
            last = time.monotonic()

    with tempfile.TemporaryDirectory(dir=parent, prefix='.springbok-') as work:
        staging = Path(work)
        candidate = staging/'profile'
        candidate.mkdir(mode=0o755)
        download(BASE_URL, ARCHIVE, staging/'base.tar.gz', check, progress, 'runtime', 0)
        progress('compose', ARCHIVE['size'])
        bundle = compose(staging/'base.tar.gz', candidate/'host.tar.gz')
        gate()
        download(MODEL_URL, MODEL, candidate/'model.onnx', check, progress, 'model', ARCHIVE['size'])
        progress('register', DOWNLOAD_BYTES)
        with (candidate/'record.json').open('x') as stream:
            json.dump(record(bundle), stream)
            stream.flush()
            os.fsync(stream.fileno())
        for item in candidate.iterdir():
            item.chmod(0o644)
        candidate.chmod(0o755)
        _sync(candidate)
        gate()
        if target.exists() or target.is_symlink():
            raise ValueError('설치 상태가 변경됐습니다. 다시 확인하세요.')
        candidate.rename(target)
        _sync(parent)


def prepare(root, manager, version, progress=None):
    """No user-supplied URL, profile, path, code or reboot parameters."""
    with ExitStack() as stack:
        try:
            stack.enter_context(manager.update_lock(root))
            stack.enter_context(manager.update_lock(root, viewer=True))
            stack.enter_context(manager.idle_backup(root))
        except BlockingIOError as error:
            raise ValueError('업데이트 또는 USB 백업이 끝난 뒤 다시 시도하세요.') from error
        state = manager.state(root)
        if (state.get('active') != version or state.get('transaction') or manager.completion_pending(state)
                or manager.pending_install(root) or manager.park_target(root) or not helpers_ready(root)):
            raise ValueError('젯슨 업데이트와 설정을 먼저 완료하세요.')
        manager.require_setup_boot(root)
        if os.uname().machine != RUNTIME['arch'] or '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text():
            raise ValueError('지원 대상 젯슨 버전을 확인하세요.')
        gate = manager.MaintenanceGate(sample=lambda: manager.park_sample(allow_offroad=True))
        gate()
        register(HOST, gate, progress)
        if not registered(HOST, verify=True):
            raise ValueError('Springbok 등록 확인에 실패했습니다.')
        return {'installed': PROFILE}
