"""Installed in tools/n16_cutin; shared viewer manages independent YOLO projects."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path('/run/carrot-data/yolop-project')
LEGACY = Path('/run/carrot-data/n16-cutin')
LINK = Path('/run/n16-cutin/link.json')
RAW = 'https://raw.githubusercontent.com/go1sk1/carrot-wip-yolo26s/'
CHANNELS = {'yolo26s': RAW + 'jetson-updates/updates/n16-cutin/channel.json',
            'yolop': RAW + 'jetson-updates/updates/yolop/channel.json'}
PYTHON = '/opt/carrot-jetlink/venv/bin/python'
BUSY = threading.Lock()


def read(path, default=None):
    try:
        return json.loads(Path(path).read_bytes())
    except (OSError, ValueError):
        return default


def store(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '-' + secrets.token_hex(6))
    try:
        with tmp.open('x', encoding='utf-8') as f:
            json.dump(value, f, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def selected():
    v = read(ROOT / 'selection.json', {})
    return v.get('project') if v.get('project') in CHANNELS else 'yolo26s'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(url, maximum=262144):
    if not url.startswith(RAW) and not url.startswith('https://raw.githubusercontent.com/hustvl/YOLOP/'):
        raise ValueError('허용되지 않은 배포 주소')
    target = url + ('?check=' + str(time.time_ns()) if '/jetson-updates/' in url and url.endswith('/channel.json') else '')
    with urllib.request.urlopen(urllib.request.Request(target, headers={'Cache-Control': 'no-cache'}), timeout=20) as response:
        if response.geturl() != target:
            raise ValueError('업데이트 주소 변경')
        value = response.read(maximum + 1)
    if len(value) > maximum:
        raise ValueError('배포 파일 크기 초과')
    return value


def validate_channel(value):
    if (not isinstance(value, dict) or value.get('schema') != 1 or value.get('project') != 'yolop' or
            not re.fullmatch('[a-f0-9]{40}', str(value.get('source_commit'))) or
            not re.fullmatch('[0-9.]{3,40}', str(value.get('version')))):
        raise ValueError('YOLOP 채널 정보 불일치')
    files = value.get('files')
    if not isinstance(files, dict) or not 10 <= len(files) <= 150:
        raise ValueError('YOLOP 소스 목록 불일치')
    for name, sha in files.items():
        if (not re.fullmatch('[A-Za-z0-9_./-]+', name) or '..' in name or name.startswith('/') or
                not re.fullmatch('[a-f0-9]{64}', str(sha))):
            raise ValueError('YOLOP 소스 경로 불일치')
    for name in ('yolop/cli.py', 'yolop/core.py', 'yolop/consumer.py', 'yolop/web/index.html', 'config/default.json'):
        if name not in files:
            raise ValueError('YOLOP 필수 파일 누락')
    return value


def status():
    from . import update
    project = selected()
    current = read(ROOT / 'install.json', {}) if project == 'yolop' else update.installed()
    checked = read(ROOT / ('checked-' + project + '.json'), {})
    latest = checked.get('release', {})
    link = read(LINK, {})
    fresh = 0 <= time.monotonic() - link.get('updated', -10.) < .5
    pc = read(ROOT / 'pc-companion.json', {})
    pc_ready = 0 <= time.monotonic() - pc.get('updated', -10.) < 6
    save_ready = fresh and link.get('connected') is True and link.get('parked') is True and pc_ready
    return {'project': project, 'installed': current.get('component_version') or current.get('version'),
            'latest': latest.get('version'), 'available': bool(latest and latest.get('source_commit') != current.get('source_commit')),
            'channels': CHANNELS, 'job': read(ROOT / 'job.json', {}),
            'check_error': checked.get('error'), 'save_ready': save_ready,
            'save_reason': None if save_ready else ('콤마 연결·시동 꺼짐 확인 필요' if not fresh or not link.get('connected') or not link.get('parked') else 'PC 상태 저장 도우미 연결 필요'),
            'save_job': read(ROOT / 'save-job.json', {}), 'checkpoint': update.status().get('checkpoint'),
            'restore_ready': update.status().get('restore_ready') is True}


def check():
    from . import update
    project = selected()
    try:
        release = (validate_channel(json.loads(fetch(CHANNELS[project]))) if project == 'yolop' else update.check(download=fetch))
        store(ROOT / ('checked-' + project + '.json'), {'release': release, 'checked_at': int(time.time()), 'error': None})
        return release
    except Exception as exc:
        store(ROOT / ('checked-' + project + '.json'), {'error': str(exc)[:200]})
        raise


def guard():
    from . import update
    state = update.status()
    if state.get('updating') or state.get('restore_reservation') in ('requesting', 'scheduled', 'cancelling') or update.HOST_BUSY.is_set():
        raise ValueError('업데이트·복구 작업을 먼저 완료해 주세요')
    if read(ROOT / 'save-job.json', {}).get('state') in ('queued', 'saving'):
        raise ValueError('현재상태 저장을 먼저 완료해 주세요')
    link = read(LINK, {})
    if not 0 <= time.monotonic() - link.get('updated', -10.) < .5:
        raise ValueError('최신 기기 연결 상태 확인 필요')
    # Manual installation is allowed when physically detached. A connected car
    # must satisfy the existing authenticated offroad/parking gate.
    if link.get('connected') is False:
        return
    if link.get('connected') is not True or link.get('parked') is not True:
        raise ValueError('시동을 끄고 주행보조를 해제해 주세요')


def stage_yolop(release):
    release = validate_channel(release)
    releases = ROOT / 'releases'
    releases.mkdir(parents=True, exist_ok=True)
    destination = releases / release['source_commit'][:12]
    if destination.exists():
        verify_release(destination, release)
        return destination
    stage = releases / ('.download-' + secrets.token_hex(8))
    stage.mkdir(mode=0o700)
    try:
        total = 0
        for name, sha in release['files'].items():
            guard()
            data = fetch(RAW + release['source_commit'] + '/' + name)
            total += len(data)
            if total > 4 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != sha:
                raise ValueError('YOLOP 소스 무결성 불일치')
            if name.endswith('.py'):
                compile(data, name, 'exec')
            path = stage / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        store(stage / 'manifest.json', release)
        verify_release(stage, release)
        stage.rename(destination)
        return destination
    finally:
        if stage.exists() and stage.resolve() == stage and stage.parent == releases.resolve():
            shutil.rmtree(stage)


def verify_release(directory, release):
    directory = Path(directory).resolve(strict=True)
    for name, sha in release['files'].items():
        path = directory / name
        if path.is_symlink() or not path.resolve().is_relative_to(directory) or digest(path) != sha:
            raise ValueError('설치 파일 무결성 불일치: ' + name)


def link_current(directory):
    directory = Path(directory).resolve(strict=True)
    if directory.parent != (ROOT / 'releases').resolve():
        raise ValueError('설치 경로 불일치')
    temp = ROOT / ('.current-' + secrets.token_hex(6))
    temp.symlink_to(directory, target_is_directory=True)
    os.replace(temp, ROOT / 'current')


def prepare_runtime(directory, release):
    models = ROOT / 'models'
    models.mkdir(exist_ok=True)
    for name, source in [('settings.json', 'config/default.json'), ('calibration.json', 'config/calibration.example.json')]:
        if not (ROOT / name).exists():
            shutil.copyfile(directory / source, ROOT / name)
    key = ROOT / 'link.key'
    if not key.exists():
        fd = os.open(key, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as f:
            f.write(secrets.token_bytes(32))
    model = release['model']
    onnx, engine = models / 'yolop.onnx', models / 'yolop.engine'
    if not onnx.exists():
        data = fetch(model['url'], 40 * 1024 * 1024)
        if hashlib.sha256(data).hexdigest() != model['sha256']:
            raise ValueError('YOLOP 모델 무결성 불일치')
        onnx.write_bytes(data)
    if digest(onnx) != model['sha256']:
        raise ValueError('YOLOP 모델 파일 확인 필요')
    if not engine.exists():
        # Reuse the exact previously verified model/engine on this Jetson.
        previous = Path('/run/carrot-data/sidevision-learning/yolop-study-20261225/display-release')
        meta = read(previous / 'installed.json', {})
        if (meta.get('source_model_sha256') == model['sha256'] and
                (previous / 'yolop.engine').is_file() and
                digest(previous / 'yolop.engine') == meta.get('hashes', {}).get('yolop.engine')):
            shutil.copyfile(previous / 'yolop.engine', engine)
            import tensorrt as trt
            store(engine.with_suffix('.json'), {'model': 'hustvl/YOLOP', 'onnx_sha256': model['sha256'],
                  'engine_sha256': digest(engine), 'tensorrt': trt.__version__, 'precision': 'fp16'})
        else:
            proc = subprocess.Popen([PYTHON, '-B', '-m', 'yolop', 'build-engine', '--onnx', str(onnx),
                                     '--sha256', model['sha256'], '--output', str(engine)], cwd=directory)
            try:
                deadline = time.monotonic() + 300
                while proc.poll() is None:
                    guard()
                    if time.monotonic() > deadline:
                        raise ValueError('엔진 준비 시간 초과')
                    time.sleep(.2)
                if proc.returncode:
                    raise ValueError('YOLOP 엔진 준비 실패')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=10)
    subprocess.run([PYTHON, '-B', '-c', 'from yolop.tensorrt_backend import TensorRTBackend; b=TensorRTBackend("' + str(engine) + '"); b.close()'],
                   cwd=directory, check=True, timeout=25)


def boot_units():
    if ROOT.is_symlink():
        raise ValueError('잘못된 프로젝트 저장 경로')
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    if os.geteuid() == 0:
        import pwd
        account = pwd.getpwnam('jetlink')
        os.chown(ROOT, account.pw_uid, account.pw_gid)
    if selected() != 'yolop':
        return None
    unit = '''[Unit]
Description=Jetson dual-camera YOLOP project
After=carrot-protected-storage.service
RequiresMountsFor=/run/carrot-data/yolop-project
[Service]
User=jetlink
WorkingDirectory=/run/carrot-data/yolop-project/current
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=1
Environment=CUDA_CACHE_DISABLE=1
ExecStart=/opt/carrot-jetlink/venv/bin/python -B -m yolop jetson --host 127.0.0.1 --port 8792 --key /run/carrot-data/yolop-project/link.key --engine /run/carrot-data/yolop-project/models/yolop.engine --config /run/carrot-data/yolop-project/settings.json --calibration /run/carrot-data/yolop-project/calibration.json
Restart=on-failure
RestartSec=3
Nice=15
MemoryMax=1400M
CPUQuota=150%
UMask=0077
TimeoutStopSec=10
'''
    path = Path('/run/systemd/system/yolop-project.service')
    if path.is_symlink():
        raise ValueError('잘못된 서비스 경로')
    path.write_text(unit)
    subprocess.run(['systemctl', 'daemon-reload'], check=True, timeout=10)
    subprocess.run(['systemctl', 'stop', 'n16-cutin-observer.service', 'n16-cutin-recording.service'], check=True, timeout=20)
    subprocess.run(['systemctl', 'start', 'yolop-project.service'], check=True, timeout=20)
    return ('n16-cutin-network.service', 'n16-cutin-receiver.service', 'n16-cutin-viewer.service', 'n16-cutin-web.service')


def install(project):
    from . import update
    if project not in CHANNELS:
        raise ValueError('지원하지 않는 프로젝트')
    previous_selection = read(ROOT / 'selection.json', {'project': 'yolo26s'})
    previous_current = (ROOT / 'current').resolve() if (ROOT / 'current').exists() else None
    previous_legacy = (LEGACY / 'current').resolve()
    try:
        guard()
        store(ROOT / 'job.json', {'state': 'installing', 'project': project, 'updated': time.monotonic()})
        if project == 'yolop':
            release = validate_channel(json.loads(fetch(CHANNELS[project])))
            directory = stage_yolop(release)
            prepare_runtime(directory, release)
            guard()
            link_current(directory)
            store(ROOT / 'install.json', release)
        else:
            release = update.check(download=fetch)
            directory = update.cache_release(LEGACY, release, download=fetch, guard=guard)
            guard()
            update.switch(LEGACY, directory)
        store(ROOT / 'selection.json', {'project': project, 'updated': int(time.time())})
        if project == 'yolop':
            subprocess.run(['sudo', '-n', '/usr/bin/python3', '-B', '-m', 'tools.n16_cutin.project_manager', 'boot'],
                           cwd=LEGACY / 'current', check=True, timeout=45)
            subprocess.run(['sudo', '-n', 'systemctl', 'restart', 'yolop-project.service'], check=True, timeout=25)
        else:
            subprocess.run(['sudo', '-n', 'systemctl', 'stop', 'yolop-project.service'], check=False, timeout=15)
            subprocess.run(['sudo', '-n', '/usr/bin/python3', '-B', str(directory / 'tools/n16_cutin/bootstrap.py'), 'restore'], check=True, timeout=45)
        store(ROOT / 'job.json', {'state': 'complete', 'project': project, 'version': release['version'], 'updated': time.monotonic()})
    except Exception as exc:
        store(ROOT / 'selection.json', previous_selection)
        if previous_current:
            link_current(previous_current)
        if (LEGACY / 'current').resolve() != previous_legacy:
            update.switch(LEGACY, previous_legacy)
        store(ROOT / 'job.json', {'state': 'failed', 'project': project, 'error': str(exc)[:200], 'updated': time.monotonic()})
        subprocess.run(['sudo', '-n', '/usr/bin/python3', '-B', str(previous_legacy / 'tools/n16_cutin/bootstrap.py'), 'restore'], check=False, timeout=45)
        raise


def launch(project):
    with BUSY:
        guard()
        job = read(ROOT / 'job.json', {})
        if job.get('state') in ('queued', 'installing') and 0 <= time.monotonic() - job.get('updated', -1000) < 600:
            raise ValueError('프로젝트 설치 진행 중')
        store(ROOT / 'job.json', {'state': 'queued', 'project': project, 'updated': time.monotonic()})
        subprocess.run(['sudo', '-n', 'systemd-run', '--collect', '--unit=yolop-project-install',
                        '--property=User=jetlink', '--property=WorkingDirectory=' + str(LEGACY / 'current'),
                        '--property=Nice=19', PYTHON, '-B', '-m', 'tools.n16_cutin.project_manager', 'install', project],
                       check=True, timeout=5)


def save_current():
    s = status()
    if not s['save_ready']:
        raise ValueError(s['save_reason'])
    existing = s['save_job']
    if existing.get('state') in ('queued', 'saving'):
        raise ValueError('현재상태 저장 진행 중')
    job = {'id': secrets.token_hex(16), 'state': 'queued', 'project': selected(), 'requested': int(time.time())}
    store(ROOT / 'save-job.json', job)
    return job


def restore_project(pin, guard):
    """Called only by the existing paired boot recovery transaction."""
    project = pin.get('project', 'yolo26s')
    if project not in CHANNELS:
        raise ValueError('저장 프로젝트 불일치')
    if project == 'yolo26s':
        guard()
        store(ROOT / 'selection.json', {'project': 'yolo26s'})
        return
    slot = LEGACY / 'checkpoints' / pin['id'] / 'project'
    state_path = slot / 'state.json'
    if state_path.resolve() != state_path or digest(state_path) != pin.get('project_hash'):
        raise ValueError('저장 YOLOP 상태 무결성 불일치')
    state = read(state_path, {})
    release = validate_channel(state['release'])
    verify_release(slot / 'source', release)
    for name, sha in state['models'].items():
        if name not in ('yolop.onnx', 'yolop.engine', 'yolop.json') or digest(slot / 'models' / name) != sha:
            raise ValueError('저장 YOLOP 엔진 무결성 불일치')
    target = ROOT / 'releases' / release['source_commit'][:12]
    if not target.exists():
        shutil.copytree(slot / 'source', target)
    verify_release(target, release)
    previous_selection = read(ROOT / 'selection.json', {'project': 'yolo26s'})
    previous_current = (ROOT / 'current').resolve() if (ROOT / 'current').exists() else None
    backup = ROOT / 'recovery' / ('before-' + pin['id'])
    backup.mkdir(parents=True, exist_ok=True)
    models = ROOT / 'models'
    for name in state['models']:
        if (models / name).exists() and not (backup / name).exists():
            shutil.copyfile(models / name, backup / name)
    guard()
    try:
        for name in state['models']:
            shutil.copyfile(slot / 'models' / name, models / name)
        link_current(target)
        store(ROOT / 'install.json', release)
        store(ROOT / 'selection.json', {'project': 'yolop'})
        guard()
    except Exception:
        for name in state['models']:
            if (backup / name).exists():
                shutil.copyfile(backup / name, models / name)
        if previous_current:
            link_current(previous_current)
        store(ROOT / 'selection.json', previous_selection)
        raise


def attach(app, same_origin):
    from aiohttp import ClientSession, web

    async def frame_headers(request, response):
        if request.path.startswith('/yolop/'):
            # The installed viewer otherwise denies all framing, including
            # this same-origin embedded project surface.
            response.headers['X-Frame-Options'] = 'SAMEORIGIN'
            response.headers['Content-Security-Policy'] = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'self'"

    app.on_response_prepare.append(frame_headers)

    async def management(request):
        if request.method == 'GET':
            return web.json_response(status(), headers={'Cache-Control': 'no-store'})
        if not same_origin(request) or not 0 < (request.content_length or 0) <= 512:
            raise web.HTTPForbidden()
        try:
            body = await asyncio.wait_for(request.json(), .5)
            action = body.get('action')
            if action == 'check':
                await asyncio.to_thread(check)
            elif action == 'select':
                if body.get('project') not in CHANNELS:
                    raise ValueError('잘못된 프로젝트')
                await asyncio.to_thread(launch, body['project'])
            elif action == 'save':
                await asyncio.to_thread(save_current)
            else:
                raise ValueError('지원하지 않는 요청')
            return web.json_response(status(), headers={'Cache-Control': 'no-store'})
        except Exception as exc:
            return web.json_response({'error': str(exc)[:200]}, status=409)

    async def proxy(request):
        suffix = request.match_info.get('path', '')
        if suffix.startswith('/') or '..' in suffix:
            raise web.HTTPBadRequest()
        if request.method == 'POST' and not same_origin(request):
            raise web.HTTPForbidden()
        if (request.content_length or 0) > 1024:
            raise web.HTTPRequestEntityTooLarge(max_size=1024, actual_size=request.content_length)
        headers = {k: v for k, v in request.headers.items() if k.lower() in ('host', 'origin', 'content-type', 'x-yolop-token', 'sec-fetch-site')}
        try:
            async with ClientSession() as client:
                async with client.request(request.method, 'http://127.0.0.1:8792/' + suffix, data=await request.read(), headers=headers) as response:
                    data = await response.content.read(1024 * 1024 + 1)
                    if len(data) > 1024 * 1024:
                        raise ValueError('response size')
                    return web.Response(body=data, status=response.status, content_type=response.content_type,
                                        headers={'Cache-Control': 'no-store'})
        except Exception:
            return web.Response(text='YOLOP 프로그램 시작 대기', status=503)

    app.router.add_get('/api/projects', management)
    app.router.add_post('/api/projects', management)
    app.router.add_route('*', '/yolop/{path:.*}', proxy)
    app.router.add_get('/n16-cutin/project_controls.js', lambda _: web.FileResponse(Path(__file__).with_name('project_controls.js')))


def markup(html):
    panel = '''<section id="projectSettings" class="panel"><h2>젯슨 프로젝트</h2>
<p id="projectCurrent">선택 프로젝트 확인 중</p><div>
<button id="projectCheck" type="button">새버전확인</button>
<button id="selectYolo26s" type="button">yolo26s프로젝트로 변경</button>
<button id="selectYolop" type="button">yolop프로젝트로 변경</button></div>
<div style="margin-top:12px"><button id="saveCurrentState" type="button">현재상태 저장</button>
<button id="restoreSavedState" type="button">저장한상태 복구</button></div>
<p id="projectMessage" role="status"></p></section>'''
    html = html.replace('<section id="updates"', panel + '<section id="updates"', 1)
    html = html.replace('</head>', '<style>#checkUpdate,#rollbackUpdate{display:none!important}.yolopSelected #screen,.yolopSelected #appliedPanel,.yolopSelected #trackPanel,.yolopSelected #strengthPanel,.yolopSelected #updates{display:none!important}#yolopLive{width:100%;height:85vh;border:0;grid-column:1/-1}</style><script defer src="/n16-cutin/project_controls.js"></script></head>', 1)
    return html


if __name__ == '__main__':
    if sys.argv[1:] == ['boot']:
        boot_units()
    elif len(sys.argv) == 3 and sys.argv[1] == 'install':
        install(sys.argv[2])
    else:
        raise SystemExit('usage: project_manager boot | install yolo26s|yolop')

