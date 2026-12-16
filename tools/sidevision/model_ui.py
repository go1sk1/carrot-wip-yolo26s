"""Distributed inference status and explicit next-boot driving model selection."""
import asyncio
import socket
import time
from pathlib import Path

from aiohttp import web
from . import cooperative, model_switch as bridge, resident_inference as worker
from .app_update_ui import same_origin
from .driving_models import MODELS
from .mobile_setup_ui import execute
from .gpu_schedule import MODE, EXTERNAL_MODE, DedicatedVision


def vision_status(root):
    config = cooperative.load_config(root)
    if not config:
        return {}
    identity = config['identity']
    link = DedicatedVision(Path('/run/carrot-jetlink'), identity=identity)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
        stream.settimeout(.5)
        stream.connect(str(worker.SOCKET))
        worker.send(stream, {'protocol':worker.PROTOCOL, 'identity':identity, 'action':'status'})
        reply, body = worker.receive(stream)
    if body or reply.get('protocol') != worker.PROTOCOL or reply.get('mode') != MODE:
        return {}
    return {'jetson_prepared':reply.get('prepared') is True,
            'jetson_connected':reply.get('available') is True and link.available(),
            'revision':reply.get('runtime_revision')}


def model_name(key):
    # The USB bridge has checked both IDs and verified the effective external model's hash.
    if key == bridge.SCARAB:
        return bridge.SCARAB_NAME
    return '콤마 내장' if key == bridge.LOCAL else MODELS[key][0]


def selection(current):
    requested = current.get('reboot_requested') is True
    writable = bridge.eligible(current) and not requested
    return {'effective': current['effective'], 'selected': current['selected'],
            'effective_name': model_name(current['effective']), 'selected_name': model_name(current['selected']),
            'reboot_required': current.get('reboot_required', False),
            'reboot_supported': current.get('reboot_protocol') == bridge.REBOOT_PROTOCOL,
            'reboot_requested': requested,
            'models': [{'id': key, 'name': model_name(key)} for key in bridge.choices(current)],
            'springbok_ready': bridge.SPRINGBOK in bridge.choices(current) and bridge.springbok.ready(),
            'scarab_failed': bool(current.get('scarab_error')),
            'selection_revision': bridge.revision(current), 'read_only': not writable,
            'reason': '콤마 재부팅 요청을 전달했습니다.' if requested else '' if writable else current.get('reason') or '콤마 연결과 정차·주행보조 해제 상태를 확인하세요.'}


def add_routes(app, root, *, detector=None):
    from .cpu_detector import backend_status
    busy = asyncio.Lock()
    install_progress = None

    async def install_springbok():
        nonlocal install_progress
        total = bridge.springbok.DOWNLOAD_BYTES
        progress = {'model': bridge.SPRINGBOK, 'stage': 'prepare', 'received': 0, 'total': total}

        def report(stage, received):
            # A delayed pipe reader can only change its own installation.
            if (stage in ('runtime', 'verify', 'compose', 'model', 'register', 'existing')
                    and type(received) is int and progress['received'] <= received <= total):
                progress.update(stage=stage, received=received)

        install_progress = progress
        try:
            await execute(root, 'install-springbok', on_progress=report)
            if not bridge.springbok.ready():
                raise ValueError('Springbok 설치 결과를 확인하세요.')
        finally:
            install_progress = None

    async def status(request):
        # Frequent progress polls need neither a USB request nor a GPU query.
        if request.query.get('progress') == '1':
            return web.json_response({'install_progress': install_progress}, headers={'Cache-Control':'no-store'})
        current, vision = await asyncio.gather(asyncio.to_thread(bridge.request),
                                              asyncio.to_thread(vision_status, root), return_exceptions=True)
        if not isinstance(current, dict):
            return web.json_response({'ok':False, 'error':str(current) if isinstance(current, ValueError)
                                      else '콤마 연결을 확인하세요.'}, status=503, headers={'Cache-Control':'no-store'})
        link = current.get('jetlink') if isinstance(current.get('jetlink'), dict) else {}
        vision = vision if isinstance(vision, dict) else {}
        if detector is not None:
            vision['vehicle_detector'] = backend_status(detector)
        external = current['mode'] == EXTERNAL_MODE
        ready = link.get('state') == 'ready' if external else link.get('auxiliary_only') is True
        paired = (isinstance(link, dict) and link.get('fresh') is True and ready
                  and vision.get('jetson_connected') is True)
        return web.json_response({'ok':True, 'mode':current['mode'], 'paired':paired, 'busy':busy.locked(), **selection(current),
                                  'install_progress':install_progress,
                                  'external_active':external and link.get('active') is True and link.get('fresh') is True,
                                  'local_running':current['local_running'], 'vehicle_mode':current.get('vehicle_mode'),
                                  **vision}, headers={'Cache-Control':'no-store'})

    async def action(request):
        headers = {'Cache-Control': 'no-store'}
        if not same_origin(request):
            return web.json_response({'ok': False, 'error': '뷰어 설정에서 요청하세요.'}, status=403, headers=headers)
        try:
            if request.content_length is None or request.content_length > 256:
                raise ValueError('잘못된 요청 크기입니다.')
            body = await asyncio.wait_for(request.json(), .5)
            if not isinstance(body, dict):
                raise ValueError('잘못된 요청입니다.')
            if busy.locked():
                raise ValueError('모델 저장 또는 재부팅을 확인하고 있습니다.')
            async with busy:
                if (set(body) == {'action', 'model', 'expected'} and body['action'] == 'install'
                        and body['model'] == bridge.SPRINGBOK):
                    current = await asyncio.to_thread(bridge.request)
                    if (not bridge.eligible(current) or current.get('reboot_requested')
                            or bridge.revision(current) != body['expected'] or bridge.SPRINGBOK not in bridge.choices(current)):
                        raise ValueError('정차 상태와 콤마 업데이트를 확인하세요.')
                    await install_springbok()
                    # No automatic selection: re-read the boot and ask for a separate save.
                    return web.json_response({'ok': True, 'installed': bridge.SPRINGBOK}, headers=headers)
                if set(body) == {'action', 'model', 'expected'} and body['action'] == 'select':
                    saved = await asyncio.to_thread(bridge.save, body['model'], body['expected'])
                    return web.json_response({'ok': True, **selection(saved)}, headers=headers)
                if (set(body) != {'action', 'model', 'expected', 'confirm'} or body['action'] != 'reboot'
                        or body['confirm'] != 'both' or body['model'] not in bridge.CHOICES
                        or not isinstance(body['expected'], str) or len(body['expected']) != 64):
                    raise ValueError('모델과 재부팅 대상을 다시 확인하세요.')
                started = time.monotonic()
                current = await asyncio.to_thread(bridge.request)
                bridge.pending(current, body['model'], body['expected'])
                await execute(root, 'model-reboot', payload={'model': body['model'], 'expected': body['expected'],
                                                             'started': started})
                return web.json_response({'ok': True, 'reboot_requested': True}, status=202, headers=headers)
        except (ValueError, OSError, RuntimeError, asyncio.TimeoutError) as error:
            return web.json_response({'ok': False, 'error': str(error)[:160] or '저장 결과를 확인하세요.'},
                                     status=409, headers=headers)

    app.router.add_get('/api/driving-model', status)
    app.router.add_post('/api/driving-model', action)
