"""Distributed inference status and explicit next-boot driving model selection."""
import asyncio
import socket
from pathlib import Path

from aiohttp import web
from . import cooperative, model_switch as bridge, resident_inference as worker
from .app_update_ui import same_origin
from .driving_models import MODELS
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
    return '콤마 내장' if key == bridge.LOCAL else MODELS[key][0]


def selection(current):
    writable = bridge.eligible(current)
    return {'effective': current['effective'], 'selected': current['selected'],
            'effective_name': model_name(current['effective']), 'selected_name': model_name(current['selected']),
            'reboot_required': current.get('reboot_required', False),
            'models': [{'id': key, 'name': model_name(key)} for key in bridge.CHOICES],
            'selection_revision': bridge.revision(current), 'read_only': not writable,
            'reason': '' if writable else current.get('reason') or '콤마 연결과 정차·주행보조 해제 상태를 확인하세요.'}


def add_routes(app, root):
    async def status(request):
        current, vision = await asyncio.gather(asyncio.to_thread(bridge.request),
                                              asyncio.to_thread(vision_status, root), return_exceptions=True)
        if not isinstance(current, dict):
            return web.json_response({'ok':False, 'error':str(current) if isinstance(current, ValueError)
                                      else '콤마 연결을 확인하세요.'}, status=503, headers={'Cache-Control':'no-store'})
        link = current.get('jetlink') if isinstance(current.get('jetlink'), dict) else {}
        vision = vision if isinstance(vision, dict) else {}
        external = current['mode'] == EXTERNAL_MODE
        ready = link.get('state') == 'ready' if external else link.get('auxiliary_only') is True
        paired = (isinstance(link, dict) and link.get('fresh') is True and ready
                  and vision.get('jetson_connected') is True)
        return web.json_response({'ok':True, 'mode':current['mode'], 'paired':paired, **selection(current),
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
            if (not isinstance(body, dict) or set(body) != {'action', 'model', 'expected'}
                    or body['action'] != 'select'):
                raise ValueError('모델 선택 저장만 지원합니다.')
            saved = await asyncio.to_thread(bridge.save, body['model'], body['expected'])
            return web.json_response({'ok': True, **selection(saved)}, headers=headers)
        except (ValueError, OSError, asyncio.TimeoutError) as error:
            return web.json_response({'ok': False, 'error': str(error)[:160] or '저장 결과를 확인하세요.'},
                                     status=409, headers=headers)

    app.router.add_get('/api/driving-model', status)
    app.router.add_post('/api/driving-model', action)
