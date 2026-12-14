"""Read-only status of the two independent inference processes."""
import asyncio
import socket
from pathlib import Path

from aiohttp import web
from . import cooperative, model_switch as bridge, resident_inference as worker
from .gpu_schedule import MODE, DedicatedVision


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


def add_routes(app, root):
    async def status(request):
        current, vision = await asyncio.gather(asyncio.to_thread(bridge.request),
                                              asyncio.to_thread(vision_status, root), return_exceptions=True)
        if not isinstance(current, dict):
            return web.json_response({'ok':False, 'error':str(current) if isinstance(current, ValueError)
                                      else '콤마 연결을 확인하세요.'}, status=503, headers={'Cache-Control':'no-store'})
        link = current.get('jetlink') or {}
        vision = vision if isinstance(vision, dict) else {}
        paired = (isinstance(link, dict) and link.get('fresh') is True and link.get('auxiliary_only') is True
                  and vision.get('jetson_connected') is True)
        return web.json_response({'ok':True, 'mode':MODE, 'read_only':True, 'paired':paired,
                                  'local_running':current['local_running'], 'vehicle_mode':current.get('vehicle_mode'),
                                  **vision}, headers={'Cache-Control':'no-store'})

    async def action(request):
        return web.json_response({'ok':False, 'error':'콤마 내장 주행 모델로 고정되어 있습니다.'}, status=409)

    app.router.add_get('/api/driving-model', status)
    app.router.add_post('/api/driving-model', action)
