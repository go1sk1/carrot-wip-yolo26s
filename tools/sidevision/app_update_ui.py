"""Read notifications and request fixed signed-update actions through a local worker."""
import asyncio
import ipaddress
import json
import math
import re
import time
from pathlib import Path
from aiohttp import web


async def worker(root, message):
    reader, writer = await asyncio.wait_for(asyncio.open_unix_connection(str(Path(root)/'app-updater/control.sock')), 3)
    try:
        writer.write(json.dumps(message).encode()+b'\n'); await writer.drain()
        data = await asyncio.wait_for(reader.readline(), 5)
        if len(data) > 16384: raise ValueError('Oversized update status')
        result = json.loads(data)
        if not result.get('ok'): raise ValueError(result.get('error', '업데이트 요청 실패'))
        return result['result']
    finally:
        writer.close(); await writer.wait_closed()


def same_origin(request):
    # Mutations only from the direct-IP viewer page. Reject cross-site forms and
    # DNS rebinding; viewing the camera still requires no password or code.
    host = request.host
    try:
        ip = ipaddress.ip_address(host.rsplit(':', 1)[0])
        local = ipaddress.ip_address(request.transport.get_extra_info('sockname')[0])
    except (ValueError, TypeError, AttributeError): return False
    # Official userspace Tailscale forwards incoming TCP to loopback. Trust only
    # this device's freshly read VPN IP, never arbitrary 100.64/10 Host headers.
    network = request.app.get('viewer_network')
    local_address = ip == local or (local.is_loopback and network is not None and network.local_vpn_address(ip))
    return (local_address and request.headers.get('Origin') == 'http://' + host
            and request.content_type == 'application/json')



def add_eligibility_route(app, *, sample=None, clock=time.monotonic):
    # This is only a UI hint, never an authorization to operate the vehicle.
    # Sample separately per admitted request; do not serve cached positives.
    active = None
    last_start = -math.inf
    nonce_pattern = re.compile(r'[0-9a-f]{32}')
    allowed = {'parked_gear', 'stationary_speed'}

    async def read_sample():
        try:
            if sample is None:
                from .mobile_manager import maintenance_sample
                return await asyncio.to_thread(maintenance_sample)
            return await asyncio.to_thread(sample)
        except Exception:
            return None

    def reply(nonce, state='unavailable', age_ms=0, status=200):
        return web.json_response({'schema': 'sidevision-viewer-update-eligibility-v1',
                                  'nonce': nonce, 'eligible': state in allowed,
                                  'age_ms': age_ms, 'state': state},
                                 status=status, headers={'Cache-Control': 'no-store'})

    async def eligibility(request):
        nonlocal active, last_start
        values = request.query.getall('nonce', [])
        if len(request.query) != 1 or len(values) != 1 or not nonce_pattern.fullmatch(values[0]):
            return reply(None, status=400)
        nonce = values[0]
        try:
            host = ipaddress.IPv4Address(request.host.rsplit(':', 1)[0])
            local = ipaddress.IPv4Address(request.transport.get_extra_info('sockname')[0])
        except (ValueError, TypeError, AttributeError):
            return reply(nonce, status=403)
        network = request.app.get('viewer_network')
        if host != local and not (local.is_loopback and network is not None and network.local_vpn_address(host)):
            return reply(nonce, status=403)
        started = clock()
        if (active is not None and not active.done()) or started - last_start < .75:
            return reply(nonce)
        last_start = started
        active = asyncio.create_task(read_sample())
        try:
            mode = await asyncio.wait_for(asyncio.shield(active), 1.25)
        except asyncio.TimeoutError:
            return reply(nonce)
        elapsed = clock() - started
        # maintenance_sample admits original messages with age <250 ms and
        # a round trip <500 ms. Add the measured time as a conservative bound.
        if not isinstance(mode, str) or mode not in allowed or not 0 <= elapsed < .5:
            return reply(nonce)
        return reply(nonce, mode, 250 + math.ceil(elapsed * 1000))

    app.router.add_get('/api/update/eligibility', eligibility, allow_head=False)


def add_routes(app, root, *, diagnostics=None):
    add_eligibility_route(app)
    async def status(request):
        try:
            result=await worker(root, {'action': 'status'})
            from .mobile_manager import progress_status
            if 'progress' not in result:result['progress']=progress_status(Path(root))
            result.setdefault('progress_supported',False)
            result.setdefault('completion_supported',False)
            if not result['completion_supported']:
                from .mobile_setup import public_status
                from .mobile_manager import read_json
                setup=public_status(Path(root))
                try: manager_status=read_json(Path(root)/'sessions/auto-manager-status.json',65536)
                except (OSError,ValueError): manager_status={}
                if manager_status.get('version')!=result.get('installed'): manager_status={}
                reason=manager_status.get('message') or setup.get('error') or '정차 상태에서 설정 업데이트를 진행해 주세요.'
                message='업데이트 관리자 준비 필요 · '+reason
                result['completion']={'stage':'manager_required', 'message':message}
                result['operation']={'action':'update','state':'pending_completion','error':message}
                result['last_result']={'state':'pending_completion'}
                if result.get('progress',{}):
                    result['progress'].update(state='pending_completion',percent=99,label=message,remaining_s=None)
            from .mobile_manager import automatic_enabled
            if 'automatic' not in result:
                result['automatic']={'supported':False,'phase':'manager_pending',
                    'message':'자동 업데이트 관리자 준비 대기 · 정차·주행보조 해제 후 자동 설정합니다.'}
            result['automatic']['enabled']=automatic_enabled(Path(root))
            if diagnostics is not None:
                resident = diagnostics().get('resident', {})
                result['resident'] = resident
                result['restart_required'] = resident.get('restart_required') is True
                if result['restart_required']:
                    result['automatic'] = {**result['automatic'], 'phase':'restart_required',
                                           'message':resident['message']}
            return web.json_response(result)
        except (OSError, asyncio.TimeoutError, ValueError):
            return web.json_response({'installed': None, 'available': False, 'unavailable': True})
    async def action(request):
        if not same_origin(request): return web.json_response({'error': '이 화면의 버튼으로 요청하세요.'}, status=403)
        try:data = await request.json()
        except (ValueError,TypeError):return web.json_response({'error':'잘못된 요청입니다.'},status=400)
        if isinstance(data,dict) and data.get('action')=='automatic':
            if set(data)!={'action','enabled'} or type(data['enabled']) is not bool:
                return web.json_response({'error':'잘못된 자동 업데이트 설정입니다.'},status=400)
            from .mobile_manager import durable
            try:
                durable(Path(root)/'sessions/app-auto-policy.json',{'schema':1,'enabled':data['enabled']})
                return web.json_response({'accepted':True,'enabled':data['enabled']})
            except OSError:
                return web.json_response({'error':'자동 업데이트 설정 저장에 실패했습니다.'},status=503)
        if not isinstance(data, dict) or data.get('action') not in ('check', 'update', 'rollback', 'finish') or set(data) - {'action', 'version'}:
            return web.json_response({'error': '지원하지 않는 요청입니다.'}, status=400)
        try: return web.json_response(await worker(root, data))
        except (OSError, asyncio.TimeoutError, ValueError) as error:
            return web.json_response({'error': str(error)}, status=503)
    app.router.add_get('/api/update', status)
    app.router.add_post('/api/update', action)
