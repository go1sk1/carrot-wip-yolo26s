"""Explicit phone setup actions, confined to one installed signed helper."""
import asyncio
import json
from pathlib import Path
import time
import uuid

from aiohttp import web
from .app_update_ui import same_origin, worker
from .mobile_setup import ROOT, plain, public_status


class SetupFailure(RuntimeError):
    def __init__(self,message,code='setup_failed'):
        super().__init__(message);self.code=code


RETRYABLE={'update_in_progress','stale_vehicle_state','vehicle_moving','accelerator_pressed','stationary_unconfirmed',
           'assistance_engaged','vehicle_state_unavailable','slow_vehicle_state','vehicle_api_error',
           'comma_update_required','unknown_vehicle_mode','comma_link_present','standalone_network_unknown',
           'standalone_gpu_unknown','primary_gpu_active','standalone_video_unknown',
           'standalone_observer_unknown','standalone_probe_failed'}


def fixed_command(root, action):
    if Path(root) != ROOT or action not in ('install', 'reboot', 'shutdown', 'auto-manager', 'model-reboot', 'install-springbok', 'storage-plan', 'storage-grow'):
        raise ValueError('Unsupported setup request')
    source = plain(Path(__file__).absolute().parents[2])
    if source.parent != plain(ROOT/'app-updater/releases'):
        raise ValueError('Setup requires the installed signed application')
    args = ['sudo', '-n']
    if action == 'storage-grow':
        args += ['/usr/bin/systemd-run', '--quiet', '--wait', '--pipe', '--collect',
                 '--unit=carrot-storage-grow', '--working-directory='+str(source)]
    return args + [str(ROOT/'venv/bin/python'), '-B', '-m', 'tools.sidevision.mobile_setup', action], source


async def execute(root, action, payload=None, *, on_progress=None):
    command, source = fixed_command(root, action)
    # Capture a bounded result in memory. The helper also saves a persistent
    # setup receipt/error on DATA, so reconnecting the phone loses no result.
    process = await asyncio.create_subprocess_exec(*command, cwd=str(source),
        stdin=asyncio.subprocess.PIPE if payload is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    if payload is not None:
        process.stdin.write(json.dumps(payload).encode()+b'\n')
        await process.stdin.drain()
        process.stdin.close()
    output = bytearray()
    async def drain():
        pending = b''
        while True:
            data = await process.stdout.read(4096)
            if not data:
                break
            output.extend(data)
            if len(output) > 16384:
                del output[:-16384]
            if on_progress is not None:
                # The signed helper flushes one JSON event per line. Pipe reads
                # can split or combine events, and sudo may also write here.
                *lines, pending = (pending + data).split(b'\n')
                pending = pending[-4096:]
                for line in lines:
                    try:
                        event = json.loads(line)
                    except (ValueError, RecursionError):
                        continue
                    if isinstance(event, dict) and 'model_stage' in event:
                        on_progress(event['model_stage'], event.get('received'))
        return await process.wait()
    reader = asyncio.create_task(drain())
    try:
        rc = await asyncio.wait_for(asyncio.shield(reader), 1800 if action in ('install-springbok', 'storage-grow') else 120)
    except BaseException:
        # SIGTERM invokes the helper's rollback. Never kill any other process
        # or try a different privilege route if sudo refuses this action.
        if process.returncode is None:
            process.terminate()
        try:
            await asyncio.wait_for(asyncio.shield(reader), 60)
        except asyncio.TimeoutError:
            # Leave a still-running rollback alone; the next request stays
            # excluded by its installation lock. No SIGKILL of root helpers.
            reader.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
        raise
    if rc:
        status = public_status(root)
        message = status.get('error')
        code = status.get('error_code','setup_failed')
        text = output.decode('utf-8', errors='replace')
        for line in reversed(text.splitlines()):
            try:
                result = json.loads(line)
                if isinstance(result, dict) and result.get('state') == 'failed':
                    message = result.get('error')
                    code = result.get('error_code','setup_failed')
                    break
            except ValueError:
                continue
        if not message:
            if 'sudo' in text:
                message = '기존 설치 계정의 관리자 실행이 허용되지 않았습니다. 자동 설정을 중단했습니다.'
                code = 'permission_denied'
            else:
                message = '설정 확인 또는 실행에 실패했습니다. 설정 진단 파일을 확인해 주세요.'
        raise SetupFailure(message,code)
    if action in ('storage-plan', 'storage-grow'):
        result = json.loads(output.decode('utf-8').strip().splitlines()[-1] if output.strip() else '{}')
        if (not isinstance(result, dict) or result.get('state') not in ('full','small','ready','resume','complete')
                or not isinstance(result.get('revision'), str) or len(result['revision']) != 64
                or not all(type(result.get(k)) is int for k in ('current', 'target', 'free'))):
            raise SetupFailure('변경 결과를 확인할 수 없습니다. 확장 가능 여부를 다시 확인하세요.')
        return result
    return {'complete': True, 'action': action}


def viewer_id(root):
    # Random per installation, independent of the IP address and the boot UUID.
    # Never transmit a hardware serial, MAC address or the OS machine ID.
    try:
        path = plain(Path(root)/'sessions/viewer-installation-id')
        if not path.exists():
            try:
                with path.open('x',encoding='ascii') as out:
                    out.write(uuid.uuid4().hex)
            except FileExistsError:
                pass
        with path.open('r',encoding='ascii') as stream:
            value = stream.read(33)
        if len(value) == 32 and uuid.UUID(hex=value).hex == value:
            return value
    except (OSError, ValueError):
        pass
    return None


def add_routes(app, root):
    task = None
    operation = None
    automatic_task = None

    def auto_note(phase,message,hold=False,error_code=None):
        from .mobile_manager import durable,read_json
        path=Path(root)/'sessions/auto-manager-status.json'
        record={'version':Path(__file__).absolute().parents[2].name,
                'phase':phase,'message':message,'hold':hold,'error_code':error_code}
        try:
            old=read_json(path,65536)
            if all(old.get(k)==v for k,v in record.items()):return
        except FileNotFoundError:pass
        durable(path,{**record,'time':time.time()})

    async def automatic_manager():
        nonlocal task,operation
        from .mobile_manager import read_json,maintenance_sample,UpdateBlocked
        # The active viewer can start before its activation transaction
        # closes. For new boot and GPU helpers, look for the first idle interval
        # ahead of the regular reboot, without delaying that reboot.
        quick = 0
        try:
            if public_status(root).get('manager_update_required'):
                quick = 12
        except (OSError,ValueError):
            pass
        await asyncio.sleep(2 if quick else 20)
        while True:
            try:
                ready=public_status(root)
                # This signed viewer requires its completion manager even when
                # optional future app downloads have been disabled by the owner.
                if (ready.get('complete') and not ready.get('reboot_required')
                        and ready.get('manager_update_required') and not (task and not task.done())):
                    try:prior=read_json(Path(root)/'sessions/auto-manager-status.json',65536)
                    except FileNotFoundError:prior={}
                    if prior.get('hold') and prior.get('version')==Path(__file__).absolute().parents[2].name:return
                    current=await worker(root,{'action':'status'})
                    rebooting = (current.get('completion') or {}).get('stage') == 'reboot_requested'
                    if quick and current.get('updating') and not rebooting:
                        quick -= 1
                        await asyncio.sleep(2)
                        continue
                    if not rebooting and not current.get('updating') and not (task and not task.done()):
                        await asyncio.to_thread(maintenance_sample)
                        # No await between rechecking the shared slot and claiming it.
                        if task and not task.done():continue
                        auto_note('installing','자동 업데이트 관리자 설정 중')
                        operation={'action':'auto-manager','state':'running','time':time.time()}
                        task=asyncio.create_task(execute(root,'auto-manager'))
                        await asyncio.shield(task)
                        operation={'action':'auto-manager','state':'complete','time':time.time()}
                        auto_note('complete','자동 업데이트 관리자 준비 완료')
                elif ready.get('complete') and not ready.get('manager_update_required'):
                    return
            except (UpdateBlocked,SetupFailure) as error:
                retry=error.code in RETRYABLE
                auto_note('waiting_vehicle' if retry else 'review_required',str(error),hold=not retry,error_code=error.code)
                operation={'action':'auto-manager','state':'failed','error':str(error),'time':time.time()}
                if not retry:return
                if quick and error.code=='update_in_progress':
                    quick -= 1
                    await asyncio.sleep(2)
                    continue
            except (OSError,ValueError,RuntimeError,asyncio.TimeoutError) as error:
                # Permission denial stops this exact action, including after a restart.
                auto_note('review_required',str(error),hold=True)
                return
            await asyncio.sleep(30)

    async def start_automatic(app):
        nonlocal automatic_task
        automatic_task=asyncio.create_task(automatic_manager())

    async def status(request):
        result = public_status(root)
        result.update(busy=bool(task and not task.done()), operation=operation)
        if request.query.get('viewer') == 'boot':
            nonce = request.query.get('nonce','')
            if len(nonce) == 32 and all(c in '0123456789abcdef' for c in nonce):
                result.update(viewer_id=viewer_id(root), nonce=nonce, viewer_park=True)
        try:
            from .mobile_manager import read_json
            result['automatic_manager']=read_json(Path(root)/'sessions/auto-manager-status.json',65536)
        except (OSError,ValueError):pass
        return web.json_response(result)

    # Pending approvals live only in this viewer process. The unprivileged client
    # gets a one-use nonce, never a path, command or writable size parameter.
    pending_growth = None
    growth_after = 0.0

    async def storage_expand(request):
        nonlocal task, operation, pending_growth, growth_after
        if not same_origin(request):
            raise web.HTTPForbidden()
        if not request.content_length or request.content_length > 192:
            raise web.HTTPBadRequest()
        try:
            data = await asyncio.wait_for(request.json(), 2)
        except (ValueError, asyncio.TimeoutError):
            raise web.HTTPBadRequest()
        if task and not task.done():
            return web.json_response({'error':'다른 관리 작업이 진행 중입니다.'}, status=409)
        peer = (request.remote, request.host)
        now = time.monotonic()
        payload = None
        if data == {'action':'check'}:
            if now < growth_after:
                return web.json_response({'error':'잠시 후 다시 확인하세요.'}, status=429)
            growth_after = now + 2
            pending_growth = None
            name = 'storage-plan'
        elif (isinstance(data, dict) and set(data) == {'action','ticket','confirm'}
              and data['action'] == 'expand' and data['confirm'] == 'expand-data'
              and isinstance(data['ticket'], str)):
            if (not pending_growth or pending_growth['peer'] != peer or pending_growth['expires'] <= now
                    or pending_growth['ticket'] != data['ticket']):
                return web.json_response({'error':'확장 승인 시간이 지났습니다. 용량을 다시 확인하세요.'}, status=409)
            payload = {'revision':pending_growth['revision']}
            pending_growth = None
            name = 'storage-grow'
        else:
            raise web.HTTPBadRequest()

        async def run():
            nonlocal operation
            try:
                result = await execute(root, name, payload)
                operation = {'action':name, 'state':'complete', 'time':time.time()}
                return result
            except (OSError, ValueError, RuntimeError, asyncio.TimeoutError) as exc:
                message = str(exc) if isinstance(exc, SetupFailure) else '저장 공간 확인에 실패했습니다. 젯슨 연결을 확인하세요.'
                operation = {'action':name, 'state':'failed', 'time':time.time(), 'error':message}
                return {'error':message}
        # Claim the setup slot before the next await. Closing the WebView cannot
        # cancel the fixed system service partway through a disk update.
        operation = {'action':name, 'state':'running', 'time':time.time()}
        task = asyncio.create_task(run())
        result = await asyncio.shield(task)
        if 'error' in result:
            return web.json_response(result, status=409)
        reply = {k:result[k] for k in ('state', 'current', 'target', 'free')}
        if name == 'storage-plan' and result['state'] in ('ready', 'resume'):
            reply['ticket'] = uuid.uuid4().hex
            pending_growth = dict(ticket=reply['ticket'], revision=result['revision'],
                                  peer=peer, expires=time.monotonic()+120)
        return web.json_response(reply, headers={'Cache-Control':'no-store'})

    async def viewer_ready(request):
        if not same_origin(request):
            return web.json_response({'error':'origin'},status=403)
        if not request.content_length or request.content_length > 2048:
            return web.json_response({'error':'size'},status=400)
        try:
            data = await request.json()
        except (ValueError,TypeError):
            return web.json_response({'error':'invalid'},status=400)
        if not isinstance(data,dict) or data.get('viewer_id') != viewer_id(root):
            return web.json_response({'error':'device'},status=409)
        try:
            result = await worker(root,{'action':'viewer-ready','data':data})
            return web.json_response(result,headers={'Cache-Control':'no-store'})
        except (OSError,ValueError,RuntimeError,asyncio.TimeoutError):
            return web.json_response({'error':'deferred'},status=409)

    async def action(request):
        nonlocal task, operation
        if not same_origin(request):
            return web.json_response({'error': '이 화면의 버튼으로 요청하세요.'}, status=403)
        try:
            data = await request.json()
        except (ValueError, TypeError):
            return web.json_response({'error': '잘못된 요청입니다.'}, status=400)
        if (not isinstance(data, dict) or set(data) != {'action'} or
                data['action'] not in ('install', 'reboot', 'shutdown')):
            return web.json_response({'error': '지원하지 않는 요청입니다.'}, status=400)
        if task and not task.done():
            return web.json_response({'error': '설정 작업이 진행 중입니다.'}, status=409)
        try:
            # Confirm the existing app transaction has finished before launching
            # anything privileged. The helper rechecks under the exclusive lock.
            current = await worker(root, {'action': 'status'})
            if current.get('updating'):
                return web.json_response({'error': '앱 업데이트가 끝난 뒤 설정하세요.'}, status=409)
            fixed_command(root, data['action'])
        except (OSError, ValueError, asyncio.TimeoutError) as error:
            return web.json_response({'error': str(error)}, status=503)
        # Recheck after the awaited worker response, closing simultaneous taps.
        if task and not task.done():
            return web.json_response({'error': '설정 작업이 진행 중입니다.'}, status=409)
        action_name = data['action']
        operation = {'action': action_name, 'state': 'running', 'time': time.time()}
        async def job():
            nonlocal operation
            try:
                await execute(root, action_name)
                operation = {'action': action_name, 'state': 'complete', 'time': time.time()}
            except (OSError, ValueError, RuntimeError, asyncio.TimeoutError) as error:
                operation = {'action': action_name, 'state': 'failed', 'error': str(error), 'time': time.time()}
        task = asyncio.create_task(job())
        return web.json_response({'accepted': True})

    async def finish(app):
        if task:
            try:await asyncio.shield(task)
            except (OSError,ValueError,RuntimeError,asyncio.TimeoutError):pass
            # Let the automatic supervisor persist its completion/denial first.
            await asyncio.sleep(0)
        if automatic_task and not automatic_task.done():
            automatic_task.cancel()
            try:await automatic_task
            except asyncio.CancelledError:pass
    app.on_cleanup.append(finish)
    app.on_startup.append(start_automatic)
    app.router.add_get('/api/setup', status)
    app.router.add_post('/api/setup', action)
    app.router.add_post('/api/storage/expand', storage_expand)
    app.router.add_post('/api/setup/viewer-ready', viewer_ready)
