"""Model picker in the existing Jetson Viewer settings, with same-origin writes."""
import asyncio
from pathlib import Path
import time
from aiohttp import web
from . import model_switch as bridge
from . import model_recovery
from .app_update_ui import same_origin, worker
from .mobile_setup_ui import RETRYABLE, SetupFailure, execute

RECOVERY_POLL_S = 10


def add_routes(app, root):
    task = None
    operation = None
    lock = asyncio.Lock()

    async def recover_preload():
        # Also cover a previous failed switch and changes made from Carrot Web.
        # No UI poll triggers a write. The signed helper independently checks
        # the local gate, pinned archive, USB selection and fresh vehicle facts.
        nonlocal operation
        while model_recovery.unmarked(bridge.HOST):
            await asyncio.sleep(RECOVERY_POLL_S)
            try:
                current = await asyncio.to_thread(bridge.request)
                if current['effective'] != model_recovery.KEY:
                    return
                if current.get('eligible') is not True or not model_recovery.failed_selection(current):
                    continue
                async with lock:
                    if task and not task.done():
                        continue
                    await execute(root, 'model-recover')
                    if not model_recovery.unmarked(bridge.HOST):
                        operation = {'state': 'recovering', 'model': model_recovery.KEY}
                        return
            except (OSError, ValueError, KeyError, TypeError, TimeoutError):
                continue
            except RuntimeError as error:
                operation = {'state': 'failed', 'error': str(error), 'recovery': True}
                if isinstance(error, SetupFailure) and error.code not in RETRYABLE:
                    return
                await asyncio.sleep(30)

    async def recovery_lifetime(app):
        recovery = asyncio.create_task(recover_preload())
        try:
            yield
        finally:
            recovery.cancel()
            try:
                await recovery
            except asyncio.CancelledError:
                pass

    app.cleanup_ctx.append(recovery_lifetime)

    async def status(request):
        try:
            current = await asyncio.to_thread(bridge.request)
            current['compatibility'] = await asyncio.to_thread(bridge.compatibility, root)
            current.update(busy=bool(task and not task.done()), operation=operation)
            try:
                current['jetson_boot_id'] = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            except OSError:
                current['jetson_boot_id'] = None
            try:
                from .mobile_setup import read_json
                current['last_reboot'] = read_json(Path(root)/'model-reboot.json')
            except (OSError, ValueError):
                pass
            return web.json_response(current, headers={'Cache-Control': 'no-store'})
        except (OSError, ValueError, KeyError, TypeError) as error:
            return web.json_response({'eligible': False, 'error': str(error), 'operation': operation}, status=503,
                                      headers={'Cache-Control': 'no-store'})

    async def action(request):
        nonlocal task, operation
        if not same_origin(request):
            return web.json_response({'error': '이 화면의 버튼으로 요청하세요.'}, status=403)
        try:
            async def read():
                raw = bytearray()
                async for block in request.content.iter_chunked(1024):
                    raw.extend(block)
                    if len(raw) > 2048:
                        raise ValueError('요청이 너무 큽니다.')
                return raw
            raw = await asyncio.wait_for(read(), .5)
            import json
            data = json.loads(raw)
            if (not isinstance(data, dict) or set(data) != {'action', 'model', 'boot_id', 'selected'}
                    or data['action'] not in ('select', 'reboot') or not isinstance(data['model'], str)
                    or data['model'] not in bridge.MODELS):
                raise ValueError('지원하지 않는 요청입니다.')
            async with lock:
                if task and not task.done():
                    raise ValueError('모델 적용을 진행 중입니다.')
                active = await worker(root, {'action': 'status'})
                if active.get('updating'):
                    raise ValueError('앱 업데이트가 끝난 뒤 모델을 변경하세요.')
                await asyncio.to_thread(bridge.compatibility, root, verify_models=True)
                expected = {k: data[k] for k in ('boot_id', 'selected')}
                current = await asyncio.to_thread(bridge.request)
                bridge.require_expected(current, expected)
                if data['action'] == 'select':
                    saved = await asyncio.to_thread(bridge.request, 'select', expected, data['model'])
                    return web.json_response({'ok': True, 'boot_id': saved['boot_id'],
                                              'selected': saved['selected'], 'effective': saved['effective']},
                                             headers={'Cache-Control': 'no-store'})
                if data['model'] != data['selected']:
                    raise ValueError('먼저 모델을 선택해 저장하세요.')
                operation = {'state': 'running', 'model': data['model'], 'time': time.time()}
                async def run():
                    nonlocal operation
                    try:
                        await execute(root, 'model-reboot', payload=expected)
                        operation = {**operation, 'state': 'requested'}
                    except (OSError, ValueError, RuntimeError, TimeoutError) as error:
                        operation = {**operation, 'state': 'failed', 'error': str(error)}
                task = asyncio.create_task(run())
                return web.json_response({'ok': True, 'started': True}, status=202)
        except (OSError, ValueError, KeyError, TypeError, TimeoutError) as error:
            return web.json_response({'error': str(error)}, status=409)

    async def cleanup(app):
        if task and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    app.on_cleanup.append(cleanup)
    app.router.add_get('/api/driving-model', status)
    app.router.add_post('/api/driving-model', action)
