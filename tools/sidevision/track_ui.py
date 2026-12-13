"""Same-origin viewer controls; pairing keys stay in the Jetson process/files."""
import asyncio
import time

from aiohttp import ClientError, web

from .app_update_ui import same_origin


def add_routes(app, bridge):
  async def applications_csv(request):
    path=getattr(bridge,'event_path',None)
    if path is None or path.is_symlink() or not path.is_file():
      raise web.HTTPNotFound(text='개입 기록이 아직 없습니다.')
    from .control_application import csv_blocks
    response=web.StreamResponse(headers={'Content-Type':'text/csv; charset=utf-8',
      'Content-Disposition':'attachment; filename="track-control-application.csv"',
      'Cache-Control':'no-store','X-Recording-Scope':'viewer-observed-control-samples'})
    await response.prepare(request)
    blocks=csv_blocks(path);end=object()
    try:
      while True:
        chunk=await asyncio.to_thread(next,blocks,end)
        if chunk is end:break
        await response.write(chunk)
    finally:
      await asyncio.to_thread(blocks.close)
    await response.write_eof()
    return response

  async def status(request):
    sampled = time.monotonic() * 1000
    value = bridge.status()
    if request.headers.get('X-Viewer-Display') == '1':
      # The live panel never consumes the diagnostics/receipt history.
      fields = ('supported', 'connected', 'paired', 'armed', 'manual_session', 'session_held',
                'session_id', 'expires_in_s', 'error', 'automatic', 'strength', 'control_request',
                'lateral_request', 'longitudinal_request', 'application')
      value = {k: value[k] for k in fields if k in value}
      value['sampled_ms'] = sampled
    return web.json_response(value, headers={'Cache-Control': 'no-store'})

  async def command(request):
    if not same_origin(request):
      return web.json_response({'error': '이 화면의 버튼으로 요청하세요.'}, status=403)
    try:
      if request.content_length is None or request.content_length > 256:
        raise ValueError('요청 크기가 올바르지 않습니다.')
      data = await asyncio.wait_for(request.json(), .5)
      if isinstance(data, dict) and set(data) == {'action', 'binding', 'expected', 'levels'} and data.get('action') == 'strength':
        result = await asyncio.wait_for(bridge.set_strength(data['binding'], data['expected'], data['levels']), 5.)
        return web.json_response(result, headers={'Cache-Control': 'no-store'})
      if isinstance(data,dict) and set(data)=={'action','enabled'} and data.get('action')=='automatic' and type(data['enabled']) is bool:
        return web.json_response(await bridge.set_automatic(data['enabled']),headers={'Cache-Control':'no-store'})
      if not isinstance(data, dict) or set(data) != {'action'} or data['action'] not in ('pair', 'arm', 'disarm'):
        raise ValueError('지원하지 않는 요청입니다.')
      result = await asyncio.wait_for(bridge.command(data['action']), 5.)
      return web.json_response(result, headers={'Cache-Control': 'no-store'})
    except (ClientError, asyncio.TimeoutError, OSError, ValueError, TypeError) as exc:
      return web.json_response({'error': str(exc)[:180] or '연결 상태를 확인해 주세요.'}, status=400)

  app.router.add_get('/api/track', status)
  app.router.add_post('/api/track', command)
  app.router.add_get('/api/track/applications.csv',applications_csv)
