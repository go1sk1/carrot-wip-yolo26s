"""Same-origin viewer controls; pairing keys stay in the Jetson process/files."""
import asyncio

from aiohttp import ClientError, web

from .app_update_ui import same_origin


def add_routes(app, bridge):
  async def status(request):
    return web.json_response(bridge.status(), headers={'Cache-Control': 'no-store'})

  async def command(request):
    if not same_origin(request):
      return web.json_response({'error': '이 화면의 버튼으로 요청하세요.'}, status=403)
    try:
      if request.content_length is None or request.content_length > 256:
        raise ValueError('요청 크기가 올바르지 않습니다.')
      data = await asyncio.wait_for(request.json(), .5)
      if not isinstance(data, dict) or set(data) != {'action'} or data['action'] not in ('pair', 'arm', 'disarm'):
        raise ValueError('지원하지 않는 요청입니다.')
      result = await asyncio.wait_for(bridge.command(data['action']), 5.)
      return web.json_response(result, headers={'Cache-Control': 'no-store'})
    except (ClientError, asyncio.TimeoutError, OSError, ValueError, TypeError) as exc:
      return web.json_response({'error': str(exc)[:180] or '연결 상태를 확인해 주세요.'}, status=400)

  app.router.add_get('/api/track', status)
  app.router.add_post('/api/track', command)
