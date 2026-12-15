"""Same-origin viewer controls; pairing keys stay in the Jetson process/files."""
import asyncio
import time

from aiohttp import ClientError, web

from .app_update_ui import same_origin


def recent_inputs(status, now):
  """Summarize only this arm and camera, without sending history to the page."""
  app = status.get('application') or {}
  arm = status.get('session_id')
  if (not arm or status.get('connected') is not True or status.get('armed') is not True
      or status.get('session_held') or app.get('session_id') != arm or app.get('armed') is not True
      or app.get('available') is not True or (app.get('input') or {}).get('fresh') is not True):
    return None
  rows = status.get('recent_deliveries') or []
  camera = rows[-1].get('source_session') if rows else None
  counts = dict(accepted=0, late=0, rejected=0, skipped=0, unconfirmed=0)
  for row in reversed(rows[-20:]):
    at = row.get('received_monotonic_s')
    if (not camera or (row.get('session_id'), row.get('source_session')) != (arm, camera)
        or type(at) not in (int,float) or not 0 <= now-at <= 5):
      break
    outcome = row.get('outcome')
    if outcome == 'native_rejected':
      age = row.get('source_age_ms')
      late = row.get('reason') == 'stale_or_future_source' and type(age) in (int,float) and 200 <= age <= 60000
      counts['late' if late else 'rejected'] += 1
    elif outcome in ('accepted','unconfirmed','local_skipped'):
      counts['skipped' if outcome == 'local_skipped' else outcome] += 1
    else:
      break
  return counts if any(counts.values()) else None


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
                'session_id', 'expires_in_s', 'error', 'automatic', 'strength', 'driver_turn', 'control_request',
                'lateral_request', 'longitudinal_request', 'application')
      counts = recent_inputs(value, time.monotonic())
      value = {k: value[k] for k in fields if k in value}
      if counts:
        app = value['application']
        value['application'] = dict(app, input=dict(app['input'], recent=counts))
      value['sampled_ms'] = sampled
    return web.json_response(value, headers={'Cache-Control': 'no-store'})

  async def command(request):
    if not same_origin(request):
      return web.json_response({'error': '이 화면의 버튼으로 요청하세요.'}, status=403)
    try:
      if request.content_length is None or request.content_length > 384:
        raise ValueError('요청 크기가 올바르지 않습니다.')
      data = await asyncio.wait_for(request.json(), .5)
      if (isinstance(data, dict) and set(data) == {'action', 'binding', 'expected', 'enabled'}
          and data.get('action') == 'driver_turn' and type(data['expected']) is bool and type(data['enabled']) is bool):
        result = await asyncio.wait_for(bridge.set_driver_turn(data['binding'], data['expected'], data['enabled']), 5.)
        return web.json_response(result, headers={'Cache-Control': 'no-store'})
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
