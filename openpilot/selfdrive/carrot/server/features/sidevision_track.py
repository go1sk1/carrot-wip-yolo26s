"""Private-USB ingress for explicitly armed closed-track assistance sessions."""
import asyncio
from contextlib import suppress
import hmac
from ipaddress import IPv4Address
import json

from aiohttp import web

from openpilot.common.sidevision_viewer import USB_NETWORK
from openpilot.selfdrive.modeld.sidevision_track.ingress import Ingress
from openpilot.selfdrive.modeld.sidevision_track.runtime import MAX_BYTES, SourceCache, clock_ns, read_json


def is_usb_peer(remote, local):
  try:
    address = IPv4Address(remote)
    return local == '192.168.60.1' and address in USB_NETWORK and address not in (
      USB_NETWORK.network_address, USB_NETWORK.broadcast_address, IPv4Address('192.168.60.1'))
  except (ValueError, TypeError):
    return False


async def collect(ingress):
  sm = None
  while True:
    try:
      ingress.session(clock_ns())
      if sm is None:
        from openpilot.cereal import messaging
        sm = messaging.SubMaster(['roadCameraState', 'modelV2', 'liveCalibration'])
        ingress.cache = SourceCache()
      sm.update(0)
      for service in ('roadCameraState', 'modelV2', 'liveCalibration'):
        if sm.updated[service]:
          value = sm[service]
          if service == 'roadCameraState':
            compact = {'frameId': int(value.frameId), 'timestampEof': int(value.timestampEof), 'sensor': str(value.sensor)}
          elif service == 'modelV2':
            compact = {'frameId': int(value.frameId), 'timestampEof': int(value.timestampEof),
                           'position': {k: list(getattr(value.position, k)) for k in ('x', 'y', 'z')}}
          else:
            compact = {'calStatus': str(value.calStatus), 'rpyCalib': list(value.rpyCalib), 'height': list(value.height)}
          ingress.cache.add(service, int(sm.logMonoTime[service]), bool(sm.valid[service]), compact)
      await asyncio.sleep(.01)
    except asyncio.CancelledError:
      raise
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
      ingress.invalidate('session_or_sources_unavailable')
      sm = None
      await asyncio.sleep(.25)


async def lifecycle(app):
  ingress = Ingress()
  app['sidevision_track_ingress'] = ingress
  task = asyncio.create_task(collect(ingress))
  yield
  task.cancel()
  with suppress(asyncio.CancelledError):
    await task
  ingress.invalidate('web_server_stopped')


async def observation(request):
  local = request.transport.get_extra_info('sockname') if request.transport else None
  if not is_usb_peer(request.remote, local[0] if local else None):
    raise web.HTTPForbidden(text='Private USB link required')
  if request.content_type != 'application/json':
    raise web.HTTPBadRequest(text='JSON required')
  ingress = request.app['sidevision_track_ingress']
  token = request.headers.get('Authorization', '').removeprefix('Bearer ')
  # Authenticate before accepting an upload or invalidating a good observation.
  try:
    config, _ = ingress.session(clock_ns())
    if not token.isascii() or not hmac.compare_digest(token, config['token']):
      raise web.HTTPForbidden(text='Invalid pairing key')
    async def body():
      raw = bytearray()
      async for block in request.content.iter_chunked(4096):
        raw.extend(block)
        if len(raw) > MAX_BYTES:
          raise ValueError('oversized_observation')
      return json.loads(raw)
    packet = await asyncio.wait_for(body(), .1)
    ingress.accept(packet, token, clock_ns())
  except PermissionError:
    raise web.HTTPForbidden(text='Invalid pairing key') from None
  except (TimeoutError, OSError, ValueError, TypeError, KeyError):
    ingress.invalidate('observation_rejected')
    raise web.HTTPBadRequest(text='Observation rejected or session not armed') from None
  return web.json_response({'accepted': True}, headers={'Cache-Control': 'no-store'})


async def status(request):
  ingress = request.app['sidevision_track_ingress']
  now_ns = clock_ns()
  try:
    _, arm = ingress.session(now_ns)
    result = {'armed': True, 'expires_in_s': max(0., (arm['expires_ns']-now_ns)/1e9), 'source_age_ms': None}
    try:
      observation = read_json(ingress.runtime/'observation.json')
      result['source_age_ms'] = (now_ns-observation['timestamp_ns'])/1e6
    except (OSError, ValueError, KeyError, TypeError):
      pass
  except (OSError, ValueError, KeyError, TypeError):
    result = {'armed': False}
  return web.json_response(dict(mode='closed-track-research', reason=ingress.reason, **result), headers={'Cache-Control': 'no-store'})


def register(app):
  app.cleanup_ctx.append(lifecycle)
  app.router.add_post('/api/sidevision/track/observation', observation)
  app.router.add_get('/api/sidevision/track/status', status)
