"""Private-USB ingress for explicitly armed closed-track assistance sessions."""
import asyncio
from contextlib import suppress
import hmac
from ipaddress import IPv4Address
import json
import math
import re
import time

from aiohttp import web

from openpilot.common.sidevision_viewer import USB_NETWORK
from openpilot.selfdrive.modeld.sidevision_track.ingress import Ingress
from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache
from openpilot.selfdrive.modeld.sidevision_track.automatic import AutomaticAdmission
from openpilot.selfdrive.modeld.sidevision_track.runtime import MAX_BYTES, SourceCache, clock_ns, config_id, configuration, read_json
from openpilot.selfdrive.modeld.sidevision_track.session import Sessions, authenticate, pairing_facts, stationary_facts
from openpilot.common.sidevision_sources import SourceReader


def poll_sources(ingress):
  reader = getattr(ingress, 'source_reader', None)
  if reader is None:
    return
  for service, stamp, valid, value in reader.drain(clock_ns()):
    if service == 'roadCameraState':
      compact = {'frameId': int(value.frameId), 'timestampEof': int(value.timestampEof), 'sensor': str(value.sensor)}
    elif service == 'modelV2':
      compact = {'frameId': int(value.frameId), 'timestampEof': int(value.timestampEof),
                 'position': {k: list(getattr(value.position, k)) for k in ('x', 'y', 'z')},
                 'track': value.sidevisionTrack.to_dict()}
    else:
      compact = {'calStatus': str(value.calStatus), 'rpyCalib': list(value.rpyCalib), 'height': list(value.height)}
    ingress.cache.add(service, stamp, valid, compact)


async def refresh_sources(ingress, packet):
  """Drain queued evidence; briefly await this exact model if still publishing."""
  if getattr(ingress, 'source_reader', None) is None:
    return
  fid = packet.get('source_frame_id') if isinstance(packet, dict) else None
  stamp = packet.get('source_timestamp_eof_ns') if isinstance(packet, dict) else None
  now = clock_ns()
  until = min(now + 40_000_000, stamp + 200_000_000) if type(stamp) is int else now
  while True:
    poll_sources(ingress)
    if type(fid) is not int or type(stamp) is not int or stamp > now or clock_ns() >= until:
      return
    missing = [rows for rows in (ingress.cache.cameras, ingress.cache.models) if fid not in rows]
    if not missing or any(rows and next(reversed(rows)) > fid for rows in missing):
      return  # A skipped source frame is never substituted with a nearby one.
    await asyncio.sleep(.003)


def is_usb_peer(remote, local):
  try:
    address = IPv4Address(remote)
    return local == '192.168.60.1' and address in USB_NETWORK and address not in (
      USB_NETWORK.network_address, USB_NETWORK.broadcast_address, IPv4Address('192.168.60.1'))
  except (ValueError, TypeError):
    return False


async def collect(ingress):
  sm = None
  next_session_check = 0
  while True:
    try:
      now = clock_ns()
      if now >= next_session_check:
        next_session_check = now+100_000_000
        try:
          ingress.session(now)
        except (OSError, ValueError, TypeError):
          if ingress.reason != 'session_not_armed':
            ingress.invalidate('session_not_armed')
      if sm is None:
        from openpilot.cereal import messaging
        sm = messaging.SubMaster(['controlsState', 'longitudinalPlan',
                                  'carState', 'carControl', 'selfdriveState'])
        ingress.cache = SourceCache()
        ingress.source_reader = SourceReader(messaging)
      poll_sources(ingress)
      sm.update(0)
      for service in ('controlsState', 'longitudinalPlan', 'carState', 'carControl', 'selfdriveState'):
        if sm.updated[service]:
          value = sm[service]
          if service in ('carState', 'carControl', 'selfdriveState'):
            from .sidevision_maintenance import FIELDS
            values = {key:getattr(value,key) for key in FIELDS[service] if key not in ('gearShifter', 'standstill')}
            received_ns = clock_ns()-int(max(0.,time.monotonic()-sm.recv_time[service])*1e9)
            ingress.automatic.add(service, sm.logMonoTime[service], received_ns, sm.valid[service], sm.alive[service], values)
          if service in ('controlsState', 'longitudinalPlan'):
            ingress.application.add('lateral' if service == 'controlsState' else 'longitudinal',
                                    sm.logMonoTime[service], sm.valid[service], value.sidevisionApplication.to_dict())
            continue
          elif service == 'carState':
            values = {key:float(getattr(value,key)) for key in ('vEgo', 'aEgo', 'steeringAngleDeg')}
            ingress.application.vehicle = {'mono_ns':int(sm.logMonoTime[service]), 'valid':bool(sm.valid[service]),
              **{key:v if math.isfinite(v) else None for key,v in values.items()}}
            continue
          elif service in ('carControl', 'selfdriveState'):
            continue
      await asyncio.sleep(.01)
    except asyncio.CancelledError:
      if getattr(ingress, 'source_reader', None) is not None:
        ingress.source_reader.close()
        ingress.source_reader = None
      raise
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
      ingress.invalidate('session_or_sources_unavailable')
      if getattr(ingress, 'source_reader', None) is not None:
        ingress.source_reader.close()
        ingress.source_reader = None
      sm = None
      await asyncio.sleep(.25)


async def lifecycle(app):
  ingress = Ingress()
  ingress.application = ApplicationCache()
  ingress.automatic = AutomaticAdmission()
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
  packet, phase = None, 'session_not_armed'
  # Authenticate before accepting an upload or invalidating a good observation.
  try:
    config, _ = ingress.session(clock_ns())
    if not token.isascii() or not hmac.compare_digest(token, config['token']):
      raise web.HTTPForbidden(text='Invalid pairing key')
    phase = 'invalid_observation_payload'
    async def body():
      raw = bytearray()
      async for block in request.content.iter_chunked(4096):
        raw.extend(block)
        if len(raw) > MAX_BYTES:
          raise ValueError('oversized_observation')
      return json.loads(raw)
    packet = await asyncio.wait_for(body(), .1)
    phase = 'observation_rejected'
    await refresh_sources(ingress, packet)
    ingress.accept(packet, token, clock_ns())
  except PermissionError:
    raise web.HTTPForbidden(text='Invalid pairing key') from None
  except (TimeoutError, OSError, ValueError, TypeError, KeyError) as error:
    reason = str(error) if phase == 'observation_rejected' and isinstance(error, ValueError) else phase
    if isinstance(error, TimeoutError):
      reason = 'observation_upload_timeout'
    # Return symbolic diagnostics, never arbitrary exception text or local paths.
    if not re.fullmatch(r'[a-z][a-z0-9_]{0,79}', reason):
      reason = phase
    ingress.invalidate(reason)
    delivery = ingress.record_delivery(packet, clock_ns(), False)
    return web.json_response(delivery, status=400, headers={'Cache-Control': 'no-store'})
  return web.json_response(ingress.last_delivery, headers={'Cache-Control': 'no-store'})


async def status(request):
  ingress = request.app['sidevision_track_ingress']
  now_ns = clock_ns()
  result = {'armed': False, 'configured': False, 'control_request': False}
  result['last_delivery'] = getattr(ingress, 'last_delivery', None)
  result['application'] = (getattr(ingress, 'application', None) or ApplicationCache()).snapshot(now_ns)
  params = request.app.get('params') or getattr(request.app.get('realtime_broker'), 'params', None)
  device = {'is_offroad':params.get_bool('IsOffroad'), 'is_onroad':params.get_bool('IsOnroad')} if params is not None else {}
  route = params.get('CurrentRoute') if params is not None and device.get('is_onroad') else None
  if isinstance(route, bytes):
    route = route.decode('utf-8', errors='replace')
  epoch = ingress.boot_id+':'+route if isinstance(route,str) and 0<len(route)<=128 else None
  result['automatic_admission'] = (getattr(ingress, 'automatic', None) or AutomaticAdmission()).snapshot(now_ns, device, epoch)
  try:
    config = configuration(ingress.config_path)
    result.update(configured=config['enabled'], config_id=config_id(config))
  except (OSError, ValueError, TypeError):
    pass
  try:
    _, arm = ingress.session(now_ns)
    result.update(armed=True, manual_session=arm['expires_ns'] is None,
                  expires_in_s=None if arm['expires_ns'] is None else max(0., (arm['expires_ns']-now_ns)/1e9), source_age_ms=None,
                  session_id=arm['epoch'], session_issued_ns=arm['issued_ns'])
    try:
      observation = read_json(ingress.runtime/'observation.json')
      result['source_age_ms'] = (now_ns-observation['timestamp_ns'])/1e6
    except (OSError, ValueError, KeyError, TypeError):
      pass
    newest = next(reversed(ingress.cache.models.values()), None)
    if newest and newest['valid'] and 0 <= now_ns-newest['mono_ns'] <= 200_000_000:
      track = newest['value'].get('track', {})
      result['latest_request'] = {'model_frame_id':newest['value']['frameId'], 'model_timestamp_ns':newest['value']['timestampEof'],
                                  'published_mono_ns':newest['mono_ns'], 'request':track}
      if track.get('active') and now_ns < track.get('validUntilNs', 0):
        result.update(control_request=True, lateral_request=track.get('lateralActive', False),
                      longitudinal_request=track.get('longitudinalActive', False), request_reason=track.get('reason', ''))
  except (OSError, ValueError, KeyError, TypeError):
    pass
  return web.json_response(dict(protocol='sidevision-track-session-v2', mode='closed-track-research', reason=ingress.reason, **result),
                           headers={'Cache-Control': 'no-store'})


async def parked(request, *, pairing=False):
  # Use the same serialized broker read as the maintenance endpoint. Do not
  # accept the Jetson/browser's claim that the car is stopped or disengaged.
  from .sidevision_maintenance import poll_snapshot
  broker = request.app.get('realtime_broker')
  lock = request.app.get('realtime_broker_poll_lock')
  if broker is None or lock is None:
    raise ValueError('fresh_vehicle_state_required')
  async with lock:
    task = asyncio.create_task(asyncio.to_thread(poll_snapshot, broker, '0'*32))
    try:
      facts = await asyncio.shield(task)
    except asyncio.CancelledError:
      try:
        await task
      finally:
        raise
  (pairing_facts if pairing else stationary_facts)(facts)


async def command(request):
  local = request.transport.get_extra_info('sockname') if request.transport else None
  if not is_usb_peer(request.remote, local[0] if local else None):
    raise web.HTTPForbidden(text='Private USB link required')
  if request.content_type != 'application/json':
    raise web.HTTPBadRequest(text='JSON required')
  ingress = request.app['sidevision_track_ingress']
  try:
    async def body():
      raw = bytearray()
      async for block in request.content.iter_chunked(1024):
        raw.extend(block)
        if len(raw) > 4096:
          raise ValueError('oversized_command')
      return json.loads(raw)
    packet = await asyncio.wait_for(body(), .5)
    if (not isinstance(packet, dict) or packet.get('schema') != 1 or
        not isinstance(packet.get('nonce'), str) or not re.fullmatch('[0-9a-f]{32}', packet['nonce'])):
      raise ValueError('invalid_session_command')
    action = packet.get('action')
    keys = {'schema', 'nonce', 'action'} | ({'perception_sha256'} if action == 'pair' else {'seconds'} if action == 'arm' else set())
    if action not in ('pair', 'arm', 'disarm') or set(packet) != keys:
      raise ValueError('invalid_session_command')
    sessions = Sessions(ingress)
    if action != 'pair':
      authenticate(configuration(ingress.config_path), request.headers.get('Authorization', '').removeprefix('Bearer '))
    if action in ('pair', 'arm'):
      await parked(request, pairing=action == 'pair')
    result = {'protocol': 'sidevision-track-session-v2', 'nonce': packet['nonce'], 'ok': True}
    if action == 'pair':
      result['configuration'] = sessions.pair(packet['perception_sha256'])
    elif action == 'arm':
      arm = sessions.arm(request.headers.get('Authorization', '').removeprefix('Bearer '), packet['seconds'], clock_ns())
      result['duration_s'] = None if arm['expires_ns'] is None else (arm['expires_ns']-arm['issued_ns'])/1e9
    else:
      sessions.disarm()
    return web.json_response(result, headers={'Cache-Control': 'no-store'})
  except PermissionError:
    raise web.HTTPForbidden(text='Invalid pairing key') from None
  except (TimeoutError, OSError, ValueError, TypeError, KeyError) as exc:
    messages = {
      'vehicle_ignition_required': '차량 신호가 없습니다. 차량에 연결하고 시동을 켠 뒤 정차·주행보조 해제 상태에서 보조를 시작하세요.',
      'fresh_vehicle_state_required': '최신 차량 신호를 확인할 수 없습니다. 시동과 콤마 차량 연결을 확인하세요.',
      'stationary_vehicle_required': '차량을 완전히 정차하고 가속페달에서 발을 뗀 뒤 다시 시도하세요.',
      'disengaged_controls_required': '주행보조를 해제한 뒤 다시 시도하세요.',
    }
    code = str(exc) if str(exc) in messages else 'invalid_session_command'
    return web.json_response({'protocol': 'sidevision-track-session-v2', 'ok': False, 'error_code': code,
                             'error': messages.get(code, '트랙 보조 요청을 확인할 수 없습니다. 연결과 설정을 확인해 주세요.')}, status=400,
                             headers={'Cache-Control': 'no-store'})


def register(app):
  app.cleanup_ctx.append(lifecycle)
  app.router.add_post('/api/sidevision/track/observation', observation)
  app.router.add_get('/api/sidevision/track/status', status)
  app.router.add_post('/api/sidevision/track/session', command)
