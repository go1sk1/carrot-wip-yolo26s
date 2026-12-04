"""Read-only maintenance facts from the existing, serialized SubMaster poll.

No Params writes, publishers, process control, or vehicle control requests.
All ages are calculated on the comma; clients never compare device clocks.
"""
import asyncio
import math
import re
import time

SCHEMA = 'sidevision-maintenance-v1'
FIELDS = {
  'carState': ('vEgo', 'standstill', 'gasPressed'),
  'selfdriveState': ('enabled', 'active'),
  'carControl': ('enabled', 'latActive', 'longActive'),
}


def snapshot(broker, nonce, clock=time.monotonic):
  params = getattr(broker, 'params', None)
  device = {'is_offroad': None, 'is_onroad': None}
  if params is not None:
    device = {'is_offroad': params.get_bool('IsOffroad'), 'is_onroad': params.get_bool('IsOnroad')}
  now = clock()
  result = {'schema': SCHEMA, 'nonce': nonce, 'device': device,
            'source_now_ns': int(now * 1e9), 'services': {}}
  if device == {'is_offroad': True, 'is_onroad': False}:
    return result
  sm = broker.sm
  for name, fields in FIELDS.items():
    received = sm.recv_time.get(name)
    event = sm.logMonoTime.get(name)
    def age(value):
      return (now - value) * 1000 if type(value) in (int, float) and math.isfinite(value) else None
    try: message = sm[name]
    except KeyError: message = None
    values = {}
    for field in fields:
      value = getattr(message, field, None)
      if field == 'vEgo':
        value = float(value) if type(value) in (int, float) and math.isfinite(value) else None
      elif type(value) is not bool:
        value = None
      values[field] = value
    result['services'][name] = {
      'seen': bool(sm.seen.get(name, False)), 'valid': bool(sm.valid.get(name, False)),
      'alive': bool(sm.alive.get(name, False)), 'receive_age_ms': age(received),
      'event_age_ms': age(event / 1e9) if type(event) is int and event > 0 else None,
      'values': values,
    }
  return result


def poll_snapshot(broker, nonce):
  broker.poll(0)
  return snapshot(broker, nonce)


async def status(request):
  from aiohttp import web
  nonce = request.query.get('nonce', '')
  if not re.fullmatch('[0-9a-f]{32}', nonce):
    return web.json_response({'error': 'invalid_nonce'}, status=400)
  broker = request.app.get('realtime_broker')
  lock = request.app.get('realtime_broker_poll_lock')
  headers = {'Cache-Control': 'no-store'}
  if broker is None or lock is None:
    return web.json_response({'error': 'vehicle_state_unavailable'}, status=503, headers=headers)
  try:
    # Cancellation must not release the shared lock while poll is still running
    # in a worker thread. All SubMaster reads occur in that same critical section.
    async with lock:
      task = asyncio.create_task(asyncio.to_thread(poll_snapshot, broker, nonce))
      try:
        result = await asyncio.shield(task)
      except asyncio.CancelledError:
        try:
          await task
        finally:
          raise
    return web.json_response(result, headers=headers)
  except asyncio.CancelledError:
    raise
  except Exception:
    return web.json_response({'error': 'vehicle_state_unavailable'}, status=503, headers=headers)


def register(app):
  app.router.add_get('/api/sidevision/maintenance', status)

