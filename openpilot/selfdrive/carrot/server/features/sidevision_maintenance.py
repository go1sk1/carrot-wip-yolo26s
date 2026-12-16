"""Read-only maintenance facts from the existing, serialized SubMaster poll.

No Params writes, publishers, process control, or vehicle control requests.
All ages are calculated on the comma; clients never compare device clocks.
"""

import asyncio
import math
import re
import time

SCHEMA = 'sidevision-maintenance-v1'
REVISION = '2026.12.04.3'
ACQUIRE_SECONDS = 0.1
FIELDS = {
  'carState': ('vEgo', 'gearShifter', 'standstill', 'gasPressed', 'canValid', 'canTimeout'),
  'selfdriveState': ('enabled', 'active'),
  'carControl': ('enabled', 'latActive', 'longActive'),
}


def snapshot(broker, nonce, clock=time.monotonic):
  params = getattr(broker, 'params', None)
  device = {'is_offroad': None, 'is_onroad': None}
  if params is not None:
    device = {'is_offroad': params.get_bool('IsOffroad'), 'is_onroad': params.get_bool('IsOnroad')}
  now = clock()
  result = {'schema': SCHEMA, 'nonce': nonce, 'device': device, 'revision': REVISION, 'source_now_ns': int(now * 1e9), 'services': {}}
  if device == {'is_offroad': True, 'is_onroad': False}:
    return result
  sm = broker.sm
  for name, fields in FIELDS.items():
    received = sm.recv_time.get(name)
    event = sm.logMonoTime.get(name)

    def age(value):
      return (now - value) * 1000 if type(value) in (int, float) and math.isfinite(value) else None

    try:
      message = sm[name]
    except KeyError:
      message = None
    values = {}
    for field in fields:
      value = getattr(message, field, None)
      if field == 'vEgo':
        value = float(value) if type(value) in (int, float) and math.isfinite(value) else None
      elif field == 'gearShifter':
        # cereal's enum string, not a display label or a guessed numeric value.
        value = str(value) if value is not None else None
        if value not in ('unknown', 'park', 'drive', 'neutral', 'reverse', 'sport', 'low', 'brake', 'eco', 'manumatic'):
          value = None
      elif type(value) is not bool:
        value = None
      values[field] = value
    result['services'][name] = {
      'subscribed': message is not None,
      'seen': bool(sm.seen.get(name, False)),
      'valid': bool(sm.valid.get(name, False)),
      'alive': bool(sm.alive.get(name, False)),
      'receive_age_ms': age(received),
      'event_age_ms': age(event / 1e9) if type(event) is int and event > 0 else None,
      'values': values,
    }
  return result


def freshness_failures(result):
  """Diagnostics only. Preserve the client's original flags and 250 ms limit."""
  failures = {}
  for name in FIELDS:
    row = result.get('services', {}).get(name, {})
    reasons = [key for key in ('subscribed', 'seen', 'valid', 'alive') if row.get(key) is not True]
    for key in ('receive_age_ms', 'event_age_ms'):
      value = row.get(key)
      if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value < 250:
        reasons.append(key)
    if reasons:
      failures[name] = reasons
  return failures


def poll_snapshot(broker, nonce, clock=time.monotonic, sleep=time.sleep):
  """Read the existing subscriptions, without HUD/route serialization or cache.

  The first nonblocking poll may precede one of the three publishers. Allow a
  bounded acquisition interval; never manufacture health or reuse an old reply.
  The caller holds the same broker lock used by the other HTTP readers.
  """
  start = clock()
  attempts = 0
  while True:
    broker.sm.update(0)
    result = snapshot(broker, nonce, clock)
    attempts += 1
    mode = result['device']
    failures = {} if mode == {'is_offroad': True, 'is_onroad': False} else freshness_failures(result)
    rows = result['services'].values()
    # A missing subscription needs a comma software fix, and a received invalid
    # CAN/control message must be reported immediately, not hidden by retries.
    invalid = any(
      row['subscribed'] is not True
      or (
        row['seen'] is True and (row['valid'] is not True or any(type(row[key]) in (int, float) and row[key] < 0 for key in ('receive_age_ms', 'event_age_ms')))
      )
      for row in rows
    )
    elapsed = clock() - start
    if not failures or invalid or elapsed >= ACQUIRE_SECONDS or attempts >= 21:
      result['freshness_failures'] = failures
      result['acquisition'] = {'attempts': attempts, 'elapsed_ms': max(0.0, elapsed * 1000)}
      return result
    sleep(min(0.005, max(0.0, ACQUIRE_SECONDS - elapsed)))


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
