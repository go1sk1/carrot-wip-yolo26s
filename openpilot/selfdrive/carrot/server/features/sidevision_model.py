"""Read-only USB status and the vehicle gate for the Carrot Web picker."""
import asyncio
import re
import time

from aiohttp import web
from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.modeld.model_switch import ERRORS, vehicle_facts
from openpilot.common.sidevision_split import library, select, valid_choice
from .sidevision_maintenance import poll_snapshot
from .sidevision_track import is_usb_peer

PROTOCOL = 'sidevision-driving-model-v1'


def private_usb(request):
  local = request.transport.get_extra_info('sockname') if request.transport else None
  if not is_usb_peer(request.remote, local[0] if local else None) or request.headers.get('Origin'):
    raise web.HTTPForbidden(text='Private USB helper required')


async def read_facts(request):
  broker = request.app.get('realtime_broker')
  lock = request.app.get('realtime_broker_poll_lock')
  if broker is None or lock is None:
    raise ValueError('fresh_vehicle_state_required')
  async with lock:
    task = asyncio.create_task(asyncio.to_thread(poll_snapshot, broker, '0'*32))
    try:
      facts = await asyncio.shield(task)
    except asyncio.CancelledError:
      await task
      raise
  return facts


def fresh_facts(facts):
  # Check the vehicle sample again after awaiting the broker.
  stamp = facts.get('source_now_ns')
  if type(stamp) is not int or not 0 <= time.monotonic_ns()-stamp < 250_000_000:
    raise ValueError('fresh_vehicle_state_required')
  elapsed = (time.monotonic_ns()-stamp)/1e6
  current = {**facts, 'services': {}}
  for name, row in facts.get('services', {}).items():
    current['services'][name] = {**row, **{key: row[key]+elapsed if type(row.get(key)) in (int, float) else None
                                         for key in ('receive_age_ms', 'event_age_ms')}}
  return vehicle_facts(current)


async def admission(request):
  return fresh_facts(await read_facts(request))


async def select_guarded(request, key):
  if not valid_choice(key):
    raise ValueError('unknown_model')
  async with request.app['sidevision_model_lock']:
    facts = await read_facts(request)
    with catalog.library_lock():
      fresh_facts(facts)
      ingress = request.app.get('sidevision_track_ingress')
      if ingress is not None:
        from openpilot.selfdrive.modeld.sidevision_track.session import Sessions
        Sessions(ingress).disarm()
      select(key)


async def status(request):
  private_usb(request)
  nonce = request.query.get('nonce', '')
  if not re.fullmatch('[0-9a-f]{32}', nonce) or len(request.query) != 1:
    raise web.HTTPBadRequest(text='Fresh nonce required')
  from openpilot.common.jetlink_status import diagnostics
  result = {'protocol': PROTOCOL, 'nonce': nonce, 'ok': True, 'boot_id': catalog.boot_id(),
            **library(), 'jetlink': diagnostics(), 'eligible': False, 'read_only': True}
  try:
    result['vehicle_mode'] = await admission(request)
    result['eligible'] = True
  except ValueError as error:
    result.update(error_code=str(error), reason=ERRORS.get(str(error), ERRORS['fresh_vehicle_state_required']))
  return web.json_response(result, headers={'Cache-Control': 'no-store'})


async def command(request):
  private_usb(request)
  return web.json_response({'ok': False, 'error_code': 'local_only',
                            'error': '당근웹에서 주행 모델을 선택하세요.'}, status=409)


def register(app):
  app['sidevision_model_lock'] = asyncio.Lock()
  app.router.add_get('/api/sidevision/model', status)
  app.router.add_post('/api/sidevision/model', command)
