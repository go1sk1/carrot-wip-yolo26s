"""Private USB model selection, with an independent comma-side vehicle gate."""
import asyncio
import json
import re
import time

from aiohttp import web
from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.modeld.model_switch import ERRORS, vehicle_facts
from openpilot.selfdrive.modeld.sidevision_track.session import Sessions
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
  # Re-age after waiting for the model-library lock, before any durable write.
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


def selection():
  return {'boot_id': catalog.boot_id(), 'effective': catalog.effective_id(), 'selected': catalog.preferences()['selected']}


def expect(packet):
  current = selection()
  if packet['boot_id'] != current['boot_id'] or packet['selected'] != current['selected']:
    raise ValueError('model_selection_changed')


def disarm(app):
  ingress = app.get('sidevision_track_ingress')
  if ingress is not None:
    Sessions(ingress).disarm()


async def select_guarded(request, key, expected=None):
  # Shared with the existing Carrot Web picker, so it cannot bypass this gate.
  async with request.app['sidevision_model_lock']:
    if request.app['sidevision_model_reboot']:
      raise ValueError('reboot_in_progress')
    facts = await read_facts(request)
    # No awaited work between the fresh gate, compare-and-set and session reset.
    with catalog.library_lock():
      fresh_facts(facts)
      if expected is not None:
        expect(expected)
      disarm(request.app)
      catalog.select(key)


async def status(request):
  private_usb(request)
  nonce = request.query.get('nonce', '')
  if not re.fullmatch('[0-9a-f]{32}', nonce) or len(request.query) != 1:
    raise web.HTTPBadRequest(text='Fresh nonce required')
  result = {'protocol': PROTOCOL, 'nonce': nonce, 'ok': True, **selection(), 'eligible': False}
  from openpilot.common.jetlink_status import diagnostics
  result['jetlink'] = diagnostics()
  result['models'] = [{'id': key, 'name': row['name'], 'noo': catalog.noo(key),
                       'sha256': catalog.model_spec(key)['sha256'], 'bytes': catalog.model_spec(key)['nbytes']}
                      for key, row in catalog.available().items()]
  try:
    result['vehicle_mode'] = await admission(request)
    if request.app['sidevision_model_reboot']:
      raise ValueError('reboot_in_progress')
    result['eligible'] = True
  except ValueError as error:
    result.update(error_code=str(error), reason=ERRORS.get(str(error), ERRORS['fresh_vehicle_state_required']))
  return web.json_response(result, headers={'Cache-Control': 'no-store'})


async def command(request):
  private_usb(request)
  if request.content_type != 'application/json':
    raise web.HTTPBadRequest(text='JSON required')
  packet = {}
  try:
    async def read():
      raw = bytearray()
      async for block in request.content.iter_chunked(1024):
        raw.extend(block)
        if len(raw) > 2048:
          raise ValueError('invalid_command')
      return json.loads(raw)
    packet = await asyncio.wait_for(read(), .5)
    if (not isinstance(packet, dict) or set(packet) != {'schema', 'nonce', 'action', 'model', 'boot_id', 'selected'}
        or type(packet['schema']) is not int or packet['schema'] != 1
        or not isinstance(packet['nonce'], str) or not re.fullmatch('[0-9a-f]{32}', packet['nonce'])
        or packet['action'] not in ('select', 'reboot') or not isinstance(packet['model'], str)
        or packet['model'] not in catalog.available()):
      raise ValueError('invalid_command')
    if packet['action'] == 'select':
      await select_guarded(request, packet['model'], packet)
    else:
      async with request.app['sidevision_model_lock']:
        if request.app['sidevision_model_reboot']:
          raise ValueError('reboot_in_progress')
        facts = await read_facts(request)
        with catalog.library_lock():
          fresh_facts(facts)
          expect(packet)
          if packet['model'] != packet['selected']:
            raise ValueError('model_selection_changed')
          disarm(request.app)
          from openpilot.common.params import Params
          Params().put_bool('DoReboot', True)
          request.app['sidevision_model_reboot'] = True
    return web.json_response({'protocol': PROTOCOL, 'nonce': packet['nonce'], 'ok': True,
                              'action': packet['action'], **selection()}, headers={'Cache-Control': 'no-store'})
  except (TimeoutError, OSError, ValueError, KeyError, TypeError) as error:
    code = str(error) if str(error) in ERRORS else 'invalid_command'
    return web.json_response({'protocol': PROTOCOL, 'nonce': packet.get('nonce') if isinstance(packet, dict) else None,
                              'ok': False, 'error_code': code, 'error': ERRORS.get(code, '모델 변경 요청을 처리하지 못했습니다.')},
                             status=409, headers={'Cache-Control': 'no-store'})


def register(app):
  app['sidevision_model_lock'] = asyncio.Lock()
  app['sidevision_model_reboot'] = False
  app.router.add_get('/api/sidevision/model', status)
  app.router.add_post('/api/sidevision/model', command)
