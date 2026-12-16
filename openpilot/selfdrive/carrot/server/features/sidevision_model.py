"""USB status, guarded next-boot selection and an explicit pending-model restart."""
import asyncio
import re
import secrets
import time

from aiohttp import web
from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.modeld.model_switch import ERRORS, vehicle_facts
from openpilot.common.sidevision_split import library, select, valid_choice
from .sidevision_maintenance import poll_snapshot
from .sidevision_track import is_usb_peer

PROTOCOL = 'sidevision-driving-model-v1'
REBOOT_PROTOCOL = 'sidevision-pending-model-reboot-v1'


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
  if key == 'springbok':
    # Only the paired viewer can check the local release registration before saving.
    private_usb(request)
  async with request.app['sidevision_model_lock']:
    if request.app['sidevision_model_reboot']['requested']:
      raise ValueError('reboot_in_progress')
    facts = await read_facts(request)
    with catalog.library_lock():
      fresh_facts(facts)
      ingress = request.app.get('sidevision_track_ingress')
      if ingress is not None:
        from openpilot.selfdrive.modeld.sidevision_track.session import Sessions
        Sessions(ingress).disarm()
      select(key)
      request.app['sidevision_model_reboot']['tickets'].clear()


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
  issue_ticket(request, result)
  return web.json_response(result, headers={'Cache-Control': 'no-store'})


def issue_ticket(request, result):
  # Only the directly attached Jetson sees the ticket. Keep it short-lived,
  # single-use and bound to the exact pending model and this boot.
  state = request.app['sidevision_model_reboot']
  result['reboot_protocol'] = REBOOT_PROTOCOL
  result['reboot_requested'] = state['requested']
  if state['requested'] or not result['eligible'] or not result['reboot_required']:
    return
  now = time.monotonic()
  tickets = state['tickets']
  for key, item in list(tickets.items()):
    if item[0] <= now:
      tickets.pop(key)
  if len(tickets) >= 16:
    return
  token = secrets.token_hex(16)
  tickets[token] = (now + 1., result['boot_id'], result['effective'], result['selected'], result['vehicle_mode'])
  result['reboot_ticket'] = token


async def reboot(request):
  private_usb(request)
  headers = {'Cache-Control': 'no-store'}
  if (request.content_type != 'application/json' or request.content_length is None or request.content_length > 512
      or request.query):
    raise web.HTTPBadRequest(text='Bounded JSON required')
  try:
    data = await asyncio.wait_for(request.json(), .5)
  except (ValueError, asyncio.TimeoutError) as exc:
    raise web.HTTPBadRequest(text='Invalid request') from exc
  if (not isinstance(data, dict) or set(data) != {'protocol', 'ticket', 'nonce', 'model'}
      or data['protocol'] != REBOOT_PROTOCOL or not valid_choice(data['model'])
      or any(not isinstance(data[k], str) or not re.fullmatch('[a-f0-9]{32}', data[k]) for k in ('ticket', 'nonce'))):
    raise web.HTTPBadRequest(text='Invalid model reboot request')
  result = {'protocol': REBOOT_PROTOCOL, 'nonce': data['nonce'], 'ok': False}
  state = request.app['sidevision_model_reboot']
  ticket = state['tickets'].pop(data['ticket'], None)
  try:
    if not ticket or ticket[0] <= time.monotonic() or ticket[3] != data['model']:
      raise ValueError('model_selection_changed')
    async with request.app['sidevision_model_lock']:
      if state['requested']:
        raise ValueError('reboot_in_progress')
      facts = await read_facts(request)
      with catalog.library_lock():
        lib = library()
        params = getattr(request.app.get('realtime_broker'), 'params', None)
        if params is None:
          raise ValueError('fresh_vehicle_state_required')
        update = request.app.get('sidevision_update_job')
        if update and update.task and not update.task.done():
          raise ValueError('update_in_progress')
        if any(params.get_bool(name) for name in ('DoReboot', 'DoShutdown', 'DoUninstall')):
          raise ValueError('reboot_in_progress')
        boot = catalog.boot_id()
        if (not lib['reboot_required'] or ticket[1:4] != (boot, lib['effective'], lib['selected'])
            or time.monotonic() >= ticket[0] or fresh_facts(facts) != ticket[4]):
          raise ValueError('model_selection_changed')
        params.put_bool('DoReboot', True)
        if not params.get_bool('DoReboot'):
          raise RuntimeError('reboot_not_confirmed')
        state['requested'] = True
        state['tickets'].clear()
        result.update(ok=True, reboot_requested=True, boot_id=boot, selected=lib['selected'])
  except (ValueError, OSError, RuntimeError) as exc:
    result['error'] = ('콤마 업데이트를 먼저 완료하세요.' if str(exc) == 'update_in_progress'
                       else ERRORS.get(str(exc), '콤마 재부팅 요청을 확인하지 못했습니다.'))
    return web.json_response(result, status=409, headers=headers)
  return web.json_response(result, headers=headers)


async def command(request):
  private_usb(request)
  return web.json_response({'ok': False, 'error_code': 'local_only',
                            'error': '당근웹에서 주행 모델을 선택하세요.'}, status=409)


def register(app):
  app['sidevision_model_lock'] = asyncio.Lock()
  app['sidevision_model_reboot'] = {'requested': False, 'tickets': {}}
  app.router.add_post('/api/sidevision/model/reboot', reboot)
  app.router.add_get('/api/sidevision/model', status)
  app.router.add_post('/api/sidevision/model', command)
