"""Fixed update action from the physically connected Jetson USB peer."""

import asyncio
import json
import re

from aiohttp import web
from openpilot.common.jetson_update import PullJob, private_peer

PROTOCOL = 'sidevision-update-v1'


async def admission(request):
  # User policy: administrative Git Pull does not inspect vehicle state.
  return None


def prepare(repo):
  from ..services.git_config import prepare_git_pull

  return prepare_git_pull(repo)


async def handle(request):
  local = request.transport.get_extra_info('sockname') if request.transport else None
  if not private_peer(request.remote, local[0] if local else None, request.headers.get('Origin')):
    raise web.HTTPForbidden(text='Private USB helper required')
  nonce = request.query.get('nonce', '')
  try:
    if request.method == 'POST':
      if request.content_type != 'application/json':
        raise ValueError('JSON required')

      async def read():
        raw = bytearray()
        async for chunk in request.content.iter_chunked(1024):
          raw.extend(chunk)
          if len(raw) > 2048:
            raise ValueError('Request too large')
        return json.loads(raw)

      body = await asyncio.wait_for(read(), 0.5)
      if not isinstance(body, dict) or set(body) != {'nonce', 'request_id', 'version'}:
        raise ValueError('Invalid request')
      nonce = body['nonce']
      if (
        not isinstance(body['request_id'], str)
        or not re.fullmatch('[0-9a-f]{32}', body['request_id'])
        or not isinstance(body['version'], str)
        or not re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]{0,63}', body['version'])
      ):
        raise ValueError('Invalid update identity')
    elif len(request.query) != 1:
      raise ValueError('Fresh nonce required')
    if not isinstance(nonce, str) or not re.fullmatch('[0-9a-f]{32}', nonce):
      raise ValueError('Fresh nonce required')
    job = request.app.get('sidevision_update_job')
    if job is None:
      job = PullJob(lambda: admission(request), prepare)
      request.app['sidevision_update_job'] = job
    if request.method == 'POST':
      await job.start(body['request_id'], body['version'])
    result = await job.status()
    return web.json_response({'protocol': PROTOCOL, 'nonce': nonce, 'ok': True, 'job': result}, headers={'Cache-Control': 'no-store'})
  except (OSError, ValueError, TypeError, TimeoutError) as error:
    return web.json_response({'protocol': PROTOCOL, 'nonce': nonce, 'ok': False, 'error': str(error)[:500]}, status=409, headers={'Cache-Control': 'no-store'})


def register(app):
  async def cleanup(app):
    job = app.get('sidevision_update_job')
    if job and job.task and not job.task.done():
      job.task.cancel()
      try:
        await job.task
      except asyncio.CancelledError:
        pass

  app.on_cleanup.append(cleanup)
  app.router.add_get('/api/sidevision/update', handle)
  app.router.add_post('/api/sidevision/update', handle)
