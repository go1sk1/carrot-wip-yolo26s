"""Fixed private-USB Carrot Web relay for the existing hotspot viewer."""

from __future__ import annotations

import asyncio

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web

UPSTREAM = 'http://192.168.60.1:7000'
HOP = {'host', 'connection', 'keep-alive', 'transfer-encoding', 'upgrade', 'proxy-authenticate', 'proxy-authorization'}
CLIENT = web.AppKey('client', ClientSession)


def same_origin(request):
  return request.headers.get('Origin') == 'http://' + request.host and request.headers.get('Sec-Fetch-Site') != 'cross-site'


def application():
  app = web.Application(client_max_size=2 * 1024 * 1024)

  async def session(app):
    async with ClientSession(timeout=ClientTimeout(total=30, connect=3), auto_decompress=False) as client:
      app[CLIENT] = client
      yield

  app.cleanup_ctx.append(session)

  async def forward(request):
    websocket = request.headers.get('Upgrade', '').lower() == 'websocket'
    if (websocket or request.method not in ('GET', 'HEAD', 'OPTIONS')) and not same_origin(request):
      raise web.HTTPForbidden(text='Use the Carrot Web controls from this device address.')
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    headers['Host'] = '192.168.60.1:7000'
    if 'Origin' in headers:
      headers['Origin'] = UPSTREAM
    if 'Referer' in headers:
      headers['Referer'] = UPSTREAM + '/'
    if websocket:
      headers = {k: v for k, v in headers.items() if not k.lower().startswith('sec-websocket-')}
      protocols = tuple(v.strip() for v in request.headers.get('Sec-WebSocket-Protocol', '').split(',') if v.strip())
      try:
        async with app[CLIENT].ws_connect(
          UPSTREAM + request.rel_url.path_qs, headers=headers, protocols=protocols, heartbeat=30, max_msg_size=2*1024*1024
        ) as upstream:
          downstream = web.WebSocketResponse(protocols=(upstream.protocol,) if upstream.protocol else (), heartbeat=30, max_msg_size=2*1024*1024)
          await downstream.prepare(request)

          async def copy(source, destination):
            async for message in source:
              if message.type == WSMsgType.TEXT:
                await destination.send_str(message.data)
              elif message.type == WSMsgType.BINARY:
                await destination.send_bytes(message.data)
              elif message.type == WSMsgType.ERROR:
                break

          tasks = [asyncio.create_task(copy(upstream, downstream)), asyncio.create_task(copy(downstream, upstream))]
          try:
            await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
          finally:
            for task in tasks:
              task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await downstream.close()
          return downstream
      except (OSError, TimeoutError, ClientError) as exc:
        raise web.HTTPServiceUnavailable(text='콤마 연결을 확인해 주세요') from exc
    body = await request.read()
    result = None
    try:
      async with app[CLIENT].request(request.method, UPSTREAM + request.rel_url.path_qs, data=body, headers=headers, allow_redirects=False) as response:
        result = web.StreamResponse(status=response.status, headers={k: v for k, v in response.headers.items() if k.lower() not in HOP})
        if response.headers.get('Location', '').startswith(UPSTREAM):
          result.headers['Location'] = 'http://' + request.host + response.headers['Location'][len(UPSTREAM):]
        await result.prepare(request)
        async for block in response.content.iter_chunked(64 * 1024):
          await result.write(block)
        await result.write_eof()
        return result
    except (OSError, TimeoutError, ClientError) as exc:
      if result is not None and result.prepared:
        result.force_close()
        return result
      raise web.HTTPServiceUnavailable(text='콤마 연결을 확인해 주세요') from exc

  app.router.add_route('*', '/{path:.*}', forward)
  return app


def main():
  web.run_app(application(), host='0.0.0.0', port=7000, access_log=None, print=None)


if __name__ == '__main__':
  main()
