"""Fixed private-USB Carrot Web relay for the existing hotspot viewer."""

from __future__ import annotations

from aiohttp import ClientError, ClientSession, ClientTimeout, web

UPSTREAM = 'http://192.168.60.1:7000'
HOP = {'host', 'connection', 'keep-alive', 'transfer-encoding', 'upgrade', 'proxy-authenticate', 'proxy-authorization'}


def same_origin(request):
  return request.headers.get('Origin') == 'http://' + request.host and request.headers.get('Sec-Fetch-Site') != 'cross-site'


def application():
  app = web.Application(client_max_size=2 * 1024 * 1024)

  async def session(app):
    async with ClientSession(timeout=ClientTimeout(total=30, connect=3), auto_decompress=False) as client:
      app['client'] = client
      yield

  app.cleanup_ctx.append(session)

  async def forward(request):
    if request.method not in ('GET', 'HEAD', 'OPTIONS') and not same_origin(request):
      raise web.HTTPForbidden(text='Use the Carrot Web controls from this device address.')
    headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP}
    headers['Host'] = '192.168.60.1:7000'
    if 'Origin' in headers:
      headers['Origin'] = UPSTREAM
    if 'Referer' in headers:
      headers['Referer'] = UPSTREAM + '/'
    body = await request.read()
    try:
      async with app['client'].request(request.method, UPSTREAM + request.rel_url.path_qs, data=body, headers=headers, allow_redirects=False) as response:
        result = web.StreamResponse(status=response.status, headers={k: v for k, v in response.headers.items() if k.lower() not in HOP})
        if response.headers.get('Location', '').startswith(UPSTREAM):
          result.headers['Location'] = 'http://' + request.host + response.headers['Location'][len(UPSTREAM):]
        await result.prepare(request)
        async for block in response.content.iter_chunked(64 * 1024):
          await result.write(block)
        await result.write_eof()
        return result
    except (OSError, TimeoutError, ClientError) as exc:
      raise web.HTTPServiceUnavailable(text='콤마 연결을 확인해 주세요') from exc

  app.router.add_route('*', '/{path:.*}', forward)
  return app


def main():
  web.run_app(application(), host='0.0.0.0', port=7000, access_log=None, print=None)


if __name__ == '__main__':
  main()
