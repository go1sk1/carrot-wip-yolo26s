"""HTTP and bidirectional Carrot Web transport without a vehicle or commands."""

import gzip
import unittest  # noqa: TID251
from unittest.mock import patch  # noqa: TID251

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from . import proxy


class ProxyTest(unittest.IsolatedAsyncioTestCase):
  async def test_preserves_compression_and_blocks_cross_origin_writes(self):
    received = []

    async def echo(request):
      received.append(request.headers.get('Origin'))
      return web.Response(body=gzip.compress(b'unchanged native response'), headers={'Content-Encoding': 'gzip'})

    upstream = web.Application()
    upstream.router.add_route('*', '/state', echo)
    server = TestServer(upstream)
    await server.start_server()
    try:
      with patch.object(proxy, 'UPSTREAM', str(server.make_url('/')).rstrip('/')):
        async with TestClient(TestServer(proxy.application())) as client:
          response = await client.get('/state')
          self.assertEqual(await response.read(), b'unchanged native response')
          response = await client.post('/state', headers={'Origin': 'http://untrusted.invalid'})
          self.assertEqual(response.status, 403)
          self.assertEqual(len(received), 1)
          origin = str(client.make_url('/')).rstrip('/')
          response = await client.post('/state', headers={'Origin': origin})
          self.assertEqual(response.status, 200)
          self.assertEqual(received[-1], proxy.UPSTREAM)
    finally:
      await server.close()

  async def test_websocket_text_binary_and_origin_validation(self):
    connections = []

    async def echo(request):
      connections.append(request.headers.get('Origin'))
      ws = web.WebSocketResponse()
      await ws.prepare(request)
      async for message in ws:
        if message.type == web.WSMsgType.TEXT:
          await ws.send_str(message.data)
        elif message.type == web.WSMsgType.BINARY:
          await ws.send_bytes(message.data)
      return ws

    upstream = web.Application()
    upstream.router.add_get('/terminal', echo)
    server = TestServer(upstream)
    await server.start_server()
    try:
      with patch.object(proxy, 'UPSTREAM', str(server.make_url('/')).rstrip('/')):
        async with TestClient(TestServer(proxy.application())) as client:
          response = await client.get('/terminal', headers={'Upgrade': 'websocket', 'Origin': 'http://untrusted.invalid'})
          self.assertEqual(response.status, 403)
          self.assertEqual(connections, [])
          origin = str(client.make_url('/')).rstrip('/')
          async with client.ws_connect('/terminal', origin=origin) as ws:
            await ws.send_str('transport test only')
            self.assertEqual((await ws.receive(timeout=2)).data, 'transport test only')
            await ws.send_bytes(b'\x01\x02')
            self.assertEqual((await ws.receive(timeout=2)).data, b'\x01\x02')
          self.assertEqual(connections, [proxy.UPSTREAM])
    finally:
      await server.close()


if __name__ == '__main__':
  unittest.main()
