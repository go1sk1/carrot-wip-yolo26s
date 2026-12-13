"""Read-only, latest-frame preview transport with a bounded per-viewer window."""
import asyncio
import json
import struct
import time

from aiohttp import WSMsgType, web

WINDOW = 3
MAX_CLIENTS = 6


class VideoWindow:
    """Limit queued JPEGs on a slow display without throttling other viewers."""
    def __init__(self):
        self.limit = WINDOW
        self.fast = 0
        self.stable = 0

    def acknowledge(self, elapsed):
        # A slow ACK includes decoding. Keep sending the newest frame, leaving
        # capacity for recognition and status instead of queuing old images.
        if elapsed >= .20:
            self.limit = min(self.limit, 1 if elapsed >= .35 else 2)
        self.fast = self.fast + 1 if elapsed < .12 else 0
        # A mobile link can recover to a steady 120-180 ms round trip
        # without ever producing three sub-120 ms ACKs. Probe one extra
        # slot after a longer stable run instead of staying at one forever.
        self.stable = self.stable + 1 if elapsed < .18 else 0
        if self.fast >= 3 or self.stable >= 8:
            self.limit = min(WINDOW, self.limit + 1)
            self.fast = self.stable = 0


def packet(value, jpeg):
    header = json.dumps(value, allow_nan=False, separators=(',', ':')).encode()
    if len(header) > 256 * 1024 or len(jpeg) > 2 * 1024 * 1024:
        raise ValueError('Oversized preview packet')
    return struct.pack('!I', len(header)) + header + jpeg


def add_routes(app, preview, status, *, display_status=None):
    clients = set()

    async def stream(request):
        mode = request.query.get('mode')
        if mode not in ('video', 'overlays'):
            raise web.HTTPBadRequest()
        display = request.query.get('view') == 'display'
        read_state = display_status if display and display_status else status
        origin = request.headers.get('Origin')
        if origin is not None and origin != request.scheme + '://' + request.host:
            raise web.HTTPForbidden()
        if len(clients) >= MAX_CLIENTS:
            raise web.HTTPServiceUnavailable()
        ws = web.WebSocketResponse(heartbeat=10, max_msg_size=512, compress=False)
        clients.add(ws)
        pending = {}
        window = VideoWindow() if display and mode == 'video' else None
        acked = asyncio.Event()
        ready = asyncio.Event()

        async def receive():
            async for message in ws:
                if message.type != WSMsgType.TEXT:
                    break
                try:
                    value = json.loads(message.data)
                    if not isinstance(value, dict):
                        break
                    if set(value) == {'ping'} and type(value['ping']) in (int, float) and 0 <= value['ping'] < 1e15:
                        await ws.send_json({'type': 'clock', 'echo': value['ping'], 'server_ms': preview.clock() * 1000})
                        ready.set()
                    elif set(value) == {'ack'} and type(value['ack']) is int and value['ack'] in pending:
                        sent = pending.pop(value['ack'])
                        if window:
                            window.acknowledge(time.monotonic() - sent)
                        acked.set()
                    else:
                        break
                except (ValueError, TypeError):
                    break
            acked.set()
            await ws.close()

        receiver = None
        try:
            await ws.prepare(request)
            receiver = asyncio.create_task(receive())
            await asyncio.wait_for(ready.wait(), 3)
            key, sequence, status_at = None, 0, 0
            while not ws.closed:
                now = time.monotonic()
                preview.last_requested = now
                # An unresponsive tab cannot accumulate a playback backlog.
                if pending and now - min(pending.values()) > 2:
                    break
                if len(pending) >= (window.limit if window else WINDOW):
                    acked.clear()
                    try:
                        await asyncio.wait_for(acked.wait(), .25)
                    except asyncio.TimeoutError:
                        pass
                    continue
                changed = preview.video_changed if mode == 'video' else preview.result_changed
                value = preview.snapshot(read_state(), mode, binary=True, display=display)
                frame = value['frame']
                fresh_key = (frame['session'], frame['index']) if frame else None
                if fresh_key is not None and fresh_key != key:
                    sequence += 1
                    stamp = value.pop('sampled_ms') if display else preview.clock() * 1000
                    value.update(type='frame', sequence=sequence, sent_ms=stamp)
                    jpeg = preview.video_jpeg if mode == 'video' else b''
                    pending[sequence] = now
                    await asyncio.wait_for(ws.send_bytes(packet(value, jpeg)), 1)
                    key = fresh_key
                else:
                    if now >= status_at:
                        await asyncio.wait_for(ws.send_json({'type': 'status', 'state': value['state'], 'fresh': value['fresh']}), 1)
                        status_at = now + 1
                    try:
                        await asyncio.wait_for(changed.wait(), .25)
                    except asyncio.TimeoutError:
                        pass
        except (ConnectionError, asyncio.TimeoutError):
            pass
        finally:
            clients.discard(ws)
            if receiver is not None:
                receiver.cancel()
                await asyncio.gather(receiver, return_exceptions=True)
            await ws.close()
        return ws

    async def shutdown(_app):
        await asyncio.gather(*(ws.close() for ws in tuple(clients)))

    app.router.add_get('/api/preview-stream', stream)
    app.on_shutdown.append(shutdown)
