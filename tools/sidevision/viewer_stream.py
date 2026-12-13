"""Read-only, latest-frame preview transport with a bounded per-viewer window."""
import asyncio
import json
import math
import statistics
import struct
import time

from collections import deque

from aiohttp import WSMsgType, web

WINDOW = 3
MAX_VIDEO_WINDOW = 6
FRAME_INTERVAL = .05  # 20 Hz camera
MAX_CLIENTS = 6


class VideoWindow:
    """Limit queued JPEGs on a slow display without throttling other viewers."""
    def __init__(self):
        self.limit = WINDOW
        self.fast = 0
        self.stable = 0
        self.samples = deque(maxlen=5)
        self.step = 0
        self.hold_until = 0.
        self.sent = deque(maxlen=64)
        self.session = None

    def delivery(self, session, now):
        if session != self.session:
            self.sent.clear()
            self.session = session
        while self.sent and now - self.sent[0] > 2:
            self.sent.popleft()
        self.sent.append(now)
        span = now - self.sent[0]
        return {'window': self.limit, 'sent_fps': round((len(self.sent) - 1) / span, 1) if span > 0 else None}

    def acknowledge(self, elapsed, feedback=None):
        if feedback is not None:
            self._adjust(elapsed, *feedback)
            return
        # Old pages and expired client clocks cannot distinguish a slow link
        # from a busy decoder. Never use additional slots without feedback.
        self.limit = min(self.limit, WINDOW)
        self.samples.clear()
        self.step = 0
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

    def _adjust(self, elapsed, extra_ms, work_ms):
        # A stable return delay consumes slots, but does not imply a backlog.
        # Only probe up on sustained ACKs. Back off immediately on queue growth
        # or slow rendering, even if the round trip looks fast.
        now = time.monotonic()
        self.samples.append(elapsed)
        self.fast = self.stable = 0
        if elapsed >= .5 or extra_ms >= 220:
            self.limit, hold = 1, .6
        elif extra_ms >= 65 or work_ms >= 90:
            self.limit, hold = min(self.limit, 2), .6
        elif elapsed >= .35:
            self.limit, hold = min(self.limit, WINDOW), .25
        else:
            if now >= self.hold_until:
                self.step += 1
                if self.step >= 2:
                    slots = math.ceil((statistics.median(self.samples) + .018) / FRAME_INTERVAL)
                    goal = min(MAX_VIDEO_WINDOW, max(WINDOW, slots))
                    self.limit += int(goal > self.limit) - int(goal < self.limit)
                    self.step = 0
            return
        self.step = 0
        self.hold_until = max(self.hold_until, now + hold)


def valid_feedback(value):
    return (isinstance(value, list) and len(value) == 2
            and all(type(n) in (int, float) and 0 <= n < 60000 for n in value))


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
                        reply = {'type': 'clock', 'echo': value['ping'], 'server_ms': preview.clock() * 1000}
                        if window:
                            reply['video_feedback'] = 1
                        await ws.send_json(reply)
                        ready.set()
                    elif (type(value.get('ack')) is int and value['ack'] in pending
                          and (set(value) == {'ack'} or
                               (window and set(value) == {'ack', 'fb'} and valid_feedback(value['fb'])))):
                        sent = pending.pop(value['ack'])
                        if window:
                            window.acknowledge(time.monotonic() - sent, value.get('fb'))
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
                    if window:
                        value['delivery'] = window.delivery(frame['session'], now)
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
