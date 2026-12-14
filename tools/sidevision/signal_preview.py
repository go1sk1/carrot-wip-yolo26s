"""Optional read-only viewer inference on the latest preview, never on the control path."""
import asyncio
import json
import logging
import os
from pathlib import Path
import struct
import sys

from aiohttp import web

from . import signal_worker

MAX_AGE = .75
PERIOD = .25
IDLE_SECONDS = 10


class SignalPreview:
    def __init__(self, preview, status, root):
        self.preview, self.status = preview, status
        self.directory = Path(root) / 'viewer-models' if root else None
        self.process = self.task = self.idle = None
        self.retry_at = self.next_at = 0
        self.last = None

    def frame(self):
        # Read the already encoded video without asking the camera to start or
        # generating another JPEG/base64 copy. No replay or recorded fallback.
        state = self.status()
        if state.get('simulation') or state.get('state') != 'receiving':
            return None
        src = self.preview.video
        if (src and self.preview.video_jpeg and src['session'] == state.get('session') and
                src['session'] is not None and 0 <= self.preview.clock() - src['received'] < MAX_AGE):
            return src
        return None

    async def stop(self):
        if self.idle:
            self.idle.cancel()
            self.idle = None
        process, self.process = self.process, None
        self.last = None
        if process:
            process.stdin.close()
            try:
                await asyncio.wait_for(process.wait(), 1)
            except asyncio.TimeoutError:
                if process.returncode is None:
                    process.kill()
                await process.wait()

    async def close(self, app):
        if self.task and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        await self.stop()

    def expire(self):
        self.idle = None
        self.task = asyncio.create_task(self.stop())

    async def infer(self, jpeg):
        if not self.process:
            worker = Path(signal_worker.__file__).resolve()
            self.process = await asyncio.create_subprocess_exec(
                sys.executable, '-I', '-B', str(worker), str(self.directory),
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                limit=256 * 1024, env={**os.environ, 'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'})
            if await self.process.stdout.readline() != b'ready\n':
                raise RuntimeError('Signal preview engine not ready')
        self.process.stdin.write(struct.pack('!I', len(jpeg)) + jpeg)
        await self.process.stdin.drain()
        return json.loads(await self.process.stdout.readline())

    async def run(self, src, jpeg):
        try:
            result = await asyncio.wait_for(self.infer(jpeg), 1 if self.process else 10)
            self.last = (src, result)
            self.idle = asyncio.get_running_loop().call_later(IDLE_SECONDS, self.expire)
        except Exception:
            logging.warning('Viewer signal preview unavailable', exc_info=True)
            self.retry_at = self.preview.clock() + 30
            await self.stop()

    def snapshot(self):
        src = self.frame()
        if not src:
            self.last = None
            return {'state': 'waiting'}
        now = self.preview.clock()
        if now < self.retry_at:
            return {'state': 'unavailable'}
        if not self.directory or not (self.directory / signal_worker.ENGINE).is_file():
            return {'state': 'unavailable'}
        # A single in-flight task and at most four inputs/sec across all viewers.
        if ((not self.task or self.task.done()) and now >= self.next_at and
                (not self.last or self.last[0] is not src)):
            self.next_at = now + PERIOD
            if self.idle:
                self.idle.cancel()
                self.idle = None
            self.task = asyncio.create_task(self.run(src, self.preview.video_jpeg))
        if self.last:
            frame, result = self.last
            age = now - frame['received']
            if frame['session'] == src['session'] and 0 <= age < MAX_AGE:
                return dict(result, session=frame['session'], index=frame['index'], age_ms=round(age * 1000))
        return {'state': 'preparing'}

    async def handle(self, request):
        # Require a same-origin script request, not an embedded image or link.
        if request.headers.get('X-Viewer-Signal') != '1':
            raise web.HTTPForbidden()
        value = self.snapshot()
        # Give a warm worker a short window to return the matched zoom now.
        if self.task and not self.task.done():
            await asyncio.wait([self.task], timeout=.08)
            value = self.snapshot()
        return web.json_response(value, dumps=lambda d: json.dumps(d, allow_nan=False))


def add_routes(app, preview, status, root):
    signals = SignalPreview(preview, status, root)
    app.router.add_get('/api/traffic-signal', signals.handle)
    app.on_cleanup.append(signals.close)
