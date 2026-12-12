"""Latest road frame over the private USB link when the negotiated RTP track stalls."""
import asyncio
import re
import struct
import time

import aiohttp

ORIGIN = 'http://192.168.60.1:7000'
ROAD_URL = 'ws://192.168.60.1:5001/road-usb'
HEADER = struct.Struct('>4sIQHH')
TIMING = struct.Struct('>II')


def unpack_road(packet, previous, converter=None, timing=None):
    import av
    import numpy as np
    if len(packet) < HEADER.size:
        raise ValueError('short_packet')
    magic, fid, stamp, w, h = HEADER.unpack_from(packet)
    timed = timing is not None
    if (magic != (b'CVN2' if timed else b'CVN1') or (w, h) not in ((672, 380), (642, 402))
            or len(packet) != HEADER.size + w*h*3//2 + (TIMING.size if timed else 0) or stamp <= previous):
        raise ValueError('invalid_packet')
    if timed:
        pickup, dispatch = TIMING.unpack_from(packet, -TIMING.size)
        if not 0 <= pickup <= dispatch <= 100000:
            raise ValueError('invalid_camera_timing')
        timing.update(camera_pickup_ms=pickup/1000, camera_dispatch_ms=dispatch/1000)
    pixels = np.frombuffer(packet, dtype=np.uint8, offset=HEADER.size, count=w*h*3//2).reshape(h*3//2, w)
    frame = av.VideoFrame.from_ndarray(pixels, format='nv12')
    # Keep the same coordinate system for tracker boxes and road masks when
    # the feed changes within a session. Only the Jetson performs this resize.
    opts = dict(width=964, height=546 if w == 672 else 604, format='yuv420p')
    frame = frame.reformat(**opts) if converter is None else converter.reformat(frame, **opts)
    return frame, fid, stamp


class RoadFeed:
    def __init__(self, observer, session, key):
        self.observer, self.session = observer, session
        self.key = key if (observer.args.endpoint == ORIGIN and isinstance(key, str)
                           and re.fullmatch('[a-f0-9]{32}', key)) else None
        self.stats = {'source':'waiting', 'usb_supported':bool(self.key), 'usb_attempts':0,
                      'usb_frames':0, 'usb_error':None, 'rtp_frames':0}
        self.last_rtp = time.monotonic()
        self.streak = self.previous = 0
        self.usb_active = False

    def current(self):
        return self.session == self.observer.session_id and not self.observer.stop.is_set()

    def publish(self, frame, now, identity):
        obj = self.observer
        obj.last_frame_at = now
        obj.offer_camera_preview(frame, now, self.session)
        obj.counts['received'] += 1
        if obj.frame_queue.full():
            obj.frame_queue.get_nowait()
            obj.counts['queue_dropped'] += 1
        obj.frame_queue.put_nowait((frame, now, self.session, identity))

    def rtp(self, frame, timestamp):
        if not self.current():
            return
        now = time.monotonic()
        self.stats['rtp_frames'] += 1
        self.streak = self.streak+1 if now-self.last_rtp < .15 else 1
        self.last_rtp = now
        if self.usb_active:
            # A single late packet must not interrupt a working fallback.
            if self.streak >= 5:
                self.usb_active = False
            return
        self.stats.update(source='webrtc', usb_error=None)
        self.publish(frame, now, timestamp)

    async def receive_usb(self, http):
        from av.video.reformatter import VideoReformatter
        # One scaler per connection, used solely on this event loop. Keep the
        # NV12 copy: 642-wide chroma rows require the aligned PyAV frame.
        converter = VideoReformatter()
        self.stats['usb_attempts'] += 1
        self.stats['usb_error'] = None
        async with http.ws_connect(ROAD_URL, headers={'X-Road-Session':self.key, 'X-Road-Timing':'usb-age-v1'},
                                   compress=0, max_msg_size=400000) as ws:
            counters = await ws.receive_json(timeout=1.)
            timed = isinstance(counters, dict) and counters.get('timing') == 'usb-age-v1'
            self.stats['usb_timing'] = timed
            if isinstance(counters, dict):
                self.stats['sender_at_stall'] = {k:counters.get(k) for k in ('recv_calls','encoded_frames','source_errors','rtp_sent')
                                                if type(counters.get(k)) is int}
                for name in ('error_stage', 'error_type'):
                    value = counters.get(name)
                    if isinstance(value, str) and re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]{0,47}', value):
                        self.stats['sender_at_stall'][name] = value
            while self.current() and (self.usb_active or time.monotonic()-self.last_rtp >= 1.):
                # Exactly one outstanding pull. Discard a late response instead
                # of giving old pixels a new receive time after a USB pause.
                start = time.monotonic()
                await ws.send_bytes(b'next')
                message = await ws.receive(timeout=1.5)
                now = time.monotonic()
                if not self.current() or (not self.usb_active and now-self.last_rtp < 1.):
                    return
                if message.type != aiohttp.WSMsgType.BINARY:
                    self.stats['usb_error'] = (message.data if message.type == aiohttp.WSMsgType.TEXT
                        and message.data in ('camera_timeout','camera_layout') else 'stream_closed')
                    return
                if now-start > .15:
                    self.stats['usb_error'] = 'slow_usb'
                    continue
                timing = {} if timed else None
                frame, fid, stamp = unpack_road(message.data, self.previous, converter, timing)
                if timed:
                    timing.update(usb_pull_ms=(now-start)*1000, usb_unpack_ms=(time.monotonic()-now)*1000)
                self.previous = stamp
                self.usb_active = True
                self.stats.update(source='usb_road', usb_frames=self.stats['usb_frames']+1, usb_error=None)
                identity = self.observer.sync.add_usb(fid, stamp, now, timing)
                self.publish(frame, now, identity)

    async def recover(self, http, pc):
        while self.current():
            await asyncio.sleep(.1)
            if not self.current() or pc.connectionState != 'connected' or time.monotonic()-self.last_rtp < 1.:
                continue
            try:
                await self.receive_usb(http)
            except aiohttp.WSServerHandshakeError as exc:
                self.stats['usb_error'] = 'http_'+str(exc.status)
            except (OSError, aiohttp.ClientError, asyncio.TimeoutError, ValueError, TypeError) as exc:
                self.stats['usb_error'] = type(exc).__name__
            finally:
                self.usb_active = False
            await asyncio.sleep(.35)
