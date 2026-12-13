"""Authenticated USB road video with a warm WebRTC standby."""
import asyncio
import re
import struct
import time

import aiohttp

ORIGIN = 'http://192.168.60.1:7000'
ROAD_URL = 'ws://192.168.60.1:5001/road-usb'
HEADER = struct.Struct('>4sIQHH')
TIMING = struct.Struct('>II')
SERVICE_TIMING = struct.Struct('>III')


def unpack_road(packet, previous, converter=None, timing=None, *, service_time=False):
    import av
    import numpy as np
    if len(packet) < HEADER.size:
        raise ValueError('short_packet')
    magic, fid, stamp, w, h = HEADER.unpack_from(packet)
    timed = timing is not None
    trailer = SERVICE_TIMING if service_time else TIMING
    expected = b'CVN3' if service_time else b'CVN2' if timed else b'CVN1'
    if ((service_time and not timed) or magic != expected or (w, h) not in ((672, 380), (642, 402))
            or len(packet) != HEADER.size + w*h*3//2 + (trailer.size if timed else 0) or stamp <= previous):
        raise ValueError('invalid_packet')
    if timed:
        pickup, dispatch, *service = trailer.unpack_from(packet, -trailer.size)
        if not 0 <= pickup <= dispatch <= 100000:
            raise ValueError('invalid_camera_timing')
        timing.update(camera_pickup_ms=pickup/1000, camera_dispatch_ms=dispatch/1000)
        if service:
            if service[0] > 1_500_000:
                raise ValueError('invalid_service_time')
            timing['usb_service_ms'] = service[0]/1000
    pixels = np.frombuffer(packet, dtype=np.uint8, offset=HEADER.size, count=w*h*3//2).reshape(h*3//2, w)
    frame = av.VideoFrame.from_ndarray(pixels, format='nv12')
    # Keep the same coordinate system for tracker boxes and road masks when
    # the feed changes within a session. Only the Jetson performs this resize.
    opts = dict(width=964, height=546 if w == 672 else 604, format='yuv420p')
    frame = frame.reformat(**opts) if converter is None else converter.reformat(frame, **opts)
    return frame, fid, stamp


class RoadFeed:
    """One session owns both transports. Only a newer picture can change the source."""
    USB_TIMEOUT = .125
    # On active adaptive sessions give USB a full 50 ms period plus
    # 30 ms jitter, then let the second *newer* synced RTP frame through.
    CONTROL_USB_TIMEOUT = .080
    USB_FRAME_BUDGET_MS = 135
    RTP_SYNC_TIMEOUT = .120
    # Leave bandwidth for the 20 Hz driving model during a burst of long
    # inferences. Only the optional raw picture requests are paced.
    BUSY_PULL_INTERVAL = .100
    BUSY_HOLD = .500

    def __init__(self, observer, session, key):
        self.observer, self.session = observer, session
        self.key = key if (observer.args.endpoint == ORIGIN and isinstance(key, str)
                           and re.fullmatch('[a-f0-9]{32}', key)) else None
        self.stats = dict(source='waiting', primary='usb_road' if self.key else 'webrtc',
                          usb_supported=bool(self.key), usb_attempts=0, usb_frames=0,
                          usb_error=None, rtp_frames=0, usb_slow=0, usb_behind=0,
                          rtp_behind=0, fallback_count=0, usb_returns=0,
                          usb_budget_recovered=0, usb_invalid_timing=0,
                          usb_fresh_supported=False, usb_fresh_pulls=0, usb_fresh_misses=0,
                          model_busy_pulls=0, model_yield_ms=0)
        self.usb_until = time.monotonic() + self.USB_TIMEOUT
        self.last_identity = None
        self.pending_rtp = None
        self.previous = 0

    def pull_delay(self, started, now):
        remaining = self.BUSY_PULL_INTERVAL - (now - started)
        if not 0 < remaining <= self.BUSY_PULL_INTERVAL:
            return 0.
        history = getattr(self.observer, 'history', None)
        rows = getattr(history, 'rows', {}).get('modelV2', ())
        near = None
        for received, model in reversed(rows):
            if now - received > self.BUSY_HOLD:
                break
            duration = model.get('modelExecutionTime')
            if received > now or type(duration) not in (float, int) or not 0 < duration <= 5:
                continue
            if duration >= .050:
                return remaining
            if duration >= .040:
                if near is not None and near - received <= .150:
                    return remaining
                near = received
        return 0.

    def adaptive_active(self):
        detector = getattr(self.observer, 'detector', None)
        return (getattr(detector, 'control_max_fps', None) == 12
                and self.observer.control_observations_active())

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

    def newer(self, fid, stamp):
        return self.last_identity is None or (fid > self.last_identity[0] and stamp > self.last_identity[1])

    def rtp(self, frame, timestamp):
        if not self.current():
            return
        now = time.monotonic()
        self.stats['rtp_frames'] += 1
        if not self.key:
            # Preserve the original preview for non-USB peers and older senders.
            self.stats['source'] = 'webrtc'
            self.publish(frame, now, timestamp)
        elif now >= self.usb_until:
            # The WebRTC data channel may deliver the identity after the image.
            # Hold at most one frame and never refresh its real receipt time.
            self.pending_rtp = (frame, now, timestamp)
            self.resolve_pending()

    def resolve_pending(self):
        if self.pending_rtp is None or not self.current():
            return
        frame, received, key = self.pending_rtp
        now = time.monotonic()
        if now - received > self.RTP_SYNC_TIMEOUT or now < self.usb_until:
            self.pending_rtp = None
            return
        sync = self.observer.sync
        stamp, fid = sync.source_timestamp(key, now), sync.frame_id(key, now)
        if stamp is None or fid is None:
            return
        self.pending_rtp = None
        if not self.newer(fid, stamp):
            self.stats['rtp_behind'] += 1
            return
        if self.stats['source'] != 'webrtc':
            self.stats['fallback_count'] += 1
        self.stats['source'] = 'webrtc'
        self.last_identity = fid, stamp
        self.publish(frame, received, key)

    def offer_usb(self, frame, fid, stamp, received, timing):
        if not self.current() or not self.key:
            return
        if timing:
            # The camera age at dispatch already includes all processing since
            # exposure. The pull also covers waiting for that exposure. Charge
            # both network directions, but count the server interval only once.
            pull = timing['usb_pull_ms']
            service = timing.get('usb_service_ms', 0.)
            if not 0 <= service <= pull:
                self.stats['usb_invalid_timing'] += 1
                self.stats['usb_error'] = 'invalid_service_time'
                return
            upper = timing['camera_dispatch_ms'] + pull + timing['usb_unpack_ms']
            if upper - service > self.USB_FRAME_BUDGET_MS:
                self.stats['usb_slow'] += 1
                self.stats['usb_error'] = 'slow_usb'
                return
        if not self.newer(fid, stamp):
            self.stats['usb_behind'] += 1
            # After an outage RTP can consistently arrive a few ms earlier.
            # A confirmed tie gives the next 20 Hz USB picture one turn.
            # Never present the tie, or extend this wait on an older picture.
            if self.stats['source'] == 'webrtc' and (fid, stamp) == self.last_identity:
                self.usb_until = received + .065
                self.pending_rtp = None
            return
        if self.stats['source'] == 'webrtc':
            self.stats['usb_returns'] += 1
        self.usb_until = received + (self.CONTROL_USB_TIMEOUT if self.adaptive_active() else self.USB_TIMEOUT)
        self.pending_rtp = None
        self.last_identity = fid, stamp
        if timing and upper > self.USB_FRAME_BUDGET_MS:
            self.stats['usb_budget_recovered'] += 1
        self.stats.update(source='usb_road', usb_frames=self.stats['usb_frames']+1, usb_error=None)
        identity = self.observer.sync.add_usb(fid, stamp, received, timing)
        self.publish(frame, received, identity)

    async def receive_usb(self, http):
        if not self.key or not self.current():
            return
        from av.video.reformatter import VideoReformatter
        converter = VideoReformatter()
        self.stats['usb_attempts'] += 1
        async with http.ws_connect(ROAD_URL, headers={'X-Road-Session':self.key, 'X-Road-Timing':'usb-age-v1',
                                                       'X-Road-Service-Time':'1', 'X-Road-Fresh':'one-v1'},
                                   compress=0, max_msg_size=400000) as ws:
            counters = await ws.receive_json(timeout=1.)
            timed = isinstance(counters, dict) and counters.get('timing') == 'usb-age-v1'
            self.stats['usb_timing'] = timed
            service_time = timed and counters.get('service_time') == 'us-v1'
            self.stats['usb_service_timing'] = service_time
            fresh_pull = service_time and counters.get('fresh_pull') == 'one-v1'
            self.stats['usb_fresh_supported'] = fresh_pull
            if isinstance(counters, dict):
                snapshot = {k:counters.get(k) for k in ('recv_calls','encoded_frames','source_errors','rtp_sent')
                            if type(counters.get(k)) is int}
                for name in ('error_stage', 'error_type'):
                    value = counters.get(name)
                    if isinstance(value, str) and re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]{0,47}', value):
                        snapshot[name] = value
                self.stats['sender_at_connect'] = snapshot
            previous_start = None
            fresh_after = 0.
            while self.current():
                # One outstanding request. The independent RTP drain can take
                # over even while this socket is waiting for its first reply.
                # Wait *before* asking for a fresh frame, never after capture.
                delay = 0.
                if previous_start is not None:
                    delay = self.pull_delay(previous_start, time.monotonic())
                    if delay:
                        self.stats['model_busy_pulls'] += 1
                        self.stats['model_yield_ms'] += round(delay*1000)
                        await asyncio.sleep(delay)
                        if not self.current():
                            return
                start = time.monotonic()
                previous_start = start
                # Pacing at half the camera rate can lock onto an old frame.
                # Keep the same request rate and only opt in on a busy cycle.
                fresh = fresh_pull and delay > 0 and start >= fresh_after and self.adaptive_active()
                if fresh:
                    self.stats['usb_fresh_pulls'] += 1
                await ws.send_bytes(b'fresh' if fresh else b'next')
                message = await ws.receive(timeout=1.5)
                now = time.monotonic()
                if not self.current():
                    return
                if fresh and message.type == aiohttp.WSMsgType.TEXT and message.data == 'fresh_miss':
                    # No new exposure arrived in a camera period. Never
                    # re-queue the buffered frame or refresh its receipt time.
                    self.stats['usb_fresh_misses'] += 1
                    fresh_after = now + 1.
                    continue
                if message.type != aiohttp.WSMsgType.BINARY:
                    self.stats['usb_error'] = (message.data if message.type == aiohttp.WSMsgType.TEXT
                        and message.data in ('camera_timeout','camera_layout') else 'stream_closed')
                    return
                if now - start > .15:
                    self.stats['usb_slow'] += 1
                    self.stats['usb_error'] = 'slow_usb'
                    continue
                timing = {} if timed else None
                frame, fid, stamp = unpack_road(message.data, self.previous, converter, timing, service_time=service_time)
                self.previous = stamp
                if timed:
                    timing.update(usb_pull_ms=(now-start)*1000, usb_unpack_ms=(time.monotonic()-now)*1000)
                self.offer_usb(frame, fid, stamp, now, timing)

    async def recover(self, http, pc):
        while self.key and self.current():
            if pc.connectionState != 'connected':
                await asyncio.sleep(.01)
                continue
            try:
                await self.receive_usb(http)
            except aiohttp.WSServerHandshakeError as exc:
                self.stats['usb_error'] = 'http_'+str(exc.status)
            except (OSError, aiohttp.ClientError, asyncio.TimeoutError, ValueError, TypeError) as exc:
                self.stats['usb_error'] = type(exc).__name__
            await asyncio.sleep(.25)
