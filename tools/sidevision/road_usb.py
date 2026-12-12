"""Latest road frame over private USB on stalled or measurably delayed RTP."""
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
        self.last_rtp_key = self.pending_rtp = self.ahead = None
        self.probe_after = 0.
        self.stats.update(lag_probes=0, lag_usb_frames=0, lag_rtp_behind=0,
                          lag_usb_slow=0, lag_usb_not_ahead=0, lag_usb_errors=0)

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
        self.last_rtp_key = timestamp
        if self.usb_active:
            # A single late packet must not interrupt a working fallback.
            if self.streak >= 5:
                self.usb_active = False
            return
        if self.ahead is not None:
            # The mapping may follow the picture. Retain only one picture,
            # and preserve its real receipt time even when sync arrives late.
            self.pending_rtp = (frame, now, timestamp)
            self.resolve_pending()
            return
        self.stats.update(source='webrtc', usb_error=None)
        self.publish(frame, now, timestamp)

    def resolve_pending(self):
        if self.pending_rtp is None or not self.current():return
        frame, received, key = self.pending_rtp
        now = time.monotonic()
        stamp = self.observer.sync.source_timestamp(key,now)
        fid = self.observer.sync.frame_id(key,now)
        if stamp is None or fid is None:return
        self.pending_rtp = None
        if self.ahead is None or stamp<=self.ahead[1] or fid<=self.ahead[0] or now-received>.15:
            self.stats['lag_rtp_behind'] += 1
            return
        self.ahead = None
        self.stats.update(source='webrtc',usb_error=None)
        self.publish(frame,received,key)

    def probe_session(self, now):
        bridge = getattr(self.observer,'track_bridge',None)
        if (not self.key or not bridge or now<self.probe_after or self.stats['source']!='webrtc'
                or self.last_rtp_key is None or not 0<=now-self.last_rtp<.25):
            return None
        return bridge.slow_video_session(self.session,now)

    def stalled(self, now):
        # Unmapped RTP after a switch is not usable video. Keep ordinary
        # stall recovery available if the data channel stops sending sync.
        return (now-self.last_rtp>=1. or
                (self.ahead is not None and now-self.observer.last_frame_at>=1.))

    def newer_usb(self, fid, stamp, now):
        if self.ahead is not None:
            return fid>self.ahead[0] and stamp>self.ahead[1]
        last_stamp = self.observer.sync.source_timestamp(self.last_rtp_key,now)
        last_id = self.observer.sync.frame_id(self.last_rtp_key,now)
        # Never replace a picture of unknown identity. Require at least
        # one camera frame of progress, allowing for 20 Hz source jitter.
        return (last_stamp is not None and last_id is not None and fid>last_id
                and 45_000_000<=stamp-last_stamp<=500_000_000)

    async def receive_usb(self, http, probe=None):
        from av.video.reformatter import VideoReformatter
        # One scaler per connection, used solely on this event loop. Keep the
        # NV12 copy: 642-wide chroma rows require the aligned PyAV frame.
        converter = VideoReformatter()
        self.stats['usb_attempts'] += 1
        self.stats['usb_error'] = None
        if probe:self.stats['lag_probes'] += 1
        # In a temporary lag probe the control path can use at most 10 Hz.
        # Spread the same bounded request budget over the lag episode, while
        # continuing to accept newer aligned RTP during the interval.
        deadline = time.monotonic()+2.
        next_pull = 0.
        pulled = 0
        slow = False

        def active(now):
            if not self.current():return False
            if not probe:return self.usb_active or self.stalled(now)
            return (now<deadline and pulled<20 and (not pulled or self.ahead is not None)
                    and self.observer.track_bridge.stream_session()==probe)

        async with http.ws_connect(ROAD_URL, headers={'X-Road-Session':self.key, 'X-Road-Timing':'usb-age-v1'},
                                   compress=0, max_msg_size=400000) as ws:
            counters = await ws.receive_json(timeout=1.)
            timed = isinstance(counters, dict) and counters.get('timing') == 'usb-age-v1'
            self.stats['usb_timing'] = timed
            if probe and not timed:return
            if isinstance(counters, dict):
                snapshot = {k:counters.get(k) for k in ('recv_calls','encoded_frames','source_errors','rtp_sent')
                            if type(counters.get(k)) is int}
                for name in ('error_stage', 'error_type'):
                    value = counters.get(name)
                    if isinstance(value, str) and re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]{0,47}', value):
                        snapshot[name] = value
                self.stats['sender_at_lag' if probe else 'sender_at_stall'] = snapshot
            while active(time.monotonic()):
                # Exactly one outstanding pull. Discard a late response instead
                # of giving old pixels a new receive time after a USB pause.
                if probe and next_pull:
                    await asyncio.sleep(max(0.,next_pull-time.monotonic()))
                    if not active(time.monotonic()):return
                start = time.monotonic()
                if probe:next_pull = start+.1
                await ws.send_bytes(b'next')
                message = await ws.receive(timeout=.15 if probe else 1.5)
                now = time.monotonic()
                if not active(now):return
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
                if probe:
                    pulled += 1
                    if not self.newer_usb(fid,stamp,now):
                        self.stats['lag_usb_not_ahead'] += 1
                        return
                    # Full pull time can include waiting for the camera. Never
                    # publish a slow sample. If already ahead, allow one fresh
                    # pull within the same request and time limits.
                    if timing['camera_dispatch_ms']+timing['usb_pull_ms']+timing['usb_unpack_ms']>105:
                        self.stats['lag_usb_slow'] += 1
                        if self.ahead is None or slow:return
                        slow = True
                        self.previous = stamp
                        continue
                    slow = False
                    self.ahead = (fid,stamp)
                    if pulled == 1:
                        # Anchor to the first actual image, not a request that
                        # may have waited most of a camera period.
                        next_pull = now+.1
                    self.stats['lag_usb_frames'] += 1
                else:
                    self.usb_active = True
                    self.ahead = self.pending_rtp = None
                self.previous = stamp
                self.stats.update(source='usb_road', usb_frames=self.stats['usb_frames']+1, usb_error=None)
                identity = self.observer.sync.add_usb(fid, stamp, now, timing)
                self.publish(frame, now, identity)

    async def recover(self, http, pc):
        while self.current():
            bridge = getattr(self.observer,'track_bridge',None)
            hint = getattr(bridge,'lag_hint',None)
            if hint is None:
                await asyncio.sleep(.1)
            else:
                try:
                    await asyncio.wait_for(hint.wait(),.1)
                except asyncio.TimeoutError:
                    pass
                hint.clear()
            if not self.current() or pc.connectionState != 'connected':
                continue
            now = time.monotonic()
            probe = self.probe_session(now)
            if not probe and not self.stalled(now):continue
            if probe:self.probe_after = now+3.
            try:
                if probe:
                    await asyncio.wait_for(self.receive_usb(http,probe),2.2)
                else:
                    await self.receive_usb(http)
            except aiohttp.WSServerHandshakeError as exc:
                if probe:self.stats['lag_usb_errors'] += 1
                self.stats['usb_error'] = 'http_'+str(exc.status)
            except (OSError, aiohttp.ClientError, asyncio.TimeoutError, ValueError, TypeError) as exc:
                if probe:self.stats['lag_usb_errors'] += 1
                self.stats['usb_error'] = type(exc).__name__
            finally:
                self.usb_active = False
            await asyncio.sleep(.35)
