"""Authenticated USB road video with a warm WebRTC standby."""
import asyncio
from collections import deque
from statistics import median
import re
import struct
import time

import aiohttp

from .live_protocol import CONTROL_FPS, LEGACY_FPS, ControlCadence, PAIR_SLOTS, slot_time, resident_fps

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
    USB_FRAME_BUDGET_MS = 135
    RTP_SYNC_TIMEOUT = .120

    def __init__(self, observer, session, key):
        self.observer, self.session = observer, session
        self.key = key if (observer.args.endpoint == ORIGIN and isinstance(key, str)
                           and re.fullmatch('[a-f0-9]{32}', key)) else None
        self.stats = dict(source='waiting', primary='usb_road' if self.key else 'webrtc',
                          usb_supported=bool(self.key), usb_attempts=0, usb_frames=0, usb_requests=0, usb_responses=0,
                          usb_error=None, rtp_frames=0, usb_slow=0, usb_behind=0,
                          rtp_behind=0, fallback_count=0, usb_returns=0,
                          rtp_preview_only=0, preview_duplicates=0,
                          usb_budget_recovered=0, usb_invalid_timing=0,
                          usb_fresh_supported=False, usb_fresh_pulls=0, usb_fresh_misses=0,
                          usb_latest_supported=False, usb_latest_pulls=0,
                          paced_pulls=0, aligned_pulls=0, alignment_ms=0.,
                          usb_grace_checks=0, usb_grace_used=0, usb_lead_adjustments=0)
        self.pull_times = deque(maxlen=5)
        self.latest_started = None
        self.usb_until = time.monotonic() + self.USB_TIMEOUT
        # Only a fully validated, newer USB exposure refreshes this clock.
        # The active display source can change several times between checks.
        self.last_usb_at = None
        self.last_identity = None
        self.preview_identity = None
        self.pending_rtp = None
        self.previous = 0
        self.pull_slot = None

    def request_rate(self):
        trial = getattr(self.observer, 'cpu_trial', None)
        if trial is not None and trial.active(self.session):
            return CONTROL_FPS
        detector = getattr(self.observer, 'detector', None)
        active = getattr(self.observer, 'control_observations_active', None)
        return resident_fps(detector, active is not None and active())

    def scheduled_pull(self, previous, rate, now):
        detector = getattr(self.observer, 'detector', None)
        cadence = getattr(detector, 'cadence', None)
        if (not isinstance(cadence, ControlCadence) or not cadence.balanced or
                rate not in PAIR_SLOTS or not cadence.key or cadence.key[:2] != (self.session, True)):
            self.pull_slot = None
            earliest = previous + 1 / rate
            return earliest, self.aligned_pull(earliest, rate), None
        # Stage one fresh image during the driving inference. The GPU worker
        # still decides admission. Do not queue a burst after a late response.
        anchor = detector.pair_anchor(now)
        lead = min(.080, max(.012, median(self.pull_times) if self.pull_times else .035))
        earliest = previous + 1 / CONTROL_FPS
        after = self.pull_slot + .025 if self.pull_slot is not None else previous + lead + .025
        # If a response was late, skip missed slots instead of pulling a
        # frame that is predicted to miss admission by another whole cycle.
        target = slot_time(anchor, max(after, max(earliest, now) + lead - .014), PAIR_SLOTS[rate])
        # At 8 Hz a late pull used to cost a whole 100/150 ms interval.
        # Cover repeated jitter, not one outlier. Keep the same target and
        # never advance the next request beyond the 20 Hz wire limit.
        if self.native_usb(rate) and len(self.pull_times) == self.pull_times.maxlen:
            lead += min(.008, .080 - lead, max(0., sorted(self.pull_times)[-2] - lead))
        return earliest, max(earliest, target - lead), target

    def native_usb(self, rate):
        return (rate == 8 and self.stats['usb_latest_supported']
                and getattr(self.observer.args, 'native_road', False))

    async def prefer_latest_usb(self, item):
        """Coalesce a due standby frame with an already outstanding latest pull."""
        _, received, session, key = item
        if (not self.key or type(key) is not int or self.latest_started is None or self.pull_slot is None
                or not self.current() or session != self.session or not self.native_usb(self.request_rate())):
            return item
        cadence = getattr(self.observer.detector, 'cadence', None)
        if (not isinstance(cadence, ControlCadence) or not cadence.balanced
                or not cadence.key or cadence.key[:2] != (session, True)):
            return item
        now = time.monotonic()
        # No extra wait on a stalled link, stale fallback, missed target
        # or unscheduled stream. Never hold a GPU lock while waiting.
        if not (-.012 <= now-self.pull_slot < .010 and 0 <= now-received < .025
                and 0 <= now-self.latest_started < .105 and now-self.usb_until < .100):
            return item
        remaining = min(.008, self.pull_slot+.010-now, received+.025-now,
                        self.latest_started+.105-now)
        if remaining <= 0:
            return item
        self.stats['usb_grace_checks'] += 1
        try:
            newer = await asyncio.wait_for(self.observer.frame_queue.get(), remaining)
        except asyncio.TimeoutError:
            return item
        # publish() accepts strictly newer identities. Take the entire tuple,
        # including the original receipt time and the matching sync key.
        self.observer.counts['queue_dropped'] += 1
        if newer[2] == session and isinstance(newer[3], tuple) and newer[3][0] == 'usb':
            self.stats['usb_grace_used'] += 1
        return newer

    def aligned_pull(self, earliest, rate):
        """Start one request just ahead of admission. Never shorten the rate limit."""
        detector = getattr(self.observer, 'detector', None)
        cadence = getattr(detector, 'cadence', None)
        if (rate not in (CONTROL_FPS, LEGACY_FPS) or not self.pull_times
                or not isinstance(cadence, ControlCadence) or not cadence.key
                or cadence.key[:2] != (self.session, True) or cadence.ready_at <= earliest):
            return earliest
        # Use the local USB turnaround, including camera service. A single
        # timeout must not pull the next request a whole frame too early.
        # Budget for a slower last response and about 3ms of frame preparation.
        # Absorb sub-4ms drift without an extra wake-up on every frame.
        typical = median(self.pull_times)
        # At full camera rate a pull already occupying over half a period
        # needs the available overlap. Do not slow a healthy 20 Hz stream.
        if rate == CONTROL_FPS and typical > .5 / rate:
            return earliest
        lead = max(typical, self.pull_times[-1]) + .003
        target = cadence.ready_at - min(.080, max(.012, lead))
        return min(target, earliest + 1 / rate) if target > earliest + .004 else earliest

    def current(self):
        return self.session == self.observer.session_id and not self.observer.stop.is_set()

    def preview(self, frame, received, camera):
        # The same exposure can arrive on either transport first. A picture
        # used only by the display must never change USB/GPU admission.
        previous = self.preview_identity
        if camera is not None and previous is not None and (camera[0] <= previous[0] or camera[1] <= previous[1]):
            self.stats['preview_duplicates'] += 1
            return False
        self.preview_identity = camera
        self.observer.offer_camera_preview(frame, received, self.session)
        return True

    def publish(self, frame, now, identity):
        obj = self.observer
        obj.last_frame_at = now
        if self.last_identity is not None:
            self.stats['last_frame_id'] = self.last_identity[0]
        self.preview(frame, now, self.last_identity)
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
        else:
            # A warm decoded picture can fill USB pacing gaps on the CPU
            # preview. Wait for its exact mapping, retaining just the newest.
            # The original receipt time determines eligibility for fallback.
            self.pending_rtp = (frame, now, timestamp)
            self.resolve_pending()

    def resolve_pending(self):
        if self.pending_rtp is None or not self.current():
            return
        frame, received, key = self.pending_rtp
        now = time.monotonic()
        if not 0 <= now - received <= self.RTP_SYNC_TIMEOUT:
            self.pending_rtp = None
            return
        sync = self.observer.sync
        stamp, fid = sync.source_timestamp(key, now), sync.frame_id(key, now)
        if stamp is None or fid is None:
            return
        self.pending_rtp = None
        if received < self.usb_until:
            if self.preview(frame, received, (fid, stamp)):
                self.stats['rtp_preview_only'] += 1
            return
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
        self.usb_until = received + max(self.USB_TIMEOUT, 1 / (self.request_rate() or LEGACY_FPS) + .025)
        self.pending_rtp = None
        self.last_identity = fid, stamp
        if timing and upper > self.USB_FRAME_BUDGET_MS:
            self.stats['usb_budget_recovered'] += 1
        self.last_usb_at = received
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
                                                       'X-Road-Service-Time':'1', 'X-Road-Fresh':'one-v1',
                                                       'X-Road-Latest':'one-v2'},
                                   compress=0, max_msg_size=400000) as ws:
            counters = await ws.receive_json(timeout=1.)
            timed = isinstance(counters, dict) and counters.get('timing') == 'usb-age-v1'
            self.stats['usb_timing'] = timed
            service_time = timed and counters.get('service_time') == 'us-v1'
            self.stats['usb_service_timing'] = service_time
            fresh_pull = service_time and counters.get('fresh_pull') == 'one-v1'
            self.stats['usb_fresh_supported'] = fresh_pull
            latest_pull = fresh_pull and counters.get('latest_pull') == 'one-v2'
            self.stats['usb_latest_supported'] = latest_pull
            if isinstance(counters, dict):
                snapshot = {k:counters.get(k) for k in ('recv_calls','encoded_frames','source_errors','rtp_sent')
                            if type(counters.get(k)) is int}
                for name in ('error_stage', 'error_type'):
                    value = counters.get(name)
                    if isinstance(value, str) and re.fullmatch('[a-zA-Z_][a-zA-Z_0-9]{0,47}', value):
                        snapshot[name] = value
                self.stats['sender_at_connect'] = snapshot
            self.pull_times.clear()
            previous_start = self.pull_slot = None
            while self.current():
                # Re-read after waking: both the rate and worker admission may
                # change while the previous frame finishes processing.
                paced = aligned = False
                while previous_start is not None:
                    rate = self.request_rate() or LEGACY_FPS
                    now = time.monotonic()
                    earliest, wake, target = self.scheduled_pull(previous_start, rate, now)
                    if wake <= now:
                        self.pull_slot = target
                        break
                    if not paced:
                        self.stats['paced_pulls'] += 1
                        paced = True
                    if wake > earliest:
                        if not aligned:
                            self.stats['aligned_pulls'] += 1
                            aligned = True
                        self.stats['alignment_ms'] += 1000 * (wake - max(now, earliest))
                    await asyncio.sleep(wake - now)
                    if not self.current():
                        return
                start = previous_start = time.monotonic()
                fresh = fresh_pull and self.previous > 0
                if fresh:
                    self.stats['usb_fresh_pulls'] += 1
                    if (self.pull_slot is not None and len(self.pull_times) == self.pull_times.maxlen
                            and self.native_usb(rate) and self.pull_slot-start > median(self.pull_times)+.001):
                        self.stats['usb_lead_adjustments'] += 1
                    if latest_pull:
                        self.stats['usb_latest_pulls'] += 1
                request = b'latest' if latest_pull else b'fresh'
                self.stats['usb_requests'] += 1
                self.latest_started = start if fresh and latest_pull else None
                try:
                    await ws.send_bytes(request if fresh else b'next')
                    message = await ws.receive(timeout=1.5)
                finally:
                    self.latest_started = None
                self.stats['usb_responses'] += 1
                now = time.monotonic()
                if not self.current():
                    return
                if fresh and message.type == aiohttp.WSMsgType.TEXT and message.data == 'fresh_miss':
                    # No new exposure arrived in a camera period. Never
                    # re-queue the buffered frame or refresh its receipt time.
                    self.stats['usb_fresh_misses'] += 1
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
                before = self.stats['usb_frames']
                self.offer_usb(frame, fid, stamp, now, timing)
                if self.stats['usb_frames'] > before:
                    self.pull_times.append(now - start)
                    # Only accepted USB exposures. Exclude the optional timing trailer.
                    trial = getattr(self.observer, 'cpu_trial', None)
                    if trial is not None and trial.active(self.session):
                        _, _, _, w, h = HEADER.unpack_from(message.data)
                        pixels = memoryview(message.data)[HEADER.size:HEADER.size+w*h*3//2]
                        trial.offer(self.session, stamp, now, w, h, pixels)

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
