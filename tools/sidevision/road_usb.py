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
    # The 10 Hz tier still requests ~3.8 MB/s while the primary is late.
    # Leave more room during sustained pressure and through a repeated
    # JS-41 burst. No camera time, validity bit or control lease is changed.
    PRIORITY_INTERVAL = .200
    ATC_PRESSURE_INTERVAL = .300
    FAULT_HOLD = 35.
    FAULT_CODES = ('commIssue/', 'commIssueAvgFreq/', 'locationdTemporaryError/', 'canError/', 'canBusMissing/')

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
                          model_busy_pulls=0, model_yield_ms=0, priority_pulls=0,
                          priority_reason=None, priority_last_reason=None, priority_preview_only=0,
                          usb_phase_adjustments=0, usb_latest_recovered=0)
        self.usb_until = time.monotonic() + self.USB_TIMEOUT
        self.last_identity = None
        self.preview_identity = None
        self.reserved_identity = None
        self.pending_rtp = None
        self.previous = 0
        self.last_candidate = None

    def priority_reason(self, now):
        log = getattr(getattr(self.observer, 'track_bridge', None), 'comma_log', None)
        reason = self._pressure(now, log)
        # Require an executing model phase. No navigation cue or blinker.
        # Keep ordinary non-ATC changes unpaced unless pressure is measured.
        if log is not None and getattr(log, 'link', False) and log.last is not None:
            rows = log.sample.get('recent_lane_changes')
            if rows and 0 <= now-log.last and rows[-1]['age_ms'] + (now-log.last)*1000 <= 750:
                lane = rows[-1]
                if lane['atc']:
                    return 'atc_lane_pressure' if reason not in (None, 'busy') else 'atc_lane_change'
                if (lane['phase'] in ('laneChangeStarting','laneChangeFinishing')
                        and lane['direction'] in ('left','right')
                        and (reason not in (None,'busy') or log.cores.lane_pressure(now))):
                    return 'lane_pressure'
        return reason

    def _pressure(self, now, log):
        if log is not None:
            last = getattr(log, 'last', None)
            if last is not None and 0 <= now - last <= self.FAULT_HOLD:
                # Native ages already include time up to the last poll.
                # A cached fault cannot keep renewing its own hold.
                limit = (self.FAULT_HOLD - (now - last)) * 1000
                for key in ('recent_can_faults', 'recent_pose_faults', 'recent_events'):
                    for fault in reversed(log.sample.get(key, ())):
                        if fault['age_ms'] > limit:
                            continue
                        if key == 'recent_events' and not any(c.startswith(self.FAULT_CODES) for c in fault['codes']):
                            continue
                        return key
            cores = getattr(log, 'cores', None)
            if cores is not None and cores.overloaded(now):
                return 'comma_cpu'

        history = getattr(self.observer, 'history', None)
        rows = getattr(history, 'rows', {}).get('modelV2', ())
        near, busy, overruns = None, False, 0
        for received, model in reversed(rows):
            if now - received > self.BUSY_HOLD:
                break
            if received > now:
                continue
            # Use publisher-reported drop and lag, never infer a camera drop
            # from the deliberately decimated metadata stream.
            drop, age = model.get('frameDropPerc'), model.get('frameAge')
            if type(drop) in (float, int) and .2 <= drop <= 100:
                return 'model_drop'
            if type(age) is int and 1 <= age < 2**31:
                return 'model_lag'
            duration = model.get('modelExecutionTime')
            if type(duration) not in (float, int) or not 0 < duration <= 5:
                continue
            if duration >= .050:
                overruns += 1
                if overruns >= 2:
                    return 'model_overruns'
                busy = True
            if duration >= .040:
                if near is not None and near - received <= .150:
                    busy = True
                near = received
        return 'busy' if busy else None

    def pull_delay(self, started, now):
        reason = self.priority_reason(now)
        self.stats['priority_reason'] = reason
        if now < started:
            return 0.
        if not reason:
            # Do not send 20 Hz of optional video into a 10 Hz recovering
            # worker. Wait before capture, never hold a received picture.
            detector = getattr(self.observer, 'detector', None)
            cadence = getattr(detector, 'control_cadence', None)
            due = getattr(detector, 'next_frame_at', None)
            if (isinstance(cadence, dict) and cadence.get('limit_fps') == 10
                    and type(cadence.get('recovery_frames')) is int and 0 < cadence['recovery_frames'] <= 10
                    and type(due) in (float, int) and -.25 <= due-now <= .1 and self.adaptive_active()):
                return max(0., self.BUSY_PULL_INTERVAL - (now - started))
            return 0.
        if reason == 'busy':
            return max(0., self.BUSY_PULL_INTERVAL - (now - started))
        self.stats['priority_last_reason'] = reason
        return max(0., self._priority_interval(reason) - (now - started))

    def _priority_interval(self, reason):
        return self.ATC_PRESSURE_INTERVAL if reason in ('atc_lane_pressure','lane_pressure') else self.PRIORITY_INTERVAL

    def reserve_exposure(self, request_time):
        # When the server is deliberately replacing a picture, an older
        # standby image must not take the worker immediately before it.
        # Never renew this bounded wait without a successful USB frame.
        if (self.stats['source'] == 'usb_road' and self.last_identity != self.reserved_identity
                and request_time <= self.usb_until):
            self.reserved_identity = self.last_identity
            self.usb_until = max(self.usb_until, request_time + .050)

    def adaptive_active(self):
        detector = getattr(self.observer, 'detector', None)
        return (getattr(detector, 'control_max_fps', None) == 12
                and self.observer.control_observations_active())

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
        # Standby RTP must not undo the yield by scheduling extra GPU work.
        # The preview remains live and every candidate keeps its own identity.
        if self.last_candidate is not None and now - self.last_candidate < self.ATC_PRESSURE_INTERVAL - .020:
            reason = self.priority_reason(now)
            if reason not in (None, 'busy') and now - self.last_candidate < self._priority_interval(reason) - .020:
                self.stats['priority_preview_only'] += 1
                return
        self.last_candidate = now
        if obj.frame_queue.full():
            obj.frame_queue.get_nowait()
            obj.counts['queue_dropped'] += 1
        obj.frame_queue.put_nowait((frame, now, self.session, identity))
        # Never cancel for preview-only, unmatched RTP or an old camera arm.
        detector = getattr(obj, 'detector', None)
        if (getattr(detector, 'pending_frame', None) is not None and self.current()
                and isinstance(identity, tuple) and identity[0] == 'usb' and self.adaptive_active()):
            stamp = obj.sync.source_timestamp(identity, now)
            fid = obj.sync.frame_id(identity, now)
            arm = obj.track_bridge.remote.get('session_id')
            if (identity == ('usb', stamp) and 'usb_service_ms' in obj.sync.camera_timing(identity, now)
                    and 0 <= time.monotonic()-now <= .006):
                detector.offer_newer(self.session, arm, fid, stamp, now)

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
            previous_late = False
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
            missed_at = None
            retry_after = 0.
            phase_adjust = False
            while self.current():
                # One outstanding request. The independent RTP drain can take
                # over even while this socket is waiting for its first reply.
                # Wait *before* asking for a fresh frame, never after capture.
                delay = 0.
                if previous_start is not None:
                    delay = self.pull_delay(previous_start, time.monotonic())
                    if delay:
                        if self.stats['priority_reason'] not in (None, 'busy'):
                            self.stats['priority_pulls'] += 1
                            if self.stats['source'] == 'usb_road':
                                # Intentional silence is not a USB outage.
                                self.usb_until = max(self.usb_until, time.monotonic() + delay)
                        # A legacy sender cannot replace a buffered frame.
                        # Step off a late 20 Hz phase once, before requesting
                        # the next picture, never by waiting on received data.
                        if phase_adjust:
                            delay += .012
                            self.stats['usb_phase_adjustments'] += 1
                        self.stats['model_busy_pulls'] += 1
                        self.stats['model_yield_ms'] += round(delay*1000)
                        if latest_pull and self.adaptive_active() and time.monotonic()+delay >= fresh_after:
                            now = time.monotonic()
                            if self.stats['source'] == 'usb_road' and now <= self.usb_until and self.reserved_identity != self.last_identity:
                                self.usb_until = max(self.usb_until, now+delay)
                                self.reserve_exposure(now+delay)
                        await asyncio.sleep(delay)
                        if not self.current():
                            return
                phase_adjust = False
                start = time.monotonic()
                previous_start = start
                # A slow transfer itself can span another exposure even when
                # pull_delay is zero. Only negotiate after the first picture.
                # v1 can also skip one buffered image after a measured late pickup.
                fresh = (fresh_pull and self.previous > 0 and start >= fresh_after
                         and (latest_pull or delay > 0 or previous_late) and self.adaptive_active())
                if fresh:
                    self.stats['usb_fresh_pulls'] += 1
                    if latest_pull:
                        self.stats['usb_latest_pulls'] += 1
                        self.reserve_exposure(start)
                request = b'latest' if latest_pull else b'fresh'
                self.stats['usb_requests'] += 1
                await ws.send_bytes(request if fresh else b'next')
                message = await ws.receive(timeout=1.5)
                self.stats['usb_responses'] += 1
                now = time.monotonic()
                if not self.current():
                    return
                if fresh and message.type == aiohttp.WSMsgType.TEXT and message.data == 'fresh_miss':
                    # No new exposure arrived in a camera period. Never
                    # re-queue the buffered frame or refresh its receipt time.
                    self.stats['usb_fresh_misses'] += 1
                    fresh_after = now + 1.
                    missed_at = now if latest_pull else None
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
                    previous_late = timing['camera_pickup_ms'] >= 40.
                    phase_adjust = not fresh_pull and previous_late
                self.offer_usb(frame, fid, stamp, now, timing)
                # A miss used to force up to a second of buffered frames.
                # If normal pulls have resumed but are still a camera period
                # old, let the next already-paced request ask for a newer
                # exposure. One early recovery per second. No extra pull.
                if (missed_at is not None and now < fresh_after and now >= retry_after
                        and now-missed_at >= .2 and previous_late and self.adaptive_active()
                        and self.stats['source']=='usb_road' and self.last_identity==(fid,stamp)
                        and self.priority_reason(now) in (None,'busy')):
                    fresh_after = 0.
                    missed_at = None
                    retry_after = now + 1.
                    self.stats['usb_latest_recovered'] += 1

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
