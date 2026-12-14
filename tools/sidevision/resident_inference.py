"""Resident observation engines, initialized before the primary server accepts work.

No driving output or service control. Startup ordering must be installed and
verified separately. Viewer reconnects never initialize CUDA in this module.
"""
from concurrent.futures import wait
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import struct
import subprocess
import time
from types import SimpleNamespace

from .gpu_schedule import FrameSuperseded, GpuDeferred, OptionalSchedule, GPU_TIMINGS

UNIT = 'sidevision-review-inference.service'
PRIMARY = 'carrot-jetlink.service'
SOCKET = Path('/run/sidevision-inference/inference.sock')
MAX_PIXELS = 2048 * 1536
MAX_BODY = MAX_PIXELS * 3
MAX_JSON = 256 * 1024
PROTOCOL = 'sidevision-resident-v1'
YUV420 = 'yuv420p-planes-v1'
ROAD_SIZES = ((964, 546), (964, 604))
# A fresh camera frame can be converted and transferred before admission.
# This is a bound on IPC lead time, not a change to the GPU rate limit.
CONTROL_PREPARE_S = .012
# v1 readers still see the 10 Hz contract. Only a matching frame request
# opts in to bounded extra starts and the longer preparation window.
ADAPTIVE_CONTROL = 'bounded-12-v1'
REPLACE_WAITING = 'before-first-v1'
ADAPTIVE_PREPARE_S = .020
# Reserve the viewer's 6 ms queue tolerance for camera/IPC jitter.
EXTRA_FRAME_WINDOW_S = .050 + ADAPTIVE_PREPARE_S - .006


class ControlCadence:
    """Worker-owned limits. Never grant GPU access or retain image data."""
    def __init__(self):
        self.timeouts = None
        self.backoffs = 0
        self.remaining = 0
        self.reset()

    def reset(self):
        self.previous = self.older = -1.
        self.session = None
        self.slow = 0
        # A reconnect cannot clear an active pressure hold.
        if self.remaining < 3:
            self.remaining = 3
            self.reason = 'warmup'

    def status(self):
        return dict(limit_fps=10 if self.remaining else 12, reason=self.reason,
                    recovery_frames=self.remaining, backoffs=self.backoffs)

    def backoff(self, reason):
        if not self.remaining:
            self.backoffs += 1
        self.slow = 0
        self.remaining = 10
        self.reason = reason

    def primary_pressure(self, scheduler, clock):
        try:
            state = scheduler.read_state()
            now = clock()  # The primary can publish while we read.
            wait, timeouts = state['last_wait_ms'], state['timeouts']
            if (type(state['updated']) not in (int,float) or not 0 <= now-state['updated'] < .15
                    or type(wait) not in (int,float) or not 0 <= wait < math.inf
                    or type(timeouts) is not int or timeouts < 0):
                return 'primary_unavailable'
        except (AttributeError, KeyError, TypeError, ValueError, OSError):
            return 'primary_unavailable'
        previous, self.timeouts = self.timeouts, timeouts
        if previous is not None and timeouts != previous:
            return 'primary_timeout'
        if wait >= 2.:
            return 'primary_wait'
        if state.get('enabled') is not True:
            return 'primary_unavailable'
        return None

    def next_at(self, start, received, clock, scheduler, session, pressure, observed=None):
        # Use time to the control result. Slow preview JPEG or evidence packing
        # must not put a healthy GPU into a ten-frame recovery sequence.
        elapsed = (observed if observed is not None else clock()) - start
        self.slow = self.slow + 1 if elapsed >= .055 else 0
        reason = self.primary_pressure(scheduler, clock) or pressure
        if reason or self.slow >= 3:
            self.backoff(reason or 'worker_busy')
        elif self.remaining:
            self.remaining -= 1
            if not self.remaining:
                self.reason = 'adaptive'
        # Any one/two/three start intervals must span >=50/150/250 ms.
        # Thus any half-open second contains at most twelve starts, including
        # across idle periods. A missed frame never creates catch-up credit.
        due = max(start+.05, self.previous+.15, self.older+.25)
        self.older, self.previous = self.previous, start
        self.session = session
        if self.remaining:
            return start+.1
        # A late start can propagate through the next two deadlines. If the
        # extra camera frame would use up our lead, prefer the second fresh
        # frame to a 50 ms burst followed by a missed 100 ms opportunity.
        if due-received > EXTRA_FRAME_WINDOW_S:
            due = max(due, received+.1)
        return due


def receive_exact(stream, size):
    # One bounded allocation avoids growing/copying a multi-megabyte BGR frame
    # in 64 KiB pieces and then copying the completed frame once more.
    result = bytearray(size)
    view = memoryview(result)
    offset = 0
    while offset < size:
        count = stream.recv_into(view[offset:])
        if not count:
            raise ConnectionError('Incomplete inference message')
        offset += count
    return result


def send(stream, header, body=b''):
    raw = json.dumps(header, allow_nan=False, separators=(',', ':')).encode()
    if len(raw) > MAX_JSON or len(body) > MAX_BODY:
        raise ValueError('Oversized inference message')
    stream.sendall(struct.pack('!II', len(raw), len(body)) + raw)
    if body:
        stream.sendall(body)


def receive(stream):
    head_size, body_size = struct.unpack('!II', receive_exact(stream, 8))
    if not 0 < head_size <= MAX_JSON or body_size > MAX_BODY:
        raise ValueError('Oversized inference message')
    header = json.loads(receive_exact(stream, head_size))
    if not isinstance(header, dict):
        raise ValueError('Invalid inference header')
    return header, receive_exact(stream, body_size)


def properties(unit):
    raw = subprocess.check_output(['systemctl', 'show', unit, '--no-pager',
        '-p', 'ActiveState', '-p', 'MainPID', '-p', 'Type', '-p', 'Before',
        '-p', 'After', '-p', 'Wants', '-p', 'TimeoutStartUSec',
        '-p', 'TimeoutStartFailureMode', '-p', 'KillMode'], text=True, timeout=3)
    return dict(line.split('=', 1) for line in raw.splitlines() if '=' in line)


def boot_preparation_allowed(primary, own, pid):
    """Only while systemd is holding a never-started primary behind this unit."""
    return (primary.get('ActiveState') in ('inactive', 'activating')
        and primary.get('MainPID') == '0'
        and UNIT in primary.get('After', '').split()
        and UNIT in primary.get('Wants', '').split()
        and own.get('MainPID') == str(pid)
        and own.get('ActiveState') == 'activating'
        and own.get('Type') == 'notify'
        and PRIMARY in own.get('Before', '').split()
        and own.get('TimeoutStartUSec') == '30s'
        and own.get('TimeoutStartFailureMode') == 'kill'
        and own.get('KillMode') == 'control-group')


def prepare(detector, probe=properties):
    if boot_preparation_allowed(probe(PRIMARY), probe(UNIT), os.getpid()):
        # READY is sent only after all GPU preparation is complete. systemd
        # kills the entire failed/timed-out worker before releasing its After
        # dependency; primary inference never waits on a preparation lock.
        detector.prepare()
        detector.cooperative_prepared = True
        return 'before-primary'
    raise RuntimeError('Resident engines must start in the verified boot order before the primary server')


def systemd_ready():
    target = os.environ.get('NOTIFY_SOCKET')
    if not target:
        raise RuntimeError('A verified systemd startup transaction is required')
    if target.startswith('@'):
        target = '\0' + target[1:]
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as channel:
        channel.connect(target)
        channel.sendall(b'READY=1\nSTATUS=Observation engines prepared')


class Pixels:
    def __init__(self, data, width, height):
        self.data, self.width, self.height = data, width, height

    def to_ndarray(self, format):
        if format != 'bgr24':
            raise ValueError('Only BGR frames are accepted')
        import numpy as np
        return np.frombuffer(self.data, dtype=np.uint8).reshape(self.height, self.width, 3)


class RoadPixels:
    """One worker thread owns the reusable, padded YUV plane storage."""
    def __init__(self, width, height):
        import av
        import numpy as np
        from av.video.reformatter import VideoReformatter
        self.frame = av.VideoFrame(width, height, 'yuv420p')
        self.converter = VideoReformatter()
        self.planes = [np.ndarray((p.height,p.width), dtype=np.uint8, buffer=p,
                                  strides=(p.line_size,1)) for p in self.frame.planes]
        # Pay import, allocation and color-conversion setup before serving.
        # Check this installed PyAV with nonuniform pixels at both boundaries.
        for i, plane in enumerate(self.planes):
            plane[:] = np.arange(plane.size, dtype=np.uint8).reshape(plane.shape) + 23*i
        expected = self.frame.to_ndarray(format='bgr24')
        packed = self.frame.to_ndarray()
        if packed.dtype != np.uint8 or packed.shape != (height*3//2,width):
            raise ValueError('Unexpected YUV camera dimensions')
        payload = packed.tobytes()
        for plane in self.planes:
            plane.fill(0)
        if not np.array_equal(expected, self.decode(payload).to_ndarray(format='bgr24')):
            raise ValueError('Camera color conversion mismatch')

    def decode(self, body):
        import numpy as np
        raw = np.frombuffer(body, np.uint8)
        offset = 0
        # Copy only live columns. A packed 546-line frame has an odd
        # chroma height, which some contiguous views round down to 544.
        for plane in self.planes:
            plane[:] = raw[offset:offset+plane.size].reshape(plane.shape)
            offset += plane.size
        if offset != raw.size:
            raise ValueError('Invalid road plane size')
        # A separate reference owns this frame's converted pixels. Both
        # engines and the JPEG see exactly this BGR view, including stride.
        return self.converter.reformat(self.frame, format='bgr24')


class Worker:
    def __init__(self, detector, identity, clock=time.monotonic, sleep=time.sleep):
        self.detector, self.identity, self.clock = detector, identity, clock
        self.sleep = sleep
        self.next_frame = 0
        self.cadence = ControlCadence()
        self.failed = None
        try:
            self.road_pixels = {size:RoadPixels(*size) for size in ROAD_SIZES}
        except (ImportError, OSError, AttributeError, TypeError, BufferError, ValueError, RuntimeError):
            # Keep the existing BGR protocol if the optional conversion fails.
            self.road_pixels = {}
        self.yuv_frames = self.center_uploads = 0
        self.last_swap = -math.inf
        self.long_gpu_wait = None

    def ready(self):
        if self.failed:
            return False
        try:
            if self.detector.scheduler is None:
                self.detector.scheduler = OptionalSchedule(
                    self.detector.args.cooperative_schedule, identity=self.identity)
            return self.detector.cooperative_prepared and self.detector.scheduler.available()
        except (OSError, ValueError):
            return False

    def fail(self, error):
        # Keep the worker alive to report the real failure. Never attempt a
        # second CUDA initialization while the primary may be driving.
        self.failed = type(error).__name__ + ': ' + str(error)[:200]
        print(json.dumps({'resident_inference_failed':self.failed}),flush=True)
        raise GpuDeferred('객체인식 실행 오류: '+self.failed) from error

    def handle(self, header, body, emit=None, *, input_stream=None):
        # If readiness is lost during prefill, the helper must still stop
        # writing the pinned buffer before any subsequent request.
        with ExitStack() as tasks:
            return self._handle(header, body, emit, input_stream, tasks)

    def _handle(self, header, body, emit, input_stream, tasks):
        if header.get('protocol') != PROTOCOL or header.get('identity') != self.identity:
            raise ValueError('Inference protocol/model identity mismatch')
        ready = self.ready()
        if header.get('action') == 'status' and not body:
            from .viewer_diagnostics import runtime_revision
            schedule = {}
            if self.detector.scheduler is not None:
                try:
                    raw = self.detector.scheduler.read_state()
                    schedule = {key:raw.get(key) for key in ('updated','enabled','busy','frames','last_wait_ms',
                                'max_wait_ms','timeouts','owner_pid','schedule_id',
                                'host_revision','handoff_status','probe_frames','handoffs',
                                'stream_deferrals','handoff_errors','last_reply_overlap_ms')}
                except (OSError,ValueError,TypeError,AttributeError):
                    pass
            return {'protocol': PROTOCOL, 'prepared': self.detector.cooperative_prepared and not bool(self.failed),
                    'available': ready, 'worker_pid': os.getpid(), 'runtime_revision':runtime_revision(__file__), 'error_reason':self.failed,
                    'engine_sha256':getattr(self.detector,'loaded_engine_sha256',None),
                    'profile_sha256':getattr(self.detector,'loaded_profile_sha256',None),
                    'schedule':schedule,'control_max_fps':10,'early_observation_supported':True,
                    'control_prepare_supported':True, 'adaptive_control':ADAPTIVE_CONTROL,
                    'replace_waiting':REPLACE_WAITING, 'road_pixels':YUV420 if self.road_pixels else None,
                    'yuv_frames':self.yuv_frames, 'center_uploads':self.center_uploads,
                    'control_cadence':self.cadence.status()}, b''
        if header.get('action') != 'frame':
            raise ValueError('Unsupported inference request')
        width, height = header.get('width'), header.get('height')
        received, session = header.get('received'), header.get('session')
        layout = header.get('road_pixels')
        if layout is not None and (layout != YUV420 or not self.road_pixels or (width,height) not in ROAD_SIZES):
            raise ValueError('Unsupported road pixel layout')
        if (type(width) is not int or type(height) is not int
                or not 16 <= width <= 2048 or not 16 <= height <= 1536
                or width * height > MAX_PIXELS or len(body) != width * height * 3 // (2 if layout else 1)
                or not isinstance(session, str) or not 1 <= len(session) <= 128
                or type(received) not in (int, float) or not math.isfinite(received)):
            raise ValueError('Invalid observation frame')
        unpack_ms = None
        if layout and ready and 0 <= self.clock()-received <= .25:
            started = self.clock()
            frame = self.road_pixels[width,height].decode(body)
            self.yuv_frames += 1
            unpack_ms = (self.clock()-started)*1000
        elif layout:
            frame = None
        else:
            frame = Pixels(body, width, height)
        now = self.clock()
        prepare = (emit is not None and header.get('control_observation') is True
                   and header.get('early_observation') is True and header.get('control_prepare') is True)
        adaptive = prepare and header.get('adaptive_control') == ADAPTIVE_CONTROL
        lead = ADAPTIVE_PREPARE_S if adaptive else CONTROL_PREPARE_S
        pressure = header.get('control_pressure')
        if pressure not in ('input_delay','input_gap','input_rejected','gpu_deferred'):
            pressure = None
        if self.cadence.session is not None and (
                not adaptive or session != self.cadence.session or now-self.cadence.previous > .25):
            # Do not transfer a 50 ms opportunity between sessions or clients.
            self.next_frame = max(self.next_frame, self.cadence.previous+.1)
            self.cadence.reset()
        if adaptive and pressure:
            self.cadence.backoff(pressure)
            self.next_frame = max(self.next_frame, self.cadence.previous+.1)
        arrived = now
        prepared = {}
        overlap = 0.
        # JS-49: either engine can wait through a primary window.
        # Use the measured wait, not a model name or an old camera session.
        previous = self.long_gpu_wait
        delayed = (adaptive and previous is not None and previous[0] == session
                   and 0 < received-previous[1] <= .25 and isinstance(self.detector.scheduler, OptionalSchedule)
                   and hasattr(self.detector, 'prepare_control_road'))
        if (frame is not None and ready and prepare and 0 < self.next_frame-now <= lead
                and 0 <= now-received and self.next_frame-received <= .25):
            # No GPU lock is held here. A wakeup can be late or the primary
            # can become unavailable, so repeat all admission checks below.
            # Hide CPU resizing and normalization inside already reserved
            # idle time. Never start CUDA, retime the image, or borrow from
            # the next slot. A rejected request retains no preparation state.
            if delayed:
                try:
                    road = self.detector.prepare_control_road(frame)
                except Exception as error:
                    self.fail(error)
                now = self.clock()
                if road is not None:
                    tasks.callback(wait, (road[1],))
                    prepared['prepared_road'] = road
                    overlap = max(0.,min(now,self.next_frame)-arrived)
            if now < self.next_frame:
                self.sleep(self.next_frame-now)
            ready = self.ready()
            now = self.clock()
        if frame is None or not ready or not 0 <= now - received <= .25 or now < self.next_frame:
            if adaptive and not ready:
                self.cadence.backoff('gpu_deferred')
                # A closed primary window must not lead to retries at 20 Hz.
                self.next_frame = max(self.next_frame, now+.1)
            raise GpuDeferred('Waiting for a fresh frame and a primary GPU window')
        if delayed and not prepared:
            prepared['parallel_prepare'] = True
        self.long_gpu_wait = None
        due_before_attempt = self.next_frame
        # Recording stays at 5 Hz. Default to 10 Hz even if inference fails.
        self.next_frame = now + (.1 if header.get('control_observation') is True else .2)
        observed = None
        def observation_ready(result):
            nonlocal observed
            from .track_bridge import compact_masks
            masks = result.get('_compact_control_masks')
            if masks is None:
                masks = compact_masks(result.get('_masks'), width, height)
            if masks is None:
                return
            # No JPEG, full-size segmentation transfer or evidence work is
            # needed to send the exact same bounded control observation.
            observation = {key:result[key] for key in ('width', 'height', 'detections')}
            observation['_compact_control_masks'] = masks
            timing = dict(result.get('_input_timing', {}))
            self.center_uploads += int(timing.get('detector_center_upload') == 1)
            observed = self.clock()
            waits = (timing.get('road_wait_ms'), timing.get('detector_wait_ms'))
            if adaptive and any(type(ms) in (float, int) and 30 <= ms <= 200 for ms in waits):
                self.long_gpu_wait = session, received
            timing.update(worker_start_ms=(now-received)*1000, worker_elapsed_ms=(observed-now)*1000)
            if unpack_ms is not None:
                timing['worker_yuv_ms'] = unpack_ms
            if prepare:
                timing['worker_cadence_wait_ms'] = (now-arrived)*1000
                if overlap:
                    timing['worker_overlap_ms'] = overlap*1000
            try:
                emit({'protocol':PROTOCOL,'kind':'observation','session':session,
                      'received':received,'result':observation,'timing':timing})
            except OSError:
                pass  # A disconnected client must not poison resident engines.
        # This worker owns the optional schedule. Accept only a duration
        # from the viewer on this Jetson. Missing metadata still caps the
        # two stages together at 200 ms from local video receipt.
        schedule = self.detector.scheduler
        bounded = (emit is not None and header.get('control_observation') is True
                   and header.get('early_observation') is True and isinstance(schedule, OptionalSchedule))
        if bounded:
            age = header.get('frame_age_floor_ms')
            age = age if type(age) in (float,int) and 0 <= age <= 500 else 0.
            schedule.frame_deadline = received + (200.-age)/1000.
            # A cancellation costs CPU but never earns a GPU start. Bound
            # retries across clients and keep the previous admission deadline.
            if (adaptive and input_stream is not None and header.get('replace_waiting') == REPLACE_WAITING
                    and now-self.last_swap >= .2):
                schedule.pending_input = input_stream
        try:
            if emit is not None and header.get('early_observation') is True:
                result, jpeg = self.detector.process(frame, session, received, observation_ready=observation_ready, **prepared)
            else:
                result, jpeg = self.detector.process(frame, session, received)
        except FrameSuperseded:
            if not bounded or schedule.pending_input is None or observed is not None:
                raise
            self.last_swap = self.clock()
            self.next_frame = due_before_attempt
            return {'protocol':PROTOCOL, 'kind':'superseded', 'session':session, 'received':received}, b''
        except GpuDeferred:
            if adaptive:
                self.cadence.backoff('gpu_deferred')
            raise
        except Exception as error:
            self.fail(error)
        finally:
            if bounded:
                schedule.frame_deadline = None
                schedule.pending_input = None
        result = dict(result)
        masks = result.pop('_masks', None)
        packed = b''
        if masks is not None:
            import numpy as np
            if masks.shape != (2, height, width):
                raise ValueError('Unexpected segmentation shape')
            packed = np.packbits(masks.reshape(2, -1), axis=1, bitorder='little').tobytes()
        if adaptive:
            self.next_frame = self.cadence.next_at(now, received, self.clock, self.detector.scheduler, session, pressure, observed)
        return {'protocol': PROTOCOL, 'result': result, 'next_frame_at': self.next_frame,
                'control_cadence':self.cadence.status(), 'jpeg_bytes': len(jpeg),
                'mask_bytes': len(packed)}, jpeg + packed


class ResidentDetector:
    """Viewer-side proxy. Never imports TensorRT or initializes an engine."""
    def __init__(self, args):
        self.args = args
        self.cooperative_prepared = False
        self.scheduler = self
        self.last_status = 0
        self.available_cached = False
        self.worker_pid = None
        self.worker_revision = None
        self.yuv_frames = self.center_uploads = None
        self.road_pixels_supported = False
        self.worker_engine_sha256 = self.worker_profile_sha256 = None
        self.schedule_state = {}
        self.worker_error = None
        self.reason = '부팅 시 객체인식 모델 준비를 기다립니다.'
        self.control_observations = False
        self.next_frame_at = 0.
        self.control_max_fps = 5
        self.control_cadence = {}
        self.control_pressure = None
        self.frame_age_sample = None
        self.replace_supported = False
        self.replace_sample = self.pending_frame = None
        self.early_observation_supported = False
        self.control_prepare_s = 0.
        self.converter = None

    def offer_newer(self, session, arm, fid, stamp, received):
        # Called by the event loop after the newer frame is in its one-item
        # queue. The socket belongs to exactly one inference request.
        pending = self.pending_frame
        if pending is None:
            return False
        stream, sample = pending
        old_session, start, old_arm, old_fid, old_stamp, replace_at = sample
        if (not arm or (old_session, old_arm) != (session, arm)
                or type(fid) is not int or type(stamp) is not int or fid <= old_fid
                or not 0 < stamp-old_stamp <= 250_000_000
                or not start < received <= start+.20 or received < replace_at):
            return False
        try:
            # Keep reading. If an engine has started, its complete original
            # result wins. Closing the write side cannot modify that result.
            stream.shutdown(socket.SHUT_WR)
            return True
        except OSError:
            return False  # This exact request already finished.

    def request(self, header, body=b'', observation_callback=None):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(1)
            stream.connect(str(self.args.resident_socket))
            sample = self.replace_sample if observation_callback is not None else None
            replacing = (self.replace_supported and header.get('adaptive_control') == ADAPTIVE_CONTROL
                         and sample and sample[:2] == (header.get('session'), header.get('received')))
            if replacing:
                header = {**header, 'replace_waiting':REPLACE_WAITING}
            send(stream, {'protocol': PROTOCOL, 'identity': self.args.cooperative_id, **header}, body)
            if replacing:
                self.pending_frame = stream, sample
            try:
                reply, data = receive(stream)
            finally:
                if replacing:
                    self.pending_frame = None
            if reply.get('kind') == 'superseded':
                if (not replacing or reply.get('protocol') != PROTOCOL or data
                        or (reply.get('session'),reply.get('received')) != sample[:2]):
                    raise ValueError('Mismatched replacement receipt')
                raise FrameSuperseded('Replaced before first GPU job')
            if reply.get('kind') == 'observation':
                result = reply.get('result')
                if (observation_callback is None or header.get('early_observation') is not True
                        or reply.get('protocol') != PROTOCOL or data
                        or reply.get('session') != header.get('session') or reply.get('received') != header.get('received')
                        or not isinstance(result, dict)
                        or set(result) != {'width', 'height', 'detections', '_compact_control_masks'}
                        or (result.get('width'), result.get('height')) != (header.get('width'), header.get('height'))):
                    raise ValueError('Invalid early observation identity')
                from .track_bridge import checked_compact_masks
                checked_compact_masks(result.get('_compact_control_masks'), result['width'], result['height'])
                # Timing is optional metadata, never a source of frame identity.
                if isinstance(reply.get('timing'),dict):
                    result['_input_timing'] = {k:round(v,3) for k,v in reply['timing'].items()
                        if k in GPU_TIMINGS + ('worker_start_ms','worker_elapsed_ms','worker_cadence_wait_ms',
                                               'worker_overlap_ms','parallel_prepare_ms','detector_first','worker_yuv_ms','detector_center_upload')
                        and type(v) in (int,float) and 0 <= v <= 2000}
                observation_callback(result)
                reply, data = receive(stream)
                if reply.get('kind') == 'observation':
                    raise ValueError('Duplicate early observation')
        if reply.get('protocol') != PROTOCOL:
            raise ValueError('Unexpected inference protocol')
        if isinstance(reply.get('control_cadence'),dict):
            self.control_cadence = reply['control_cadence']
        ready_at = reply.get('next_frame_at')
        now = time.monotonic()
        if type(ready_at) in (int,float) and math.isfinite(ready_at) and 0 <= ready_at-now <= 1:
            self.next_frame_at = ready_at
        if reply.get('error'):
            raise GpuDeferred(str(reply['error'])[:300])
        return reply, data

    def refresh(self):
        self.yuv_frames = self.center_uploads = None
        self.road_pixels_supported = False
        self.replace_supported = False
        self.control_prepare_s = 0.
        self.control_max_fps = 5
        self.control_cadence = {}
        self.early_observation_supported = False
        try:
            reply, _ = self.request({'action': 'status'})
            pid=reply.get('worker_pid')
            if type(pid) is not int or pid<=0 or type(reply.get('prepared')) is not bool or type(reply.get('available')) is not bool:
                raise ValueError('Invalid inference status')
            self.worker_pid=pid
            self.road_pixels_supported = reply.get('road_pixels') == YUV420
            for key in ('yuv_frames','center_uploads'):
                count=reply.get(key)
                if type(count) is int and 0 <= count < 2**53:
                    setattr(self,key,count)
            revision = reply.get('runtime_revision')
            self.worker_revision = revision if isinstance(revision, str) and len(revision) <= 80 else None
            profile_hash = reply.get('profile_sha256')
            self.worker_profile_sha256 = profile_hash if isinstance(profile_hash,str) and len(profile_hash)==64 else None
            engine_hash = reply.get('engine_sha256')
            self.worker_engine_sha256 = engine_hash if isinstance(engine_hash,str) and len(engine_hash)==64 else None
            self.control_max_fps=10 if reply.get('control_max_fps')==10 else 5
            self.early_observation_supported=reply.get('early_observation_supported') is True
            if (self.control_max_fps == 10 and self.early_observation_supported
                    and reply.get('control_prepare_supported') is True):
                self.control_prepare_s = CONTROL_PREPARE_S
                if reply.get('adaptive_control') == ADAPTIVE_CONTROL:
                    self.control_max_fps = 12
                    self.control_prepare_s = ADAPTIVE_PREPARE_S
                    self.replace_supported = reply.get('replace_waiting') == REPLACE_WAITING
            self.schedule_state=reply.get('schedule') if isinstance(reply.get('schedule'),dict) else {}
            self.worker_error=str(reply['error_reason'])[:250] if reply.get('error_reason') else None
            self.cooperative_prepared = reply.get('prepared') is True
            self.available_cached = reply.get('available') is True
            self.reason = self.worker_error or ('' if self.available_cached else
                '객체인식 모델 준비 완료. 주행모델 연결 또는 GPU 처리 여유를 기다립니다.' if self.cooperative_prepared else
                '객체인식 모델 준비 서비스의 상태를 확인해야 합니다.')
        except (OSError, ValueError, GpuDeferred) as error:
            self.cooperative_prepared = self.available_cached = False
            self.worker_pid=None;self.worker_revision=None;self.worker_engine_sha256=None;self.worker_profile_sha256=None;self.schedule_state={}
            self.reason = '객체인식 준비 서비스에 연결하지 못했습니다: ' + str(error)[:160]
        self.last_status = time.monotonic()

    def available(self):
        return self.available_cached and time.monotonic() - self.last_status < 5

    def read_state(self):
        # The viewer's ordinary diagnostics must never open or initialize CUDA.
        return dict(self.schedule_state) if time.monotonic()-self.last_status<5 else {}

    def process(self, frame, session, timestamp):
        return self._process(frame, session, timestamp)

    def process_early(self, frame, session, timestamp, callback):
        return self._process(frame, session, timestamp, callback)

    def _pixels(self, frame):
        import av
        if not isinstance(frame, av.VideoFrame):
            return frame.to_ndarray(format='bgr24')
        # The viewer has one detector executor. Do not share its conversion
        # context with preview or USB unpacking on other threads.
        if self.converter is None:
            from av.video.reformatter import VideoReformatter
            self.converter = VideoReformatter()
        return self.converter.reformat(frame, format='bgr24').to_ndarray()

    def _process(self, frame, session, timestamp, callback=None):
        import numpy as np
        import av
        # Send the same displayed YUV samples to a compatible local worker.
        # Keep legacy BGR for prior workers and any other color metadata.
        planar = (self.road_pixels_supported and isinstance(frame, av.VideoFrame)
                  and (frame.width,frame.height) in ROAD_SIZES and frame.format.name == 'yuv420p'
                  and frame.colorspace == 2 and frame.color_range == 0)
        if planar:
            width, height = frame.width, frame.height
            pixels = frame.to_ndarray()
            if pixels.dtype != np.uint8 or pixels.shape != (height*3//2,width):
                raise ValueError('Unexpected YUV camera dimensions')
        else:
            pixels = self._pixels(frame)
            if pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3:
                raise ValueError('Expected a BGR image')
            height, width = pixels.shape[:2]
            if width * height > MAX_PIXELS:
                raise ValueError('Oversized camera frame')
        body = memoryview(np.ascontiguousarray(pixels)).cast('B')
        try:
            header = {'action': 'frame', 'width': width, 'height': height,
                'session': session, 'received': timestamp,
                'control_observation':self.control_observations}
            if planar:
                header['road_pixels'] = YUV420
            if callback is not None:
                header['early_observation'] = True
                if self.control_observations and self.control_prepare_s:
                    header['control_prepare'] = True
                    if self.control_max_fps == 12:
                        header['adaptive_control'] = ADAPTIVE_CONTROL
                        sample, self.frame_age_sample = self.frame_age_sample, None
                        if sample and sample[:2] == (session,timestamp):
                            header['frame_age_floor_ms'] = sample[2]
                        if self.control_pressure:
                            header['control_pressure'] = self.control_pressure
                        self.control_pressure = None
                reply, data = self.request(header, body, observation_callback=callback)
            else:
                reply, data = self.request(header, body)
        except (OSError, ValueError) as error:
            self.available_cached = False
            self.road_pixels_supported = False
            raise GpuDeferred('Resident inference connection interrupted') from error
        jpeg_size, mask_size = reply.get('jpeg_bytes'), reply.get('mask_bytes')
        expected_mask_size = 2 * ((width * height + 7) // 8)
        if (type(jpeg_size) is not int or not 0 < jpeg_size <= 2 * 1024 * 1024
                or mask_size not in (0, expected_mask_size) or jpeg_size + mask_size != len(data)
                or not isinstance(reply.get('result'), dict)):
            raise ValueError('Invalid inference result')
        result = reply['result']
        if result.get('width') != width or result.get('height') != height:
            raise ValueError('Inference dimensions changed')
        masks = None
        if mask_size:
            packed = np.frombuffer(memoryview(data)[jpeg_size:], dtype=np.uint8).reshape(2, -1)
            masks = np.unpackbits(packed, axis=1, count=width * height,
                                  bitorder='little').reshape(2, height, width).astype(bool)
        result['_masks'] = masks
        return result, bytes(memoryview(data)[:jpeg_size])

    def close(self):
        # Closing a viewer never destroys resident GPU engines.
        self.available_cached = False


def serve(root):
    from .cooperative import load_config
    from .live import Detector
    config = load_config(root, verify_models=True)
    if not config:
        raise ValueError('Verified cooperative observation configuration required')
    if not json.loads((root/'collection-enabled.json').read_text()).get('enabled'):
        raise ValueError('Collection is disabled by the owner')
    # Load the active, hash-pinned engines only after boot recovery.
    models = root / 'models'
    args = SimpleNamespace(engine=models/'yolo26s-fp16.plan', metadata=models/'model-meta.json',
        profile=models/'profile.json', road_engine=models/'yolop-fp16.plan',
        review_spool=root/'candidates', cooperative_schedule=Path('/run/carrot-jetlink'),
        cooperative_id=config['identity'])
    detector = Detector(args)
    # RuntimeDirectory is created, owned and removed by our dedicated unit.
    # Never unlink an existing socket, whose worker may still be running.
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(str(SOCKET))
        os.chmod(SOCKET, 0o600)
        mode = prepare(detector)
        from .core import sha256
        detector.loaded_engine_sha256 = sha256(args.engine)
        # Hash the in-memory rules, not a file that may already have been replaced.
        detector.loaded_profile_sha256 = hashlib.sha256(
            json.dumps(detector.profile, sort_keys=True, ensure_ascii=True, allow_nan=False).encode()).hexdigest()
        worker = Worker(detector, config['identity'])
        listener.listen(2)
        systemd_ready()
        print(json.dumps({'resident_prepared': True, 'mode': mode}), flush=True)
        while True:
            stream, _ = listener.accept()
            with stream:
                stream.settimeout(.5)
                _, uid, _ = struct.unpack('3i', stream.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
                if uid not in (0, os.getuid()):
                    continue
                try:
                    header, body = receive(stream)
                    reply, data = worker.handle(header, body, lambda result:send(stream, result), input_stream=stream)
                    send(stream, reply, data)
                except (OSError, ValueError, GpuDeferred) as error:
                    try: send(stream, {'protocol': PROTOCOL, 'error': str(error)[:300], 'next_frame_at':worker.next_frame,
                                       'control_cadence':worker.cadence.status()})
                    except OSError: pass


def unit_text(root):
    return f'''[Unit]
Description=Resident Sidevision observation engines
After=carrot-protected-storage.service
Before=carrot-jetlink.service
RequiresMountsFor={root}
[Service]
Type=notify
NotifyAccess=main
User=jetlink
WorkingDirectory={root}
RuntimeDirectory=sidevision-inference
RuntimeDirectoryMode=0700
ExecStart={root}/venv/bin/python -B {root}/app-updater/app_updater.py run-inference
Restart=no
TimeoutStartSec=30
TimeoutStartFailureMode=kill
TimeoutStopSec=5
KillMode=control-group
Environment=OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
Nice=10
MemoryHigh=768M
MemoryMax=1200M
UMask=0077
'''
