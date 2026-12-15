"""Resident observation engines, initialized before the primary server accepts work.

No driving output or service control. Startup ordering must be installed and
verified separately. Viewer reconnects never initialize CUDA in this module.
"""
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

from .live_protocol import CONTROL_FPS, LEGACY_FPS, RECORD_FPS, ControlCadence, resident_fps, PLAN, PAIR_SLOTS, SIGNAL_SLOT
from .perception_graphs import PREFIX_SECONDS, TAIL_SECONDS, RESUME_SECONDS
from .gpu_schedule import EXTERNAL_MODE, MODE, GpuDeferred, DedicatedVision, OptionalSchedule, GPU_TIMINGS, admissible

UNIT = 'sidevision-review-inference.service'
PRIMARY = 'carrot-jetlink.service'
SOCKET = Path('/run/sidevision-inference/inference.sock')
MAX_PIXELS = 2048 * 1536
MAX_BODY = MAX_PIXELS * 3
MAX_JSON = 256 * 1024
PROTOCOL = 'sidevision-resident-v1'
YUV420 = 'yuv420p-planes-v1'
ROAD_SIZES = ((964, 546), (964, 604))
def control_cadence(rate=CONTROL_FPS):
    return dict(limit_fps=rate, reason='worker', recording_fps=RECORD_FPS)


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


def camera_cycle(state):
    # The pinned host increments 'frames' only AFTER the USB reply. Its
    # early grant and the final publication belong to the same exposure.
    frames = state.get('frames')
    if type(frames) is not int or frames < 0 or not state.get('generation'):
        return None
    if not state.get('busy') and not state.get('reply_pending'):
        frames -= 1
    return (state['generation'], frames) if frames >= 0 else None


class PhaseWindow(OptionalSchedule):
    """Narrow the existing host grants. Both snapshots include the slot check."""
    gate = None
    slot = None

    def snapshot(self):
        state = super().snapshot()
        self.slot = camera_cycle(state)
        if self.gate and not self.gate(self.slot):
            return {}
        return state


class ResidentSchedule(DedicatedVision):
    """One CUDA owner. No modification of the primary's pinned scheduler."""
    pair_slots = last_pair = last_signal = None
    started_pair = recover_missed = False

    def available(self):
        if self.shared is None and self.read_state().get('mode') == EXTERNAL_MODE:
            try:
                self.shared = PhaseWindow(self.link.parent, self.clock, self.identity)
            except OSError:
                return False
        return super().available()

    def begin_pair(self, slots, *, single_detector=False):
        self.pair_slots = slots
        self.started_pair = False
        self.recover_missed = single_detector and slots == PAIR_SLOTS[8]
        self.retry_slot = None
        self.request_generation = None

    def _allow_pair(self, slot):
        if slot is None or self.last_signal == slot:
            return False
        if self.recover_missed:
            # One detector only. A request that saw an unused 0 or 2 can
            # finish in 1 or 3 respectively if the first grant was missed.
            # No credit across requests, groups, or owners. Slot 4 stays
            # reserved. The normal budget and both lock checks still apply.
            generation, cycle = slot
            if self.request_generation is None:
                self.request_generation = generation
            if generation != self.request_generation:
                raise GpuDeferred('Primary changed during detector admission')
            if self.started_pair or slot == self.last_pair:
                return False
            if cycle % 5 in self.pair_slots:
                self.retry_slot = (generation, cycle + 1)
                return True
            return slot == self.retry_slot
        # A late second job still needs its own grant. If it spills into the
        # preview cycle, suppress the signal instead of splitting the frame.
        return (self.started_pair or self.pair_slots is None or
                (slot != self.last_pair and slot[1] % 5 in self.pair_slots))

    def _claim(self, operation, signal=False):
        def run():
            if signal:
                self.last_signal = self.shared.slot
            else:
                self.last_pair = self.shared.slot
                self.started_pair = True
            return operation()
        return run

    def _external(self):
        if not self.available():
            raise GpuDeferred('No verified GPU owner')
        mode = self.read_state().get('mode')
        if mode == MODE:
            return False
        if mode != EXTERNAL_MODE or not isinstance(self.shared, PhaseWindow):
            raise GpuDeferred('Primary mode changed')
        return True

    def _shared(self, operation, budget, alternate=None):
        window = self.shared
        window.frame_deadline = self.frame_deadline
        window.gate = self._allow_pair
        try:
            first, result = window.run_first(self._claim(operation), budget, alternate)
            timing = window.records[-1]
            if self.recover_missed:
                timing = dict(timing, recovered=int(self.last_pair == self.retry_slot))
            self.records.append(timing)
            if self.frame_deadline is not None and self.clock() >= self.frame_deadline:
                raise GpuDeferred('Expired camera observation')
            return first, result
        finally:
            window.gate = window.frame_deadline = None

    def run_prepared(self, road, detector, ready):
        # If a fresh 8-10 ms grant is too narrow for YOLOP, a fully prepared
        # detector can use it. Never join a CPU future under the primary lock.
        if self._external():
            return self._shared(road, .010, (self._claim(detector), .008, ready))
        return False, self.run(road, budget=.010)

    def run(self, operation, *, budget=.010):
        if self._external():
            return self._shared(operation, budget)[1]
        now = self.clock()
        slot = ('local', int(now*CONTROL_FPS))
        if not self._allow_pair(slot) or (self.pair_slots and not self.started_pair and now % .05 > .029):
            raise GpuDeferred('Local pair slot missed')
        self.last_pair, self.started_pair = slot, True
        return super().run(operation, budget=budget)

    def run_detector(self, engine):
        """Finish the same exposure across two independently checked grants."""
        window = self.shared
        if (not self.pair_slots or not self.started_pair or not isinstance(window, PhaseWindow)
                or not getattr(engine, 'slices', None) or getattr(self, 'slices_disabled', False)
                or self.frame_deadline is None or self.clock()+.012 >= self.frame_deadline):
            return self.run(engine.run, budget=.008)

        # Only use a prefix if a full graph cannot start in the current
        # release. Never hold a priority lock while waiting for the tail.
        link = self.read_state()
        state = window.snapshot()
        now = self.clock()
        if (link.get('mode') != EXTERNAL_MODE or link.get('enabled') is not True
                or link.get('owner_pid') != state.get('owner_pid')
                or link.get('host_revision') != state.get('host_revision')
                or not window.slot or window.slot != self.last_pair
                or not admissible(state, now, PREFIX_SECONDS)):
            return self.run(engine.run, budget=.008)

        if admissible(state, now, .008):
            return self._shared(engine.run, .008)[1]

        generation = window.slot[0]
        def same_owner(slot):
            if slot is not None and slot[0] != generation:
                raise GpuDeferred('GPU owner changed while processing an observation')
            return self._allow_pair(slot)

        window.gate = same_owner
        try:
            window.frame_deadline = self.frame_deadline - RESUME_SECONDS
            window.run(self._claim(engine.run_prefix), PREFIX_SECONDS)
            first = window.records[-1]
            if first['run_ms'] >= PREFIX_SECONDS*1000:
                self.slices_disabled = True
            if self.clock() >= window.frame_deadline or self.read_state() != link:
                raise GpuDeferred('Camera deadline or primary link changed between detector stages')
            window.frame_deadline = self.frame_deadline
            original_slot = self.last_pair
            def hot_tail():
                if window.slot != original_slot:
                    raise GpuDeferred('Primary changed during detector reacquisition')
                return engine.run_tail()
            hot, outputs = window.run_first(self._claim(engine.run_tail), RESUME_SECONDS,
                (self._claim(hot_tail), TAIL_SECONDS, lambda:window.slot == original_slot))
            last = window.records[-1]
            if last['run_ms'] >= (TAIL_SECONDS if hot else RESUME_SECONDS)*1000:
                self.slices_disabled = True
            if self.clock() >= self.frame_deadline:
                raise GpuDeferred('Expired camera observation')
            # Keep the first offer and BOTH waits. A partial result is never
            # observed by the tracker, evidence recorder or caller.
            record = dict(first)
            record['wait_ms'] += last['wait_ms']
            record['run_ms'] += last['run_ms']
            record['prefix_ms'] = first['run_ms']
            record['tail_wait_ms'] = last['wait_ms']
            self.records.append(record)
            return outputs
        finally:
            window.gate = window.frame_deadline = None

    def run_signal(self, operation, expires):
        def allowed(slot):
            if (slot is None or slot[1] % 5 != SIGNAL_SLOT or
                    slot in (self.last_pair, self.last_signal)):
                raise GpuDeferred('Signal slot unavailable')
            return True

        if self.clock()+.009 >= expires:
            raise GpuDeferred('Expired signal frame')
        if self._external():
            window = self.shared
            window.frame_deadline, window.gate = expires, allowed
            try:
                return window.run(self._claim(operation, True), .009, timeout=.034)
            finally:
                window.gate = window.frame_deadline = None
        now = self.clock()
        slot = ('local', int(now*CONTROL_FPS))
        allowed(slot)
        if now % .05 > .036 or now+.009 >= expires:
            raise GpuDeferred('Signal slot missed')
        self.last_signal = slot
        return operation()


class Worker:
    def __init__(self, detector, identity, clock=time.monotonic, sleep=time.sleep):
        self.detector, self.identity, self.clock = detector, identity, clock
        self.next_frame = 0
        self.failed = None
        try:
            self.road_pixels = {size:RoadPixels(*size) for size in ROAD_SIZES}
        except (ImportError, OSError, AttributeError, TypeError, BufferError, ValueError, RuntimeError):
            # Keep the existing BGR protocol if the optional conversion fails.
            self.road_pixels = {}
        self.yuv_frames = self.center_uploads = 0
        self.signal = None
        self.signal_frames = self.signal_skips = 0

    def prepare_signal(self, root):
        # Called only inside the verified before-primary boot barrier. Never
        # initialize CUDA from a viewer request or a running drive session.
        from . import signal_worker
        try:
            import numpy as np
            data = signal_worker.engine_bytes(root/'viewer-models')
            model = signal_worker.Detector(data)
            model(np.zeros((640,640,3),np.uint8))
            self.signal = model
        except Exception as exc:
            print('Optional signal engine unavailable: '+type(exc).__name__, flush=True)

    def signal_frame(self, header, body, ready):
        from . import signal_worker
        received = header.get('received')
        if (not ready or self.signal is None or not 0 < len(body) <= signal_worker.MAX_JPEG
                or type(received) not in (int,float) or not 0 <= self.clock()-received < .25):
            raise GpuDeferred('No fresh signal preview')
        def predict(tile):
            self.signal.prepare(tile)
            return self.detector.scheduler.run_signal(self.signal.run, received+.25)
        try:
            result = signal_worker.recognize(body, predict)
        except GpuDeferred:
            self.signal_skips += 1
            raise
        except Exception as exc:
            self.signal_skips += 1
            raise GpuDeferred('Signal preview failed') from exc
        self.signal_frames += 1
        return {'protocol':PROTOCOL, 'signal':result}, b''

    def ready(self):
        if self.failed:
            return False
        try:
            if self.detector.scheduler is None:
                self.detector.scheduler = ResidentSchedule(
                    self.detector.args.cooperative_schedule, identity=self.identity)
            return self.detector.cooperative_prepared and self.detector.scheduler.available()
        except (OSError, ValueError):
            return False

    def fail(self, error):
        # Keep the worker alive to report the real failure. Never attempt a
        # second CUDA initialization during a session.
        self.failed = type(error).__name__ + ': ' + str(error)[:200]
        print(json.dumps({'resident_inference_failed':self.failed}),flush=True)
        raise GpuDeferred('객체인식 실행 오류: '+self.failed) from error

    def handle(self, header, body, emit=None):
        if header.get('protocol') != PROTOCOL or header.get('identity') != self.identity:
            raise ValueError('Inference protocol/model identity mismatch')
        ready = self.ready()
        if header.get('action') == 'signal':
            return self.signal_frame(header, body, ready)
        if header.get('action') == 'status' and not body:
            from .viewer_diagnostics import runtime_revision
            schedule = {}
            if self.detector.scheduler is not None:
                try:
                    raw = self.detector.scheduler.read_state()
                    schedule = {key:raw.get(key) for key in ('updated','enabled','owner_pid','schedule_id',
                                                              'host_revision','mode','driving_engine')}
                except (OSError,ValueError,TypeError,AttributeError):
                    pass
            return {'protocol': PROTOCOL, 'prepared': self.detector.cooperative_prepared and not bool(self.failed),
                    'available': ready, 'worker_pid': os.getpid(), 'runtime_revision':runtime_revision(__file__), 'error_reason':self.failed,
                    'engine_sha256':getattr(self.detector,'loaded_engine_sha256',None),
                    'profile_sha256':getattr(self.detector,'loaded_profile_sha256',None),
                    'schedule':schedule,'control_max_fps':CONTROL_FPS,'early_observation_supported':True,
                    'mode':MODE, 'road_pixels':YUV420 if self.road_pixels else None,
                    'yuv_frames':self.yuv_frames, 'center_uploads':self.center_uploads,
                    'native_road':bool(getattr(getattr(self.detector,'args',None),'native_road',False)),
                    'plan':PLAN, 'signal_ready':self.signal is not None,
                    'signal_frames':self.signal_frames, 'signal_skips':self.signal_skips,
                    'control_cadence':control_cadence()}, b''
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
        control = header.get('control_observation') is True
        # A definite expiry must not occupy either engine. The clock
        # at receipt and here is local. Age is a duration, never a timestamp.
        age = header.get('frame_age_floor_ms',0.)
        if control and (type(age) not in (int,float) or not 0 <= age <= 500):
            raise GpuDeferred('Invalid camera age')
        deadline = received + (200.-age)/1000. if control else None
        if control and max(self.clock(), self.next_frame) >= deadline:
            raise GpuDeferred('Expired observation before unpacking')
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
        if frame is None or not ready or not 0 <= now-received <= .25 or now < self.next_frame:
            raise GpuDeferred('Waiting for a fresh frame and a ready YOLO worker')
        if control and now >= deadline:
            raise GpuDeferred('Expired observation after unpacking')
        # Old observers cannot implicitly opt in to the new camera-time policy.
        requested = header.get('control_fps')
        rate = CONTROL_FPS if type(requested) is int and requested == CONTROL_FPS else LEGACY_FPS
        if not control:
            rate = RECORD_FPS
        slots = None
        if control and header.get('plan') == PLAN and type(requested) is int and requested in PAIR_SLOTS:
            rate, slots = requested, PAIR_SLOTS[requested]
        # The 12/16 Hz patterns contain adjacent 20 Hz frames. The GPU gate
        # enforces the permitted slots; this remains the hard wire ceiling.
        self.next_frame = now + 1 / (CONTROL_FPS if slots else rate)
        observed = None
        def observation_ready(result):
            nonlocal observed
            from .track_bridge import compact_masks, NATIVE_ROAD
            native = result.get('road_source') == NATIVE_ROAD
            masks = result.get('_compact_control_masks')
            if not native and masks is None:
                masks = compact_masks(result.get('_masks'), width, height)
                if masks is None:
                    return
            # No JPEG, full-size segmentation transfer or evidence work is
            # needed to send the exact same bounded control observation.
            observation = {key:result[key] for key in ('width', 'height', 'detections')}
            if native:
                observation['road_source'] = NATIVE_ROAD
            else:
                observation['_compact_control_masks'] = masks
            timing = dict(result.get('_input_timing', {}))
            self.center_uploads += int(timing.get('detector_center_upload') == 1)
            observed = self.clock()
            timing.update(worker_start_ms=(now-received)*1000, worker_elapsed_ms=(observed-now)*1000)
            if unpack_ms is not None:
                timing['worker_yuv_ms'] = unpack_ms
            if control and observed >= deadline:
                return
            try:
                emit({'protocol':PROTOCOL,'kind':'observation','session':session,
                      'received':received,'result':observation,'timing':timing})
            except OSError:
                pass  # A disconnected client must not poison resident engines.
        schedule = self.detector.scheduler
        if isinstance(schedule, DedicatedVision):
            schedule.frame_deadline = deadline
            if isinstance(schedule, ResidentSchedule):
                args = getattr(self.detector, 'args', None)
                single = (getattr(args, 'native_road', False) and not getattr(args, 'road_engine', None)
                          and emit is not None and header.get('early_observation') is True)
                schedule.begin_pair(slots, single_detector=single)
        try:
            if emit is not None and header.get('early_observation') is True:
                opts = {'parallel_prepare':True} if slots else {}
                result, jpeg = self.detector.process(frame, session, received, observation_ready=observation_ready, **opts)
            else:
                result, jpeg = self.detector.process(frame, session, received)
        except GpuDeferred:
            raise
        except Exception as error:
            self.fail(error)
        finally:
            if isinstance(schedule, DedicatedVision):
                schedule.frame_deadline = None
                if isinstance(schedule, ResidentSchedule):
                    schedule.begin_pair(None)
        result = dict(result)
        masks = result.pop('_masks', None)
        packed = b''
        if masks is not None:
            import numpy as np
            if masks.shape != (2, height, width):
                raise ValueError('Unexpected segmentation shape')
            packed = np.packbits(masks.reshape(2, -1), axis=1, bitorder='little').tobytes()
        return {'protocol': PROTOCOL, 'result': result, 'next_frame_at': self.next_frame,
                'gpu_wait_ms':round(sum(getattr(self.detector,'frame_timing',{}).get(k,0.)
                                         for k in ('road_wait_ms','detector_wait_ms')),3),
                'control_cadence':control_cadence(rate), 'jpeg_bytes': len(jpeg),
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
        self.control_max_fps = RECORD_FPS
        self.cadence = ControlCadence()
        self.plan = self.last_gpu_wait = None
        self.signal_ready = False
        self.signal_frames = self.signal_skips = 0
        self.frame_age_sample = None
        self.early_observation_supported = False
        self.converter = None

    def request(self, header, body=b'', observation_callback=None):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stream:
            stream.settimeout(1)
            stream.connect(str(self.args.resident_socket))
            send(stream, {'protocol': PROTOCOL, 'identity': self.args.cooperative_id, **header}, body)
            reply, data = receive(stream)
            if reply.get('kind') == 'observation':
                from .track_bridge import checked_compact_masks, NATIVE_ROAD
                native = getattr(self.args, 'native_road', False)
                result = reply.get('result')
                if (observation_callback is None or header.get('early_observation') is not True
                        or reply.get('protocol') != PROTOCOL or data
                        or reply.get('session') != header.get('session') or reply.get('received') != header.get('received')
                        or not isinstance(result, dict)
                        or set(result) != {'width', 'height', 'detections', 'road_source' if native else '_compact_control_masks'}
                        or (result.get('width'), result.get('height')) != (header.get('width'), header.get('height'))):
                    raise ValueError('Invalid early observation identity')
                if native:
                    if result['road_source'] != NATIVE_ROAD:
                        raise ValueError('Invalid early road source')
                else:
                    checked_compact_masks(result.get('_compact_control_masks'), result['width'], result['height'])
                # Timing is optional metadata, never a source of frame identity.
                if isinstance(reply.get('timing'),dict):
                    result['_input_timing'] = {k:round(v,3) for k,v in reply['timing'].items()
                        if k in GPU_TIMINGS + ('detector_prefix_ms','detector_tail_wait_ms','detector_recovered',
                                        'worker_start_ms','worker_elapsed_ms','worker_cadence_wait_ms',
                                               'worker_overlap_ms','parallel_prepare_ms','detector_first','worker_yuv_ms','detector_center_upload')
                        and type(v) in (int,float) and 0 <= v <= 2000}
                observation_callback(result)
                reply, data = receive(stream)
                if reply.get('kind') == 'observation':
                    raise ValueError('Duplicate early observation')
        if reply.get('protocol') != PROTOCOL:
            raise ValueError('Unexpected inference protocol')
        ready_at = reply.get('next_frame_at') if header.get('action')=='frame' else None
        now = time.monotonic()
        if type(ready_at) in (int,float) and math.isfinite(ready_at) and 0 <= ready_at-now <= 1:
            self.next_frame_at = ready_at
        if reply.get('error'):
            raise GpuDeferred(str(reply['error'])[:300])
        return reply, data

    @property
    def control_cadence(self):
        return self.cadence.status()

    def refresh(self):
        # Do not briefly advertise recording-only mode while a status
        # request waits behind a running frame.
        try:
            reply, _ = self.request({'action': 'status'})
            self.yuv_frames = self.center_uploads = None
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
            limit = reply.get('control_max_fps')
            self.control_max_fps = limit if type(limit) is int and limit in (LEGACY_FPS, CONTROL_FPS) else RECORD_FPS
            self.early_observation_supported=reply.get('early_observation_supported') is True
            self.plan = PLAN if reply.get('plan') == PLAN else None
            self.signal_ready = reply.get('signal_ready') is True and self.plan == PLAN
            self.signal_frames = reply.get('signal_frames', 0)
            self.signal_skips = reply.get('signal_skips', 0)
            if (reply.get('mode') != MODE or (getattr(self.args, 'native_road', False)
                    and reply.get('native_road') is not True)):
                raise ValueError('젯슨 분산 처리 업데이트 후 재시작이 필요합니다.')
            self.schedule_state=reply.get('schedule') if isinstance(reply.get('schedule'),dict) else {}
            self.worker_error=str(reply['error_reason'])[:250] if reply.get('error_reason') else None
            self.cooperative_prepared = reply.get('prepared') is True
            self.available_cached = reply.get('available') is True
            self.reason = self.worker_error or ('' if self.available_cached else
                '객체인식 모델 준비 완료. 콤마 USB 연결을 기다립니다.' if self.cooperative_prepared else
                '객체인식 모델 준비 서비스의 상태를 확인해야 합니다.')
        except (OSError, ValueError, GpuDeferred) as error:
            self.cooperative_prepared = self.available_cached = False
            self.plan = self.last_gpu_wait = None
            self.control_max_fps = RECORD_FPS
            self.road_pixels_supported = self.early_observation_supported = self.signal_ready = False
            self.yuv_frames = self.center_uploads = None
            self.worker_pid=None;self.worker_revision=None;self.worker_engine_sha256=None;self.worker_profile_sha256=None;self.schedule_state={}
            self.reason = '객체인식 준비 서비스에 연결하지 못했습니다: ' + str(error)[:160]
        self.last_status = time.monotonic()

    def available(self):
        return self.available_cached and time.monotonic() - self.last_status < 5

    def read_state(self):
        # The viewer's ordinary diagnostics must never open or initialize CUDA.
        return dict(self.schedule_state) if time.monotonic()-self.last_status<5 else {}

    def phase_anchor(self, now):
        # A scheduling hint only. The resident always checks the actual
        # primary lock, owner, generation and remaining budget before work.
        if self.schedule_state.get('mode') == EXTERNAL_MODE:
            try:
                path = self.args.cooperative_schedule/'sidevision-window.json'
                with path.open('rb') as stream:
                    state = json.loads(stream.read(4097))
                cycle = camera_cycle(state)
                if (cycle and state['schedule_id'] == self.args.cooperative_id
                        and state['owner_pid'] == self.schedule_state.get('owner_pid')
                        and 0 <= now-state['updated'] < .100):
                    # While busy the publication is the actual start. Once
                    # open, infer the start from the conservative 4 ms cutoff.
                    start = state['updated'] if state['busy'] else state['deadline'] - .046
                    if 0 <= now-start < .125:
                        return start - cycle[1] % 5 * .05
            except (AttributeError, KeyError, OSError, TypeError, ValueError):
                pass
        return 0.

    def pair_anchor(self, now):
        # JS-69: avoid queuing for the whole primary. Allow ~10 ms for
        # IPC, pixel conversion and both CPU inputs before a ~24 ms N16.
        offset = .014 if self.schedule_state.get('mode') == EXTERNAL_MODE else 0.
        return self.phase_anchor(now) + offset

    def preview_signal(self, jpeg, received):
        if not self.signal_ready:
            return None
        try:
            reply, _ = self.request({'action':'signal', 'received':received}, jpeg)
            return reply['signal']
        except GpuDeferred:
            return None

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
                'control_observation':self.control_observations,
                'control_fps':resident_fps(self, self.control_observations)}
            if self.cadence.balanced and self.control_observations:
                header['plan'] = PLAN
            if planar:
                header['road_pixels'] = YUV420
            if callback is not None:
                header['early_observation'] = True
                sample, self.frame_age_sample = self.frame_age_sample, None
                if self.control_observations and sample and sample[:2] == (session,timestamp):
                    header['frame_age_floor_ms'] = sample[2]
                reply, data = self.request(header, body, observation_callback=callback)
            else:
                reply, data = self.request(header, body)
        except (OSError, ValueError) as error:
            self.available_cached = False
            self.road_pixels_supported = False
            raise GpuDeferred('Resident inference connection interrupted') from error
        wait = reply.get('gpu_wait_ms')
        self.last_gpu_wait = wait if type(wait) in (float,int) and 0 <= wait <= 500 else None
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
        profile=models/'profile.json', road_engine=None, native_road=True,
        review_spool=root/'candidates', cooperative_schedule=Path('/run/carrot-jetlink'),
        cooperative_id=config['identity'], resident_camera_graphs=True)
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
        worker.prepare_signal(root)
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
                    reply, data = worker.handle(header, body, lambda result:send(stream, result))
                    send(stream, reply, data)
                except (OSError, ValueError, GpuDeferred) as error:
                    try: send(stream, {'protocol': PROTOCOL, 'error': str(error)[:300], 'next_frame_at':worker.next_frame,
                                       'control_cadence':control_cadence()})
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
