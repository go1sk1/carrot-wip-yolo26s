"""Receive-only Carrot Vision wire protocol and bounded, explicit associations."""
from collections import OrderedDict, deque
import math
from pathlib import Path
import struct
import time

from .compact_schema import SCHEMAS

# One rate for the camera pull and both resident networks. The worker still
# enforces a minimum interval across clients, sessions and reconnects.
CONTROL_FPS = 20
LEGACY_FPS = 10
RECORD_FPS = 5

# Keep 20 as the wire capability. A negotiated schedule is a subset of
# camera exposures, never a change to the primary driving frequency.
PLAN = 'perception-slots-v1'
PAIR_SLOTS = {8: (0, 2), 12: (0, 2, 3), 16: (0, 1, 2, 3)}
SIGNAL_SLOT = 4
PERIOD = 1 / CONTROL_FPS


def slot_time(anchor, earliest, slots):
    """First eligible time on the same 20 Hz grid, skipping past work."""
    tick = math.ceil((earliest - anchor) * CONTROL_FPS - 1e-7)
    return anchor + (tick + min((s - tick) % 5 for s in slots)) * PERIOD


class GpuLoad:
    """Average asynchronous GR3D samples rather than sampling after every inference."""
    def __init__(self, path=Path('/sys/devices/platform/17000000.gpu/load')):
        self.path = path
        self.samples = deque(maxlen=96)

    def sample(self, now):
        try:
            value = int(self.path.read_text().strip())
            if 0 <= value <= 1100:
                self.samples.append((now, min(value, 1000)/10))
        except (OSError, ValueError):
            pass

    def average(self, now):
        samples = [(t,v) for t,v in tuple(self.samples) if 0 <= now-t <= 2.]
        if len(samples) < 30 or now-samples[-1][0] > .25 or samples[-1][0]-samples[0][0] < 1.25:
            return None
        return round(sum(v for _,v in samples)/len(samples),1)


class ControlCadence:
    """Adapt only optional perception. Preserve previous limits for older peers."""
    def __init__(self):
        self.recent = deque(maxlen=8)
        self.completed = deque(maxlen=41)
        self.key = None
        self.recovery = deque(maxlen=64)
        self.good = 0
        self.ready_at = 0.
        self.last_backoff = None
        self.backoffs = self.recoveries = 0
        self.limit = LEGACY_FPS
        self.reason = 'waiting'
        self.load = GpuLoad()
        self.gpu = None
        self.balanced = False
        self.last_wait_ms = None

    def select(self, session, active, native_limit, worker_limit, *, plan=None):
        capable = (type(native_limit) is int and native_limit == CONTROL_FPS
                   and worker_limit == CONTROL_FPS)
        balanced = bool(active and capable and plan == PLAN)
        key = session, active, capable, balanced
        if self.key == key:
            return
        self.key = key
        self.balanced = balanced
        self.load.samples.clear()
        self.gpu = None
        self.last_wait_ms = None
        self.completed.clear()
        self.recovery.clear()
        self.good = 0
        self.ready_at = 0.
        self.last_backoff = None
        self.backoffs = self.recoveries = 0
        self.recent.clear()
        self.limit = CONTROL_FPS if active and capable else LEGACY_FPS
        self.reason = ('camera' if capable else 'compatibility') if active else 'recording'

        if balanced:
            self.limit, self.reason = 12, 'balanced'

    def next_start(self, start, anchor, worker_ready):
        if self.balanced:
            # Consume the slot actually used. A delayed frame cannot build
            # credit, and the worker's minimum separation always wins.
            return slot_time(anchor, max(start + .022, worker_ready - .008), PAIR_SLOTS[self.limit])
        return max(start + 1 / self.limit, worker_ready)

    def _adapt(self, elapsed, age, deferred, wait):
        self.last_wait_ms = wait
        # 12 -> 16 cost about eight percentage points on the Orin Nano.
        # Require real sustained headroom. A missing sensor cannot authorize 16.
        crowded = (self.gpu is not None and self.gpu >= (83 if self.limit == 16 else 89))
        self.recent.append((deferred, elapsed > .050, age > .100, wait is not None and wait > 30, crowded))
        bad = sum(map(any, self.recent))
        if bad >= 3 or (deferred and len(self.recent) >= 2 and self.recent[-2][0]) or (self.limit == 16 and self.gpu is None):
            if self.limit > 8:
                missed, slow, late, blocked, loaded = map(sum, zip(*self.recent))
                self.last_backoff = dict(samples=len(self.recent), deferred=missed,
                    work_over_50ms=slow, age_over_100ms=late, gpu_wait_over_30ms=blocked, high_load=loaded)
                self.limit -= 4
                self.backoffs += 1
            self.reason = 'busy' if self.limit == 8 else 'balanced'
            self.good = 0
            self.recent.clear()
            self.recovery.clear()
            return
        healthy = (not deferred and elapsed <= .045 and age <= .090
                   and (wait is None or wait <= 22)
                   and ((self.limit == 8 and (self.gpu is None or self.gpu < 79))
                        or (self.gpu is not None and self.gpu <= 72)))
        self.good = self.good+1 if healthy else 0
        self.recovery.append(healthy)
        if deferred or elapsed > .075 or age > .100 or (wait is not None and wait > 30):
            self.recovery.clear()
        stable = len(self.recovery) == 64 and sum(self.recovery) >= 60 and self.good >= 8
        if self.limit < 16 and (self.good >= 30 or stable):
            self.limit += 4
            self.reason = 'balanced' if self.limit == 12 else 'headroom'
            self.recoveries += 1
            self.good = 0
            self.recent.clear()
            self.recovery.clear()

    def observe(self, elapsed, age, *, deferred=False, finished=None, wait_ms=None):
        if not deferred and finished is not None:
            if self.completed and finished-self.completed[-1] > .5:
                self.completed.clear()
            self.completed.append(finished)
        if self.balanced:
            self.gpu = self.load.average(finished if finished is not None else time.monotonic())
            return self._adapt(elapsed, age, deferred, wait_ms)
        if self.reason == 'camera':
            # Preserve the cause of the last slowdown after the timing window rolls off.
            self.recent.append((deferred, elapsed > 1/CONTROL_FPS, age > .100))
            if sum(map(any, self.recent)) >= 3:
                skipped, slow, late = map(sum, zip(*self.recent))
                self.last_backoff = dict(samples=len(self.recent), deferred=skipped,
                                         work_over_50ms=slow, age_over_100ms=late)
                self.backoffs += 1
                self.limit, self.reason = LEGACY_FPS, 'busy'
                self.recent.clear()
        elif self.reason == 'busy':
            # Keep the fast path at 30 clean frames. A single periodic jitter
            # spike must not pin an otherwise healthy 20 Hz peer at 10 Hz.
            # A deferral, long stall or aged frame invalidates both windows.
            if deferred or elapsed > .075 or age > .100:
                self.good = 0
                self.recovery.clear()
                return
            healthy = elapsed <= .045 and age <= .090
            self.good = self.good + 1 if healthy else 0
            self.recovery.append(healthy)
            stable = (len(self.recovery) == self.recovery.maxlen and
                      sum(self.recovery) >= 60 and self.good >= 8)
            if self.good >= 30 or stable:
                self.limit, self.reason = CONTROL_FPS, 'camera'
                self.recoveries += 1
                self.good = 0
                self.recovery.clear()

    def status(self):
        times = tuple(self.completed)
        measured = None
        if len(times) >= 2 and times[-1] > times[0] and time.monotonic()-times[-1] <= .5:
            measured = round((len(times)-1)/(times[-1]-times[0]), 1)
        return dict(limit_fps=RECORD_FPS if self.reason == 'recording' else self.limit,
                    measured_fps=measured, reason=self.reason, recording_fps=RECORD_FPS,
                    balanced=self.balanced, gpu_wait_ms=self.last_wait_ms, gpu_avg_pct=self.gpu,
                    backoffs=self.backoffs, recoveries=self.recoveries,
                    recovery_frames=self.good, recent_good=sum(self.recovery), last_backoff=self.last_backoff)


def resident_fps(detector, active):
    if getattr(detector,'cpu_yolo',False) is True:
        return detector.cadence.limit
    limit = getattr(detector, 'control_max_fps', None)
    if limit is None:
        return None  # Standalone observer with its own explicit rate.
    if not active or limit not in (LEGACY_FPS, CONTROL_FPS):
        return RECORD_FPS
    cadence = getattr(detector, 'cadence', None)
    return min(limit, cadence.limit) if isinstance(cadence, ControlCadence) else LEGACY_FPS


SERVICES = tuple(SCHEMAS)
BY_ID = {value[0]: (name, value[1]) for name, value in SCHEMAS.items()}


class Cursor:
    def __init__(self, data):
        self.data, self.offset = data, 0

    def take(self, count):
        if count < 0 or self.offset + count > len(self.data):
            raise ValueError('Truncated compact-state packet')
        value = self.data[self.offset:self.offset+count]
        self.offset += count
        return value

    def number(self, fmt):
        value = struct.unpack('<'+fmt, self.take(struct.calcsize('<'+fmt)))[0]
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('Non-finite compact state')
        return value

    def schema(self, fields, top=False):
        result = {}
        for name, spec, *_ in fields:
            if top and self.offset == len(self.data):
                break  # append-only schema evolution, never mid-field truncation
            result[name] = self.field(spec)
        return result

    def field(self, spec):
        scalar = {'bool':'B','i8':'b','u8':'B','i16':'h','u16':'H',
                  'i32':'i','u32':'I','u64':'Q','f32':'f','f64':'d'}
        if isinstance(spec, str):
            if spec in scalar:
                value = self.number(scalar[spec])
                return bool(value) if spec == 'bool' else value
            if spec == 'text':
                return self.take(self.number('H')).decode('utf-8', errors='replace')
            lists = {'f32_list':('f',1), 'f32_first_list':('f',1),
                     'i16_list':('h',1), 'u16_cm_list':('H',100),
                     'i16_cm_list':('h',100), 'i16_mm_list':('h',1000)}
            if spec in lists:
                fmt, scale = lists[spec]
                count = self.number('H')
                if count > 4096:
                    raise ValueError('Compact list too large')
                return [self.number(fmt)/scale for _ in range(count)]
        elif spec[0] == 'enum':
            index = self.number('B')
            return spec[1][index] if index < len(spec[1]) else 'unknown'
        elif spec[0] == 'struct':
            return self.schema(spec[1])
        elif spec[0] == 'struct_list':
            return [self.schema(spec[1]) for _ in range(self.number('B'))]
        raise ValueError(f'Unsupported compact field: {spec}')


def decode_compact(data):
    if not isinstance(data, bytes) or len(data) > 1024*1024:
        raise ValueError('Invalid compact payload')
    if data[:4] == b'CVB1':
        cursor = Cursor(data)
        cursor.take(4)
        count = cursor.number('H')
        if count > 256:
            raise ValueError('Compact batch too large')
        result = []
        for _ in range(count):
            frame = cursor.take(cursor.number('I'))
            if frame[:4] != b'CVS1':
                raise ValueError('Nested/invalid compact batch')
            result.extend(decode_compact(frame))
        if cursor.offset != len(data):
            raise ValueError('Trailing compact batch bytes')
        return result
    cursor = Cursor(data)
    if cursor.take(4) != b'CVS1':
        raise ValueError('Invalid compact magic')
    service_id, flags, sequence = cursor.number('B'), cursor.number('B'), cursor.number('H')
    if flags:
        raise ValueError('Unsupported compact flags')
    if service_id not in BY_ID:
        return []
    name, fields = BY_ID[service_id]
    decoded = cursor.schema(fields, top=True)
    required = {'modelV2': ('frameId','position','laneLines','leadsV3'),
                'carState': ('vEgo','steeringAngleDeg'), 'roadCameraState': ('frameId',),
                'radarState': ('leadOne','leadTwo'), 'liveCalibration': ('calStatus','rpyCalib')}
    if any(key not in decoded for key in required[name]):
        raise ValueError('Compact state missing required fields')
    return [(name, sequence, decoded)]


class FrameSync:
    def __init__(self):
        self.rows = OrderedDict()
        self.decoded = OrderedDict()

    def note_decode(self, rtp, complete, received):
        if type(rtp) is int and complete is not None and 0<=received-complete<=2:
            self.decoded[rtp]=(received,(received-complete)*1000)
            if len(self.decoded)>64:self.decoded.popitem(last=False)

    def add(self, packet, now):
        if not isinstance(packet, bytes):
            return False
        if len(packet) == 20 and packet[:4] == b'CVF2':
            _, frame_id, rtp, stamp = struct.unpack('>4sIIQ', packet)
            if not stamp:
                return False
        elif len(packet) == 12 and packet[:4] == b'CVF1':
            _, frame_id, rtp = struct.unpack('>4sII', packet)
            previous = self.rows.get(rtp)
            stamp = previous[2] if previous and previous[0] == frame_id else None
        else:
            return False
        self._remember(rtp, frame_id, now, stamp)
        return True

    def add_usb(self, frame_id, stamp, now, timing=None):
        # USB has no RTP timestamp. A distinct key prevents a delayed CVF1/2
        # on the still-connected data channel from changing this association.
        key = ('usb', stamp)
        self._remember(key, frame_id, now, stamp, timing)
        return key

    def _remember(self, rtp, frame_id, now, stamp, timing=None):
        self.rows[rtp] = (frame_id, now, stamp, timing)
        self.rows.move_to_end(rtp)
        while len(self.rows) > 256:
            self.rows.popitem(last=False)

    def frame_id(self, rtp, now):
        row = self.rows.get(rtp)
        return row[0] if row and 0 <= now-row[1] <= 2 else None

    def source_timestamp(self, rtp, now):
        row = self.rows.get(rtp)
        return row[2] if row and 0 <= now-row[1] <= 2 else None

    def camera_timing(self, rtp, now):
        row = self.rows.get(rtp)
        if not row or not 0<=now-row[1]<=2:return {}
        timing=dict(row[3] or {})
        decode=self.decoded.get(rtp)
        if decode and 0<=now-decode[0]<=2:
            timing['rtp_complete_to_receive_ms']=decode[1]
        return timing


def rtp_timestamp(receiver, frame):
    """aiortc 1.15.0 resets decoded PTS to its initial RTP origin.

    This read-only compatibility adapter is tested with a real WebRTC peer,
    including a nonzero source PTS. If unavailable, do NOT guess frame IDs.
    """
    mapper = getattr(receiver, '_RTCRtpReceiver__timestamp_mapper', None)
    origin = getattr(mapper, '_origin', None)
    if origin is None or frame.pts is None or frame.time_base is None:
        return None
    ticks = frame.pts * frame.time_base * 90000
    if ticks.denominator != 1:
        return None
    return (int(ticks) + origin) & 0xffffffff


class StateHistory:
    def __init__(self):
        self.rows = {name: deque(maxlen=128) for name in SERVICES}
        self.sequences = {}

    def update(self, service, sequence, value, now):
        previous = self.sequences.get(service)
        if previous is not None and not 0 < (sequence-previous) % 65536 < 32768:
            return False
        self.sequences[service] = sequence
        self.rows[service].append((now, value))
        return True

    def associated(self, frame_id, now):
        result = {'association': 'display-context-only', 'transport_carries_valid_flag': False,
                  'model_frame_id_exact': False}
        for service, rows in self.rows.items():
            for received, value in reversed(rows):
                if now-received > .5:
                    break
                if service in ('modelV2', 'roadCameraState'):
                    if frame_id is None or value.get('frameId') != frame_id:
                        continue
                result[service] = {'value':value, 'received_age_ms':(now-received)*1000,
                                   'association':'exact-frame-id' if service in ('modelV2','roadCameraState')
                                   else 'nearby-receipt-time-only'}
                if service == 'modelV2':
                    result['model_frame_id_exact'] = True
                break
        return result
