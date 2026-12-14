"""Dedicated local-mode YOLO and opt-in shared Jetson scheduling. This filename is pinned by the SSD updater."""
from collections import deque
import json
import logging
import math
import select
import uuid
import os
from pathlib import Path
import tempfile
import time

MODE = 'comma-local-yolo-v1'
EXTERNAL_MODE = 'jetson-driving-v1'
LINK = 'sidevision-companion.json'
# Retain the numerical fields when reading recordings from older releases.
GPU_FIELDS = ('wait_ms', 'run_ms', 'window_ms', 'first_busy', 'first_window_ms',
              'in_reply', 'grant_lag_ms', 'reply_ms')
GPU_TIMINGS = tuple(engine+'_'+field for engine in ('road', 'detector') for field in GPU_FIELDS)


class GpuDeferred(RuntimeError):
    pass


def publish_link(directory, identity, revision, connected, *, external=False):
    # A capability check during mixed-version updates, never a GPU time grant.
    record = dict(mode=EXTERNAL_MODE if external else MODE, enabled=connected, owner_pid=os.getpid(), schedule_id=identity,
                  host_revision=revision, updated=time.monotonic(), driving_engine=external)
    fd, name = tempfile.mkstemp(dir=directory, prefix='.companion-')
    try:
        with os.fdopen(fd, 'w') as stream:
            json.dump(record, stream, allow_nan=False)
        os.replace(name, Path(directory)/LINK)
    finally:
        Path(name).unlink(missing_ok=True)


class DedicatedVision:
    """One resident worker owns both engines for the lifetime of the process."""
    def __init__(self, directory, clock=time.monotonic, *, identity):
        self.link = Path(directory)/LINK
        self.identity = identity
        self.clock = clock
        self.frame_deadline = None
        self.records = deque(maxlen=2)
        self.shared = None

    def read_state(self):
        try:
            with self.link.open('rb') as stream:
                value = json.loads(stream.read(4097))
            if (not isinstance(value, dict) or value.get('mode') not in (MODE, EXTERNAL_MODE)
                    or value.get('schedule_id') != self.identity
                    or value.get('driving_engine') is not (value['mode'] == EXTERNAL_MODE)
                    or type(value.get('owner_pid')) is not int or value['owner_pid'] <= 0
                    or type(value.get('updated')) not in (int, float) or not math.isfinite(value['updated'])):
                return {}
            os.kill(value['owner_pid'], 0)
            return value
        except (OSError, ValueError, TypeError, OverflowError):
            return {}

    def available(self):
        status = self.read_state()
        if status.get('enabled') is not True:
            return False
        if status['mode'] == EXTERNAL_MODE:
            # A mode advertisement alone never grants GPU time. Only an
            # active primary with the same identity and live lock may do so.
            try:
                if self.shared is None:
                    self.shared = OptionalSchedule(self.link.parent, self.clock, self.identity)
                state = self.shared.read_state()
                return (state.get('owner_pid') == status['owner_pid']
                        and state.get('host_revision') == status.get('host_revision')
                        and self.shared.available())
            except OSError:
                return False
        return 0 <= self.clock()-status['updated'] < 2.5

    def run(self, operation, *, budget=.010):
        start = self.clock()
        if self.frame_deadline is not None and start >= self.frame_deadline:
            raise GpuDeferred('Expired camera observation')
        if self.shared is not None:
            status = self.read_state()
            if status.get('mode') == EXTERNAL_MODE:
                if not self.available():
                    raise GpuDeferred('Primary is unavailable')
                self.shared.frame_deadline = self.frame_deadline
                result = self.shared.run(operation, budget)
                self.records.append(self.shared.records[-1])
                if self.frame_deadline is not None and self.clock() >= self.frame_deadline:
                    raise GpuDeferred('Expired camera observation')
                return result
            if not self.available():
                raise GpuDeferred('USB companion unavailable')
        result = operation()
        end = self.clock()
        self.records.append({'run_ms': (end-start)*1000})
        if self.frame_deadline is not None and end >= self.frame_deadline:
            raise GpuDeferred('Expired camera observation')
        return result

    def close(self):
        self.frame_deadline = None
        if self.shared is not None:
            self.shared.close()
            self.shared = None


# Primary-priority policy used by the reviewed Jetson driving releases.
class FrameSuperseded(GpuDeferred):
    """A newer camera exposure was queued before either engine started."""


class FrameWindow:
    def __init__(self, margin=.004):
        self.margin=margin
        self.intervals=deque(maxlen=8)
        self.last_start=None

    def start(self, now):
        if self.last_start is not None:
            interval=now-self.last_start
            if .025 <= interval <= .080:self.intervals.append(interval)
            else:self.intervals.clear()
        self.last_start=now

    def deadline(self, now):
        if self.last_start is None or len(self.intervals)<8:return now
        # The shortest recent inter-arrival time reserves early primary frames.
        return max(now,self.last_start+min(self.intervals)-self.margin)


def admissible(state, now, budget):
    try:
        return (state['schema']==1 and state['enabled'] is True and state['busy'] is False
                and 0 <= now-state['updated'] < .10
                and 0 < budget <= .015 and now+budget <= state['deadline'])
    except (KeyError,TypeError):
        return False


class PrimarySchedule:
    def __init__(self, directory, clock=time.monotonic, identity='offroad-test'):
        import fcntl
        self.fcntl=fcntl
        self.directory=Path(directory)
        self.clock=clock
        self.window=FrameWindow()
        self.lock=os.open(self.directory/'sidevision-priority.lock',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        self.lock_identity=[os.fstat(self.lock).st_dev,os.fstat(self.lock).st_ino]
        self.identity=identity
        self.generation=uuid.uuid4().hex
        self.state=self.directory/'sidevision-window.json'
        self.cooldown=0
        self.count=0
        self.last_wait=0
        self.max_wait=0
        self.timeouts=0
        self.host_revision = self.handoff_status = None
        self.probe_frames = 0
        self.handoffs = self.stream_deferrals = self.handoff_errors = 0
        self.last_reply_overlap_ms = None
        self._stream_ready = None
        self.held=False
        self.reply_started=None
        self.reply_ms=None
        self.opened=None
        self.publish(False,clock())

    def publish(self, busy, now, *, allow_window=True):
        value={'schema':1,'owner_pid':os.getpid(),'busy':busy,'enabled':now>=self.cooldown,
               'schedule_id':self.identity,'generation':self.generation,'lock_identity':self.lock_identity,
               'updated':now,'deadline':now if busy or not allow_window else self.window.deadline(now),
               'frames':self.count,'last_wait_ms':self.last_wait*1000,
               'max_wait_ms':self.max_wait*1000,'timeouts':self.timeouts,
               'host_revision':self.host_revision, 'handoff_status':self.handoff_status,
               'probe_frames':self.probe_frames, 'handoffs':self.handoffs, 'stream_deferrals':self.stream_deferrals,
               'handoff_errors':self.handoff_errors, 'last_reply_overlap_ms':self.last_reply_overlap_ms}
        if not busy:
            value['reply_pending'] = self.reply_started is not None
            if self.opened is not None:
                value['opened'] = self.opened
            if self.reply_ms is not None:
                value['reply_ms'] = self.reply_ms
        pending=self.state.with_suffix('.pending')
        fd=os.open(pending,os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_NOFOLLOW,0o600)
        try:
            data = json.dumps(value,allow_nan=False).encode()
            if os.write(fd, data) != len(data):
                raise OSError('Incomplete GPU schedule publication')
        finally:os.close(fd)
        os.replace(pending,self.state)

    def _ready(self):
        try:
            return self._stream_ready() is True
        except Exception:
            # An optional probe cannot replace a driving result/exception.
            self.handoff_errors += 1
            self.cooldown = self.clock() + 1
            return False

    def begin_reply(self):
        # Publish the SAME cutoff early, never add response time to it.
        # A slow or failed USB send must not authorize a cold engine load.
        now = self.clock()
        if not self.held or self._stream_ready is None or self._validated:
            return
        self._validated = True
        if now < self.cooldown or now + .008 > self.window.deadline(now):
            return
        if not self._ready():
            self.stream_deferrals += 1
            return
        now = self.clock()
        if now + .008 > self.window.deadline(now):
            return
        try:
            self.fcntl.flock(self.lock, self.fcntl.LOCK_UN)
            self.held = False
            self.opened = self.reply_started = now
            self.publish(False, now)
            self.handoffs += 1
            self._published = self.clock()
        except OSError:
            self.opened = self.reply_started = None
            self.handoff_errors += 1
            self.cooldown = now + 60

    def run(self, operation, *, stream_ready=None):
        start=self.clock()
        self.reply_ms = self.opened = None
        self.window.start(start)
        try:self.publish(True,start)
        except OSError:self.cooldown=start+60
        held=False
        # A stopped/crashed observer cannot make the primary wait indefinitely.
        while self.clock()-start < .012:
            try:
                self.fcntl.flock(self.lock,self.fcntl.LOCK_EX|self.fcntl.LOCK_NB)
                held=True
                break
            except BlockingIOError:time.sleep(.0002)
        self.last_wait=self.clock()-start
        self.max_wait=max(self.max_wait,self.last_wait)
        if not held:
            self.timeouts+=1
            self.cooldown=self.clock()+60
        elif self.last_wait > .002:
            # An unexpectedly early frame closes the optional window for a while.
            self.cooldown=self.clock()+1
        self.held = held
        self._stream_ready = stream_ready
        self._validated = False
        completed = False
        try:
            result = operation()
            completed = True
            return result
        finally:
            if self.held:
                self.fcntl.flock(self.lock,self.fcntl.LOCK_UN)
                self.held = False
            finished = self.clock()
            allow = completed
            if self.reply_started is not None:
                self.reply_ms = (finished-self.reply_started)*1000
                self.last_reply_overlap_ms = (finished-self._published)*1000
                self.reply_started = None
            elif stream_ready is not None:
                # If the first query was pending, check once after USB. Never
                # spin. Failed output checks or ongoing copies close this gap.
                allow = (completed and self._validated and finished >= self.cooldown
                         and finished + .008 <= self.window.deadline(finished) and self._ready())
            self._stream_ready = None
            if stream_ready is not None:
                self.probe_frames += 1
            self.count+=1
            try:self.publish(False,self.clock(),allow_window=allow)
            except OSError:self.cooldown=self.clock()+60
            # After the primary reply: the existing bounded SSD journal and USB
            # diagnostic exporter retain scheduling faults across reboots.
            if not held:
                logging.getLogger('carrot.sidevision.gpu').warning('optional GPU lock timeout: primary wait %.2f ms; observation paused for 60 s',self.last_wait*1000)
            elif self.last_wait>.002:
                logging.getLogger('carrot.sidevision.gpu').warning('early primary GPU request waited %.2f ms; observation paused for 1 s',self.last_wait*1000)


def _window_notifications(directory):
    """Wake the optional worker on atomic state replacement on Linux."""
    import ctypes
    fd = -1
    try:
        libc = ctypes.CDLL(None)
        fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if fd >= 0:
            # The primary publishes its state via os.replace in this directory.
            if libc.inotify_add_watch(fd, os.fsencode(directory), 0x80) >= 0:  # IN_MOVED_TO
                return fd
            os.close(fd)
    except (AttributeError, OSError):
        if fd >= 0:
            os.close(fd)
    return None


class OptionalSchedule:
    def __init__(self, directory, clock=time.monotonic, identity='offroad-test'):
        import fcntl
        self.fcntl=fcntl
        self.directory=Path(directory)
        self.clock=clock
        self.identity=identity
        self.lock=os.open(self.directory/'sidevision-priority.lock',os.O_RDWR|os.O_NOFOLLOW)
        self.state=self.directory/'sidevision-window.json'
        self.records=deque(maxlen=4096)
        self._decoded = (None, None)
        self.frame_deadline=None
        self.pending_input=None
        self.notification=_window_notifications(self.directory)

    def _wait_for_state(self, remaining):
        # A notification is only a wakeup. Always recheck the owner's state,
        # identity, lock and remaining budget. Keep a bounded fallback for a
        # replaced runtime directory or an unavailable notification API.
        if remaining<=0:return
        fds = [fd for fd in (self.notification, self.pending_input) if fd is not None]
        if fds:
            try:
                delay = .005 if self.notification is not None else .001
                ready = select.select(fds, [], [], min(delay, remaining))[0]
                if self.pending_input is not None and self.pending_input in ready:
                    # SHUT_WR on this individual request is a cancellation
                    # hint only. No new frame bytes are accepted on this socket.
                    raise FrameSuperseded('Newer camera frame ready before first GPU job')
                if self.notification in ready:
                    os.read(self.notification,4096)
                return
            except (OSError,ValueError):
                if self.notification is not None:
                    os.close(self.notification)
                    self.notification=None
                self.pending_input=None
        time.sleep(min(.001,remaining))

    def read_state(self):
        try:
            # Atomic replacement gives us one immutable, bounded record.
            # Read it afresh on both sides of the lock with no buffered I/O.
            fd = os.open(self.state, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                raw = os.read(fd,4097)
            finally:
                os.close(fd)
            if len(raw)>4096:return {}
            # JS-62: even a few dozen microseconds can decide the second
            # grant. Reuse JSON decoding only after a complete byte match.
            # Every call still opens the path anew and checks owner liveness.
            previous, value = self._decoded
            if raw != previous:
                value = json.loads(raw)
            if not isinstance(value,dict) or value.get('schedule_id')!=self.identity:return {}
            if raw != previous:
                self._decoded = raw, value
            os.kill(value['owner_pid'],0)
            # Neither the worker nor a concurrent status poll may mutate the
            # stored record. The published schema has one non-scalar field.
            result = value.copy()
            if isinstance(result.get('lock_identity'),list):
                result['lock_identity'] = result['lock_identity'].copy()
            return result
        except (OSError,ValueError,KeyError,TypeError):return {}

    def snapshot(self):
        value=self.read_state()
        if not value:return {}
        lock_stat = os.fstat(self.lock)
        if value.get('lock_identity')!=[lock_stat.st_dev,lock_stat.st_ino]:
            # Only the CUDA worker calls snapshot; the status thread never
            # closes/reopens a descriptor while that worker holds a lease.
            try:fresh=os.open(self.directory/'sidevision-priority.lock',os.O_RDWR|os.O_NOFOLLOW)
            except OSError:return {}
            os.close(self.lock);self.lock=fresh
            if self.notification is not None:
                os.close(self.notification)
                self.notification=_window_notifications(self.directory)
            return {}
        return value

    def available(self):
        state=self.read_state()
        try:return state['enabled'] is True and 0<=self.clock()-state['updated']<2.5
        except (KeyError,TypeError):return False

    def prepare_idle(self, operation):
        """Caller must freshly confirm offroad; never cold-load during driving."""
        state=self.snapshot()
        if not state or state.get('busy') is not False or state.get('reply_pending') or self.clock()-state['updated']<.5:
            raise GpuDeferred('Primary has not been idle for preparation')
        try:self.fcntl.flock(self.lock,self.fcntl.LOCK_EX|self.fcntl.LOCK_NB)
        except BlockingIOError:raise GpuDeferred('Primary owns GPU during preparation')
        held=self.lock
        try:
            current=self.snapshot()
            if (self.lock!=held or current.get('generation')!=state.get('generation')
                    or current.get('busy') is not False or current.get('reply_pending')):
                raise GpuDeferred('Primary changed during preparation')
            return operation()
        finally:
            if self.lock==held:self.fcntl.flock(held,self.fcntl.LOCK_UN)

    def run(self, operation, budget, timeout=.15, *, on_wait=None):
        return self.run_first(operation, budget, None, timeout=timeout, on_wait=on_wait)[1]

    def run_first(self, operation, budget, alternate, timeout=.15, *, on_wait=None):
        """Pick one prepared job, never share a lease between engines."""
        start=self.clock()
        # Both engines must finish on the same image. The second request
        # gets the remaining camera time, never another full frame lease.
        # Independently acquire and recheck the primary lock for each job.
        until=start+timeout
        if self.frame_deadline is not None:
            reserve=budget+(alternate[1] if alternate else 0.)
            until=min(until,self.frame_deadline-reserve)
        initial = None
        while self.clock()<until:
            # On a retry start any deferred CPU work outside the priority lock.
            if initial is not None and on_wait is not None:
                on_wait()
                on_wait = None
            state=self.snapshot()
            now=self.clock()
            if now>=until:break
            if initial is None:
                initial = {}
                if state.get('enabled') is True and type(state.get('busy')) is bool:
                    initial['first_busy'] = int(state['busy'])
                    if not state['busy'] and type(state.get('deadline')) in (int,float):
                        initial['first_window_ms'] = max(0., (state['deadline']-now)*1000)
            shorter=False
            if not admissible(state,now,budget):
                if not alternate or not admissible(state,now,alternate[1]):
                    if on_wait is not None:
                        continue
                    self._wait_for_state(until-self.clock())
                    continue
                if not alternate[2]():
                    # A CPU helper may still be writing the detector input.
                    # Never join that future under the primary lock.
                    self._wait_for_state(min(.0005, until-self.clock()))
                    continue
                shorter=True
            # The first read can leave just over 10 ms. Lock acquisition
            # and the mandatory second read may consume the difference. Take
            # the readiness snapshot here, never call helper code under lock.
            ready = shorter or (alternate is not None and alternate[1] < budget
                                and state['deadline']-now < budget+.002 and alternate[2]())
            cost = alternate[1] if shorter else budget
            if self.clock()>=until or not admissible(state,self.clock(),cost):
                continue
            try:self.fcntl.flock(self.lock,self.fcntl.LOCK_EX|self.fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(max(0.,min(.001,until-self.clock())))
                continue
            held=self.lock
            try:
                # Primary publishes busy before requesting this lock.
                current=self.snapshot()
                now=self.clock()
                if self.lock!=held or now>=until or current.get('generation') != state.get('generation'):continue
                if not admissible(current,now,cost):
                    if not ready or not admissible(current,now,alternate[1]):continue
                    shorter = True
                job = alternate[0] if shorter else operation
                # From this point the pair owns one immutable exposure.
                # Never interrupt between road and detector, in either order.
                self.pending_input=None
                result=job()
                elapsed = self.clock()-now
                record = dict(initial, wait_ms=(now-start)*1000, run_ms=elapsed*1000,
                              window_ms=(current['deadline']-now)*1000)
                if type(current.get('reply_pending')) is bool:
                    record['in_reply'] = int(current['reply_pending'])
                opened = current.get('opened', current['updated'])
                if type(opened) in (int,float) and 0 <= now-opened < .1:
                    record['grant_lag_ms'] = (now-opened)*1000
                if type(current.get('reply_ms')) in (int,float) and 0 <= current['reply_ms'] < 1000:
                    record['reply_ms'] = current['reply_ms']
                self.records.append(record)
                return shorter,result
            finally:
                if self.lock==held:self.fcntl.flock(held,self.fcntl.LOCK_UN)
        raise GpuDeferred('No primary idle window before the optional frame deadline')

    def close(self):
        if self.notification is not None:
            os.close(self.notification)
            self.notification=None
        os.close(self.lock)
