from types import SimpleNamespace

import pytest

from openpilot.selfdrive.modeld.camera_gap import CameraGapTrace
from openpilot.selfdrive.modeld.camera_sync import MainLookahead, receive_camera_pair
from openpilot.selfdrive.modeld.tests.test_camera_sync import Camera


def test_recorded_camera_pair_is_complete_if_both_frames_reach_the_reader():
  # Owner N16 drive: both camera states contain frame 18031. Its 11 us skew
  # is within the existing 20 ms rule; do not relax that rule to hide the gap.
  main = [(18030, 13129977409028), (18031, 13130030963101), (18032, 13130077419154)]
  wide = [(18030, 13129977419861), (18031, 13130030974403), (18032, 13130077430352)]
  for traced in (False, True):
    a, b = Camera(main), Camera(wide)
    ids = [receive_camera_pair(a, b, trace=[] if traced else None)[1].frame_id for _ in range(3)]
    assert ids == [18030, 18031, 18032]


def test_trace_distinguishes_queue_gap_from_pair_resync(monkeypatch):
  calls = []
  clock = [10.]
  monkeypatch.setattr('openpilot.selfdrive.modeld.camera_gap.time.monotonic', lambda: clock[0])
  recorder = CameraGapTrace(lambda *a, **kw: calls.append(kw))
  main = Camera([(1, 50_000_000), (3, 150_000_000)])
  wide = Camera([(1, 50_000_000), (2, 100_000_000), (3, 150_000_000)])
  assert recorder.receive(main, wide)[1].frame_id == 1
  recorder.record(1, 0, 'JoiningModel', loop=50.)
  assert not calls
  assert recorder.receive(main, wide)[1].frame_id == 3
  recorder.record(3, 1, 'JoiningModel', loop=80.)
  assert len(calls) == 1
  row = calls[0]
  assert row['previous']['frame_id'] == 1 and row['previous']['timings_ms']['loop'] == 50.
  assert [(v['camera'], v['frame_id']) for v in row['current']['received']] == [('main', 3), ('extra', 2), ('extra', 3)]
  for frame in range(4, 100):
    recorder.record(frame, 1, 'JoiningModel', loop=80.)
  assert len(calls) == 1 and recorder.previous['frame_id'] == 99
  clock[0] += 1
  recorder.record(100, 1, 'JoiningModel', loop=80.)
  assert len(calls) == 2 and calls[-1]['previous']['frame_id'] == 99


def test_trace_is_bounded_and_logging_failure_cannot_stop_inference():
  def fail(*args, **kwargs):
    raise OSError('logger unavailable')
  recorder = CameraGapTrace(fail)
  main = Camera((i, i * 100_000_000) for i in range(100))
  wide = Camera((i, i * 100_000_000 + 50_000_000) for i in range(100))
  assert recorder.receive(main, wide) is None
  assert len(recorder.received) <= 12
  recorder.record(20, 1, 'JoiningModel', loop=100.)
  assert recorder.previous['frame_id'] == 20


class Latest:
  def __init__(self, clock, frames):
    self.clock = clock
    self.frames = list(frames)
    self.polls = 0

  def recv(self, timeout_ms=100):
    assert timeout_ms in (0, 100)
    self.polls += int(timeout_ms == 0)
    latest = None
    while self.frames and self.frames[0][0] <= self.clock[0]:
      _, self.frame_id, self.timestamp_sof = self.frames.pop(0)
      self.timestamp_eof = self.timestamp_sof + 1_000_000
      latest = SimpleNamespace(frame_id=self.frame_id)
    return latest


def ns(ms):
  return 1_000_000_000 + round(ms * 1e6)


@pytest.mark.parametrize('present,expected', [(True, 1291), (False, 1292)])
def test_overrun_poll_before_postprocessing(monkeypatch, present, expected):
  # An initially fresh call took 95 ms. A second exposure arrived during
  # postprocessing, before the next ordinary receive on the main stream.
  clock = [ns(99.683)]
  monkeypatch.setattr('openpilot.selfdrive.modeld.camera_sync.time.monotonic_ns', lambda: clock[0])
  frames = [(ns(55.073), 1291, ns(48.982)), (ns(102.359), 1292, ns(99.012))]
  main = Latest(clock, frames if present else frames[1:])
  wide = Camera([(i, sof - 10_000) for _, i, sof in frames])
  ahead = MainLookahead(main)
  ahead.poll()
  clock[0] = ns(103.126)
  previous = SimpleNamespace(frame_id=1290, timestamp_sof=ns(-1), timestamp_eof=ns(0))
  _, a, _, b = receive_camera_pair(main, wide, reserved=ahead.take(previous))
  assert a.frame_id == b.frame_id == expected
  assert main.polls == 1 and ahead.pending is None
  assert receive_camera_pair(Latest(clock, frames), Camera([(i, sof) for _, i, sof in frames]))[1].frame_id == 1292


@pytest.mark.parametrize('prev,eof,arrival,next_eof,next_arrival,start,done,finish', [
  (143442, 39.700, 50.135, 92.452, 88.699, 43.501, 87.975, 93.838),
  (143516, 50.024, 53.266, 103.604, 103.000, 50.150, 103.428, 108.402),
  (143556, 51.983, 52.932, 99.920, 102.829, 52.896, 98.948, 103.512),
  (143935, 48.339, 58.061, 102.846, 105.633, 57.667, 102.417, 106.973),
])
def test_n16_late_loop_single_successor(monkeypatch, prev, eof, arrival, next_eof, next_arrival, start, done, finish):
  # Replay four gap windows. CameraState is an arrival proxy. USB dispatch
  # is modeled at +4 ms and reply at the recorded end of inference.
  clock = [ns(finish)]
  monkeypatch.setattr('openpilot.selfdrive.modeld.camera_sync.time.monotonic_ns', lambda: clock[0])
  times = [(ns(arrival), prev+1, ns(eof-1)), (ns(next_arrival), prev+2, ns(next_eof-1))]
  wide_frames = [(fid, stamp+10_000) for _, fid, stamp in times]
  assert receive_camera_pair(Latest(clock, times), Camera(wide_frames))[1].frame_id == prev+2
  main, wide = Latest(clock, times), Camera(wide_frames)
  ahead = MainLookahead(main)
  for t in (start+4, done):
    clock[0] = ns(t)
    ahead.poll()
  clock[0] = ns(finish)
  previous = SimpleNamespace(frame_id=prev, timestamp_sof=ns(-1), timestamp_eof=ns(0))
  trace = []
  reserved = ahead.take(previous)
  assert reserved is not None and ahead.take(previous) is None
  _, a, _, b = receive_camera_pair(main, wide, trace=trace, reserved=reserved)
  assert a.frame_id == b.frame_id == prev+1 and a.timestamp_eof == ns(eof)
  assert trace[0]['lookahead']
  assert receive_camera_pair(main, wide)[1].frame_id == prev+2


@pytest.mark.parametrize('arrival,reply,take,eof', [
  (52.389, 52.729, 57.327, 61.001),  # The exposure arrives before the reply and its estimated EOF.
  (41., 43., 47., 50.),
])
def test_noo_v8_mode2_early_reply_leaves_successor_for_normal_receive(monkeypatch, arrival, reply, take, eof):
  from functools import partial
  from openpilot.selfdrive.modeld import camera_sync
  from openpilot.selfdrive.modeld.jetlink import link

  clock = [ns(17.)]
  timer = SimpleNamespace(monotonic=lambda: clock[0] * 1e-9, monotonic_ns=lambda: clock[0])
  monkeypatch.setattr(camera_sync, 'time', timer)
  monkeypatch.setattr(link, 'time', timer)

  def ready(read, write, errors, delay):
    assert clock[0] + round(delay * 1e9) == ns(75)
    clock[0] = ns(reply)
    return read, [], []

  monkeypatch.setattr(link, 'select', SimpleNamespace(select=ready))
  frames = [(ns(arrival), 101, ns(eof - 1)), (ns(103.5), 102, ns(99))]
  main = Latest(clock, frames)
  wide = Camera([(fid, sof) for _, fid, sof in frames])
  ahead = MainLookahead(main)
  poll = partial(ahead.poll, retry_at=ns(75) * 1e-9, defer_until_retry=True)
  link.poll_during_reply(object(), ns(167) * 1e-9, poll)
  assert clock[0] == ns(reply)
  poll()  # JoiningModel also polls when the reply arrives, before parsing it.
  assert main.polls == 0 and ahead.pending is None
  clock[0] = ns(take)
  prev = SimpleNamespace(frame_id=100, timestamp_sof=ns(-1), timestamp_eof=ns(0))
  _, a, _, b = receive_camera_pair(main, wide, reserved=ahead.take(prev))
  assert a.frame_id == b.frame_id == prev.frame_id + 1
  assert a.timestamp_eof == ns(eof) > clock[0]
  clock[0] = ns(104)
  assert receive_camera_pair(main, wide)[1].frame_id == 102


@pytest.mark.parametrize('noo_v8', [False, True])
@pytest.mark.parametrize('present,finish,expected', [(True, 108.758, 661), (False, 108.758, 662), (True, 120.891, 662)])
def test_mode2_retry_preserves_only_a_fresh_successor(monkeypatch, present, finish, expected, noo_v8):
  from functools import partial
  from openpilot.selfdrive.modeld.jetlink import link

  # During a 20 Hz replay an early send missed the successor. The reply
  # arrived after the following frame, too late for a normal conflated read.
  clock = [ns(34.)]
  frames = [(ns(53.5), 661, ns(49)), (ns(103.5), 662, ns(99))][int(not present):]
  main = Latest(clock, frames)
  wide = Camera([(fid, sof) for _, fid, sof in frames])
  ahead = MainLookahead(main)

  def wait(read, write, errors, delay):
    clock[0] += round(delay * 1e9)
    assert clock[0] == ns(75)
    return [], [], []

  monkeypatch.setattr(link, 'select', SimpleNamespace(select=wait))
  timer = SimpleNamespace(monotonic=lambda: clock[0] * 1e-9, monotonic_ns=lambda: clock[0])
  monkeypatch.setattr(link, 'time', timer)
  monkeypatch.setattr('openpilot.selfdrive.modeld.camera_sync.time', timer)
  poll = partial(ahead.poll, retry_at=ns(75) * 1e-9, defer_until_retry=noo_v8)
  link.poll_during_reply(object(), ns(184) * 1e-9, poll)
  assert main.polls == (1 if noo_v8 else 2)
  clock[0] = ns(finish)
  poll()
  prev = SimpleNamespace(frame_id=660, timestamp_sof=ns(-1), timestamp_eof=ns(0))
  _, a, _, b = receive_camera_pair(main, wide, reserved=ahead.take(prev))
  assert a.frame_id == b.frame_id == expected
  assert a.timestamp_eof == ns(50 if expected == 661 else 100)
  assert ahead.pending is None


@pytest.mark.parametrize('fault', ['old', 'late', 'overwrite', 'repeated', 'backwards', 'future', 'fallback'])
def test_lookahead_drops_unusable_slot(monkeypatch, fault):
  clock = [ns(45)]
  monkeypatch.setattr('openpilot.selfdrive.modeld.camera_sync.time.monotonic_ns', lambda: clock[0])
  main = Latest(clock, [(ns(44), 7, ns(39))])
  ahead = MainLookahead(main)
  ahead.poll()
  ahead.poll()
  assert main.polls == 1
  buf, _, _ = ahead.pending
  previous = SimpleNamespace(frame_id=6, timestamp_sof=ns(0), timestamp_eof=ns(1))
  if fault == 'old':
    clock[0] = ns(100.001)
    ahead.pending = buf, ahead.pending[1], ns(70)
  elif fault == 'late':
    clock[0] = ns(105.001)
    ahead.pending[1].timestamp_eof = ns(46)
  elif fault == 'overwrite':
    buf.frame_id += 1
  elif fault == 'repeated':
    previous.frame_id = 7
  elif fault == 'backwards':
    previous.timestamp_sof = ns(41)
  elif fault == 'future':
    ahead.pending[1].timestamp_eof = ns(46)
  else:
    previous = None
  assert ahead.take(previous) is None and ahead.pending is None


@pytest.mark.parametrize('fault', ['missing', 'wide_ahead', 'expired_while_pairing'])
def test_lookahead_does_not_hide_actual_gap_or_mispair(monkeypatch, fault):
  clock = [ns(50)]
  monkeypatch.setattr('openpilot.selfdrive.modeld.camera_sync.time.monotonic_ns', lambda: clock[0])
  frames = [(ns(50), 8, ns(49)), (ns(100), 9, ns(99))]
  main = Latest(clock, frames)
  ahead = MainLookahead(main)
  ahead.poll()
  previous = SimpleNamespace(frame_id=6, timestamp_sof=ns(-50), timestamp_eof=ns(-49))
  reserved = ahead.take(previous)
  assert reserved is not None
  if fault == 'expired_while_pairing':
    clock[0] = ns(111)
    assert receive_camera_pair(main, Camera([(8, ns(49))]), reserved=reserved) is None
    return
  expected = 9 if fault == 'wide_ahead' else 8
  clock[0] = ns(100)
  wide = Camera([(expected, ns(99 if expected == 9 else 49))])
  _, a, _, b = receive_camera_pair(main, wide, reserved=reserved)
  assert a.frame_id == b.frame_id == expected
  assert a.frame_id - previous.frame_id - 1 > 0


@pytest.mark.parametrize('exception', [BlockingIOError, InterruptedError, TimeoutError])
def test_transient_nonblocking_poll_does_not_replace_required_receive(exception):
  class Pending:
    def recv(self, wait=100):
      if wait == 0:
        raise exception
      raise ConnectionError('required receive failed')

  main = Pending()
  lookahead = MainLookahead(main)
  lookahead.poll()
  assert lookahead.take(None) is None
  with pytest.raises(ConnectionError, match='required receive failed'):
    receive_camera_pair(main)


def test_only_current_buffer_is_eligible_at_age_boundary(monkeypatch):
  clock = [ns(45)]
  monkeypatch.setattr('openpilot.selfdrive.modeld.camera_sync.time.monotonic_ns', lambda: clock[0])
  lookahead = MainLookahead(Latest(clock, [(ns(44), 7, ns(39))]))
  lookahead.poll()
  previous = SimpleNamespace(frame_id=6, timestamp_sof=ns(0), timestamp_eof=ns(1))
  clock[0] = ns(100)
  reserved = lookahead.take(previous)
  assert reserved is not None
  assert lookahead.take(previous) is None
