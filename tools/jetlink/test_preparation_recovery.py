"""Replay the N16 cold compile, USB re-enumeration and parked retry paths."""
from concurrent.futures import Future
import sys
from types import SimpleNamespace as NS

import pytest

from openpilot.selfdrive.modeld.jetlink import daemon, model, prepare, startup
from test_hotplug_resources import joining_model


@pytest.mark.parametrize('raw,elapsed,wait', [
  ('2656829477 11191054181 5169', 14., 11.191054181),
  ('1242258015 5775675779 2367', 7.1, 5.775675779),
  ('0 0 0', 62., 0.), ('-1 123 5', 62., 0.), ('12 -1 4', 62., 0.),
  ('1000 70000000000 42', 60., 0.), ('invalid', 61., 0.), ('', 61., 0.), (None, 61., 0.),
])
def test_main_thread_scheduler_accounting(monkeypatch, raw, elapsed, wait):
  def read():
    if raw is None:
      raise FileNotFoundError
    return raw

  def path(p):
    assert p == '/proc/60232/schedstat'
    return NS(read_text=read)

  monkeypatch.setattr(prepare, 'Path', path)
  assert prepare.runqueue_wait(NS(pid=60232), elapsed) == pytest.approx(wait)


def supervise(monkeypatch, tmp_path, samples, finished, *, cancel=False):
  now = [0.]
  waited = [0.]
  stopped = []
  clock = iter(samples)

  def tick(dt):
    assert dt == .05
    now[0], waited[0] = next(clock)
    return cancel and now[0] > 61.

  class Worker:
    returncode = None
    pid = 42
    def poll(self):
      if self.returncode is None and now[0] >= finished:
        self.returncode = 0
      return self.returncode

    def kill(self):
      self.returncode = -9
      stopped.append('kill')

    def wait(self):
      stopped.append('reap')

  worker = Worker()
  monkeypatch.setattr(prepare, 'time', NS(monotonic=lambda: now[0]))
  monkeypatch.setattr(prepare.subprocess, 'Popen', lambda *args, **kw: worker)
  monkeypatch.setattr(prepare, 'runqueue_wait', lambda proc, elapsed: waited[0])
  with (tmp_path / 'worker.log').open('w+b') as log:
    try:
      prepare.run_preparation(['worker'], tmp_path, {}, log, NS(wait=tick, is_set=lambda: False), 0.)
    finally:
      assert stopped == ([] if worker.returncode == 0 else ['kill', 'reap'])


def test_cpu_starved_compile_can_finish_without_higher_priority(monkeypatch, tmp_path):
  supervise(monkeypatch, tmp_path, [(14., 11.19), (60.1, 48.), (109., 87.), (136., 108.)], 136.)


@pytest.mark.parametrize('samples', [
  [(60.01, 0.)],  # no accounting or only GPU/I/O stall
  [(60.01, 48.), (108.1, 48.)],  # stale sample cannot be credited twice
  [(60.01, 48.), (109., 87.), (148., 126.), (180.1, 157.)],  # hard wall cap
])
def test_stalls_have_a_single_deadline(monkeypatch, tmp_path, samples):
  with pytest.raises(TimeoutError, match='preparation timed out'):
    supervise(monkeypatch, tmp_path, samples, 200.)


def test_cancellation_still_reaps_worker_during_extension(monkeypatch, tmp_path):
  with pytest.raises(InterruptedError):
    supervise(monkeypatch, tmp_path, [(60.1, 48.), (61.1, 49.)], 150., cancel=True)


def adapter(monkeypatch, tmp_path):
  m = joining_model(monkeypatch)
  m.warp = None
  m.phase_enabled = False
  closed = []
  m.preparation = NS(future=Future(), close=lambda: closed.append(True))
  monkeypatch.setattr(model, 'MODEL_STATUS', tmp_path/'model.json')
  monkeypatch.setattr(model, 'may_join', lambda *args: True)
  monkeypatch.setattr(model, 'WarpPreparation', lambda *a: pytest.fail('restarted compile'))
  return m, closed


def update(monkeypatch, m, state):
  m.next_status = 0
  monkeypatch.setattr(model, 'state', lambda: {'state': state})
  class Messages:
    recv_time = {}
    valid = alive = dict.fromkeys(['carState', 'selfdriveState', 'carControl'], True)
    def __getitem__(self, key):
      return object()
  m.update(Messages(), NS())


def test_interrupted_session_keeps_only_local_compile_and_rechecks_join(monkeypatch, tmp_path):
  m, closed = adapter(monkeypatch, tmp_path)
  pending = m.preparation
  installed = []
  def install(*args, prepared, **kw):
    installed.append(prepared)
    return object()
  monkeypatch.setattr(model, 'Warp', install)
  monkeypatch.setattr(model, 'ClientConnection', lambda: NS(future=Future()))
  for state in ('retrying', 'connecting', 'loading', 'ready', 'retrying', 'connecting', 'loading'):
    update(monkeypatch, m, state)
    if state == 'ready':
      pending.future.set_result((b'validated', 94.))
      m.join_allowed = False
    assert m.run({}, {}, {}, False) == 'local'
    assert not installed and not closed and not m.active and m.client is None and m.connection is None
    assert m.preparation is pending
  update(monkeypatch, m, 'ready')
  assert m.run({}, {}, {}, False) == 'local'
  assert installed == [b'validated'] and m.connection and m.client is None and not m.active


@pytest.mark.parametrize('state', ['waiting', 'unavailable', 'blocked', 'stopped', 'incompatible', 'updating', 'auxiliary'])
def test_absence_and_unknown_status_still_cancel(monkeypatch, tmp_path, state):
  m, closed = adapter(monkeypatch, tmp_path)
  update(monkeypatch, m, state)
  assert m.run({}, {}, {}, False) == 'local'
  assert closed == [True] and not m.preparation and not m.active and not m.client


@pytest.mark.parametrize('offroad,onroad,permitted', [
  (True, False, True), (True, True, False), (False, False, False), (False, True, False),
  (None, False, False), (True, None, False), ('1', '0', False),
])
def test_rebind_requires_unambiguous_offroad(monkeypatch, offroad, onroad, permitted):
  values = {'IsOffroad': offroad, 'IsOnroad': onroad}
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', NS(Params=lambda: values))
  assert daemon.parked_for_usb_retry() is permitted


def test_recover_once_after_established_jetson_then_default_and_offroad():
  retry = startup.ParkedUsbRetry()
  owner = NS(_udc_state=lambda: 'default')
  def due(now, parked):
    return retry.due(owner, now=now, tcp_seen=False, parked=lambda: parked)
  assert not due(0., True) and not due(90., True)
  retry.had_jetson = True
  assert not due(100., False) and not due(129.9, True) and not due(420., False)
  assert due(421., True)
  retry.begin_selection()
  assert not due(500., True) and not due(1000., True)


@pytest.mark.parametrize('state', ['configured', 'suspended', 'addressed', 'not attached', None])
def test_usb_selection_never_interrupts_other_controller_states_or_tcp(state):
  retry = startup.ParkedUsbRetry()
  retry.had_jetson = True
  owner = NS(_udc_state=lambda: state)
  for t in (1., 32., 400.):
    assert not retry.due(owner, now=t, tcp_seen=False, parked=lambda: True)
  owner._udc_state = lambda: 'default'
  for t in (401., 440.):
    assert not retry.due(owner, now=t, tcp_seen=True, parked=lambda: True)
  assert not retry.due(owner, now=441., tcp_seen=False, parked=lambda: True)
  owner._udc_state = iter(('default', 'configured')).__next__
  assert not retry.due(owner, now=480., tcp_seen=False, parked=lambda: True)
  assert not retry.consumed


@pytest.mark.parametrize('unsafe', [False, True])
def test_stalled_auto_uses_existing_owner_cleanup_before_rebinding(monkeypatch, tmp_path, unsafe):
  from pathlib import Path

  events = []
  ticks = [0.]
  retry = startup.ParkedUsbRetry()
  retry.had_jetson = True
  udc = tmp_path/'udc'
  (udc/'usb').mkdir(parents=True)
  owner = NS(bound_udc='usb', _configured=lambda: False, _udc_state=lambda: 'default',
             close=lambda: events.append('release'))
  def close_network():
    events.append('network')
    if unsafe:
      raise RuntimeError('cleanup failed')

  def accept(timeout):
    ticks[0] += timeout
    if ticks[0] > 60.:
      pytest.fail('waiting forever')
    raise daemon.LinkTimeout('no dial')

  def bind(mode):
    events.append('bind')
    if events.count('bind') > 1:
      raise KeyboardInterrupt

  def publish(state, **kw):
    if state == 'blocked':
      events.append('blocked')
      raise KeyboardInterrupt

  for name in ('SESSION_DETACHED', 'SESSION_MODE', 'ACTIVE_UDC', 'TRANSPORT_MODE', 'EXTERNAL'):
    monkeypatch.setattr(daemon, name, getattr(daemon, name))
  monkeypatch.setattr(daemon, 'Path', lambda name: udc if name == '/sys/class/udc' else Path(name))
  monkeypatch.setattr(daemon, 'SOCKET', tmp_path/'local.sock')
  def noop(*a, **kw):
    pass

  listener = NS(bind=noop, listen=noop, settimeout=noop, close=noop)
  monkeypatch.setattr(daemon, 'open', noop, raising=False)
  monkeypatch.setattr(daemon, 'os', NS(cpu_count=lambda: 4, SCHED_OTHER=0, sched_param=noop, sched_setscheduler=noop,
                                     sched_setaffinity=noop, chmod=noop))
  monkeypatch.setattr(daemon, 'fcntl', NS(LOCK_EX=2, LOCK_NB=4, flock=noop))
  monkeypatch.setattr(daemon, 'socket', NS(AF_UNIX=1, SOCK_STREAM=1, socket=lambda *a: listener))
  monkeypatch.setattr(daemon, 'gc', NS(disable=noop, freeze=noop, collect=noop))
  monkeypatch.setattr(daemon, 'time', NS(monotonic=lambda: ticks[0], sleep=lambda _: None))
  monkeypatch.setattr(daemon, 'hybrid_external', lambda: 'n16')
  monkeypatch.setattr(daemon, 'update_affinity', lambda: None)
  monkeypatch.setattr(daemon, 'UsbInputPower', lambda: NS(step=noop))
  monkeypatch.setattr(daemon, 'UsbCompletionPriority', lambda: NS(close=noop))
  monkeypatch.setattr(daemon, 'transport_mode', lambda: 'auto')
  monkeypatch.setattr(daemon, 'host_attached', lambda: True)
  monkeypatch.setattr(daemon, 'setup_gadget', bind)
  monkeypatch.setattr(daemon, 'CarrotTransport', lambda *a, **kw: owner)
  monkeypatch.setattr(daemon, 'MobileCable', lambda *_: NS(start=lambda: None, accept=accept, close=close_network, listener=object()))
  monkeypatch.setattr(daemon, 'ParkedUsbRetry', lambda: retry)
  monkeypatch.setattr(daemon, 'parked_for_usb_retry', lambda: ticks[0] >= 41.)
  monkeypatch.setattr(daemon, 'publish', publish)
  monkeypatch.setattr(daemon, 'JetlinkClient', lambda *a, **kw: pytest.fail('unconfigured bulk access'))
  with pytest.raises(KeyboardInterrupt):
    daemon.main()
  assert events == ['bind', 'network', 'release', 'blocked' if unsafe else 'bind']
  assert ticks[0] == 41. and retry.consumed
