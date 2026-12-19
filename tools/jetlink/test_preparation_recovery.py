"""Keep one local warp build during a transient reconnect. Always require a fresh join."""
from concurrent.futures import Future
from types import SimpleNamespace as NS

import pytest

from openpilot.selfdrive.modeld.jetlink import model
from test_hotplug_resources import joining_model


def adapter(monkeypatch, tmp_path):
  m = joining_model(monkeypatch)
  m.warp = None
  m.phase_enabled = False
  closed = []
  m.preparation = NS(future=Future(), cache_status='disabled', close=lambda: closed.append(True))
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


@pytest.mark.parametrize('stage', ['connecting', 'loading'])
def test_paired_observer_overlaps_only_local_compile(monkeypatch, tmp_path, stage):
  m, closed = adapter(monkeypatch, tmp_path)
  m.preparation = None
  pending = NS(future=Future(), cache_status='rebuilt', close=lambda: closed.append(True))
  starts, installs, requests = [], [], []
  monkeypatch.setattr(model, 'WarpPreparation', lambda *a, **kw: starts.append(a) or pending)
  monkeypatch.setattr(model, 'Warp', lambda *a, **kw: installs.append(kw['prepared']) or object())
  monkeypatch.setattr(model, 'ClientConnection', lambda: requests.append(True) or NS(future=Future()))
  update(monkeypatch, m, stage)
  assert m.run({}, {}, {}, False) == 'local' and not starts
  m.paired_observer = True
  update(monkeypatch, m, stage)
  m.small_runs = 2
  assert m.run({}, {}, {}, False) == 'local' and not starts
  m.join_allowed = False
  assert m.run({}, {}, {}, False) == 'local' and not starts
  m.join_allowed = True
  assert m.run({}, {}, {}, False) == 'local'
  assert starts == [m.warp_size]
  pending.future.set_result((b'validated', 30.959))
  for state in (stage, 'unavailable', 'loading', 'ready'):
    update(monkeypatch, m, state)
    if state == 'ready':
      m.join_allowed = False
    assert m.run({}, {}, {}, False) == 'local'
    assert not installs and not requests and not closed and not m.active
  update(monkeypatch, m, 'ready')
  assert m.run({}, {}, {}, False) == 'local'
  assert installs == [b'validated'] and requests == [True] and len(starts) == 1


@pytest.mark.parametrize('state', ['waiting', 'blocked', 'unavailable'])
def test_preparation_grace_never_authorizes_work_or_survives_detach(monkeypatch, tmp_path, state):
  m, closed = adapter(monkeypatch, tmp_path)
  m.paired_observer = True
  update(monkeypatch, m, 'connecting')
  if state == 'unavailable':
    m.compile_until = model.time.monotonic() - .01
  update(monkeypatch, m, state)
  assert m.run({}, {}, {}, False) == 'local'
  assert closed == [True] and not m.preparation and not m.connection and not m.active
  assert m.run({}, {}, {}, False) == 'local'


@pytest.mark.parametrize('paired,state,expected', [
  (True, 'waiting', False), (True, 'unavailable', False), (True, 'blocked', False),
  (True, 'connecting', True), (True, 'loading', True), (False, 'waiting', True),
])
def test_parked_cache_does_not_bypass_paired_handshake(monkeypatch, tmp_path, paired, state, expected):
  m, closed = adapter(monkeypatch, tmp_path)
  m.warp_cache_enabled = True
  m.paired_observer = paired
  worker, m.preparation = m.preparation, None
  starts = []
  monkeypatch.setattr(model, 'WarpPreparation', lambda *a, **kw: starts.append(kw) or worker)
  monkeypatch.setenv('JETLINK_WARP_EARLY', '1')
  monkeypatch.setattr(model, 'state', lambda: {'state': state})

  class Parked(dict):
    recv_time = {}
    valid = alive = dict.fromkeys(['carState', 'selfdriveState', 'carControl'], True)

  sm = Parked(carState=NS(gearShifter='park', standstill=True, vEgo=0.),
              carControl=NS(enabled=False, latActive=False, longActive=False),
              selfdriveState=NS(enabled=False, active=False))
  m.update(sm, NS())
  assert m.run({}, {}, {}, False) == 'local'
  assert bool(starts) is expected and m.prewarming is (not paired)
  assert m.warp is m.connection is m.client is None
  if paired and expected:
    m.next_status = 0
    monkeypatch.setattr(model, 'state', lambda: {'state': 'waiting'})
    m.update(sm, NS())
    assert m.run({}, {}, {}, False) == 'local'
    assert closed == [True] and m.preparation is None and len(starts) == 1
