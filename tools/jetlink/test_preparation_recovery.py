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
