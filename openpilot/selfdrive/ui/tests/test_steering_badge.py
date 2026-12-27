"""A turn comparison is visual information, never a control receipt."""
import os
import sys
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from openpilot.common.internal_identity import CD210, INTERNAL_BY_HASH
from openpilot.selfdrive.ui import steering_badge as badge

MS = badge.MS
NOW, BOOT = 5_000 * MS, 7_000 * MS


class Messages(dict):
  pass


@pytest.fixture
def live(monkeypatch):
  monkeypatch.setattr(badge, '_boot_id', lambda: 'boot')
  monkeypatch.setattr(badge, 'time', NS(monotonic_ns=lambda: NOW, CLOCK_BOOTTIME=1, clock_gettime_ns=lambda _: BOOT))
  cs = NS(latEnabled=True, leftBlinker=True, rightBlinker=False, steeringPressed=False, gasPressed=False, brakePressed=False, vEgo=5.)
  sm = Messages(carState=cs, carControl=NS(latActive=True), modelV2=NS(meta=NS(cutinModelSha256=CD210), frameId=100))
  sm.valid, sm.alive = dict.fromkeys(sm, True), dict.fromkeys(sm, True)
  sm.logMonoTime = dict.fromkeys(sm, NOW - 2 * MS)
  app = dict(schema=2, shift_um=90000, boot='boot', sent=False, frame=98, side=-1, mode=1,
             model='cd210', capture=BOOT - 125 * MS, decision=BOOT - 70 * MS)
  monkeypatch.setattr(badge, '_read', lambda _: app)
  return NS(sm=sm, started=True, started_time=1.), app


@pytest.mark.parametrize('mode', (1, -1))
@pytest.mark.parametrize('side,kph', ((-1, 60), (1, 40)))
@pytest.mark.parametrize('identity,model', INTERNAL_BY_HASH.items())
def test_matched_model(live, identity, model, mode, side, kph):
  ui, app = live
  cs = ui.sm['carState']
  cs.leftBlinker, cs.rightBlinker = side < 0, side > 0
  cs.vEgo = kph / 3.6
  ui.sm['modelV2'].meta.cutinModelSha256 = identity
  app.update(model=model, mode=mode, shift_um=mode * 90000, side=side)
  assert badge.current(ui, alert=False) == mode
  assert badge.current(ui, alert=True) is None
  cs.vEgo += .001
  assert badge.current(ui, alert=False) is None


@pytest.mark.parametrize('change', [
  dict(boot='other'), dict(sent=True), dict(schema=True), dict(side=1), dict(mode=True), dict(mode=0), dict(shift_um=0), dict(shift_um=-50000),
  dict(schema=1), dict(shift_um=150001), dict(mode=3),
  dict(frame=101), dict(frame=93), dict(frame=0), dict(model='scarab'), dict(model='other'),
  dict(capture=BOOT - 350 * MS), dict(capture=BOOT - 271 * MS), dict(decision=BOOT + 1),
  dict(decision=BOOT - 126 * MS), dict(capture=BOOT - 300 * MS, decision=BOOT - 285 * MS),
])
def test_invalid_or_stale(live, change):
  ui, app = live
  app.update(change)
  assert badge.current(ui, alert=False) is None


@pytest.mark.parametrize('key,value', [
  ('steeringPressed', True), ('brakePressed', True), ('gasPressed', True), ('latEnabled', False),
  ('leftBlinker', False), ('rightBlinker', True), ('vEgo', float('nan')),
])
def test_driver_and_indicator(live, key, value):
  ui, _ = live
  setattr(ui.sm['carState'], key, value)
  assert badge.current(ui, alert=False) is None


def test_cancel_and_restart(live):
  ui, _ = live
  ui.sm['carControl'].latActive = False
  assert badge.current(ui, alert=False) is None
  ui.sm['carControl'].latActive = True
  ui.started_time = 4.98
  assert badge.current(ui, alert=False) is None
  ui.started = False
  assert badge.current(ui, alert=False) is None


@pytest.mark.parametrize('service,ms', badge.LIMITS)
def test_old_logged_sample_or_dead_service(live, service, ms):
  ui, _ = live
  ui.sm.logMonoTime[service] = NOW - ms * MS - 1
  assert badge.current(ui, alert=False) is None
  ui.sm.logMonoTime[service] = NOW
  ui.sm.valid[service] = False
  assert badge.current(ui, alert=False) is None
  ui.sm.valid[service] = True
  ui.sm.alive[service] = False
  assert badge.current(ui, alert=False) is None


@pytest.mark.skipif(os.name != 'posix', reason='Linux private shared memory')
def test_private_read():
  with tempfile.TemporaryDirectory() as folder:
    tmp_path = Path(folder)
    path = tmp_path / 'sample'
    path.write_text('{}')
    path.chmod(0o600)
    assert badge._read(path) == {}
    path.chmod(0o644)
    with pytest.raises(ValueError):
      badge._read(path)
    path.chmod(0o600)
    path.write_text(' ' * 1025)
    with pytest.raises(ValueError):
      badge._read(path)
    link = tmp_path / 'link'
    link.symlink_to(path)
    with pytest.raises(OSError):
      badge._read(link)


@pytest.mark.parametrize('compact,w,h', [(False, 2160, 1080), (False, 1080, 1080), (True, 556, 360), (True, 510, 360), (True, 476, 240)])
@pytest.mark.parametrize('mode', (1, -1))
def test_unambiguous_label_stays_inside_camera(monkeypatch, compact, w, h, mode):
  rl = Mock()
  rl.Vector2 = lambda x, y: NS(x=x, y=y)
  rl.Rectangle = lambda x, y, width, height: NS(x=x, y=y, width=width, height=height)
  def measure(font, text, size):
    return NS(x=sum(.4 if ch in ' ·' else 1. for ch in text) * size, y=size)
  for key, value in (('pyray', rl), ('openpilot.system.ui.lib.application', Mock()),
                     ('openpilot.system.ui.lib.text_measure', NS(measure_text_cached=measure))):
    monkeypatch.setitem(sys.modules, key, value)
  rect = rl.Rectangle(42, 8, w, h)
  badge.draw(rect, None, compact=compact)
  rl.draw_rectangle_rounded.assert_not_called()
  badge.draw(rect, mode, compact=compact, min_top=310, top_free=False)
  box = rl.draw_rectangle_rounded.call_args.args[0]
  assert rect.x + (156 if compact else w / 2) <= box.x < box.x + box.width <= rect.x + w - (80 if compact else 0)
  assert rect.y + (90 if compact else 310) <= box.y < box.y + box.height <= rect.y + h
  assert [call.args[1] for call in rl.draw_text_ex.call_args_list] == ['모의 계산 · 조향 미반영', badge.LABELS[mode][0]]
  for call in rl.draw_text_ex.call_args_list:
    font, text, point, size = call.args[:4]
    assert box.x <= point.x and point.x + measure(font, text, size).x <= box.x + box.width
    assert box.y <= point.y and point.y + size <= box.y + box.height
