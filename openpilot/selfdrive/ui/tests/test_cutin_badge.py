import json
import sys
from types import SimpleNamespace as NS

import pytest

from openpilot.selfdrive.ui import cutin_badge as badge


@pytest.fixture
def screen(tmp_path, monkeypatch):
  path = tmp_path / 'hud.json'
  monkeypatch.setattr(badge, 'HUD', path)
  clock = NS(monotonic=lambda: 20., monotonic_ns=lambda: 20_000_000_000, CLOCK_BOOTTIME=1,
             clock_gettime_ns=lambda _: 30_000_000_000)
  monkeypatch.setattr(badge, 'time', clock)
  return path, NS(started=True, started_time=10.)


def test_original_holds_and_deceleration_priority(screen):
  path, ui = screen
  for approach, braking, expected in [
    (549_999_999, None, '끼어들기 접근'),
    (550_000_000, None, None),
    (0, 2_999_999_999, '끼어들기 감속'),
    (0, 3_000_000_000, '끼어들기 접근'),
    (None, 3_000_000_000, None),
    (-1, -1, None),
  ]:
    events = {key: 30_000_000_000 - age for key, age in [('approach', approach), ('braking', braking)] if age is not None}
    path.write_text(json.dumps(events))
    assert badge.current(ui, alert=False) == expected
    assert badge.current(ui, alert=True) is None


def test_hide_previous_drive_offroad_and_malformed_input(screen):
  path, ui = screen
  assert badge.current(ui, alert=False) is None
  for data in (b'{}', b'[1]', b'{"braking":true}', b'{"approach":', b'{"braking":30000000000}' + b' ' * 128):
    path.write_bytes(data)
    assert badge.current(ui, alert=False) is None
  path.write_text('{"braking":29000000000}')
  ui.started = False
  assert badge.current(ui, alert=False) is None
  ui.started, ui.started_time = True, 19.5
  assert badge.current(ui, alert=False) is None


@pytest.mark.parametrize('width,height,compact', [(2100, 1020, False), (1800, 1020, False), (1400, 1020, False),
                                                   (1050, 1020, False), (476, 240, True)])
@pytest.mark.parametrize('label,color', [('끼어들기 접근', (255, 235, 59)), ('끼어들기 감속', (118, 255, 195))])
def test_notice_stays_clear_of_top_controls_and_indicator(monkeypatch, width, height, compact, label, color):
  boxes, texts = [], []
  rl = NS(Rectangle=lambda x, y, w, h: NS(x=x, y=y, width=w, height=h), Vector2=lambda *a: a, Color=lambda *a: a,
          draw_rectangle_rounded=lambda box, *_: boxes.append(box), draw_rectangle_rounded_lines_ex=lambda *_: None,
          draw_text_ex=lambda *a: texts.append(a))
  monkeypatch.setitem(sys.modules, 'pyray', rl)
  monkeypatch.setitem(sys.modules, 'openpilot.system.ui.lib.application', NS(gui_app=NS(font=lambda _: None), FontWeight=NS(DISPLAY=1)))
  monkeypatch.setitem(sys.modules, 'openpilot.system.ui.lib.text_measure',
                      NS(measure_text_cached=lambda _, s, size: NS(x=len(s)*size, y=size)))
  rect = rl.Rectangle(30, 30, width, height)
  inset = 24 if compact else 30
  badge.draw(rect, None)
  assert not texts and not boxes
  badge.draw(rect, label, inset=inset, min_top=0 if compact else 246, compact=compact)
  box, = boxes
  text, = texts
  assert text[1] == label and text[-1] == (*color, 255)
  assert rect.x <= box.x < box.x + box.width <= rect.x + width - inset
  assert rect.y + 80 <= box.y < box.y + box.height < rect.y + height
  assert box.y >= rect.y + height * .16 + 71
  if compact:
    assert text[3] == 23
  else:
    assert box.x >= rect.x + width / 2 + 24 and box.y >= rect.y + 246
    if width >= 1800:
      assert text[3] == 88
    else:
      assert text[3] >= (80 if width >= 1400 else 58)
