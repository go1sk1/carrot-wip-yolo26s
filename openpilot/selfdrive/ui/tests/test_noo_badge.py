import sys
from types import SimpleNamespace

import numpy as np
import pytest

from openpilot.selfdrive.navigation.noo_status import NooStatusWriter, read_status
from openpilot.selfdrive.ui.noo_badge import COLORS, LABELS, NooBadge


@pytest.mark.parametrize('source, state, rgb', [
  ('active', 'active', (32, 133, 255)),
  (None, 'inactive', (148, 157, 170)),
  ('standby', 'standby', (255, 147, 40)),
  ('partial', 'standby', (255, 147, 40)),
])
def test_colors(source, state, rgb):
  badge = NooBadge(lambda now: source)
  assert badge.poll(onroad=True, now=2.) == state
  assert COLORS[state] == rgb


def test_fallback_alert_offroad_and_resume():
  calls = []
  states = iter(['active', None, 'standby', 'active'])

  def read(now):
    calls.append(now)
    return next(states)

  badge = NooBadge(read)
  assert badge.poll(onroad=True, now=0.) == 'active'
  assert badge.poll(onroad=True, now=.1) == 'active'
  assert badge.poll(onroad=True, now=.2) == 'inactive'
  assert badge.poll(onroad=True, alert=True, now=.21) is None
  assert badge.poll(onroad=True, now=.22) == 'standby'
  assert badge.poll(onroad=False, now=.23) is None
  assert badge.poll(onroad=True, now=.24) == 'active'
  assert calls == [0., .2, .22, .24]


def test_status_roundtrip_without_actuation(tmp_path):
  path = str(tmp_path / 'noo.json')
  model = SimpleNamespace(views={'nav_map': None}, active=True)
  badge = NooBadge(lambda now: read_status(now, path))
  writer = NooStatusWriter(path, clock=lambda: 1.)
  image = np.zeros((256, 256), np.uint8)
  writer.update(model, {'nav_map': image})
  assert badge.poll(onroad=True, now=1.) == 'standby'
  image[0, 0] = 255
  writer.update(model, {'nav_map': image})
  assert badge.poll(onroad=True, now=1.25) == 'active'
  assert badge.poll(onroad=True, now=2.) == 'inactive'


@pytest.mark.parametrize('state', COLORS)
def test_c4_full_screen_and_c3x_centered_styles(monkeypatch, state):
  frames, pills, labels, colors = [], [], [], []

  def rounded(box, radius, segments, color):
    pills.append(box)
    colors.append(color)

  rl = SimpleNamespace(Color=lambda *v: v, Rectangle=lambda *v: v, WHITE=(255, 255, 255, 255),
                       Vector2=lambda x, y: (x, y), draw_rectangle_lines_ex=lambda *v: frames.append(v),
                       draw_rectangle_rounded=rounded,
                       draw_rectangle_rounded_lines_ex=lambda *v: None, draw_circle=lambda *v: None,
                       draw_rectangle=lambda *v: None, draw_text_ex=lambda font, text, *v: labels.append(text))
  monkeypatch.setitem(sys.modules, 'pyray', rl)
  app = SimpleNamespace(FontWeight=SimpleNamespace(DISPLAY=1), gui_app=SimpleNamespace(font=lambda weight: weight))
  monkeypatch.setitem(sys.modules, 'openpilot.system.ui.lib.application', app)
  measure = SimpleNamespace(measure_text_cached=lambda font, text, size: SimpleNamespace(x=100, y=32))
  monkeypatch.setitem(sys.modules, 'openpilot.system.ui.lib.text_measure', measure)

  from openpilot.selfdrive.ui.mici.onroad import noo_frame
  from openpilot.selfdrive.ui.onroad import noo_badge
  full = SimpleNamespace(x=0, y=0, width=536, height=240)
  noo_frame.draw(full, None)
  noo_badge.draw(full, None)
  assert not (frames or pills or labels)
  noo_frame.draw(full, state)
  assert frames == [(full, 5, (*COLORS[state], 255))]
  assert pills == [(12, 66, 62, 20)]
  assert colors == [frames[0][2]] and labels == ['NOO']
  for x in (30, 330):
    rect = SimpleNamespace(x=x, y=30, width=2130-x, height=1020)
    for compact in (False, True):
      for scale in (1., 1.6, 1.8):
        labels.clear()
        noo_badge.draw(rect, state, compact=compact, scale=scale)
        left, top, width, height = pills[-1]
        assert abs(left + width/2 - (rect.x + rect.width/2)) <= .5
        assert top + height < rect.y + rect.height*.16
        assert left + width < rect.x + rect.width*.72 - 96
        assert labels == (['NOO'] if compact else ['NOO', LABELS[state]])
  assert noo_badge.dimensions(False) == (565, 122)
  assert noo_badge.dimensions(True) == (270, 122)


def test_c4_equal_vertical_gaps_at_all_wheel_sizes(monkeypatch):
  monkeypatch.setitem(sys.modules, 'pyray', SimpleNamespace(Color=tuple))
  from openpilot.selfdrive.ui.mici.onroad.noo_frame import placement
  assert placement(61, 91) == (66, 20, 91)
  for bottom in range(61, 82):
    top, height, mode = placement(bottom, 91)
    assert 15 <= height <= 20
    assert top - bottom == mode - (top + height) >= 2
    assert mode + 29 <= 129
