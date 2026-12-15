"""C3X only. Place the NOO badge above the central turn indicator."""
from openpilot.selfdrive.ui.noo_badge import COLORS, LABELS

COMPACT = False
SCALE = 1.8
TOP = 24


def dimensions(compact: bool, scale: float = SCALE):
  return round((150 if compact else 314) * scale), round(68 * scale)


def draw(rect, state: str | None, *, compact: bool = COMPACT, scale: float = SCALE):
  if state is None:
    return
  import pyray as rl
  from openpilot.system.ui.lib.application import FontWeight, gui_app
  from openpilot.system.ui.lib.text_measure import measure_text_cached

  width, height = dimensions(compact, scale)
  x, y = round(rect.x + (rect.width - width) / 2), rect.y + TOP
  if width > rect.width or TOP + height > rect.height:
    return
  box = rl.Rectangle(x, y, width, height)
  accent = rl.Color(*COLORS[state], 255)
  dark = rl.Color(6, 15, 27, 255)
  font = gui_app.font(FontWeight.DISPLAY)

  def label(text, center, size, color):
    size = round(size * scale)
    extent = measure_text_cached(font, text, size)
    pos = rl.Vector2(round(center - extent.x / 2), round(y + (height - extent.y) / 2))
    rl.draw_text_ex(font, text, pos, size, 0, color)

  if compact:
    rl.draw_rectangle_rounded(box, .68, 12, accent)
    label('NOO', x + width / 2, 39, dark)
  else:
    rl.draw_rectangle_rounded(box, 1., 16, dark)
    rl.draw_rectangle_rounded_lines_ex(box, 1., 16, round(3 * scale), accent)
    rl.draw_circle(round(x + 31 * scale), round(y + height / 2), 9 * scale, accent)
    label('NOO', x + 96 * scale, 32, rl.WHITE)
    rl.draw_rectangle(round(x + 150 * scale), round(y + height / 4), round(2 * scale), round(height / 2), rl.Color(91, 104, 121, 255))
    label(LABELS[state], x + 228 * scale, 29, rl.WHITE)
