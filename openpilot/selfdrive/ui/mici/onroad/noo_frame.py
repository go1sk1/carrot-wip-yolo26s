"""C4 full display border and a matching NOO tag under the steering wheel."""
from openpilot.selfdrive.ui.noo_badge import COLORS

FRAME_PX = 5
BADGE_X = 12
BADGE_WIDTH = 62
BADGE_HEIGHT = 20
FONT_SIZE = 17


def placement(wheel_bottom: int, mode_top: int) -> tuple[int, int, int]:
  """Centre the tag between the visible wheel and the mode text with equal gaps."""
  # The speed digits begin near y=131. Keep the 29 px mode label above them,
  # even if an enlarged, rotated wheel leaves less room for the tag.
  height = min(BADGE_HEIGHT, 100 - wheel_bottom - 4)
  gap = max(2, (mode_top - wheel_bottom - height) // 2)
  top = wheel_bottom + gap
  return top, height, top + height + gap


def draw(rect, state: str | None, *, top: int = 66, height: int = BADGE_HEIGHT):
  if state is None:
    return
  import pyray as rl
  from openpilot.system.ui.lib.application import FontWeight, gui_app
  from openpilot.system.ui.lib.text_measure import measure_text_cached

  color = rl.Color(*COLORS[state], 255)
  rl.draw_rectangle_lines_ex(rect, FRAME_PX, color)
  # The wheel is centred at x=43. Leave the clock, which starts at x=83, clear.
  x, y = rect.x + BADGE_X, rect.y + top
  rl.draw_rectangle_rounded(rl.Rectangle(x, y, BADGE_WIDTH, height), .45, 8, color)
  font = gui_app.font(FontWeight.DISPLAY)
  size = round(FONT_SIZE * height / BADGE_HEIGHT)
  extent = measure_text_cached(font, 'NOO', size)
  pos = rl.Vector2(round(x + (BADGE_WIDTH - extent.x) / 2), round(y + (height - extent.y) / 2))
  rl.draw_text_ex(font, 'NOO', pos, size, 0, rl.Color(6, 15, 27, 255))
