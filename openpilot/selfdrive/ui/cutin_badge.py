"""Display current cut-in braking or a recent approach outside the cached HUD layers."""

import json
from pathlib import Path
import time


HUD = Path('/dev/shm/n16-cutin-hud.json')
APPROACH_NS = 550_000_000
# The relay clears braking on release. Reject a stale plan if it stops publishing.
BRAKING_MAX_AGE_NS = 200_000_000
APPROACH = '끼어들기 접근'
BRAKING = '끼어들기 감속'


def current(ui, *, alert):
  if alert or not ui.started:
    return None
  try:
    with HUD.open('rb') as f:
      raw = f.read(129)
    if len(raw) > 128:
      return None
    events = json.loads(raw)
  except (OSError, ValueError, RecursionError):
    return None
  if not isinstance(events, dict):
    return None
  # Capture and plan times use cereal's boot clock. Never extend the hold
  # on a repeated draw or replay a notice from a previous drive.
  now = time.clock_gettime_ns(time.CLOCK_BOOTTIME) if hasattr(time, 'CLOCK_BOOTTIME') else time.monotonic_ns()
  elapsed = (time.monotonic() - ui.started_time) * 1e9
  for key, label, max_age in (('braking', BRAKING, BRAKING_MAX_AGE_NS), ('approach', APPROACH, APPROACH_NS)):
    stamp = events.get(key)
    if type(stamp) is int and stamp > 0 and 0 <= now - stamp < min(max_age, elapsed):
      return label
  return None


def draw(rect, label, *, inset=24, min_top=0, compact=False):
  if label is None:
    return
  import pyray as rl
  from openpilot.system.ui.lib.application import FontWeight, gui_app
  from openpilot.system.ui.lib.text_measure import measure_text_cached

  # C3X uses the space below the top controls, including TPMS, so a
  # full-size Korean label fits without extending into the road centre.
  pad = 10 if compact else 24
  left = rect.x + (16 if compact else rect.width / 2 + 24)
  right = rect.x + rect.width - inset
  available = right - left - 2 * pad
  if available < 80:
    return
  top = rect.y + max(min_top, rect.height * .16 + (78 if compact else 90))
  font = gui_app.font(FontWeight.DISPLAY)
  size = 23 if compact else 88
  extent = measure_text_cached(font, label, size)
  if extent.x > available:
    size = max(1, int(size * available / extent.x))
    extent = measure_text_cached(font, label, size)
  width, height = extent.x + 2 * pad, extent.y + pad
  if top + height > rect.y + rect.height:
    return
  if label == BRAKING:
    accent, fill = rl.Color(255, 71, 71, 255), rl.Color(38, 4, 5, 250)
  else:
    accent, fill = rl.Color(255, 235, 59, 255), rl.Color(44, 38, 2, 250)
  box = rl.Rectangle(right - width, top, width, height)
  rl.draw_rectangle_rounded(box, .45, 8, fill)
  rl.draw_rectangle_rounded_lines_ex(box, .45, 8, 3 if compact else 5, accent)
  rl.draw_text_ex(font, label, rl.Vector2(box.x + pad, top + pad / 2), size, 0, accent)
