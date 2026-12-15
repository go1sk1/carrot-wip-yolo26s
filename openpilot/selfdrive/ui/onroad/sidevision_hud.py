"""Display-only notices at camera cadence, outside both cached HUD layers."""

from openpilot.selfdrive.modeld.sidevision_track.notice import CutinDisplay, hud_notice
from openpilot.selfdrive.modeld.sidevision_track.runtime import clock_ns

APPROACH = '끼어들기 접근'
DETECTION = '끼어들기 감지'


class SidevisionHud:
  def __init__(self):
    self.cutin = CutinDisplay()

  def labels(self, sm, now):
    notice = hud_notice(sm, now)
    detected = self.cutin.detected(now)
    labels = (notice['label'],) if notice else ()
    if notice and 'speed_label' in notice:
      labels += (notice['speed_label'],)
    if DETECTION not in labels and '끼어들기 감속' not in labels:
      if detected or (notice and 'cutin_age_ms' in notice):
        labels += (DETECTION,)
      elif self.cutin.approaching(now):
        labels += (APPROACH,)
    return labels

  def draw(self, sm, rect, font, right, *, compact=False):
    labels = self.labels(sm, clock_ns())
    if not labels:
      return
    import pyray as rl
    from openpilot.system.ui.lib.text_measure import measure_text_cached

    # Reserve the mode button and link badge. On narrower layouts start
    # below the central indicator. The road alert layer still draws last.
    wide = not compact and rect.width >= 1800
    pad = 10 if compact else 16
    left = rect.x + (rect.width / 2 + 266 if wide else 16)
    available = right - left - 2 * pad
    if available < 80:
      return
    top = rect.y + (100 if wide else max(80 if compact else 100, rect.height * .16 + 78))
    for text in labels:
      detection = text == DETECTION
      accent = rl.Color(255, 216, 125, 255) if detection else rl.Color(118, 255, 195, 255)
      fill = rl.Color(50, 32, 5, 250) if detection else rl.Color(3, 47, 38, 250)
      if text == APPROACH:
        accent, fill = rl.Color(255, 235, 59, 255), rl.Color(44, 38, 2, 250)
      size = 23 if compact else 46 if wide else 34
      extent = measure_text_cached(font, text, size)
      if extent.x > available:
        size = max(1, int(size * available / extent.x))
        extent = measure_text_cached(font, text, size)
      width = extent.x + 2 * pad
      badge = rl.Rectangle(right - width, top, width, extent.y + pad)
      rl.draw_rectangle_rounded(badge, .45, 8, fill)
      rl.draw_rectangle_rounded_lines_ex(badge, .45, 8, 3, accent)
      rl.draw_text_ex(font, text, rl.Vector2(badge.x + pad, top + pad / 2), size, 0, accent)
      top += badge.height + 8
