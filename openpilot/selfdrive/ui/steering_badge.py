"""Show a published YOLOP turn correction on the live, uncached HUD."""
from functools import lru_cache
import json
from pathlib import Path
import time

from yolop.config import DRIVE_SILENCE_NS


RECEIPT = Path('/dev/shm/yolop-lateral-application.json')
OWNER = Path('/dev/shm/yolop-owner.json')
LABEL = '조향보정중'


@lru_cache(maxsize=1)
def _boot_id():
  return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def _read(path):
  with path.open('rb') as f:
    data = f.read(4097)
  if len(data) > 4096:
    raise ValueError('oversize receipt')
  return json.loads(data)


def current(ui, *, alert):
  if alert or not ui.started:
    return None
  sm = ui.sm
  cs = sm['carState']
  if (cs.leftBlinker == cs.rightBlinker or not sm['carControl'].latActive or not cs.latEnabled or
      cs.steeringPressed or cs.brakePressed or cs.gasPressed or not sm['lateralPlan'].useLaneLines or
      not all(sm.valid[k] and sm.alive[k] for k in ('carState', 'carControl', 'lateralPlan'))):
    return None
  try:
    app = _read(RECEIPT)
    turn = 'left' if cs.leftBlinker else 'right'
    if (app['stage'] != 'lateralPlan' or app['lateral_applied'] is not True or app['longitudinal_applied'] is not False or
        app['hold'] is not None or app['turn'] != turn or app['session'] != _boot_id() or
        type(app['candidate_sequence']) is not int or app['candidate_sequence'] <= 0):
      return None
    # The base and corrected plans can share modelMonoTime. Match only the
    # message sent inside the recorded publication interval on cereal's clock.
    start, end, model = app['plan_start_ns'], app['plan_end_ns'], app['model_mono_ns']
    source, published = app['source_timestamp_ns'], app['timestamp_ns']
    if (not all(type(t) is int for t in (start, end, model, source, published)) or
        model != sm['lateralPlan'].modelMonoTime or not 0 < model <= start <= sm.logMonoTime['lateralPlan'] <= end or
        start <= ui.started_time * 1e9 or end > time.monotonic_ns()):
      return None
    owner = _read(OWNER)
    cfg = owner['cfg']
    age = cfg['max_source_age_ms']
    now = time.clock_gettime_ns(time.CLOCK_BOOTTIME) if hasattr(time, 'CLOCK_BOOTTIME') else time.monotonic_ns()
    if (not isinstance(owner['relay_id'], str) or len(owner['relay_id']) != 32 or owner['relay_id'] != app['relay_id'] or
        type(owner['at']) is not int or not 0 <= now - owner['at'] < 1_000_000_000 or
        cfg['control_enabled'] is not True or cfg['turn_enabled'] is not True or
        type(age) is not int or not 50 <= age <= 200 or not 0 < source <= published <= now or
        now - published >= DRIVE_SILENCE_NS or now - source >= age * 1_000_000):
      return None
    return turn
  except (OSError, KeyError, TypeError, ValueError, RecursionError):
    return None


def _arrow(rl, cx, cy, size, turn, color):
  # Mirror the viewer's bent arrow without relying on font glyph coverage.
  scale = size / 24
  sign = 1 if turn == 'left' else -1
  def point(x, y):
    return rl.Vector2(cx + sign * (x - 12) * scale, cy + (y - 12) * scale)

  stroke = 2.6 * scale
  for vertices in (((19, 21), (19, 14), (18.5, 11.3), (17, 9), (14.7, 7.5), (12, 7), (4, 7)),
                   ((9, 2), (4, 7), (9, 12))):
    prev = None
    for xy in vertices:
      p = point(*xy)
      if prev is not None:
        rl.draw_line_ex(prev, p, stroke, color)
      rl.draw_circle_v(p, stroke / 2, color)
      prev = p


def c4_top_free(ui):
  """The normal Jetson tag can share the S3 row. Leave faults and updates in place."""
  if ui.usbgpu_active or ui.usbgpu_loading or ui.usbgpu_startup_failed or ui.usbgpu_recovery_badge:
    return False
  if ui.jetlink_badge:
    text, state = ui.jetlink_badge
    return state == 'active' and text.isascii() and len(text) <= 7
  return not (ui.usbgpu_present or ui.usbgpu_delivery_badge)


def draw(rect, turn, *, compact=False, inset=24, min_top=0, top_free=True):
  if turn is None:
    return
  import pyray as rl
  from openpilot.system.ui.lib.application import FontWeight, gui_app
  from openpilot.system.ui.lib.text_measure import measure_text_cached

  # C4's rect already excludes the side panel. Leave room for the S3 row.
  # With a link warning, use the gap above the driver preview instead.
  if compact:
    top = rect.y + (9 if top_free else rect.height * .16 + 58)
  else:
    top = rect.y + max(min_top, rect.height * .16 + 90)
  right = rect.x + rect.width - inset
  available = right - (rect.x + rect.width / 2 + (8 if compact else 24))
  font = gui_app.font(FontWeight.DISPLAY)
  size = 25 if compact else 96
  pad = 8 if compact else 24
  extent = measure_text_cached(font, LABEL, size)
  if extent.x + size * 1.45 + 2 * pad > available:
    size = int(size * (available - 2 * pad) / (extent.x + size * 1.45))
    if size < (18 if compact else 42):
      return
    extent = measure_text_cached(font, LABEL, size)
  width, height = extent.x + size * 1.45 + 2 * pad, extent.y + pad
  if width > available or top + height > rect.y + rect.height - (100 if compact else 0):
    return
  accent, fill = rl.Color(118, 255, 195, 255), rl.Color(3, 47, 38, 248)
  box = rl.Rectangle(right - width, top, width, height)
  rl.draw_rectangle_rounded(box, .60, 10, fill)
  rl.draw_rectangle_rounded_lines_ex(box, .60, 10, 2 if compact else 5, accent)
  _arrow(rl, box.x + pad + size * .57, top + height / 2, size * 1.15, turn, accent)
  rl.draw_text_ex(font, LABEL, rl.Vector2(right - pad - extent.x, top + pad / 2), size, 0, accent)
