"""Local, read-only turn comparison. Never imply that a steering command was sent."""
from functools import lru_cache
import json
import os
from pathlib import Path
import stat
import time

from openpilot.common.internal_identity import INTERNAL_BY_HASH
from openpilot.selfdrive.turnlab.turn_observer import eligible
from openpilot.selfdrive.turnlab.assist_contract import trace_direction

RECEIPT = Path('/dev/shm/carrot-turnlab.json')
MS = 1_000_000
LABELS = {
  1: ('자동보정중 - 회전률 추가', (112, 225, 205)),
  -1: ('자동보정중 - 회전률 감소', (213, 182, 255)),
  2: ('자동보정중 - 회전률 추가', (112, 225, 205)),
  -2: ('자동보정중 - 회전률 감소', (213, 182, 255)),
}
LIMITS = (('carState', 100), ('carControl', 100), ('modelV2', 180))
NOTE = '모의 계산 · 조향 미반영'
CONTROL_NOTE = 'v5 조향목표 반영'


def control_current(ui,now):
  sm=ui.sm
  try:
    cs,cc,md=sm['carState'],sm['carControl'],sm['modelV2']
    source=sm['controlsState'].turnlabAssist
    side=int(source.side)
    if (not source.active or source.status != 'control_target' or not cc.latActive or not cs.latEnabled
        or cs.steeringPressed or cs.brakePressed or cs.gasPressed or side not in (-1,1)
        or (cs.leftBlinker and cs.rightBlinker)
        or source.side != side or source.mode not in (-1,1) or source.frame != md.frameId
        or not trace_direction(source,int(cs.rightBlinker)-int(cs.leftBlinker),side)
        or len(str(source.weight)) != 64 or any(ch not in '0123456789abcdef' for ch in str(source.weight))
        or source.modelMonoTime != sm.logMonoTime['modelV2']
        or not 0 < source.pathPeakM*source.mode <= .150001
        or not 0 < source.curvatureDelta*side*source.mode
        or str(md.meta.cutinModelSha256) not in INTERNAL_BY_HASH
        or sm.logMonoTime['controlsState'] <= int(ui.started_time*1e9)
        or not all(sm.valid[k] and sm.alive[k] and 0 <= now-sm.logMonoTime[k] <= 100*MS
                   for k in ('controlsState','carState','carControl','modelV2'))):
      return None
    return source.mode*2
  except (AttributeError,KeyError,TypeError,ValueError,OverflowError):
    return None


@lru_cache(maxsize=1)
def _boot_id():
  return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def _read(path):
  with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), 'rb') as f:
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_uid != os.getuid() or st.st_mode & 0o077:
      raise ValueError('unsafe comparison file')
    data = f.read(1025)
  if len(data) > 1024:
    raise ValueError('oversize comparison')
  return json.loads(data)


def _mode(ui, app, boot_id, boot, now):
  sm = ui.sm
  cs, md = sm['carState'], sm['modelV2']
  side = app.get('side') if isinstance(app,dict) else None
  indicator=int(cs.rightBlinker)-int(cs.leftBlinker)
  if (not sm['carControl'].latActive or not cs.latEnabled or cs.steeringPressed or cs.brakePressed or cs.gasPressed
      or (cs.leftBlinker and cs.rightBlinker) or not eligible(cs.vEgo, side)
      or not all(sm.valid[k] and sm.alive[k] and 0 <= now - sm.logMonoTime[k] <= age * MS for k, age in LIMITS)):
    return None
  if (not isinstance(app, dict) or not boot_id or app.get('boot') != boot_id or app.get('sent') is not False
      or not all(type(app.get(k)) is int for k in ('schema', 'frame', 'side', 'mode', 'shift_um', 'capture', 'decision'))
      or app['schema'] != 2 or app['side'] != side or app['mode'] not in (-1,1) or not 0 < app['mode'] * app['shift_um'] <= 150_000
      or app['model'] not in INTERNAL_BY_HASH.values() or app['model'] != INTERNAL_BY_HASH.get(str(md.meta.cutinModelSha256))):
    return None
  inferred=app.get('direction_inferred',False)
  raw=app.get('indicator',app['side'])
  if (type(inferred) is not bool or type(raw) is not int or raw!=indicator
      or (inferred and indicator!=0) or (not inferred and indicator!=side)):
    return None
  capture, decision = app['capture'], app['decision']
  if (not 0 < app['frame'] <= md.frameId <= app['frame'] + 6 or capture <= 0
      or not 0 <= boot - capture < min(350 * MS, now - int(ui.started_time * 1e9))
      or not 0 <= decision - capture <= 200 * MS or not 0 <= boot - decision < 285 * MS):
    return None
  return app['mode']


def current(ui, *, alert):
  if alert or not ui.started:
    return None
  try:
    controlled=control_current(ui,time.monotonic_ns())
    if controlled is not None:
      return controlled
    app = _read(RECEIPT)
    if not app:
      return None
    return _mode(ui, app, _boot_id(), time.clock_gettime_ns(time.CLOCK_BOOTTIME), time.monotonic_ns())
  except (OSError, AttributeError, KeyError, TypeError, ValueError, OverflowError, RecursionError):
    return None


def c4_top_free(ui):
  """Preserve existing connection, update and fault indicators."""
  if ui.usbgpu_active or ui.usbgpu_loading or ui.usbgpu_startup_failed or ui.usbgpu_recovery_badge:
    return False
  if ui.jetlink_badge:
    text, state = ui.jetlink_badge
    return state == 'active' and text.isascii() and len(text) <= 7
  return not (ui.usbgpu_present or ui.usbgpu_delivery_badge)


def draw(rect, turn, *, compact=False, inset=24, min_top=0, top_free=True):
  if type(turn) is not int or turn not in LABELS:
    return
  import pyray as rl
  from openpilot.system.ui.lib.application import FontWeight, gui_app
  from openpilot.system.ui.lib.text_measure import measure_text_cached

  label, rgb = LABELS[turn]
  font = gui_app.font(FontWeight.DISPLAY)
  if compact:
    # Leave the compact turn arrow, limit and driver icon on the right.
    top, inset = rect.y + 116, 80
  else:
    top = rect.y + max(min_top, 308, rect.height * .16 + 90)
  pad = 8 if compact else 24
  right = rect.x + rect.width - inset
  available = right - rect.x - (156 if compact else rect.width / 2 + pad)
  size = 18 if compact else 56
  # Reserve the same area for both labels, including when the state changes.
  max_width = max(measure_text_cached(font, s, size).x for s, _ in LABELS.values())
  if max_width + pad * 2 > available:
    size = int(size * (available - 2 * pad) / max(1, max_width))
    if size < (14 if compact else 30):
      return
    max_width = max(measure_text_cached(font, s, size).x for s, _ in LABELS.values())
  sub = int(size * .90)
  note = CONTROL_NOTE if abs(turn)==2 else NOTE
  primary, secondary = measure_text_cached(font, label, size), measure_text_cached(font, note, sub)
  width, height = max(max_width, secondary.x) + 2 * pad, 2.40 * size + pad
  if width > available or top + height > rect.y + rect.height - (64 if compact else 0):
    return
  accent = rl.Color(*rgb, 255)
  box = rl.Rectangle(right - width, top, width, height)
  rl.draw_rectangle_rounded(box, .32, 10, rl.Color(16, 42, 59, 248))
  rl.draw_rectangle_rounded_lines_ex(box, .32, 10, 2 if compact else 4, accent)
  mid = right - width / 2
  rl.draw_text_ex(font, note, rl.Vector2(mid - secondary.x / 2, top + pad / 2), sub, 0, rl.WHITE)
  rl.draw_text_ex(font, label, rl.Vector2(mid - primary.x / 2, top + pad / 2 + 1.06 * size), size, 0, accent)
