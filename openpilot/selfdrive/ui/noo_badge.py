"""Onroad NOO indication shared by the C3X and C4 displays."""
from enum import Enum
import time

import numpy as np


C4_FRAME_PX = 5


class NooState(Enum):
  ACTIVE = (32, 133, 255)
  INACTIVE = (148, 157, 170)
  CHECKING = (196, 202, 214)  # Neutral; never the active blue.


# Presentation-only transient state: a loss clears ACTIVE immediately. Do
# not call this a GPS diagnosis: the source may be late or unavailable.
_WAIT_SECONDS = 1.0
_RECOVERY_MESSAGES = 3
_MAX_RECOVERY_GAP = 0.2


class _History:
  def __init__(self, started_frame):
    self.started_frame = started_frame
    self.active_seen = False
    self.loss_at = None
    self.frames = 0
    self.last_frame = None
    self.last_at = None

  def clear_recovery(self):
    self.frames = 0
    self.last_frame = self.last_at = None

  def loss(self, now):
    if self.active_seen and self.loss_at is None:
      self.loss_at = now
    self.clear_recovery()

  def checking(self, now):
    return (NooState.CHECKING if self.loss_at is not None and now - self.loss_at < _WAIT_SECONDS
            else NooState.INACTIVE)

  def present(self, frame, now):
    if self.loss_at is not None:
      if self.last_at is not None and now - self.last_at > _MAX_RECOVERY_GAP:
        self.clear_recovery()
      if self.last_frame is not None and frame < self.last_frame:
        self.clear_recovery()
      if frame != self.last_frame:
        self.frames += 1
        self.last_frame, self.last_at = frame, now
      if self.frames < _RECOVERY_MESSAGES:
        return self.checking(now)
      self.loss_at = None
      self.clear_recovery()
    self.active_seen = True
    return NooState.ACTIVE


def status(ui, *, alert: bool) -> NooState | None:
  """Presentation only. Never keep ACTIVE on a missing/invalid map or output."""
  sm = ui.sm
  if not ui.started or alert:
    ui._noo_badge_history = None
    return None
  frame = sm.recv_frame['modelV2']
  if frame < ui.started_frame:
    ui._noo_badge_history = None
    return None
  meta = sm['modelV2'].meta
  if str(meta.nooBackend) != 'jetsonNative':
    ui._noo_badge_history = None
    return None
  history = getattr(ui, '_noo_badge_history', None)
  if history is None or history.started_frame != ui.started_frame:
    history = ui._noo_badge_history = _History(ui.started_frame)
  now = time.monotonic()
  if not sm.alive['modelV2'] or not sm.valid['modelV2']:
    history.loss(now)
    return NooState.INACTIVE
  if not meta.nooMapPresent:
    history.loss(now)
    return history.checking(now)
  return history.present(frame, now)


def c4_panel_rect(rect, state: NooState | None):
  if state is None:
    return rect
  import pyray as rl

  # The right-side lamps are normally flush with the top and right edges.
  inset = C4_FRAME_PX
  return rl.Rectangle(rect.x, rect.y + inset, rect.width - inset, rect.height - 2 * inset)


def draw_c4_frame(rect, state: NooState | None):
  if state is None:
    return
  import pyray as rl

  rl.draw_rectangle_lines_ex(rect, C4_FRAME_PX, rl.Color(*state.value, 255))


def _label(font, text, x, y, size, color):
  import pyray as rl
  from openpilot.system.ui.lib.text_measure import measure_text_cached

  extent = measure_text_cached(font, text, size)
  pos = rl.Vector2(round(x - extent.x / 2), round(y - extent.y / 2))
  rl.draw_text_ex(font, text, pos, size, 0, color)


def draw_c3x(rect, state: NooState | None):
  """Keep the large badge above the centre turn indicator."""
  if state is None:
    return
  import pyray as rl
  from openpilot.system.ui.lib.application import FontWeight, gui_app

  width, height, top = 565, 122, 24
  if rect.width < width or rect.height < top + height:
    return
  x, y = round(rect.x + (rect.width - width) / 2), rect.y + top
  middle = y + height / 2
  box = rl.Rectangle(x, y, width, height)
  accent = rl.Color(*state.value, 255)
  font = gui_app.font(FontWeight.DISPLAY)
  rl.draw_rectangle_rounded(box, 1., 16, rl.Color(6, 15, 27, 255))
  rl.draw_rectangle_rounded_lines_ex(box, 1., 16, 5, accent)
  rl.draw_circle(x + 56, round(middle), 16, accent)
  _label(font, 'NOO', x + 173, middle, 58, rl.WHITE)
  rl.draw_rectangle(x + 270, round(y + height / 4), 4, height // 2, rl.Color(91, 104, 121, 255))
  label = {NooState.ACTIVE: '경로 안내', NooState.INACTIVE: '미작동', NooState.CHECKING: '경로 신호 확인 중'}[state]
  _label(font, label, x + 418, middle, 27 if state is NooState.CHECKING else 52, rl.WHITE)


def c4_placement(angle: float, scale: float, lane_lines: bool, mode_top: int) -> tuple[int, int, int]:
  """Equal gaps between the visible wheel, NOO tag and driving mode."""
  angle = abs(angle) % 180
  radius = float(np.interp(min(angle, 180 - angle), [0, 15, 30, 45], [18, 21, 23, 25]))
  drop = radius * scale
  bottom = 43 + (round(drop) if np.isfinite(drop) else 25)
  if lane_lines:
    bottom = max(bottom, 64)
  # Leave the mode label above the speed digits even with a 1.5x wheel.
  height = min(20, 100 - bottom - 4)
  gap = max(2, (mode_top - bottom - height) // 2)
  top = bottom + gap
  return top, height, top + height + gap


def draw_c4(rect, state: NooState, font, top: int, height: int):
  import pyray as rl

  # Centre under the wheel at x=43, clear of the clock starting at x=83.
  x, y = rect.x + 12, rect.y + top
  rl.draw_rectangle_rounded(rl.Rectangle(x, y, 62, height), .45, 8, rl.Color(*state.value, 255))
  _label(font, 'NOO?' if state is NooState.CHECKING else 'NOO', x + 31, y + height / 2,
         round((15 if state is NooState.CHECKING else 17) * height / 20), rl.Color(6, 15, 27, 255))
