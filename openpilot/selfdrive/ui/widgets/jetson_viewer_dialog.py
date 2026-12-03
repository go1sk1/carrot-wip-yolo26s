import time
import pyray as rl

from openpilot.selfdrive.ui.jetson_viewer import ViewerPoller
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.selfdrive.ui.widgets.qr_code import QRCodeTexture
from openpilot.system.ui.lib.application import FontWeight, TextAlignment, gui_app
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.label import gui_label

STATUS_TEXT = {
  "checking": tr_noop("Finding the Jetson viewer..."),
  "waiting": tr_noop("Update the Jetson viewer app\nand check the USB connection."),
  "expired": tr_noop("Jetson connection lost.\nWaiting for a new address..."),
  "wifi_disconnected": tr_noop("Connect Jetson to your\nphone hotspot or Wi-Fi."),
  "unavailable": tr_noop("Checking the connection.\nPlease wait a moment."),
}


class JetsonViewerDialog(Widget):
  def __init__(self):
    super().__init__()
    self._qr = QRCodeTexture()
    self._poller = None
    self._urls = ()
    self._index = 0
    self._state = "checking"
    self._opened = 0.0
    self._closed = False
    self._close_rect = rl.Rectangle(0, 0, 0, 0)
    self._next_rect = rl.Rectangle(0, 0, 0, 0)

  def show_event(self):
    super().show_event()
    self._opened, self._closed = time.monotonic(), False
    self._poller = ViewerPoller()
    self._poller.start()

  def hide_event(self):
    if self._poller:
      self._poller.stop()
    self._qr.destroy()
    super().hide_event()

  def _close(self):
    if not self._closed:
      self._closed = True
      if self._poller:
        self._poller.stop()
      self._qr.destroy()
      gui_app.pop_widget()

  def _update_state(self):
    # An ignition transition closes this offroad-only display immediately.
    if not ui_state.is_offroad() or time.monotonic() - self._opened >= 60:
      self._close()
      return
    if self._poller:
      state, urls = self._poller.snapshot()
      selected = self._urls[self._index] if self._urls else None
      self._state, self._urls = state, urls
      self._index = urls.index(selected) if selected in urls else 0
      self._qr.set_data(urls[self._index] if urls else None)

  def _handle_mouse_release(self, mouse_pos):
    if time.monotonic() - self._opened < .35:
      return
    if rl.check_collision_point_rec(mouse_pos, self._close_rect):
      self._close()
    elif len(self._urls) > 1 and rl.check_collision_point_rec(mouse_pos, self._next_rect):
      self._index = (self._index + 1) % len(self._urls)
      self._qr.set_data(self._urls[self._index])

  def _render(self, rect):
    rl.clear_background(rl.BLACK)
    scale = min(rect.width / 600, rect.height / 320)
    x = rect.x + (rect.width - 600 * scale) / 2
    y = rect.y + (rect.height - 320 * scale) / 2
    def box(left, top, width, height):
      return rl.Rectangle(x + left * scale, y + top * scale, width * scale, height * scale)
    qr_rect = box(10, 24, 256, 256)
    if not self._qr.render(qr_rect):
      rl.draw_rectangle_rounded(qr_rect, .04, 8, rl.Color(38, 38, 38, 255))
      gui_label(qr_rect, "QR", int(50 * scale), rl.Color(120, 120, 120, 255), alignment=TextAlignment.CENTER)

    gui_label(box(286, 28, 300, 48), tr("Jetson Viewer"), int(32 * scale), rl.WHITE,
              alignment=TextAlignment.LEFT, font_weight=FontWeight.BOLD)
    message = tr("Scan with your phone camera.\nUse the same hotspot or Wi-Fi.") if self._urls else tr(
      STATUS_TEXT.get(self._state, STATUS_TEXT["unavailable"]))
    gui_label(box(286, 94, 300, 86), message, int(20 * scale), rl.Color(205, 205, 205, 255),
              alignment=TextAlignment.LEFT)
    address = self._urls[self._index].removeprefix("http://").rstrip('/') if self._urls else ""
    size = int(26 * scale)
    while size > 1 and measure_text_cached(gui_app.font(), address, size).x > 300 * scale:
      size -= 1
    gui_label(box(286, 184, 300, 38), address, size, rl.WHITE,
              alignment=TextAlignment.LEFT, elide_right=False)

    if len(self._urls) > 1:
      self._next_rect = box(286, 247, 144, 48)
      rl.draw_rectangle_rounded(self._next_rect, .15, 8, rl.Color(55, 55, 55, 255))
      gui_label(self._next_rect, tr("Next address"), int(19 * scale), rl.WHITE, alignment=TextAlignment.CENTER)
    self._close_rect = box(442, 247, 144, 48)
    rl.draw_rectangle_rounded(self._close_rect, .15, 8, rl.Color(55, 55, 55, 255))
    gui_label(self._close_rect, tr("Close"), int(22 * scale), rl.WHITE, alignment=TextAlignment.CENTER)
