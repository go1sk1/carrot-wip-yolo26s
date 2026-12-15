"""Three shared NOO input states. Device-specific drawing lives in the two onroad directories."""
import time

from openpilot.selfdrive.navigation.noo_status import read_status

COLORS = {'active': (32, 133, 255), 'inactive': (148, 157, 170), 'standby': (255, 147, 40)}
LABELS = {'active': '경로 안내', 'inactive': '미작동', 'standby': '경로 없음'}
POLL_INTERVAL = .20


class NooBadge:
  def __init__(self, reader=read_status):
    self._read = reader
    self._next = 0.
    self._state = None

  def poll(self, *, onroad: bool, alert: bool = False, now: float | None = None) -> str | None:
    if not onroad or alert:
      self._state = None
      self._next = 0.
      return None
    now = time.monotonic() if now is None else now
    if now >= self._next:
      self._next = now + POLL_INTERVAL
      status = self._read(now)
      # A turn instruction without a usable route image does not count as route guidance.
      self._state = 'standby' if status == 'partial' else status or 'inactive'
    return self._state
