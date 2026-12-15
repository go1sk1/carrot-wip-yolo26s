"""Report current local NOO inputs for the onroad display.

modeld writes a local /dev/shm record for the C3X badge and C4 border.
It describes map availability at the sender only.

States
  active   a drawn (non-black) route map is fed to the model
  partial  a turn command is fed, but there is no route map
  standby  the model accepts NOO inputs, but no valid route is present
  (absent) no valid NAV-capable output, including a Jetlink fallback
"""
import json
import os
import tempfile
import time

import numpy as np

STATUS_PATH = '/dev/shm/carrot-noo.json'
STALE_SECONDS = 1.
WRITE_INTERVAL = .25
STATES = ('active', 'partial', 'standby')


def classify(model, nav_inputs) -> str | None:
  views = getattr(model, 'views', None) or {}
  # JoiningModel retains remote views while the internal model is running.
  if 'nav_map' not in views or not getattr(model, 'active', True):
    return None
  # mapsd sends a black image and the tracker an all-zero command when there is no route.
  if 'nav_map' in nav_inputs and np.any(nav_inputs['nav_map']):
    return 'active'
  if 'navigation' in nav_inputs and np.any(nav_inputs['navigation']):
    return 'partial'
  return 'standby'


class NooStatusWriter:
  def __init__(self, path: str = STATUS_PATH, clock=time.monotonic):
    self.path = path
    self.clock = clock
    self._next = 0.
    self._last = object()

  def update(self, model, nav_inputs) -> str | None:
    state = classify(model, nav_inputs)
    now = self.clock()
    if state == self._last and (state is None or now < self._next):
      return state
    self._last, self._next = state, now + WRITE_INTERVAL
    try:
      if state is None:
        os.unlink(self.path)
        return None
      # Create a private file in the same tmpfs for atomic replacement.
      fd, tmp = tempfile.mkstemp(dir=os.path.dirname(self.path), prefix='.carrot-noo-')
      try:
        with os.fdopen(fd, 'w') as stream:
          json.dump({'state': state, 'time': now}, stream)
        os.replace(tmp, self.path)
      except OSError:
        os.unlink(tmp)
        raise
    except OSError:
      # A missing or unwritable status file must not interrupt modeld.
      pass
    return state


def read_status(now: float | None = None, path: str = STATUS_PATH) -> str | None:
  now = time.monotonic() if now is None else now
  try:
    with open(path, 'rb') as stream:
      record = json.loads(stream.read(256))
    if record['state'] in STATES and type(record['time']) in (float, int) and 0 <= now - record['time'] < STALE_SECONDS:
      return record['state']
  except (OSError, KeyError, ValueError, TypeError):
    pass
  return None
