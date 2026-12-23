"""Pair current camera frames by exposure time, without assuming a fixed cadence."""
import time

# SOF timestamps are taken in the kernel IRQ callback. EV9 2cc--10 records
# 12.6-13.2 ms skew with both camera streams complete; a 10 ms hard limit
# discarded four usable main frames. Allow bounded IRQ timing jitter while
# staying below half the nominal 50 ms camera period. Do not accept the
# 50-150 ms stale pairs observed during Ioniq camera recovery.
MAX_CAMERA_SKEW_NS = 20_000_000


class FrameMeta:
  frame_id: int = 0
  timestamp_sof: int = 0
  timestamp_eof: int = 0

  def __init__(self, vipc=None):
    if vipc is not None:
      self.frame_id, self.timestamp_sof, self.timestamp_eof = vipc.frame_id, vipc.timestamp_sof, vipc.timestamp_eof


class MainLookahead:
  """Reserve at most one real main exposure on the model thread during USB I/O."""
  # Apply one bound to both clocks. At 20 Hz allow a period and 10 ms
  # capture jitter, measured from the earlier of EOF and receipt.
  MAX_AGE_NS = 60_000_000

  def __init__(self, main):
    self.main = main
    self.pending = None

  def poll(self, *, retry_at=None, defer_until_retry=False):
    """Reserve one successor, or request one more poll during a slow reply."""
    # VisionIPC main conflates. Once a newer exposure arrives, the pending
    # successor can no longer be read. Never block the current inference.
    if self.pending is None:
      # VIPC can publish before the sensor's estimated EOF. Consuming that
      # frame early can make take() reject it before the normal receive.
      if defer_until_retry and retry_at is not None and time.monotonic() < retry_at:
        return retry_at
      try:
        buf = self.main.recv(0)
      except (BlockingIOError, InterruptedError, TimeoutError):
        # A transient miss on this optional poll must not tear down a valid USB request.
        # The normal required receive still runs with its original error handling.
        return retry_at
      if buf is None:
        return retry_at
      self.pending = buf, FrameMeta(self.main), time.monotonic_ns()
    return None

  @classmethod
  def fresh(cls, buf, meta, read_ns):
    now = time.monotonic_ns()
    return (buf.frame_id == meta.frame_id and 0 < meta.timestamp_sof <= meta.timestamp_eof
            and 0 <= now - read_ns <= cls.MAX_AGE_NS and 0 <= now - meta.timestamp_eof <= cls.MAX_AGE_NS)

  def take(self, previous):
    pending, self.pending = self.pending, None
    if pending is not None and previous is not None:
      buf, meta, read_ns = pending
      # Preserve real forward gaps so the existing odometry validity logic
      # sees them. Never reuse a buffer, synthesize ids or retime a frame.
      if (meta.frame_id > previous.frame_id and meta.timestamp_sof > previous.timestamp_sof
          and meta.timestamp_eof > previous.timestamp_eof and self.fresh(buf, meta, read_ns)):
        return pending
    return None


def _receive(client, name, trace):
  started = time.monotonic() if trace is not None else 0.
  buf = client.recv()
  meta = FrameMeta(client)
  if trace is not None:
    trace.append({'camera': name, 'frame_id': meta.frame_id if buf is not None else None,
                  'sof': meta.timestamp_sof if buf is not None else None,
                  'wait_ms': round((time.monotonic() - started) * 1000, 3)})
  return buf, meta


def receive_camera_pair(main, extra=None, *, trace=None, reserved=None):
  """Return a fresh exposure pair, or None after a timeout/bounded resync.

  Camera intervals can alternate between 23 and 77 ms at 20 Hz. Comparing
  against the previous exposure plus half a nominal period drops valid frames.
  Instead, compare the two current exposures and advance only the older one.
  """
  if reserved is None:
    main_buf, main_meta = _receive(main, 'main', trace)
  else:
    main_buf, main_meta, read_ns = reserved
    if trace is not None:
      trace.append({'camera': 'main', 'frame_id': main_meta.frame_id, 'sof': main_meta.timestamp_sof,
                    'wait_ms': 0., 'lookahead': True})
  if main_buf is None:
    return None
  if extra is None:
    return main_buf, main_meta, main_buf, main_meta
  extra_buf, extra_meta = _receive(extra, 'extra', trace)
  for _ in range(10):
    if main_buf is None or extra_buf is None:
      return None
    delta = main_meta.timestamp_sof - extra_meta.timestamp_sof
    if abs(delta) <= MAX_CAMERA_SKEW_NS:
      # Waiting for the wide camera may have invalidated the reserved buffer.
      if reserved is not None and not MainLookahead.fresh(main_buf, main_meta, read_ns):
        return None
      return main_buf, main_meta, extra_buf, extra_meta
    if delta < 0:
      reserved = None
      main_buf, main_meta = _receive(main, 'main', trace)
    else:
      extra_buf, extra_meta = _receive(extra, 'extra', trace)
  return None
