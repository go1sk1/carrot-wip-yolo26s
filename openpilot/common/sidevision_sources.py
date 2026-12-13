"""Bounded, non-conflating history for exact camera/model associations."""

SOURCE_SERVICES = ('roadCameraState', 'modelV2', 'liveCalibration')


class SourceReader:
  MAX_BATCH = 64
  MAX_HISTORY_NS = 2_000_000_000

  def __init__(self, messaging):
    self.messaging = messaging
    self.sockets = {name: messaging.sub_sock(name, conflate=False) for name in SOURCE_SERVICES}

  def drain(self, now_ns):
    for service, socket in self.sockets.items():
      for _ in range(self.MAX_BATCH):
        message = self.messaging.recv_one_or_none(socket)
        if message is None:
          break
        # A producer can publish after this drain's initial clock sample.
        # Keep those new messages; ingress still checks the actual capture
        # timestamp. Old publications cannot renew a source lease.
        if now_ns - message.logMonoTime <= self.MAX_HISTORY_NS:
          yield service, int(message.logMonoTime), bool(message.valid), getattr(message, service)

  def close(self):
    # msgq.ipc_pyx.SubSocket releases its native handle in __dealloc__.
    # Drop ownership even when a transport has no explicit close method.
    sockets, self.sockets = self.sockets, {}
    for socket in sockets.values():
      close = getattr(socket, 'close', None)
      if callable(close):
        close()
