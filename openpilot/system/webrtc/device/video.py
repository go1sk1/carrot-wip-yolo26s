import asyncio
import logging
import time

import av
from aiortc.mediastreams import VIDEO_CLOCK_RATE, VIDEO_TIME_BASE
from teleoprtc.tracks import TiciVideoStreamTrack

from openpilot.cereal import messaging
from openpilot.common.realtime import DT_MDL, DT_DMON
from openpilot.common.swaglog import cloudlog


class LiveStreamVideoStreamTrack(TiciVideoStreamTrack):
  RECOVERY_LOG_THRESHOLD_SECONDS = 1.0

  camera_to_sock_mapping = {
    "driver": "livestreamDriverEncodeData",
    "wideRoad": "livestreamWideRoadEncodeData",
    "road": "livestreamRoadEncodeData",
  }

  def __init__(self, camera_type: str, *, use_source_frame_timestamps: bool = False):
    dt = DT_DMON if camera_type == "driver" else DT_MDL
    super().__init__(camera_type, dt)

    self._media_step = round(dt * VIDEO_CLOCK_RATE)
    self._logger = logging.getLogger("WebRTCStream")
    self._error_log_at = 0.
    self.last_source_error = None
    self._source_name = self.camera_to_sock_mapping[camera_type]
    self._sock = messaging.sub_sock(self._source_name, conflate=True)
    self._pts = 0
    self._sock_closed = False
    self._timeout_started_at = None
    self._use_source_frame_timestamps = camera_type == "road" and bool(use_source_frame_timestamps)
    self._frame_sync_sender = None
    self._frame_sync_callback = None
    self._last_source_frame_id = None
    self._last_source_timestamp_eof_ns = None
    self._last_sync_frame_id = None
    self._before_packets = self._before_timestamp = None
    self.recv_calls = self.encoded_frames = self.source_errors = 0
    self._bad_packets = 0

  def bind_frame_sync(self, sender, callback) -> None:
    """Publish the RTP timestamp for a source frame after aiortc sent it."""
    self._frame_sync_sender = sender
    self._frame_sync_callback = callback

  def _publish_completed_frame_sync(self) -> None:
    frame_id = self._last_source_frame_id
    if frame_id is None or frame_id == self._last_sync_frame_id:
      return

    sender = self._frame_sync_sender
    callback = self._frame_sync_callback
    if sender is None or callback is None:
      return

    # A muted/empty encoder can consume frames without sending RTP. Only
    # bind the previous frame when aiortc actually sent packets for it.
    # Some older senders expose only the timestamp. A real zero is valid.
    rtp_timestamp = getattr(sender, "_RTCRtpSender__rtp_timestamp", None)
    packets = getattr(sender, "_RTCRtpSender__packet_count", None)
    if rtp_timestamp is None:
      return
    if self._before_packets is not None and packets is not None:
      if packets == self._before_packets:
        return
    elif rtp_timestamp == self._before_timestamp:
      return

    self._last_sync_frame_id = frame_id
    try:
      callback(int(frame_id), int(rtp_timestamp) & 0xFFFFFFFF, self._last_source_timestamp_eof_ns)
    except Exception:
      self._logger.exception("failed to publish frame sync (%s frame=%s)", self._source_name, frame_id)

  async def recv(self):
    self.recv_calls += 1
    self._publish_completed_frame_sync()
    waited = 0
    while True:
      stage = "receive"
      try:
        msg = messaging.recv_one_or_none(self._sock)
        if msg is None:
          await asyncio.sleep(0.005)
          waited += 0.005
          if self._timeout_started_at is None:
            self._timeout_started_at = time.monotonic()
          if waited > 1.0:
            elapsed = time.monotonic() - self._timeout_started_at if self._timeout_started_at is not None else waited
            self._logger.warning("%s frame recv timed out (elapsed=%.2fs pts=%s sock_closed=%s)",
                                 self._source_name, elapsed, self._pts, self._sock_closed)
            cloudlog.warning("[webrtcd-video] %s frame recv timed out (elapsed=%.2fs pts=%s sock_closed=%s)",
                             self._source_name, elapsed, self._pts, self._sock_closed)
            waited = 0
          continue

        if self._timeout_started_at is not None:
          elapsed = time.monotonic() - self._timeout_started_at
          if elapsed >= self.RECOVERY_LOG_THRESHOLD_SECONDS:
            self._logger.info("%s frame recv recovered after %.2fs (pts=%s)", self._source_name, elapsed, self._pts)
            cloudlog.info("[webrtcd-video] %s frame recv recovered after %.2fs (pts=%s)", self._source_name, elapsed, self._pts)
          self._timeout_started_at = None
        waited = 0
        stage = "source"
        evta = getattr(msg, msg.which())
        frame_id = int(evta.idx.frameId)
        stamp = int(getattr(evta.idx, 'timestampEof', 0))
        stage = "packet_header"
        header = bytes(evta.header)
        stage = "packet_data"
        payload = bytes(evta.data)
        stage = "packet"
        packet = av.Packet(header + payload)
        # Avoid private track attributes and floating point PTS across installed
        # teleoprtc/PyAV versions. The camera ID is still the original source ID.
        stage = "timestamp"
        packet.time_base = VIDEO_TIME_BASE
        packet_pts = frame_id * self._media_step if self._use_source_frame_timestamps else self._pts
        packet.pts = packet_pts

        self._pts = packet_pts + self._media_step
        self._last_source_frame_id = frame_id
        self._last_source_timestamp_eof_ns = stamp
        if self._frame_sync_sender is not None:
          self._before_packets = getattr(self._frame_sync_sender, "_RTCRtpSender__packet_count", None)
          self._before_timestamp = getattr(self._frame_sync_sender, "_RTCRtpSender__rtp_timestamp", None)
        self.encoded_frames += 1
        self._bad_packets = 0

        return packet
      except asyncio.CancelledError:
        raise
      except Exception as exc:
        self.source_errors += 1
        self.last_source_error = (stage, type(exc).__name__[:48])
        # Repeated failures must not log two tracebacks per camera frame while
        # the USB path is providing the live feed.
        if time.monotonic() >= self._error_log_at:
          self._error_log_at = time.monotonic() + 5.
          cloudlog.exception("[webrtcd-video] %s failed (%s pts=%s errors=%d)", stage, self._source_name, self._pts, self.source_errors)
        # A broken standby stream must not spend every camera period decoding
        # unreadable packets. The conflated socket resumes with the latest one.
        if self._use_source_frame_timestamps and stage in ("packet_header", "packet_data"):
          self._bad_packets += 1
        await asyncio.sleep(.2 if self._bad_packets >= 4 else .01)

  def close_sock(self):
    if not self._sock_closed and self._sock is not None:
      try:
        self._sock.close()
      except Exception:
        pass
      self._sock_closed = True
    self._frame_sync_sender = None
    self._frame_sync_callback = None

  def codec_preference(self) -> str | None:
    return "H264"
