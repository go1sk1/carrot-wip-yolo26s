"""On-demand, read-only road preview for the connected Jetson camera owner."""
import asyncio
import hmac
import struct
import time

from aiohttp import WSMsgType, web

from openpilot.common.sidevision_viewer import is_usb_peer

HEADER = struct.Struct(">4sIQHH")
TIMING = struct.Struct(">II")  # camera age in us at pickup and just before send
SERVICE_TIME = struct.Struct(">I")  # time inside this pull, including the wait for a new exposure
# Integer decimation of the complete NV12 field. Keep Y and interleaved
# chroma aligned, never include DMA padding, and bound USB traffic to <8 MB/s
# at the camera's 20 Hz. No additional VIDC session, JPEG or software H.264.
STEPS = {(1344, 760): 2, (1928, 1208): 3, (2688, 1520): 4}


def boot_ns():
  return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def pack_road(frame, frame_id, eof, *, timed=False, service_time=False):
  import numpy as np
  width, height, stride, offset = frame.width, frame.height, frame.stride, frame.uv_offset
  step = STEPS.get((width, height))
  if not step or stride < width or stride % 2 or offset < height * stride:
    raise ValueError("unsupported_layout")
  pickup_age = boot_ns() - eof
  if frame.frame_id != frame_id or eof <= 0 or not 0 <= pickup_age <= 100_000_000:
    return None
  w, h = (width // step) & ~1, (height // step) & ~1
  # Centre samples in the source grid, including the two spare pixels
  # when the requested luma dimensions must be rounded down to even.
  x, y = (width - (w - 1) * step) // 2, (height - (h - 1) * step) // 2
  raw = frame.data
  luma = np.ndarray((h, w), dtype=np.uint8, buffer=raw, offset=y * stride + x, strides=(step * stride, step))
  uv = np.ndarray((h // 2, w // 2), dtype=np.uint16, buffer=raw,
                  offset=offset + (y // 2) * stride + (x & ~1), strides=(step * stride, 2 * step))
  # Gather directly into the outgoing packet. Do not allocate intermediate
  # contiguous Y/UV arrays or concatenate several full images on the event loop.
  # Reserve the service-time trailer before filling the image. Extending a
  # full packet at dispatch can move the entire NV12 payload on the event loop.
  service_time = timed and service_time
  tail = (TIMING.size if timed else 0) + (SERVICE_TIME.size if service_time else 0)
  packet = bytearray(HEADER.size + w*h*3//2 + tail)
  marker = b"CVN3" if service_time else b"CVN2" if timed else b"CVN1"
  HEADER.pack_into(packet, 0, marker, frame_id, eof, w, h)
  np.ndarray(luma.shape, dtype=luma.dtype, buffer=packet, offset=HEADER.size)[:] = luma
  np.ndarray(uv.shape, dtype=uv.dtype, buffer=packet, offset=HEADER.size + w*h)[:] = uv
  if timed:
    TIMING.pack_into(packet, -tail, pickup_age // 1000, 0)
  # The camera ring may wrap while the copy releases the GIL.
  if frame.frame_id != frame_id or not 0 <= boot_ns() - eof <= 100_000_000:
    return None
  return packet


def road_client():
  from msgq.visionipc import VisionIpcClient, VisionStreamType
  return VisionIpcClient("camerad", VisionStreamType.VISION_STREAM_ROAD, True)


def authorized(streams, session):
  from openpilot.system.webrtc import webrtcd
  params = webrtcd._carrot_vision_params
  return (webrtcd._carrot_vision_mode and params is not None and streams.get(session.identifier) is session
          and session.uses_road_camera and session.stream.peer_connection.connectionState == "connected"
          and params.get_bool("IsOnroad") and not params.get_bool("IsOffroad")
          and params.get_bool("CarrotVisionEnabled") and params.get_bool("CarrotVisionActive"))


# A paced 10 Hz pull can repeatedly pick up the older of two 20 Hz
# exposures. Only a negotiated pull may pass over one buffered frame.
BUFFERED_AGE_NS = 40_000_000
# The new peer also requests a fresh sample after an unpaced pull.
# A camera that exposes every 50 ms and publishes at +32 ms may need
# another 2 ms poll. Keep a 30-34 ms sample instead of missing the pull.
LATEST_AGE_NS = 35_000_000
REPLACEMENT_WAIT_S = .050


def finish_timing(packet, age, service):
  # Only dispatcher-owned durations are filled here. Leave the source
  # timestamp and the age measured at camera pickup untouched.
  if service is None:
    struct.pack_into(">I", packet, -4, age // 1000)
  else:
    struct.pack_into(">II", packet, -8, age // 1000, service // 1000)


def poll_interval(age_ns, latest):
  # The negotiated camera runs at 20 Hz. After an empty poll, coalesce
  # wakeups well before the next exposure. Keep the fine polling boundary
  # and cap the wait independently of the duration of a stalled camera.
  if latest and 0 <= age_ns < 40_000_000:
    return min(.015, max(.005, (40_000_000 - age_ns) / 1e9))
  return .002 if age_ns >= 45_000_000 else .005


async def next_frame(client, previous, *, timed=False, fresh=False, latest=False, service_time=False):
  until = time.monotonic() + 1.
  latest = latest and timed and previous > 0
  first = (fresh or latest) and timed and previous > 0
  threshold = LATEST_AGE_NS if latest else BUFFERED_AGE_NS
  replacing = False
  while time.monotonic() < until:
    if not client.is_connected() and not client.connect(False):
      if replacing:
        return None
      first = False
      await asyncio.sleep(.05)
      continue
    frame = client.recv(timeout_ms=0)
    if frame is not None and client.timestamp_eof > previous:
      stamp = client.timestamp_eof
      if first and threshold <= boot_ns() - stamp <= 100_000_000:
        # Do not copy, cache or re-stamp the old DMA buffer. If the next
        # exposure stalls, release this pull and let the client back off.
        previous = stamp
        replacing = True
        until = time.monotonic() + REPLACEMENT_WAIT_S
      else:
        packet = pack_road(frame, client.frame_id, stamp, timed=timed, service_time=service_time)
        if packet is not None:
          return packet
      first = False
    elif not latest:
      # A v1 peer only requested replacement of an immediately buffered
      # picture. For v2 an empty poll is not an exposure.
      first = False
    # Avoid spinning or blocking the WebRTC event loop while waiting for the
    # next 20 Hz camera frame. Poll more closely only near the expected frame.
    await asyncio.sleep(poll_interval(boot_ns() - previous, latest) if previous else .005)
  if replacing:
    return None
  raise TimeoutError("no_fresh_road_frame")


async def sender_snapshot(owner):
  # The viewer alone cannot distinguish a silent encoder from lost RTP.
  # Record just the road track counters at the instant recovery starts.
  values = {"rtp_sent": None}
  for track in owner._video_tracks:
    if track._source_name == "livestreamRoadEncodeData":
      values.update(recv_calls=track.recv_calls, encoded_frames=track.encoded_frames, source_errors=track.source_errors)
      if getattr(track, "last_source_error", None):
        values["error_stage"], values["error_type"] = track.last_source_error
  try:
    reports = await asyncio.wait_for(owner.stream.peer_connection.getStats(), .15)
    values["rtp_sent"] = sum(r.packetsSent for r in reports.values() if r.type == "outbound-rtp" and r.kind == "video")
  except Exception:
    pass  # Diagnostic failure must not disable recovery.
  return values


async def road_usb(request: web.Request):
  local = request.transport.get_extra_info("sockname") if request.transport else None
  key = request.headers.get("X-Road-Session", "")
  if ("Origin" in request.headers or not is_usb_peer(request.remote, local[0] if local else None)
      or len(key) != 32 or not key.isascii()):
    raise web.HTTPForbidden()
  streams = request.app["streams"]
  owner = next((s for s in streams.values() if hmac.compare_digest(key, getattr(s, "road_usb_key", ""))), None)
  if owner is None or not authorized(streams, owner):
    raise web.HTTPForbidden()
  if getattr(owner, "road_usb_open", False):
    raise web.HTTPConflict()

  owner.road_usb_open = True
  ws = web.WebSocketResponse(max_msg_size=32, compress=False)
  try:
    counters = await sender_snapshot(owner)
    timed = request.headers.get("X-Road-Timing") == "usb-age-v1"
    service_time = timed and request.headers.get("X-Road-Service-Time") == "1"
    if timed:
      counters["timing"] = "usb-age-v1"
    if service_time:
      counters["service_time"] = "us-v1"
    fresh_pull = service_time and request.headers.get("X-Road-Fresh") == "one-v1"
    if fresh_pull:
      counters["fresh_pull"] = "one-v1"
    latest_pull = fresh_pull and request.headers.get("X-Road-Latest") == "one-v2"
    if latest_pull:
      counters["latest_pull"] = "one-v2"
    await ws.prepare(request)
    await ws.send_json(counters)
    client = road_client()
    previous = 0
    # One request per frame. A slow receiver cannot build a send queue.
    while True:
      msg = await ws.receive(timeout=2.)
      requested = boot_ns()
      fresh = fresh_pull and msg.data == b"fresh"
      latest = latest_pull and msg.data == b"latest"
      if msg.type != WSMsgType.BINARY or (msg.data != b"next" and not fresh and not latest) or not authorized(streams, owner):
        break
      try:
        packet = await next_frame(client, previous, timed=timed, fresh=fresh, latest=latest, service_time=service_time)
      except (TimeoutError, ValueError) as exc:
        await ws.send_str("camera_timeout" if isinstance(exc, TimeoutError) else "camera_layout")
        break
      if not authorized(streams, owner):
        break
      if packet is None:
        await ws.send_str("fresh_miss")
        continue
      previous = client.timestamp_eof
      if timed:
        dispatch = boot_ns()
        age = dispatch - previous
        if not 0 <= age <= 100_000_000:
          await ws.send_str("camera_timeout")
          break
        service = dispatch - requested if service_time else None
        if service is not None and not 0 <= service <= 1_500_000_000:
          await ws.send_str("camera_timeout")
          break
        finish_timing(packet, age, service)
      await asyncio.wait_for(ws.send_bytes(packet), .15)
  except (TimeoutError, ConnectionError):
    pass
  finally:
    owner.road_usb_open = False
    if ws.prepared:
      await ws.close()
  return ws
