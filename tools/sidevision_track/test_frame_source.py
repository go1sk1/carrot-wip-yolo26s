"""Real H.264/WebRTC frame identity roundtrip, with a CPU camera fixture."""

import asyncio
from collections import deque
from fractions import Fraction
import importlib.util
import logging
from pathlib import Path
import struct
import sys
from types import SimpleNamespace

import av
import numpy as np
from aiortc import RTCConfiguration, RTCPeerConnection, RTCRtpSender

from openpilot.cereal import log


def load_module(name, path, monkeypatch):
  spec = importlib.util.spec_from_file_location(name, path)
  module = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, name, module)
  spec.loader.exec_module(module)
  return module


def test_encoded_source_timestamp_matches_decoded_frame_over_real_webrtc(monkeypatch):
  root = Path(__file__).resolve().parents[2]
  monkeypatch.syspath_prepend(str(root / 'teleoprtc_repo'))
  monkeypatch.setattr('aioice.ice.get_host_addresses', lambda **_: ['127.0.0.1'])
  queue = deque(maxlen=1)

  class Publisher:
    def __init__(self, *_):
      pass

  messaging = SimpleNamespace(
    PubMaster=Publisher,
    SubMaster=Publisher,
    sub_sock=lambda *a, **kw: SimpleNamespace(close=lambda: None),
    recv_one_or_none=lambda *_: queue.popleft() if queue else None,
  )
  monkeypatch.setitem(sys.modules, 'openpilot.cereal.messaging', messaging)
  monkeypatch.setattr(sys.modules['openpilot.cereal'], 'messaging', messaging, raising=False)
  monkeypatch.setitem(sys.modules, 'openpilot.common.realtime', SimpleNamespace(DT_MDL=0.05, DT_DMON=0.1))
  monkeypatch.setitem(sys.modules, 'openpilot.common.swaglog', SimpleNamespace(cloudlog=logging.getLogger('frame-test')))
  video = load_module('frame_test_video', root / 'openpilot/system/webrtc/device/video.py', monkeypatch)
  server = load_module('frame_test_server', root / 'openpilot/system/webrtc/webrtcd.py', monkeypatch)

  async def run():
    left, right = (RTCPeerConnection(RTCConfiguration(iceServers=[])) for _ in range(2))
    channel = left.createDataChannel('sync')
    legacy, sources, decoded = {}, {}, []

    @right.on('datachannel')
    def data_channel(received):
      @received.on('message')
      def message(raw):
        if raw[:4] == b'CVF1':
          _, fid, rtp = struct.unpack('>4sII', raw)
          legacy[rtp] = fid
        elif raw[:4] == b'CVF2':
          _, fid, rtp, stamp = struct.unpack('>4sIIQ', raw)
          sources[rtp] = (fid, stamp)

    track = video.LiveStreamVideoStreamTrack('road', use_source_frame_timestamps=True)
    sender = left.addTrack(track)
    for transceiver in left.getTransceivers():
      transceiver.setCodecPreferences([c for c in RTCRtpSender.getCapabilities('video').codecs if c.mimeType == 'video/H264'])
    session = server.StreamSession.__new__(server.StreamSession)
    session.stream = SimpleNamespace(has_messaging_channel=lambda: True, get_messaging_channel=lambda: channel)
    track.bind_frame_sync(sender, session._send_frame_sync)
    await left.setLocalDescription(await left.createOffer())
    await right.setRemoteDescription(left.localDescription)
    await right.setLocalDescription(await right.createAnswer())
    await left.setRemoteDescription(right.localDescription)
    for _ in range(200):
      if left.connectionState == 'connected' and channel.readyState == 'open':
        break
      await asyncio.sleep(0.01)
    if left.connectionState != 'connected' or channel.readyState != 'open':
      states = (left.connectionState, right.connectionState, channel.readyState)
      await left.close()
      await right.close()
      track.close_sock()
      raise AssertionError(states)
    receiver = right.getTransceivers()[0].receiver
    codec = av.CodecContext.create('libx264', 'w')
    codec.width, codec.height, codec.pix_fmt, codec.time_base = 64, 48, 'yuv420p', Fraction(1, 20)
    codec.options = {'preset': 'ultrafast', 'tune': 'zerolatency', 'crf': '0'}
    capture_times = {}

    async def camera():
      for i in range(28):
        frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), 40 + i * 7, np.uint8), format='bgr24')
        frame.pts, frame.time_base = i, Fraction(1, 20)
        encoded = b''.join(bytes(p) for p in codec.encode(frame))
        event = log.Event.new_message()
        data = event.init('livestreamRoadEncodeData')
        data.idx.frameId, data.idx.timestampEof = 1000 + i, 10_000_000_000 + i * 50_000_000
        capture_times[1000 + i] = data.idx.timestampEof
        data.data = encoded
        queue.append(event)
        await asyncio.sleep(0.05)

    producer = asyncio.create_task(camera())
    try:
      while len(decoded) < 12:
        frame = await asyncio.wait_for(receiver.track.recv(), 3)
        origin = receiver._RTCRtpReceiver__timestamp_mapper._origin
        rtp = (int(frame.pts * frame.time_base * 90000) + origin) & 0xFFFFFFFF
        for _ in range(20):
          if rtp in sources:
            break
          await asyncio.sleep(0.005)
        if rtp not in sources:
          continue  # initial data channel handshake
        fid, stamp = sources[rtp]
        image_id = 1000 + round((float(frame.to_ndarray(format='bgr24').mean()) - 40) / 7)
        assert fid == image_id == legacy[rtp]
        assert stamp == capture_times[image_id]
        decoded.append(fid)
      assert len(set(decoded)) == 12
    finally:
      producer.cancel()
      (outcome,) = await asyncio.gather(producer, return_exceptions=True)
      await left.close()
      await right.close()
      track.close_sock()
      if isinstance(outcome, Exception):
        raise outcome

  asyncio.run(run())
