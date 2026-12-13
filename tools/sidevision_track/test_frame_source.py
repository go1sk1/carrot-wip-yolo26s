"""Real H.264/WebRTC frame identity roundtrip, with a CPU camera fixture."""

import asyncio
from collections import deque
from fractions import Fraction
import importlib.util
import logging
from pathlib import Path
import shutil
import struct
import subprocess
import sys
from types import SimpleNamespace

import av
import numpy as np
import pytest
from aiortc import RTCBundlePolicy, RTCConfiguration, RTCPeerConnection, RTCRtpSender

from openpilot.cereal import log


def load_module(name, path, monkeypatch):
  spec = importlib.util.spec_from_file_location(name, path)
  module = importlib.util.module_from_spec(spec)
  monkeypatch.setitem(sys.modules, name, module)
  spec.loader.exec_module(module)
  return module


@pytest.fixture
def camera_runtime(monkeypatch):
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
  load_module('openpilot.system.webrtc.device.video', root / 'openpilot/system/webrtc/device/video.py', monkeypatch)
  server = load_module('frame_test_server', root / 'openpilot/system/webrtc/webrtcd.py', monkeypatch)
  server._carrot_vision_mode = True
  return queue, server


def test_standby_skips_backlog_before_encoding_and_resumes_at_camera_rate(tmp_path):
  compiler = shutil.which('c++')
  if not compiler:
    pytest.skip('C++ compiler needed for encoder pacing test')
  include = Path(__file__).resolve().parents[2] / 'openpilot/system/loggerd/encoder'
  binary = tmp_path / 'stream_pacing'
  program = """
    #include <cassert>
    #include "stream_pacing.h"
    int main() {
      RoadStreamPacer p;
      assert(p.accept(99, 1, 100000001, 0, true));
      assert(p.accept(100, 1, 2, 1, true));
      assert(!p.accept(101, 1, 2, 2, true));
      assert(p.accept(102, 1, 2, 2, true));
      assert(!p.accept(103, 1, 2, 3, true));
      assert(p.accept(104, 1, 2, 4, true));
      assert(p.accept(105, 1, 2, 0, true));
      assert(!p.accept(106, 1, 2, 0, false));
      assert(!p.accept(107, 1, 100000002, 0, true));
      assert(!p.accept(108, 3, 2, 0, true));
      assert(p.accept(109, 2, 3, 2, true));
      assert(p.accept(UINT32_MAX, 3, 4, 2, true));
      assert(!p.accept(0, 4, 5, 2, true));
      assert(p.accept(1, 5, 6, 2, true));
    }
  """
  subprocess.run([compiler, '-std=c++17', '-I', str(include), '-x', 'c++', '-', '-o', str(binary)],
                 input=program, text=True, check=True)
  subprocess.run([str(binary)], check=True)


def test_packet_builder_uses_public_timebase_and_bounds_repeated_error_logs(camera_runtime, monkeypatch):
  video = sys.modules['openpilot.system.webrtc.device.video']
  track = video.LiveStreamVideoStreamTrack('road', use_source_frame_timestamps=True)
  for name in ('_time_base', '_clock_rate', '_dt'):
    track.__dict__.pop(name, None)
  data = SimpleNamespace(idx=SimpleNamespace(frameId=13123, timestampEof=234567890),
                         header=memoryview(b'header'), data=memoryview(b'payload'))
  msg = SimpleNamespace(which=lambda: 'livestreamRoadEncodeData', livestreamRoadEncodeData=data)
  rows = iter([object(), object(), object(), msg])
  errors = []
  monkeypatch.setattr(video.messaging, 'recv_one_or_none', lambda _: next(rows))
  monkeypatch.setattr(video.cloudlog, 'exception', lambda *args: errors.append(args))
  packet = asyncio.run(track.recv())
  assert packet.pts == 13123 * 4500 and packet.time_base == Fraction(1, 90000)
  assert track._last_source_timestamp_eof_ns == 234567890 and bytes(packet) == b'headerpayload'
  assert (track.source_errors, track.encoded_frames, len(errors)) == (3, 1, 1)
  assert track.last_source_error == ('source', 'AttributeError')


@pytest.mark.parametrize('size', [1901, 8179, 120001])
def test_serialized_road_packet_survives_single_segment_read(camera_runtime, monkeypatch, size):
  video = sys.modules['openpilot.system.webrtc.device.video']
  track = video.LiveStreamVideoStreamTrack('road', use_source_frame_timestamps=True)
  event = log.Event.new_message(num_first_segment_words=64 + (size + 5)//8)
  encoded = event.init('livestreamRoadEncodeData')
  encoded.idx.frameId, encoded.idx.timestampEof = 218, 100200300
  encoded.header, encoded.data = b'start', bytes(range(256)) * (size//256) + bytes(range(size%256))
  packet = event.to_bytes()
  assert struct.unpack_from('<I', packet)[0] == 0
  with log.Event.from_bytes(packet) as decoded:
    monkeypatch.setattr(video.messaging, 'recv_one_or_none', lambda _: decoded)
    received = asyncio.run(asyncio.wait_for(track.recv(), 1))
  assert bytes(received) == b'start' + bytes(encoded.data)
  assert track._last_source_frame_id == 218 and track._last_source_timestamp_eof_ns == 100200300


def test_bad_standby_data_backs_off_and_resumes_only_on_a_real_packet(camera_runtime, monkeypatch):
  video = sys.modules['openpilot.system.webrtc.device.video']
  track = video.LiveStreamVideoStreamTrack('road', use_source_frame_timestamps=True)
  delays = []

  class Broken:
    idx = SimpleNamespace(frameId=77, timestampEof=10000)
    header = b''

    @property
    def data(self):
      raise ValueError('unreadable packet data')

  async def sleep(delay):
    delays.append(delay)

  good = SimpleNamespace(idx=SimpleNamespace(frameId=83, timestampEof=30000), header=b'h', data=b'video')
  rows = iter([Broken()]*5 + [good])
  monkeypatch.setattr(video.messaging, 'recv_one_or_none', lambda _: SimpleNamespace(which=lambda: 'road', road=next(rows)))
  monkeypatch.setattr(video.asyncio, 'sleep', sleep)
  packet = asyncio.run(track.recv())
  assert delays == [.01, .01, .01, .2, .2]
  assert bytes(packet) == b'hvideo' and track._last_source_frame_id == 83
  assert track.last_source_error == ('packet_data', 'ValueError')
  assert track._bad_packets == 0 and track.encoded_frames == 1


def test_encoder_activation_recovers_cleared_parameter_and_failed_write(camera_runtime):
  _, server = camera_runtime
  state = {'active': False, 'fail': True}

  def put(_name, value):
    if state['fail']:
      state['fail'] = False
      raise OSError('temporary Params failure')
    state['active'] = value

  server._carrot_vision_params = SimpleNamespace(get_bool=lambda _: state['active'], put_bool_nonblocking=put)
  sessions = {'viewer': SimpleNamespace(uses_road_camera=True)}
  server._sync_carrot_vision_active(sessions)
  assert server._carrot_vision_active is None
  server._sync_carrot_vision_active(sessions)
  assert state['active']
  state['active'] = False  # manager clears runtime Params during restart
  server._sync_carrot_vision_active(sessions)
  assert state['active']
  server._sync_carrot_vision_active({})
  assert state['active'] is False


@pytest.mark.parametrize('size', [(964, 546), (964, 604)])
def test_encoded_source_timestamp_matches_decoded_frame_over_real_webrtc(camera_runtime, size):
  queue, server = camera_runtime

  async def run():
    right = RTCPeerConnection(RTCConfiguration(iceServers=[], bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
    transceiver = right.addTransceiver('video', direction='recvonly')
    transceiver.setCodecPreferences([c for c in RTCRtpSender.getCapabilities('video').codecs if c.mimeType == 'video/H264'])
    channel = right.createDataChannel('data', ordered=False, maxRetransmits=0)
    legacy, sources, decoded = {}, {}, []

    @channel.on('message')
    def message(raw):
      if raw[:4] == b'CVF1':
        _, fid, rtp = struct.unpack('>4sII', raw)
        legacy[rtp] = fid
      elif raw[:4] == b'CVF2':
        _, fid, rtp, stamp = struct.unpack('>4sIIQ', raw)
        sources[rtp] = (fid, stamp)

    await right.setLocalDescription(await right.createOffer())
    session = server.StreamSession(right.localDescription.sdp, ['road'], [], [], carrot_state=True)
    left = session.stream.peer_connection
    track = session._video_tracks[0]
    try:
      # Exercise the actual answer builder: an offline STUN lookup used to take
      # five seconds, competing with the five-second HTTP proxy deadline.
      answer = await asyncio.wait_for(session.get_answer(), 2)
      await right.setRemoteDescription(answer)
    except BaseException:
      await left.close()
      await right.close()
      track.close_sock()
      raise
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
    width, height = size
    codec.width, codec.height, codec.pix_fmt, codec.time_base = width, height, 'yuv420p', Fraction(1, 20)
    codec.options = {'preset': 'ultrafast', 'tune': 'zerolatency', 'crf': '0'}
    capture_times = {}

    async def camera():
      for i in range(28):
        frame = av.VideoFrame.from_ndarray(np.full((height, width, 3), 40 + i * 7, np.uint8), format='bgr24')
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
        assert (frame.width, frame.height) == size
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


@pytest.mark.parametrize('counter', [False, True])
def test_standby_never_maps_unsent_frames_to_last_rtp_timestamp(camera_runtime, counter):
  queue, _ = camera_runtime
  video = sys.modules['openpilot.system.webrtc.device.video']
  track = video.LiveStreamVideoStreamTrack('road', use_source_frame_timestamps=True)
  sender = SimpleNamespace(_RTCRtpSender__rtp_timestamp=0)
  if counter:
    sender._RTCRtpSender__packet_count = 0
  rows = []
  track.bind_frame_sync(sender, lambda *row: rows.append(row))
  async def step(fid):
    data = SimpleNamespace(idx=SimpleNamespace(frameId=fid, timestampEof=1000+fid), header=b'h', data=b'payload')
    queue.append(SimpleNamespace(which=lambda: 'livestreamRoadEncodeData', livestreamRoadEncodeData=data))
    await track.recv()
  asyncio.run(step(1))
  asyncio.run(step(2))
  assert not rows
  if counter:
    sender._RTCRtpSender__packet_count = 3  # zero is a legal RTP timestamp
  else:
    sender._RTCRtpSender__rtp_timestamp = 11
  asyncio.run(step(3))
  asyncio.run(step(4))
  assert rows == [(2, 0 if counter else 11, 1002)]
  sender._RTCRtpSender__rtp_timestamp = 17
  if counter:
    sender._RTCRtpSender__packet_count += 1
  asyncio.run(step(5))
  assert rows[-1] == (4, 17, 1004) and len(rows) == 2
  track.stop()
