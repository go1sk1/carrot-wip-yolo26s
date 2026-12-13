"""Simulated padded NV12 buffers and real loopback WebSocket, without vehicle I/O."""
import asyncio
import struct
from types import SimpleNamespace

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import numpy as np
import pytest

from openpilot.system.webrtc import road_usb as road


def camera(width=1344, height=760):
  stride, offset = width+64, (width+64)*(height+8)
  buf = np.full((height*3//2+8, stride), 255, np.uint8)
  buf[:height, :width] = 90
  buf[:16, :16] = 16
  buf[height-16:height, width-16:width] = 235
  buf[height+8:, 0:width:2] = 70
  buf[height+8:, 1:width:2] = 110
  return SimpleNamespace(frame_id=7, width=width, height=height, stride=stride, uv_offset=offset, data=buf)


@pytest.mark.parametrize("source,target", [
  ((1928, 1208), (642, 402)), ((1344, 760), (672, 380)), ((2688, 1520), (672, 380)),
])
def test_usb_layout_identity_and_chroma(source, target):
  frame = camera(*source)
  now = road.boot_ns()
  buf = road.pack_road(frame, 7, now)
  assert road.HEADER.unpack_from(buf) == (b"CVN1", 7, now, *target)
  area = target[0]*target[1]
  assert len(buf) == road.HEADER.size + area*3//2 < 400000
  pixels = buf[road.HEADER.size:]
  assert (pixels[0], pixels[area-1]) == (16, 235)
  assert 255 not in pixels
  assert pixels[area:] == bytes([70, 110])*(area//4)
  timed = road.pack_road(frame, 7, now, timed=True)
  assert road.HEADER.unpack_from(timed) == (b"CVN2", 7, now, *target)
  assert timed[road.HEADER.size:-road.TIMING.size] == pixels
  assert len(timed) < 400000


@pytest.mark.parametrize("size", [(1344, 760), (1928, 1208), (2688, 1520)])
def test_single_buffer_preserves_every_sample_and_discards_padding(size):
  frame = camera(*size)
  frame.data[:] = np.random.default_rng(29).integers(0, 256, frame.data.shape, np.uint8)
  packet = road.pack_road(frame, 7, road.boot_ns())
  _, _, _, w, h = road.HEADER.unpack_from(packet)
  step = road.STEPS[size]
  x, y = (frame.width-(w-1)*step)//2, (frame.height-(h-1)*step)//2
  luma = frame.data[y:y+h*step:step, x:x+w*step:step]
  uv = frame.data[frame.height+8:].view(np.uint16)[y//2:y//2+h//2*step:step, x//2:x//2+w//2*step:step]
  assert packet[road.HEADER.size:] == luma.tobytes()+uv.tobytes()


def test_rejects_stale_recycled_and_unknown_buffers(monkeypatch):
  now = 20_000_000_000
  monkeypatch.setattr(road, 'boot_ns', lambda: now)
  frame = camera()
  for fid, stamp in [(7, 0), (7, now+1), (7, now-100_000_001), (6, now)]:
    assert road.pack_road(frame, fid, stamp) is None
  frame.width = 760
  with pytest.raises(ValueError):
    road.pack_road(frame, 7, now)
  frame = camera()
  frame.uv_offset = frame.width
  with pytest.raises(ValueError):
    road.pack_road(frame, 7, now)
  ids = iter((7, 8))
  class Recycling:
    @property
    def frame_id(self):
      return next(ids)
  changed = Recycling()
  changed.__dict__.update(vars(camera()))
  assert road.pack_road(changed, 7, now) is None


def test_single_connected_road_owner_and_live_switches(monkeypatch):
  from openpilot.system import webrtc
  state = {"IsOnroad": True, "IsOffroad": False, "CarrotVisionEnabled": True, "CarrotVisionActive": True}
  server = SimpleNamespace(_carrot_vision_params=SimpleNamespace(get_bool=state.get), _carrot_vision_mode=True)
  monkeypatch.setattr(webrtc, 'webrtcd', server, raising=False)
  async def stats():
    return {}
  peer = SimpleNamespace(connectionState='connected', getStats=stats)
  owner = SimpleNamespace(identifier='id', road_usb_key='a'*32, uses_road_camera=True, _video_tracks=[],
                          stream=SimpleNamespace(peer_connection=peer))
  streams = {'id': owner}
  assert road.authorized(streams, owner)
  for field in state:
    state[field] = not state[field]
    assert not road.authorized(streams, owner)
    state[field] = not state[field]
  peer.connectionState = 'failed'
  assert not road.authorized(streams, owner)
  peer.connectionState = 'connected'
  assert not road.authorized({'id': object()}, owner)
  assert road.is_usb_peer('192.168.60.2', '192.168.60.1')
  assert not road.is_usb_peer('192.168.55.2', '192.168.60.1')
  assert not road.is_usb_peer('192.168.60.2', '127.0.0.1')
  app = web.Application()
  app['streams'] = streams
  app.router.add_get('/road-usb', road.road_usb)
  frame = camera()
  client = SimpleNamespace(is_connected=lambda: True, frame_id=7, timestamp_eof=0)
  def recv(timeout_ms):
    assert timeout_ms == 0
    client.timestamp_eof = road.boot_ns()
    return frame
  client.recv = recv
  monkeypatch.setattr(road, 'road_client', lambda: client)

  async def run():
    async with TestClient(TestServer(app)) as http:
      key = {'X-Road-Session': owner.road_usb_key}
      async def refused(headers, status=403):
        with pytest.raises(aiohttp.WSServerHandshakeError) as error:
          await http.ws_connect('/road-usb', headers=headers)
        assert error.value.status == status
      await refused(key)
      monkeypatch.setattr(road, 'is_usb_peer', lambda *_: True)
      await refused({})
      await refused({'X-Road-Session': 'x'*32})
      await refused({**key, 'Origin': 'https://example.org'})
      async with http.ws_connect('/road-usb', headers=key) as ws:
        assert (await ws.receive_json()) == {'rtp_sent': 0}
        await refused(key, 409)
        await ws.send_bytes(b'next')
        assert road.HEADER.unpack_from(await ws.receive_bytes())[1] == 7
        state['CarrotVisionEnabled'] = False
        await ws.send_bytes(b'next')
        assert (await ws.receive(timeout=1.)).type == aiohttp.WSMsgType.CLOSE
      assert not owner.road_usb_open
      state["CarrotVisionEnabled"] = True
      async with http.ws_connect('/road-usb', headers={**key, 'X-Road-Timing': 'usb-age-v1'}) as ws:
        assert (await ws.receive_json())['timing'] == 'usb-age-v1'
        await ws.send_bytes(b'next')
        buf = await ws.receive_bytes()
        assert road.HEADER.unpack_from(buf) == (b'CVN2', 7, client.timestamp_eof, 672, 380)
        pickup, dispatch = road.TIMING.unpack_from(buf, -road.TIMING.size)
        assert 0 <= pickup <= dispatch <= 100_000
      async with http.ws_connect('/road-usb', headers={**key, 'X-Road-Timing': 'usb-age-v1',
                                                       'X-Road-Service-Time': '1'}) as ws:
        assert (await ws.receive_json())['service_time'] == 'us-v1'
        start = road.boot_ns()
        await ws.send_bytes(b'next')
        timed = await ws.receive_bytes()
        elapsed = road.boot_ns() - start
        assert road.HEADER.unpack_from(timed) == (b'CVN3', 7, client.timestamp_eof, 672, 380)
        assert timed[road.HEADER.size:-12] == buf[road.HEADER.size:-8]
        pickup, dispatch, service = struct.unpack_from('>III', timed, -12)
        assert 0 <= pickup <= dispatch <= service <= elapsed // 1000
  asyncio.run(run())


@pytest.mark.parametrize('fresh,age_ms,expected', [(False, 64, 7), (True, 39, 7), (True, 40, 8), (True, 64, 8)])
def test_paced_pull_picks_one_new_exposure_with_original_identity(monkeypatch, fresh, age_ms, expected):
  # First sample is already buffered after the viewer paced a busy model.
  # An older or repeated publication cannot become the replacement.
  now = 20_000_000_000
  stamp = now - age_ms * 1_000_000
  client = SimpleNamespace(is_connected=lambda: True)
  frame = camera()
  ids = iter((7, 7, 6, 8, 9))

  def recv(timeout_ms):
    assert timeout_ms == 0
    fid = next(ids)
    client.frame_id = frame.frame_id = fid
    client.timestamp_eof = stamp + (fid - 7) * 50_000_000
    frame.data[0:16, 0:16] = fid
    return frame

  client.recv = recv
  monkeypatch.setattr(road, 'boot_ns', lambda: now)
  async def advance(_):
    nonlocal now
    now += 10_000_000
  monkeypatch.setattr(road.asyncio, 'sleep', advance)
  packet = asyncio.run(road.next_frame(client, stamp-100_000_000, timed=True, fresh=fresh))
  assert road.HEADER.unpack_from(packet)[1:3] == (expected, stamp + (expected-7)*50_000_000)
  assert packet[road.HEADER.size] == expected
  assert road.TIMING.unpack_from(packet, -road.TIMING.size)[0] == (now-client.timestamp_eof)//1000


def test_paced_pull_skips_only_immediate_buffer_and_never_spins(monkeypatch):
  now = 20_000_000_000
  monkeypatch.setattr(road, 'boot_ns', lambda: now)
  frame = camera()
  client = SimpleNamespace(is_connected=lambda: True, frame_id=7, timestamp_eof=now-65_000_000)
  for samples in ((None, frame), (frame,)):
    stream = iter(samples)
    client.recv = lambda timeout_ms, source=stream: next(source, None)
    packet = asyncio.run(asyncio.wait_for(road.next_frame(client, now-150_000_000, timed=True, fresh=True), .4))
    if len(samples) == 1:
      assert packet is None
    else:
      assert road.HEADER.unpack_from(packet)[1] == 7


def test_fresh_pull_protocol_requires_opt_in_and_checks_owner_again(monkeypatch):
  source = SimpleNamespace(is_connected=lambda: True)
  frame = camera()
  sequence = iter([(7, 12), (8, 65), (9, 15), (10, 67)])
  def recv(timeout_ms):
    sample = next(sequence, None)
    if sample is None:
      return None
    fid, age = sample
    source.frame_id = frame.frame_id = fid
    source.timestamp_eof = road.boot_ns() - age*1_000_000
    return frame
  source.recv = recv

  owner = SimpleNamespace(road_usb_key='c'*32, _video_tracks=[])
  monkeypatch.setattr(road, 'authorized', lambda s, o: s.get('id') is o)
  monkeypatch.setattr(road, 'road_client', lambda: source)
  monkeypatch.setattr(road, 'is_usb_peer', lambda *_: True)
  app = web.Application()
  app['streams'] = {'id': owner}
  app.router.add_get('/road-usb', road.road_usb)
  headers = {'X-Road-Session': owner.road_usb_key, 'X-Road-Timing': 'usb-age-v1', 'X-Road-Service-Time': '1'}

  async def run():
    async with TestClient(TestServer(app)) as http:
      async with http.ws_connect('/road-usb', headers=headers) as ws:
        assert 'fresh_pull' not in await ws.receive_json()
        await ws.send_bytes(b'fresh')
        assert (await ws.receive(timeout=1.)).type == aiohttp.WSMsgType.CLOSE
      async with http.ws_connect('/road-usb', headers={**headers, 'X-Road-Fresh': 'one-v1'}) as ws:
        assert (await ws.receive_json())['fresh_pull'] == 'one-v1'
        await ws.send_bytes(b'next')
        assert road.HEADER.unpack_from(await ws.receive_bytes())[1] == 7
        await asyncio.sleep(.085)
        await ws.send_bytes(b'fresh')
        packet = await ws.receive_bytes()
        assert road.HEADER.unpack_from(packet)[:3] == (b'CVN3', 9, source.timestamp_eof)
        pickup, dispatch, service = struct.unpack_from('>III', packet, -12)
        assert 15_000 <= pickup <= dispatch <= 100_000
        assert service >= 2000
        await asyncio.sleep(.085)
        await ws.send_bytes(b'fresh')
        assert await ws.receive_str(timeout=1.) == 'fresh_miss'
        def revoke(timeout_ms):
          app['streams'].clear()
          frame.frame_id = source.frame_id = 11
          source.timestamp_eof = road.boot_ns()
          return frame
        source.recv = revoke
        await ws.send_bytes(b'next')
        assert (await ws.receive(timeout=1.)).type == aiohttp.WSMsgType.CLOSE

  asyncio.run(run())


@pytest.mark.parametrize('first_poll', [True, False])
@pytest.mark.parametrize('age,expected', [(21, 7), (29, 7), (30, 7), (34, 7), (35, 8), (39, 8), (67, 8)])
def test_latest_request_checks_the_first_real_exposure(monkeypatch, first_poll, age, expected):
  now = 40_000_000_000
  frame = camera()
  source = SimpleNamespace(is_connected=lambda: True)
  frames = iter(([None] if not first_poll else []) + [7, None, 8, 9])
  def recv(timeout_ms):
    assert timeout_ms == 0
    fid = next(frames)
    if fid is None:
      return None
    frame.frame_id = source.frame_id = fid
    source.timestamp_eof = now - age*1_000_000 if fid == 7 else now - 21_000_000
    frame.data[0:16, 0:16] = fid
    return frame
  async def delay(seconds):
    nonlocal now
    now += 25_000_000
  source.recv = recv
  monkeypatch.setattr(road, 'boot_ns', lambda: now)
  monkeypatch.setattr(road.asyncio, 'sleep', delay)
  packet = asyncio.run(road.next_frame(source, now-150_000_000, timed=True, latest=True))
  assert road.HEADER.unpack_from(packet)[1:3] == (expected, source.timestamp_eof)
  assert packet[road.HEADER.size] == expected
  assert road.TIMING.unpack_from(packet, -road.TIMING.size)[0] == (now-source.timestamp_eof)//1000


def test_latest_usb_negotiation_and_single_replacement(monkeypatch):
  source = SimpleNamespace(is_connected=lambda: True)
  frame = camera()
  sequence = iter([(7, 20), (8, 36), (9, 32), (10, 52)])
  def recv(timeout_ms):
    sample = next(sequence, None)
    if sample is None:
      return None
    fid, age = sample
    source.frame_id = frame.frame_id = fid
    source.timestamp_eof = road.boot_ns() - age*1_000_000
    return frame
  source.recv = recv
  owner = SimpleNamespace(road_usb_key='e'*32, _video_tracks=[])
  monkeypatch.setattr(road, 'authorized', lambda streams, item: streams.get('id') is item)
  monkeypatch.setattr(road, 'road_client', lambda: source)
  monkeypatch.setattr(road, 'is_usb_peer', lambda *_: True)
  app = web.Application()
  app['streams'] = {'id': owner}
  app.router.add_get('/road-usb', road.road_usb)
  headers = {'X-Road-Session': owner.road_usb_key, 'X-Road-Timing': 'usb-age-v1', 'X-Road-Service-Time': '1', 'X-Road-Fresh': 'one-v1'}

  async def run():
    async with TestClient(TestServer(app)) as http:
      async with http.ws_connect('/road-usb', headers=headers) as ws:
        assert 'latest_pull' not in await ws.receive_json()
        await ws.send_bytes(b'latest')
        assert (await ws.receive(timeout=1.)).type == aiohttp.WSMsgType.CLOSE
      async with http.ws_connect('/road-usb', headers={**headers, 'X-Road-Latest': 'one-v2'}) as ws:
        assert (await ws.receive_json())['latest_pull'] == 'one-v2'
        await ws.send_bytes(b'next')
        assert road.HEADER.unpack_from(await ws.receive_bytes())[1] == 7
        await asyncio.sleep(.065)
        await ws.send_bytes(b'latest')
        packet = await ws.receive_bytes()
        assert road.HEADER.unpack_from(packet)[:3] == (b'CVN3', 9, source.timestamp_eof)
        await asyncio.sleep(.065)
        await ws.send_bytes(b'latest')
        assert await ws.receive_str(timeout=1.) == 'fresh_miss'
  asyncio.run(run())


@pytest.mark.parametrize('size', list(road.STEPS))
def test_service_packet_never_resizes_and_keeps_original_exposure(monkeypatch, size):
  frame = camera(*size)
  now = 3_000_000_000
  monkeypatch.setattr(road, 'boot_ns', lambda: now)
  legacy = road.pack_road(frame, 7, now-25_000_000, timed=True)
  service = road.pack_road(frame, 7, now-25_000_000, timed=True, service_time=True)
  assert len(service) == len(legacy)+4
  assert service[:4] == b'CVN3' and service[4:-4] == legacy[4:]
  with memoryview(service) as view:
    road.finish_timing(service, 29_000_000, 6_000_000)
    assert struct.unpack_from('>III', view, -12) == (25_000, 29_000, 6_000)
    assert view[4:-12] == legacy[4:-8]
  road.finish_timing(legacy, 28_000_000, None)
  assert struct.unpack_from('>II', legacy, -8) == (25_000, 28_000)


def test_negotiated_poll_skips_only_early_empty_wakeups():
  # One ordinary 20 Hz camera cycle. Wake in time for the previous 45 ms
  # fine-poll boundary without depending on the clocks of the USB peer.
  def polls(latest):
    age_ns, ticks = 0, []
    while age_ns < 50_000_000:
      ticks.append(age_ns)
      age_ns += round(road.poll_interval(age_ns, latest)*1e9)
    return ticks
  old, new = polls(False), polls(True)
  assert len(new) < len(old)
  assert 40_000_000 in new
  assert [n for n in new if n>=40_000_000] == [n for n in old if n>=40_000_000]
  for age in (-1, 40_000_000, 44_000_000, 45_000_000, 100_000_000):
    assert road.poll_interval(age, True) == road.poll_interval(age, False)
