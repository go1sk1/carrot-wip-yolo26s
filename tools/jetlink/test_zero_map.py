"""N16 empty inline maps, through the deployed protocol-2 reader."""
import json

import numpy as np
import pytest

from test_output_projection import pair
from test_nav_rl import SPEC
from jetlink import block_codec as block, deferred_map, packed_codec as maps, protocol as P, request_chunks
from jetlink.transport.base import LinkError, Message
from server import CarrotSession


def connect(monkeypatch, **peer):
  client, session, loaded, _ = pair()
  wire = client.t
  wire_type = type(wire)
  # Exercise hello including the transport's opt-in, without accessing USB.
  monkeypatch.setattr(wire_type, '_send_bounded_request', None, raising=False)
  monkeypatch.setattr(wire, '_prepare_bounded_requests', lambda: True, raising=False)
  response = {'protocol': 2, 'carrot_host': 'jetson', 'stateful_v2': True, maps.CAPABILITY: True,
              block.CAPABILITY: True, deferred_map.CAPABILITY: deferred_map.descriptor(),
              request_chunks.CAPABILITY: request_chunks.descriptor(), **peer}
  wire.handler = lambda m: wire.send(P.Msg.HELLO_RESP, m.seq, (json.dumps(response).encode(),))
  client.hello()
  session.__class__ = CarrotSession
  session.deferred_maps = deferred_map.Receiver()
  session.deferred_negotiated = True
  session.telemetry.health = None
  wire.handler = lambda m: session._infer(loaded, m)
  return client, loaded, response


def context():
  ctx = np.arange(SPEC.packed_nelem, dtype=np.float32) * .0625
  start = maps._layout(SPEC) // 4
  ctx[start:start+maps.MAP_PIXELS] = 0
  return ctx


@pytest.mark.skipif(block.library() is None, reason='requires host liblz4')
def test_zero_map_roundtrip_current_camera_scalars_and_navigation(monkeypatch):
  client, loaded, _ = connect(monkeypatch)
  assert client._zero_map_lz4 and not client._lz4
  monkeypatch.setattr(block, 'encode', lambda *a: pytest.fail('full image compressor called'))
  rng = np.random.default_rng(75)
  # Do not infer a gap from an inference sequence, or reuse any input bytes.
  for seq, value in enumerate((0, 2, 0, 255, 0), 1):
    image = rng.integers(0, 256, SPEC.warped_shape, dtype=np.uint8)
    ctx = context()
    ctx[-1] = seq + .125
    ctx[12 + (seq*733) % maps.MAP_PIXELS] = value
    token = client.infer_begin(image, ctx, seq, reset=(seq == 1), nav_metadata=(0, 0, 0))
    assert client.flush_map() == 0
    assert np.isfinite(client.infer_end(token)).all()
    req = client.t.requests[-1]
    fid, flags = P.unpack_infer_req(req.payload)
    assert fid == seq and flags & maps.FLAG and not flags & deferred_map.FLAG
    assert bool(flags & block.FLAG) == (value == 0)
    assert bool(flags & P.Flag.RESET_QUEUES) == (seq == 1)
    assert len(req.payload) == client.last_request_bytes
    if not value:
      assert len(req.payload) < SPEC.warped_nbytes + 3000
    assert loaded.host_inputs['new_img'].tobytes() == image.astype(np.float32).tobytes()
    assert b''.join(loaded.host_inputs[k].tobytes() for k in SPEC.packed_shapes) == ctx.tobytes()


@pytest.mark.parametrize(('cap', 'bad'), [(block.CAPABILITY, False), (block.CAPABILITY, 1), (maps.CAPABILITY, False),
                                         (deferred_map.CAPABILITY, {}), (request_chunks.CAPABILITY, {}), ('carrot_host', 'mac')])
def test_rehello_rechecks_every_capability(monkeypatch, cap, bad):
  client, _, response = connect(monkeypatch)
  assert client._zero_map_lz4
  response[cap] = bad
  client.t.handler = lambda m: client.t.send(P.Msg.HELLO_RESP, m.seq, (json.dumps(response).encode(),))
  client.hello()
  assert not client._zero_map_lz4
  client.t.handler = lambda m: None
  client.infer_begin(np.zeros(SPEC.warped_shape, np.uint8), context(), 12,
                     nav_metadata=(0, 0, 0) if client.deferred_map_available else None)
  assert not P.unpack_infer_req(client.t.requests[-1].payload)[1] & block.FLAG


def test_failed_native_setup_never_uses_shortcut(monkeypatch):
  client, _, response = connect(monkeypatch)
  client.t.handler = lambda m: client.t.send(P.Msg.HELLO_RESP, m.seq, (json.dumps(response).encode(),))
  monkeypatch.setattr(client.t, '_prepare_bounded_requests', lambda: False)
  client.hello()
  assert not client._zero_map_lz4


@pytest.mark.parametrize('value', [-0., .5, -1., 256., np.inf, np.nan])
def test_noncanonical_input_retains_original_float_bytes(monkeypatch, value):
  client, _, _ = connect(monkeypatch)
  client.t.handler = lambda m: None
  ctx = context()
  ctx[12] = value
  client.infer_begin(np.zeros(SPEC.warped_shape, np.uint8), ctx, 5, nav_metadata=(0, 0, 0))
  raw = client.t.requests[-1].payload
  assert not P.unpack_infer_req(raw)[1] & (block.FLAG | maps.FLAG)
  assert bytes(raw[-ctx.nbytes:]) == ctx.tobytes()


def test_map_reference_is_never_a_literal_block(monkeypatch):
  client, _, _ = connect(monkeypatch)
  client.t.handler = lambda m: None
  now = deferred_map.time.monotonic_ns()
  client.infer_begin(np.zeros(SPEC.warped_shape, np.uint8), context(), 5, nav_metadata=(77, now, now+500_000_000))
  assert client.flush_map() > 0
  client.infer_begin(np.zeros(SPEC.warped_shape, np.uint8), context(), 6, nav_metadata=(77, now, now+500_000_000))
  flags = P.unpack_infer_req(client.t.requests[-1].payload)[1]
  assert client.last_map_used and flags & deferred_map.FLAG and not flags & block.FLAG


@pytest.mark.skipif(block.library() is None, reason='requires host liblz4')
def test_chunk_reassembly_crc_and_truncation(monkeypatch):
  client, _, _ = connect(monkeypatch)
  client.t.handler = lambda m: None
  client.infer_begin(np.zeros(SPEC.warped_shape, np.uint8), context(), 7, nav_metadata=(0, 0, 0))
  req = client.t.requests[-1]
  parts = []
  request_chunks.send(lambda k, s, p, **kwargs: parts.append(Message(k, s, 0, memoryview(b''.join(p)))),
                      req.msg_type, req.seq, (req.payload,))
  assert len(parts) == 13
  for corrupt in (False, True):
    reader = request_chunks.Receiver()
    for item in parts[:-1]:
      assert reader.accept(item, 0) is None
    last = parts[-1]
    if corrupt:
      last.payload = memoryview(bytes(last.payload[:-1]) + bytes([last.payload[-1] ^ 1]))
      with pytest.raises(LinkError):
        reader.accept(last, 0)
    else:
      assert bytes(reader.accept(last, 0).payload) == bytes(req.payload)
  payload = req.payload[P.INFER_REQ_SIZE:]
  with pytest.raises(ValueError):
    block.decode(payload[:-1], SPEC.warped_nbytes + SPEC.packed_nbytes - 3 * maps.MAP_PIXELS)
