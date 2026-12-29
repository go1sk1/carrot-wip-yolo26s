"""Offline same-frame preparation order, exact bytes and failure drain."""
from concurrent.futures import Future
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.selfdrive.modeld.jetlink import contracts, link, model, shared_input
from openpilot.selfdrive.modeld.jetlink.inputs import fill_inputs
from test_nav_rl import buffers, frame_inputs
from test_nav_rl import SPEC
from test_hotplug_resources import joining_model
from jetlink import parallax_wire as px


def fake_warp(monkeypatch, calls, read_error=False):
  monkeypatch.setitem(sys.modules, 'tinygrad', NS(Tensor=NS(from_blob=lambda *a, **kw: object())))
  warp = object.__new__(model.Warp)
  warp.size = 16
  warp.blobs = {}
  warp.transforms = {k: np.eye(3, dtype=np.float32) for k in ('tfm', 'big_tfm')}
  warp.inputs = {}
  output = np.arange(16, dtype=np.uint8)
  def submit(**kw):
    calls.append('submit')
    def read():
      calls.append('read')
      if read_error:
        raise RuntimeError('GPU read failed')
      return output
    def copyout(dest):
      dest[:] = memoryview(read()).cast('B')
    return NS(numpy=read, shape=output.shape, _buffer=lambda: NS(copyout=copyout))
  warp.run_warp = submit
  return warp, {k: NS(data=output) for k in ('img', 'big_img')}, {k: np.eye(3) for k in ('img', 'big_img')}


def test_overlap_preserves_every_image_context_and_desire_bit(monkeypatch):
  calls = []
  warp, bufs, transforms = fake_warp(monkeypatch, calls)
  original, old_views = buffers()
  candidate, new_views = buffers()
  old_desire, new_desire = np.zeros(8, np.float32), np.zeros(8, np.float32)
  inputs = frame_inputs()
  for have_route in (True, True, False):
    if not have_route:
      del inputs['nav_map'], inputs['navigation']
    fill_inputs(old_views, inputs, old_desire)
    expected_image = warp(bufs, transforms)
    calls.clear()
    def prepare():
      calls.append('prepare')
      fill_inputs(new_views, inputs, new_desire)
    actual_image = warp(bufs, transforms, prepare=prepare)
    assert calls == ['submit', 'prepare', 'read']
    assert actual_image.tobytes() == expected_image.tobytes()
    assert candidate.tobytes() == original.tobytes()
    assert new_desire.tobytes() == old_desire.tobytes()


def test_invalid_context_still_drains_gpu_before_raising(monkeypatch):
  calls = []
  warp, bufs, transforms = fake_warp(monkeypatch, calls)
  _, views = buffers()
  inputs = frame_inputs()
  inputs['navigation'][3] = np.nan
  def prepare():
    calls.append('prepare')
    fill_inputs(views, inputs, np.zeros(8, np.float32))
  with pytest.raises(ValueError, match='Invalid Jetlink navigation'):
    warp(bufs, transforms, prepare=prepare)
  assert calls == ['submit', 'prepare', 'read']


def test_gpu_read_failure_is_not_replaced_with_a_previous_image(monkeypatch):
  calls = []
  warp, bufs, transforms = fake_warp(monkeypatch, calls, read_error=True)
  with pytest.raises(RuntimeError, match='GPU read failed'):
    warp(bufs, transforms, prepare=lambda: calls.append('prepare'))
  assert calls == ['submit', 'prepare', 'read']


@pytest.mark.parametrize("overlap", [True, False])
def test_joining_adapter_prepares_same_frame_before_usb(monkeypatch, overlap):
  monkeypatch.setenv("JETLINK_CPU_OVERLAP", str(int(overlap)))
  m = joining_model(monkeypatch)
  calls = []
  m.warp, bufs, transforms = fake_warp(monkeypatch, calls)
  m.spec = SPEC
  m.packed, m.views = buffers()
  m.source_sof = 123456
  inputs = frame_inputs()
  expected, views = buffers()
  desire = np.zeros(8, np.float32)
  original_fill = model.fill_inputs
  def fill(*args):
    calls.append('prepare')
    original_fill(*args)
  monkeypatch.setattr(model, 'fill_inputs', fill)
  def infer(image, packed, frame, reset, source_sof):
    calls.append('usb')
    assert calls == (['submit', 'prepare', 'read', 'usb'] if overlap else ['prepare', 'submit', 'read', 'usb'])
    assert frame == m.frame and reset == (frame == 1) and source_sof == 123456
    assert image.tobytes() == np.arange(16, dtype=np.uint8).tobytes()
    assert packed.tobytes() == expected.tobytes()
    assert m.prev_desire.tobytes() == desire.tobytes()
    return np.zeros(SPEC.output_nelem, np.float32)
  m.client = NS(image_buffer=lambda: None, infer=infer, timings=(0, 0, 0), close=lambda: pytest.fail('unexpected fallback'))
  for frame in range(1, 33):
    inputs['desire_pulse'][:] = np.eye(8, dtype=np.float32)[frame % 8]
    if frame == 16:
      del inputs['nav_map'], inputs['navigation']
    original_fill(views, inputs, desire)
    calls.clear()
    assert m.run(bufs, transforms, inputs, False) == 'external'


@pytest.mark.parametrize('failure', ['context', 'gpu', 'usb'])
def test_joining_adapter_drains_before_fault_and_local_fallback(monkeypatch, tmp_path, failure):
  m = joining_model(monkeypatch)
  calls = []
  m.warp, bufs, transforms = fake_warp(monkeypatch, calls, read_error=failure == 'gpu')
  m.spec = SPEC
  m.packed, m.views = buffers()
  m.active = True
  inputs = frame_inputs()
  if failure == 'context': inputs['navigation'][3] = np.nan
  def infer(*a, **kw):
    calls.append('usb')
    assert failure == 'usb'
    raise ConnectionError('bounded USB timeout')
  m.client = NS(image_buffer=lambda: None, infer=infer, close=lambda: calls.append('close'))
  m.small.reset = lambda: calls.append('reset')
  def fallback(*a):
    calls.append('local')
    return 'local'
  m.small.run = fallback
  monkeypatch.setattr(model, 'FAULT', tmp_path / 'fault')
  assert m.run(bufs, transforms, inputs, False) == 'local'
  assert calls == ['submit', 'read', *(['usb'] if failure == 'usb' else []), 'close', 'reset', 'local']
  assert (tmp_path / 'fault').exists() and not m.active and m.client is None


@pytest.mark.parametrize('fault', ['shape', 'dtype', 'strided', 'readonly'])
def test_invalid_shared_destination_still_drains_submitted_gpu(fault):
  calls = []
  result = NS(shape=(16,), numpy=lambda: calls.append('drain'))
  target = np.zeros(16, np.uint8)
  if fault == 'shape': target = target.reshape(2, 8)
  if fault == 'dtype': target = target.astype(np.float32)
  if fault == 'strided': target = np.zeros(32, np.uint8)[::2]
  if fault == 'readonly': target.flags.writeable = False
  with pytest.raises(ValueError, match='invalid warp destination'):
    model.Warp.read_result(result, target)
  assert calls == ['drain']


@pytest.mark.parametrize('bad_context', [False, True])
def test_same_submission_copyout_uses_reserved_buffer_and_keeps_fence(monkeypatch, bad_context):
  calls = []
  warp, bufs, transforms = fake_warp(monkeypatch, calls)
  target = np.zeros(16, np.uint8)
  def prepare():
    calls.append('prepare')
    if bad_context: raise ValueError('bad context')
  if bad_context:
    with pytest.raises(ValueError, match='bad context'):
      warp(bufs, transforms, prepare=prepare, output_buffer=target)
  else:
    assert warp(bufs, transforms, prepare=prepare, output_buffer=target) is target
  assert calls == ['submit', 'prepare', 'read']
  assert target.tobytes() == np.arange(16, dtype=np.uint8).tobytes()


@pytest.mark.parametrize('overlap', [False, True])
def test_n16_join_packs_owned_slot_and_polls_this_frames_map_once(monkeypatch, overlap):
  monkeypatch.setenv('JETLINK_CPU_OVERLAP', str(int(overlap)))
  m = joining_model(monkeypatch)
  calls = []
  m.warp, bufs, transforms = fake_warp(monkeypatch, calls)
  packed, _ = buffers()
  packed.fill(np.nan)
  observed = []
  def borrow():
    calls.append('own')
    return None

  def infer(image, actual, frame, reset, source_sof):
    assert actual is packed
    observed.append(actual.copy())
    calls.append('usb')
    return np.zeros(SPEC.output_nelem, np.float32)

  m.connection = NS(future=Future())
  m.connection.future.set_result(NS(spec=SPEC, jetson=True, shared=NS(packed=packed), image_buffer=borrow, infer=infer,
                                    timings=(0, 0, 0), close=lambda: pytest.fail('unexpected fallback')))
  assert not m.overlap_navigation()
  first = frame_inputs()
  assert m.run(bufs, transforms, first, False) == 'external'
  assert m.overlap_navigation() == overlap
  expected, views = buffers()
  prev = np.zeros(8, np.float32)
  fill_inputs(views, first, prev)
  assert observed[0].tobytes() == expected.tobytes()
  sm = object()
  for present in (True, False, True):
    inputs = frame_inputs()
    packet = {k:inputs.pop(k) for k in ('nav_map', 'navigation')}
    packet['nav_map'][0, 0] = 221
    def read_map(runner, messages, speed, result=packet if present else None):
      assert runner is m and messages is sm and speed == 10.
      calls.append('map')
      return result or {}

    calls.clear()
    nav = None
    if m.overlap_navigation():
      nav = NS(update=read_map), sm, 10.
    else:
      inputs.update(read_map(m, sm, 10.))
    assert m.run(bufs, transforms, inputs, False, navigation=nav) == 'external'
    assert calls == (['own','submit','map','read','usb'] if overlap else ['map','own','submit','read','usb'])
    fill_inputs(views, inputs, prev)
    assert expected.tobytes() == observed[-1].tobytes()
    assert ('nav_map' in inputs) == present
    assert observed[-1][12] == (221 if present else 0)


def test_map_failure_drains_warp_before_fault_without_sending(monkeypatch, tmp_path):
  monkeypatch.setenv('JETLINK_CPU_OVERLAP', '1')
  m = joining_model(monkeypatch)
  m.active = True
  m.spec = SPEC
  m.packed, m.views = buffers()
  calls = []
  m.warp, bufs, transforms = fake_warp(monkeypatch, calls)
  def lookup(*args):
    calls.append('map')
    raise ValueError('invalid navigation context')

  m.client = NS(spec=SPEC, jetson=True, image_buffer=lambda: None, close=lambda: calls.append('closed'),
                infer=lambda *a, **kw: pytest.fail('invalid context submitted'))
  m.small.reset = lambda: calls.append('reset')
  monkeypatch.setattr(model, 'FAULT', tmp_path/'failure')
  assert m.run(bufs, transforms, frame_inputs(), False, navigation=(NS(update=lookup), object(), 1.)) == 'local'
  assert calls == ['submit','map','read','closed','reset']
  assert (tmp_path/'failure').exists() and not m.active


def test_shared_input_only_skips_copy_for_exact_slot(monkeypatch):
  writer = shared_input.Writer(bytearray(shared_input.size_for(SPEC)), SPEC, b'a'*16)
  writer.busy = False
  data = np.arange(SPEC.packed_nelem, dtype=np.float32)
  real_copy = np.copyto
  copies = []
  monkeypatch.setattr(np, 'copyto', lambda a, b: (copies.append(b is data), real_copy(a, b))[1])
  for i, source in enumerate((data, writer.packed, data)):
    image = writer.begin()
    writer.token(image, source, i, 0, 0)
    assert writer.packed.tobytes() == data.tobytes()
    with pytest.raises(ConnectionError):
      writer.begin()
    writer.complete()
  assert copies == [True, True]


def test_only_badge_text_is_cached(monkeypatch):
  from openpilot.common import big_model_catalog as catalog
  read = catalog.model_spec
  calls = []
  def count(name):
    calls.append(name)
    return read(name)

  monkeypatch.setattr(catalog, 'model_spec', count)
  link._display_name.cache_clear()
  contracts._catalog_model_name.cache_clear()
  try:
    initial = link.cached_model_name(SPEC)
    assert calls and initial.startswith('N16')
    calls.clear()
    # The upstream catalog now has its own one-entry cache. Isolate the hybrid badge cache.
    contracts._catalog_model_name.cache_clear()
    assert link.cached_model_name(SPEC) == initial
    assert not calls
    assert link.cached_model_name(model.SPEC) != initial
    assert calls
  finally:
    link._display_name.cache_clear()
    contracts._catalog_model_name.cache_clear()


@pytest.mark.parametrize('setup', [False, True])
def test_camera_poll_between_dispatch_and_reply_keeps_one_deadline(monkeypatch, setup):
  from openpilot.selfdrive.modeld.jetlink import link
  calls = []
  client = object.__new__(link.Client)
  client.spec, client.timeout = SPEC, .15
  client.shared, client.deferred_nav, client.project_output = None, False, False
  client.sock = NS(settimeout=lambda t: None)
  def receive(sock, deadline):
    calls.append(('reply', deadline))
    return link.REPLY.pack(7, 0, 0, 0) + bytes(SPEC.output_nbytes)

  client.reader = NS(receive=receive)
  monkeypatch.setattr(link, 'send_parts', lambda *args, deadline: calls.append(('send', deadline)))
  prepare = (lambda: calls.append(('setup', 0))) if setup else None
  client.infer(np.zeros(SPEC.warped_shape, np.uint8), buffers()[0], 7,
               while_waiting=prepare, after_send=lambda: calls.append(('poll', 0)))
  expected = ['send', 'setup', 'poll', 'reply'] if setup else ['send', 'poll', 'reply']
  assert [c[0] for c in calls] == expected
  assert calls[0][1] == calls[-1][1]


@pytest.mark.parametrize('disconnected', [False, True])
def test_inflight_poll_precedes_reply_and_cannot_skip_fault(monkeypatch, tmp_path, disconnected):
  m = joining_model(monkeypatch)
  m.active = True
  m.spec = SPEC
  m.packed, m.views = buffers()
  calls = []
  m.warp, bufs, transforms = fake_warp(monkeypatch, calls)
  def infer(image, actual, frame, reset, source_sof, *, after_send):
    calls.append('dispatch')
    after_send()
    if disconnected:
      raise TimeoutError('no reply')
    calls.append('reply')
    return np.zeros(SPEC.output_nelem, np.float32)

  m.client = NS(image_buffer=lambda: None, infer=infer, timings=(0, 0, 0), close=lambda: calls.append('closed'))
  m.small.reset = lambda: calls.append('reset')
  monkeypatch.setattr(model, 'FAULT', tmp_path/'fault')
  result = m.run(bufs, transforms, frame_inputs(), False, poll_camera=lambda: calls.append('poll'))
  assert calls[:4] == ['submit', 'read', 'dispatch', 'poll']
  if disconnected:
    assert calls[4:] == ['closed', 'reset']
    assert not m.active and result == 'local' and model.FAULT.exists()
  else:
    assert calls[4:] == ['reply', 'poll']
    assert m.active and result == 'external' and not model.FAULT.exists()


@pytest.mark.parametrize('active,jetson,match,enabled,expected', [
  (True, True, True, True, True),
  (False, True, True, True, False),
  (True, False, True, True, False),
  (True, True, False, True, False),
  (True, True, True, False, False),
])
def test_overlap_requires_live_n16_and_current_jetson(monkeypatch, active, jetson, match, enabled, expected):
  m = joining_model(monkeypatch)
  monkeypatch.setenv('JETLINK_CPU_OVERLAP', str(int(enabled)))
  m.active, m.client = active, NS(jetson=jetson)
  m.spec = SPEC if match else NS(sha256='different-model')
  assert m.overlap_navigation() is expected
  assert m.camera_lookahead() is expected
  m.client = None
  assert not m.overlap_navigation()


@pytest.mark.parametrize('overlap', [False, True])
def test_parallax_join_keeps_motion_separate_from_n16_shared_fields(monkeypatch, overlap):
  from openpilot.common import big_model_catalog as catalog

  monkeypatch.setenv('JETLINK_CPU_OVERLAP', str(int(overlap)))
  data = json.loads((catalog.DIRECTORY / 'parallax.json').read_text())
  spec = contracts.validate_model_spec(contracts.ModelSpec.from_dict(data))
  assert link.cached_model_name(NS(sha256=spec.sha256)) == contracts.model_name(spec)
  assert contracts.model_name(spec).startswith('Springbock + Parallax ')
  m = joining_model(monkeypatch)
  calls = []
  m.warp, bufs, transforms = fake_warp(monkeypatch, calls)
  observed = []
  shared = NS(packed=np.full(spec.wire_packed_nelem, np.nan, np.float32))

  def infer(image, packed, frame, reset, source_sof):
    assert packed is not shared.packed
    assert packed.size == spec.wire_packed_nelem
    observed.append(packed.copy())
    return np.zeros(spec.wire_output_nelem, np.float32)

  m.connection = NS(future=Future())
  m.connection.future.set_result(NS(spec=spec, jetson=True, shared=shared, image_buffer=lambda: None, infer=infer,
                                    timings=(0, 0, 0), close=lambda: pytest.fail('unexpected fallback')))
  sample = px.motion(2, 20., .001, True, False, 7, 1234567890)
  strips = np.arange(2 * 80 * 80, dtype=np.uint8).reshape(2, 80, 80)
  mask = np.arange(16) % 2 == 0
  mel = np.ones((16, 128), np.float32)

  def prepare_sample():
    calls.append('sensors')
    px.add_sensors(sample, strips, (mel, mask))
    return sample

  m.parallax_input = prepare_sample
  assert m.run(bufs, transforms, frame_inputs(), False) == 'external'
  assert calls == (['submit', 'sensors', 'read'] if overlap else ['sensors', 'submit', 'read'])
  assert m.parallax_input is None and not m.overlap_navigation()
  assert m.camera_lookahead() is overlap
  assert sum(v.size for v in m.views.values()) == spec.packed_nelem
  payload = observed[0][spec.packed_nelem:]
  np.testing.assert_array_equal(payload, sample)
  actual_strips, (actual_mel, actual_mask) = px.sensors(payload)
  np.testing.assert_array_equal(actual_strips, strips)
  np.testing.assert_array_equal(actual_mask, mask)
  np.testing.assert_array_equal(actual_mel, np.where(mask[:, None], mel, 0.))
  assert m.run(bufs, transforms, frame_inputs(), False) == 'external'
  np.testing.assert_array_equal(observed[1][spec.packed_nelem:], np.zeros(px.MOTION, np.float32))


@pytest.mark.parametrize('v8', [False, True])
@pytest.mark.parametrize('capability', [None, 'carrot_parallax_v1', 'carrot_parallax_v39', 'carrot_parallax_v402',
                                       'carrot_parallax_v404', px.STANDARD_CAPABILITY, px.NOO_CAPABILITY])
def test_parallax_daemon_capability_and_jetson_identity(monkeypatch, capability, v8):
  monkeypatch.setattr(px, 'V8', v8)
  monkeypatch.setattr(px, 'CAPABILITY', px.NOO_CAPABILITY if v8 else px.STANDARD_CAPABILITY)
  from openpilot.common import big_model_catalog as catalog
  from jetlink import output_projection as C

  hello = {'spec': json.loads((catalog.DIRECTORY / 'parallax.json').read_text()),
           'peer': {'carrot_host': 'jetson', 'backend': 'trt'}, C.IPC_CAPABILITY: C.descriptor()}
  # Older policies can share both the ONNX and spec hash. Require the current handshake.
  if capability:
    hello[capability] = px.SPEC_SHA
  sock = NS(settimeout=lambda *a: None, connect=lambda *a: None, close=lambda: None)
  monkeypatch.setattr(link.socket, 'AF_UNIX', 1, raising=False)
  monkeypatch.setattr(link.socket, 'socket', lambda *a: sock)
  monkeypatch.setattr(link, 'receive', lambda *a: json.dumps(hello).encode())
  if capability != px.CAPABILITY:
    with pytest.raises(ValueError, match='Parallax support'):
      link.Client()
    return
  client = link.Client()
  assert client.jetson and not client.project_output and not client.deferred_nav
  assert client.noo_v8 is v8
  client.close()


@pytest.mark.parametrize('profile', ['springbock', 'parallax'])
@pytest.mark.parametrize('active,peer,overlap,accepted', [
  (True, True, True, True),
  (False, True, True, False),
  (True, False, True, False),
  (True, True, False, False),
])
def test_springbock_lookahead_without_n16_navigation(monkeypatch, profile, active, peer, overlap, accepted):
  from openpilot.common import big_model_catalog as catalog
  monkeypatch.setenv('JETLINK_CPU_OVERLAP', str(int(overlap)))
  m = joining_model(monkeypatch)
  m.active = active
  m.spec = contracts.validate_model_spec(contracts.ModelSpec.from_dict(json.loads((catalog.DIRECTORY / f'{profile}.json').read_text())))
  m.client = NS(spec=m.spec, jetson=peer)
  assert m.camera_lookahead() is accepted
  assert not m.overlap_navigation()
  m.client = None
  assert not m.camera_lookahead()


@pytest.mark.parametrize('profile', ['springbock', 'parallax'])
@pytest.mark.parametrize('missing,expired,expected', [(False, False, 11), (True, False, 12), (False, True, 12)])
def test_late_springbock_preserves_pair_or_reports_gap(monkeypatch, profile, missing, expired, expected):
  from openpilot.common import big_model_catalog as catalog
  from openpilot.selfdrive.modeld.camera_sync import MainLookahead, receive_camera_pair
  from openpilot.selfdrive.modeld.tests.test_camera_gap import Latest, ns
  from openpilot.selfdrive.modeld.tests.test_camera_sync import Camera

  monkeypatch.setenv('JETLINK_CPU_OVERLAP', '1')
  clock = [ns(54)]
  monkeypatch.setattr('openpilot.selfdrive.modeld.camera_sync.time.monotonic_ns', lambda: clock[0])
  times = [(ns(51), 11, ns(49)), (ns(101), 12, ns(99))]
  main = Latest(clock, times[int(missing):])
  wide = Camera([(i, sof + 10_000) for _, i, sof in times])
  ahead = MainLookahead(main)
  m = joining_model(monkeypatch)
  m.warp, bufs, transforms = fake_warp(monkeypatch, [])
  spec = contracts.validate_model_spec(contracts.ModelSpec.from_dict(json.loads((catalog.DIRECTORY / f'{profile}.json').read_text())))
  m.spec = spec
  m.active = True
  m.packed = np.zeros(spec.wire_packed_nelem, np.float32)
  m.views = {k: part.reshape(shape) for (k, shape), part in zip(
    spec.packed_shapes.items(), np.split(m.packed[:spec.packed_nelem], np.cumsum(spec.packed_sizes[:-1])), strict=True)}
  sample = px.motion(1, 10., .001, False, False, 10, ns(0))
  m.parallax_input = lambda: sample

  def infer(image, actual, frame, reset, source_sof, *, after_send=None):
    if profile == 'parallax':
      np.testing.assert_array_equal(actual[spec.packed_nelem:], sample)
    else:
      assert actual.size == spec.packed_nelem
    if after_send is not None:
      after_send()
    clock[0] = ns(102)
    return np.zeros(spec.wire_output_nelem, np.float32)

  m.client = NS(spec=spec, jetson=True, image_buffer=lambda: None, infer=infer, timings=(0, 0, 0),
                close=lambda: pytest.fail('unexpected fallback'))
  poll = ahead.poll if m.camera_lookahead() else None
  assert m.run(bufs, transforms, frame_inputs(), False, poll_camera=poll) == 'external'
  clock[0] = ns(111 if expired else 107)
  reserved = ahead.take(NS(frame_id=10, timestamp_sof=ns(-1), timestamp_eof=ns(0)))
  _, a, _, b = receive_camera_pair(main, wide, reserved=reserved)
  assert a.frame_id == b.frame_id == expected
  assert a.timestamp_eof == ns(50 if expected == 11 else 100)
  assert ahead.pending is None


@pytest.mark.parametrize('overlap', [False, True])
def test_v8_map_only_on_the_current_jetson_session(monkeypatch, overlap):
  import time
  from openpilot.common import big_model_catalog as catalog
  from openpilot.selfdrive.navigation.noo import output_backend

  monkeypatch.setenv('JETLINK_CPU_OVERLAP', str(int(overlap)))
  monkeypatch.setattr(px, 'V8', True)
  monkeypatch.setattr(px, 'WIRE', px.PIXELS.stop)
  monkeypatch.setattr(px, 'CAPABILITY', px.NOO_CAPABILITY)
  spec = contracts.validate_model_spec(contracts.ModelSpec.from_dict(catalog.model_spec('springbock-noo-v8')))
  m = joining_model(monkeypatch)
  m.small.k_navigation = True
  m.warp, bufs, transforms = fake_warp(monkeypatch, [])
  m.parser = NS(parse_outputs=lambda _: {})
  observed = []

  def infer(image, packed, frame, reset, source_sof):
    observed.append(packed[spec.packed_nelem:].copy())
    return np.zeros(px.REPLY, np.float32)

  m.connection = NS(future=Future())
  m.connection.future.set_result(NS(spec=spec, jetson=True, noo_v8=True, image_buffer=lambda: None, infer=infer,
                                    timings=(0, 0, 0), close=lambda: pytest.fail('unexpected fallback')))
  m.noo_motion = None
  m.parallax_input = None
  assert m.run(bufs, transforms, frame_inputs(), False) == {}
  assert not observed[0].any() and output_backend(m) == 'jetsonNative'
  assert not m.overlap_navigation()
  for frame, ttl in [(2, 10**9), (3, -1)]:
    m.noo_motion = (frame, frame * 50_000_000, 10., .001)
    m.set_nav_metadata((73, 1, time.monotonic_ns() + ttl))
    inputs = frame_inputs()
    inputs['navigation'][:] = 0
    inputs['navigation'][10] = 1.
    m.run(bufs, transforms, inputs, False)
    assert len(observed) == frame
    wire = observed[-1]
    assert bool(wire[px.ROUTE].any()) is (ttl > 0)
    assert bool(wire[px.PIXELS].any()) is (ttl > 0)
    assert (m.noo.route is not None) is (ttl > 0)
    assert ('nav_map' in inputs) is (ttl > 0)


@pytest.mark.parametrize('exclude', ['other_mode', 'no_slot', 'not_jetson', 'no_poll', 'reset', 'disabled', None])
def test_mode2_camera_optimization_requires_the_live_standard_session(monkeypatch, exclude):
  from openpilot.common import big_model_catalog as catalog
  from openpilot.selfdrive.modeld.parallax.vision import camera_map as cm

  monkeypatch.setenv('JETLINK_CPU_OVERLAP', '0' if exclude == 'disabled' else '1')
  m = joining_model(monkeypatch)
  m.warp, bufs, transforms = fake_warp(monkeypatch, [])
  m.spec = spec = contracts.validate_model_spec(contracts.ModelSpec.from_dict(catalog.read_json(catalog.DIRECTORY / 'parallax.json')))
  m.packed = np.zeros(spec.wire_packed_nelem, np.float32)
  m.views = {k: part.reshape(shape) for (k, shape), part in zip(
    spec.packed_shapes.items(), np.split(m.packed[:spec.packed_nelem], np.cumsum(spec.packed_sizes[:-1])), strict=True)}
  m.active, m.reset, m.mode2_camera = True, exclude == 'reset', exclude != 'other_mode'
  calls, observed = [], []
  slot = None if exclude == 'no_slot' else np.empty(16, np.uint8)
  sample = px.motion(2, 15., .001, True, False, 8, 20_000_000_000)
  m.parallax_input = lambda: sample

  def infer(image, packed, frame, reset, source_sof, *, after_send=None):
    if after_send is not None:
      after_send()
    observed.append((image, packed.copy()))
    return np.zeros(spec.wire_output_nelem, np.float32)

  def apply(warp, bufs, transforms, prepare, output, poll):
    calls.append('mapped')
    def wrapped():
      calls.append('after_send')
      poll()
    return warp(bufs, transforms, prepare=prepare, output_buffer=output), wrapped

  monkeypatch.setattr(cm, 'CameraMap', lambda: NS(run=apply, close=lambda: calls.append('closed')))
  m.client = NS(spec=spec, jetson=exclude != 'not_jetson', image_buffer=lambda: slot, infer=infer, timings=(0, 0, 0),
                close=lambda: pytest.fail('unexpected fallback'))
  poll = None if exclude == 'no_poll' else lambda: None
  assert m.run(bufs, transforms, frame_inputs(), False, poll_camera=poll) == 'external'
  assert calls == ([] if exclude else ['mapped', 'after_send'])
  assert len(observed) == 1 and (slot is None or observed[0][0] is slot)
  np.testing.assert_array_equal(observed[0][1][spec.packed_nelem:], sample)
  if not exclude:
    m.mode2_camera = False
    assert m.run(bufs, transforms, frame_inputs(), False, poll_camera=poll) == 'external'
    assert calls[-1] == 'closed' and m.camera_map is None
    assert not observed[-1][1][spec.packed_nelem:].any()


@pytest.mark.parametrize('dynamic,enabled', [(False, True), (True, True), (False, False)])
def test_warp_binding_reuses_only_checked_ring_entries(monkeypatch, dynamic, enabled):
  monkeypatch.setitem(sys.modules, 'tinygrad.helpers', NS(JIT=enabled))
  calls = []

  class Buffer:
    def __init__(self, value):
      self.base = self
      self.realized = value

  class Capture:
    expected_names = ['big_frame', 'big_tfm', 'frame', 'tfm']
    expected_input_info = [(None, ('dim',) if dynamic else (), None, None)] * 4

    def __call__(self, bases, variables):
      calls.append('cached')
      assert variables == {}
      return tuple(b.realized for b in bases)

  class Checked:
    captured = Capture()
    cnt = 2

    def __call__(self, **tensors):
      calls.append('checked')
      bases = [tensors[k].uop for k in sorted(tensors)]
      if len(set(bases)) != 4 or any(b.realized is None for b in bases):
        raise ValueError('invalid buffer')
      self.cnt += 1
      return tuple(b.realized for b in bases)

  jit = Checked()
  dispatch = model.WarpDispatch(jit)
  inputs = dict(tfm=NS(uop=Buffer(4)), big_tfm=NS(uop=Buffer(2)))
  frames = dict(frame=NS(uop=Buffer(3)), big_frame=NS(uop=Buffer(1)))
  assert dispatch(inputs, frames) == (1, 2, 3, 4)
  inputs['tfm'].uop.realized = 5
  frames['big_frame'].uop.realized = 6
  assert dispatch(inputs, frames) == (6, 2, 3, 5)
  assert calls == ['checked', 'cached' if enabled and not dynamic else 'checked']
  for i in range(75):
    frames['frame'].uop = Buffer(100 + i)
    assert dispatch(inputs, frames) == (6, 2, 100 + i, 5)
    assert calls[-1] == 'checked' and len(dispatch.bindings) <= 64
  assert jit.cnt == 79
  frames['frame'].uop.realized = None
  with pytest.raises(ValueError):
    dispatch(inputs, frames)
  frames['frame'] = frames['big_frame']
  with pytest.raises(ValueError):
    dispatch(inputs, frames)
  assert calls[-2:] == ['checked', 'checked']


def test_warp_output_needs_completion_and_invalidation_every_frame(monkeypatch):
  calls = []
  dev = NS(synchronize=lambda: calls.append('complete'), fd=42)
  def sync(fd, *, id, op):
    assert (fd, id, op) == (42, 27, 2)
    calls.append('invalidate')

  kgsl = NS(IOCTL_KGSL_GPUMEM_SYNC_CACHE=sync, KGSL_GPUMEM_CACHE_INV=2)
  monkeypatch.setitem(sys.modules, 'tinygrad.runtime.ops_qcom', NS(kgsl=kgsl))
  monkeypatch.setitem(sys.modules, 'tinygrad.engine.realize', NS(capturing=[]))
  buf = NS(allocator=NS(dev=dev), _buf=NS(meta=(NS(id=27), True)))
  uop = NS(base=NS(buffer=buf))
  result = NS(uop=uop, shape=(16,))
  warp = object.__new__(model.Warp)
  warp.cached_output = (buf, uop)
  dst = np.zeros(16, np.uint8)
  def copy(dest):
    calls.append('copy')
    dest[:] = bytes([len(calls)]) * 16

  buf.copyout = copy
  for i in (3, 6):
    assert warp._read_output(result, dst) is dst
    assert np.all(dst == i)
  assert calls == ['complete', 'invalidate', 'copy'] * 2
  def direct():
    assert calls[-2:] == ['complete', 'invalidate']
    calls.append('direct')
    return NS(mv=memoryview(bytes([len(calls)]) * 16))
  buf.nbytes = dst.nbytes
  buf._buf.cpu_view = direct
  for i in (9, 12):
    assert warp._read_output(result, dst) is dst
    assert np.all(dst == i)
  assert calls[-6:] == ['complete', 'invalidate', 'direct'] * 2

  def fail(*args, **kwargs):
    raise OSError('invalidate failed')
  kgsl.IOCTL_KGSL_GPUMEM_SYNC_CACHE = fail
  with pytest.raises(OSError, match='invalidate failed'):
    warp._read_output(result, dst)
  uop.base.buffer = object()
  with pytest.raises(ValueError, match='allocation changed'):
    warp._read_output(result, dst)
  assert calls[-2:] == ['complete', 'complete']


@pytest.mark.parametrize('audio', ['0', '1'])
def test_sensor_warmup_uses_only_scratch_inputs(monkeypatch, audio):
  monkeypatch.setenv('CARROT_PARALLAX_AUDIO', audio)
  calls = []
  monkeypatch.setattr(model.px, 'add_sensors', lambda sample, strips, features: calls.append((sample, strips, features)))
  model._warm_sensors()
  sample, strips, features = calls.pop()
  assert not sample.any() and strips.shape == (2, 80, 80)
  assert (features is None) == (audio == '0')
  if features is not None:
    assert np.isfinite(features[0]).all() and features[1].all()
