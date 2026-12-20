"""Production Parallax host staging and overlap against the serial policy."""
from concurrent.futures import Future
import json
from types import SimpleNamespace as NS

import numpy as np
import pytest

from jetlink import parallax_wire as px
from jetlink.server.session import EngineHost
from jetlink.spec import ModelSpec
from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.modeld.parallax.context.indexes import SOURCE_LAG

SPEC = ModelSpec.from_dict(json.loads((catalog.DIRECTORY / 'parallax.json').read_text()))


@pytest.mark.parametrize('native', [True, False])
def test_parallax_image_cast(monkeypatch, native):
  monkeypatch.delenv('CARROT_TRT_NATIVE_IMAGE', raising=False)
  monkeypatch.delenv('CARROT_TRT_DIRECT_MAP', raising=False)
  if not native:
    monkeypatch.setenv('CARROT_TRT_NATIVE_IMAGE', '0')
  inputs = {n: np.zeros(s, np.float16 if n == 'new_img' else np.float32) for n, s in SPEC.input_shapes.items()}
  engine = NS(inputs={n: NS(shape=s) for n, s in SPEC.input_shapes.items()},
              outputs={n: NS(shape=s) for n, s in SPEC.output_shapes.items()},
              host_input=inputs.__getitem__, warm=lambda: 'warm')
  loaded = EngineHost._warm(None, engine, SPEC)
  if native and loaded.queues.input_cast is None:
    pytest.skip('Native conversion depends on the Linux compiler')
  assert (loaded.queues.input_cast is not None) == native
  assert loaded.queues.direct_map is None
  image = np.arange(SPEC.warped_nbytes, dtype=np.uint8).reshape(SPEC.warped_shape)
  loaded.queues.step_into(image, np.zeros(SPEC.packed_nelem, np.float32), inputs)
  assert inputs['new_img'].tobytes() == image.astype(np.float16).tobytes()


def test_overlap_matches_serial_and_does_not_cross_reset(monkeypatch):
  monkeypatch.setenv('CARROT_PARALLAX_PARALLEL', '0')
  serial = px.HostPolicy(SPEC)
  monkeypatch.delenv('CARROT_PARALLAX_PARALLEL')
  host = px.HostPolicy(SPEC)
  rng = np.random.default_rng(47)
  row = np.zeros(22040, np.float32)
  traffic = np.array([1., 0.])
  try:
    for i in [*range(44), 45, 46, 47]:
      sample = px.motion(0 if i < 35 else 1 + i % 2, 9., .001, False, True, i, 20_000_000_000 + 50_000_000 * i)
      strips = None if i == 46 else rng.integers(0, 256, (2, 80, 80), dtype=np.uint8)
      px.add_sensors(sample, strips, None)
      assert serial.begin_side(sample) is None
      prepared = host.begin_side(sample)
      if i in (0, 45, 46):
        assert prepared is None
      if prepared:
        prepared[2].result(timeout=3)
      expected = serial.reply(row, sample, traffic)
      actual = host.reply(row, sample, traffic, prepared=prepared)
      np.testing.assert_array_equal(actual, expected)
      assert actual.shape == (px.SCENE_END + len(px.HORN_T),)
      if actual[px.PREFIX]:
        horn = actual[px.SCENE_END:]
        assert np.all((0. <= horn) & (horn <= 1.))
      sample.fill(0)
    assert host.encoder.reported
    host.reset()
    assert not host.runner.context.side_tokens
    assert not host.runner.context.strips
  finally:
    host.close()


@pytest.mark.parametrize('cause', ['wrong_frame', 'changed', 'late', 'failed', 'nan', 'shape'])
def test_unusable_result_recomputes_the_exact_pair(cause):
  runner = px.HostPolicy(SPEC).runner
  context = runner.context
  strips = np.arange(12800, dtype=np.uint8).reshape(2, 80, 80)
  context.add_strips(3, strips)
  pair = context.side_pair(3)
  expected = runner.heads.side.tokens(pair)
  source = 4 if cause == 'wrong_frame' else 3
  if cause == 'changed':
    pair.fill(1)
  job = Future()
  if cause == 'failed':
    job.set_exception(RuntimeError())
  elif cause != 'late':
    job.set_result(np.full((1,) if cause == 'shape' else expected.shape, np.nan if cause == 'nan' else 42., np.float32))
  assert not runner.prepare_side(3 + SOURCE_LAG, strips, prepared=(source, pair, job))
  np.testing.assert_array_equal(context.side_tokens[3], expected)
