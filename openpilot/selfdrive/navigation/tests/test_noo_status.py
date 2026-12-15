from types import SimpleNamespace

import numpy as np

from openpilot.selfdrive.navigation.noo_status import NooStatusWriter, classify, read_status

NAV_MODEL = SimpleNamespace(views={'nav_map': None, 'navigation': None})
PLAIN_MODEL = SimpleNamespace(views={'desire': None})
MAP = np.ones((256, 256), np.uint8)
CMD = np.ones(47, np.float32)


def test_classify_states():
  assert classify(PLAIN_MODEL, {}) is None
  assert classify(SimpleNamespace(), {}) is None
  assert classify(NAV_MODEL, {}) == 'standby'
  assert classify(NAV_MODEL, {'navigation': CMD}) == 'partial'
  assert classify(NAV_MODEL, {'nav_map': MAP, 'navigation': CMD}) == 'active'

  # Tmap safe-driving without a route: black map and empty command are not NOO.
  assert classify(NAV_MODEL, {'nav_map': MAP * 0, 'navigation': CMD * 0}) == 'standby'
  assert classify(NAV_MODEL, {'nav_map': MAP * 0, 'navigation': CMD}) == 'partial'


def test_writer_round_trip_and_staleness(tmp_path):
  path = str(tmp_path / 'noo.json')
  clock = iter([10., 10.1, 10.6]).__next__
  writer = NooStatusWriter(path, clock=clock)
  assert writer.update(NAV_MODEL, {'nav_map': MAP, 'navigation': CMD}) == 'active'
  assert read_status(10.2, path) == 'active'
  assert read_status(12., path) is None  # modeld stopped writing
  # Same state inside the throttle window is not rewritten.
  writer.update(NAV_MODEL, {'nav_map': MAP, 'navigation': CMD})
  assert read_status(11., path) is None  # still the 10.0 record
  # A state change is written immediately.
  writer.update(NAV_MODEL, {})
  assert read_status(10.7, path) == 'standby'


def test_writer_removes_record_for_models_without_nav(tmp_path):
  path = tmp_path / 'noo.json'
  clock = iter([1., 1.05]).__next__
  writer = NooStatusWriter(str(path), clock=clock)
  writer.update(NAV_MODEL, {})
  assert path.exists()
  writer.update(PLAIN_MODEL, {})
  assert not path.exists()


def test_writer_ignores_unwritable_path():
  writer = NooStatusWriter('/nonexistent-dir/noo.json', clock=lambda: 1.)
  assert writer.update(NAV_MODEL, {}) == 'standby'


def test_reader_rejects_garbage(tmp_path):
  path = tmp_path / 'noo.json'
  path.write_text('{"state": "bogus", "time": 1}')
  assert read_status(1., str(path)) is None
  path.write_text('not json')
  assert read_status(1., str(path)) is None


def test_joining_model_retains_views_during_local_fallback(tmp_path):
  path = tmp_path / 'noo.json'
  model = SimpleNamespace(views=NAV_MODEL.views, active=False)
  writer = NooStatusWriter(str(path), clock=lambda: 4.)
  inputs = {'nav_map': MAP, 'navigation': CMD}
  assert writer.update(model, inputs) is None
  model.active = True
  assert writer.update(model, inputs) == 'active'
  assert read_status(4., path) == 'active'
  model.active = False
  assert writer.update(model, inputs) is None
  assert not path.exists()
  model.active = True
  assert writer.update(model, inputs) == 'active'
  assert writer.update(None, inputs) is None
  assert not path.exists()


def test_atomic_replace_failure_leaves_no_temp_file(monkeypatch, tmp_path):
  def fail(*args):
    raise OSError('read-only')

  monkeypatch.setattr('openpilot.selfdrive.navigation.noo_status.os.replace', fail)
  writer = NooStatusWriter(str(tmp_path / 'noo.json'), clock=lambda: 5.)
  assert writer.update(NAV_MODEL, {}) == 'standby'
  assert not list(tmp_path.iterdir())


def test_reader_rejects_future_or_invalid_time(tmp_path):
  path = tmp_path / 'noo.json'
  for value in ('7', 'false', '"1"', 'null'):
    path.write_text('{"state":"active","time":' + value + '}')
    assert read_status(.5, path) is None
