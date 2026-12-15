"""YOLO26s-only wire observations with real local ModelDataV2 and camera clocks."""
import json
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.modeld.sidevision_track.native_road import SOURCE, ModelRoad, boundaries
from openpilot.selfdrive.modeld.sidevision_track.runtime import MAX_BYTES, atomic_json, config_id
from test_track import BASE, CONFIG, Subscriber, add_sources, native_model, raw_packet, source_path, vehicle
from test_track import setup as setup


def lines(curve=0., shift=0.):
  model = native_model(BASE, curve)

  def shifted(gap):
    p = source_path(curve)
    return dict(p, y=[y+gap+shift for y in p['y']])

  model.laneLines = [shifted(y) for y in (-5.4, -1.8, 1.8, 5.4)]
  model.laneLineProbs = [.01, .95, .95, .01]
  model.roadEdges = [shifted(y) for y in (-5., 5.)]
  model.roadEdgeStds = [.1, .2]
  return model


@pytest.fixture
def paired(setup):
  ingress, hook, arm = setup
  hashes = {k: v for k, v in CONFIG['perception_sha256'].items() if k != 'road_engine'}
  config = dict(CONFIG, perception_sha256=hashes)
  atomic_json(ingress.config_path, config)
  atomic_json(ingress.runtime/'arm.json', dict(arm, config_id=config_id(config)))

  def step(i, y=None, curve=0., *, data=None, extra=None, change=False, sensor='ox03c10', brake=False):
    stamp = BASE+i*50_000_000
    add_sources(ingress.cache, i, stamp, curvature=curve, sensor=sensor)
    if data is None:
      data = boundaries(lines(curve, .18 if curve else 0.))
    ingress.cache.models[i]['value']['boundaries'] = data
    raw = raw_packet(i, stamp, object_y=y, sensor=sensor)
    raw.pop('masks')
    raw.update(road_source=SOURCE, perception_sha256=hashes)
    raw.update(extra or {})
    bound = ingress.accept(raw, config['token'], stamp+100_000_000)
    assert bound['masks'] is None and bound['boundaries'] == data
    assert len(json.dumps(bound)) < MAX_BYTES
    model = native_model(stamp+50_000_000, curve)
    state = vehicle()
    if change:
      model.meta.laneChangeState = 'laneChangeStarting'
    state.brakePressed = brake
    hook.update(model, Subscriber(stamp+50_000_000, state), True, stamp+100_000_000)
    return model.sidevisionTrack
  return step


@pytest.mark.parametrize('side', [-1., 1.])
def test_both_sides_confirm_only_after_lane_intrusion(paired, side):
  requests = [paired(i, side*y) for i, y in enumerate((2.55, 2.35, 2.15, 1.95))]
  assert all(not t.longitudinalActive or t.accelerationLimit >= 0. for t in requests[:3])
  assert requests[-1].reason == 'confirmed_cutin'
  assert requests[-1].longitudinalActive and requests[-1].accelerationLimit < 0.
  assert not paired(4).longitudinalActive


@pytest.mark.parametrize('guard', ['lost', 'lane_change', 'pedal', 'weak', 'offroad', 'reversed'])
def test_no_stale_brake_or_unobserved_surface(paired, guard):
  for i, y in enumerate((2.55, 2.35, 2.15)):
    paired(i, y)
  data = boundaries(lines())
  if guard == 'weak':
    data = {}
  if guard == 'offroad':
    data['edge'][1][1][:] = [1.81]*33
  if guard == 'reversed':
    data['lane'].reverse()
  track = paired(3, None if guard == 'lost' else 1.95, data=data, change=guard == 'lane_change', brake=guard == 'pedal')
  assert not track.longitudinalActive and not track.lateralActive


@pytest.mark.parametrize('extra', [{'masks': {}}, {'boundaries': {}}, {'road_source': 'unrecognized'},
                                   {'source_timestamp_eof_ns': BASE+1}])
def test_sender_cannot_supply_native_road_or_borrow_clock(paired, extra):
  with pytest.raises(ValueError):
    paired(0, extra=extra)


@pytest.mark.parametrize('curve', [-.01, .01])
@pytest.mark.parametrize('sensor', ['ar0231', 'os04c10', 'ox03c10'])
def test_curves_require_real_lane_pair_and_release(paired, curve, sensor):
  observed = [paired(i, curve=curve, sensor=sensor) for i in range(4)]
  assert not observed[0].lateralActive and not observed[1].lateralActive
  assert observed[-1].lateralActive
  assert 0. < observed[-1].curvatureDelta <= .002
  assert not paired(4, curve=curve, sensor=sensor, data={}).lateralActive


def test_model_path_or_broad_edges_cannot_create_lane(paired):
  edge = {'edge': boundaries(lines())['edge']}
  for i in range(6):
    t = paired(i, curve=.01, data=edge)
    assert not t.lateralActive and not t.longitudinalActive
  with pytest.raises(ValueError):
    ModelRoad({}).contact(source_path(), 12., 1.1, .6)


def test_reject_bad_spatial_grid_and_low_confidence():
  model = lines()
  model.roadEdgeStds = [.1, .9]
  model.laneLineProbs = [.9, .9, .2, .9]
  assert not boundaries(model)
  model = lines()
  model.laneLines[1].x = [0.]*33
  assert set(boundaries(model)) == {'edge'}
  assert not boundaries(SimpleNamespace())


def test_poll_preserves_distinct_lane_grid_and_copies_wire_fields():
  import importlib.util
  from pathlib import Path
  from openpilot.selfdrive.modeld.sidevision_track.runtime import SourceCache

  model = lines()
  for stripe in model.laneLines:
    stripe.x = [float(i*2) for i in range(33)]
  reader = SimpleNamespace(drain=lambda _: [('modelV2', BASE, True, model)])
  ingress = SimpleNamespace(cache=SourceCache(), source_reader=reader)
  file = Path(__file__).resolve().parents[2]/'openpilot/selfdrive/carrot/server/features/sidevision_track.py'
  spec = importlib.util.spec_from_file_location('track_native_road', file)
  feature = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(feature)
  feature.poll_sources(ingress)
  saved = ingress.cache.models[model.frameId]['value']
  model.laneLines[1].y = [4.]*33
  assert saved['boundaries']['lane'][0][0][1] == 2.
  assert saved['position']['x'][1] == 1.5
  assert saved['boundaries']['lane'][0][1][0] == pytest.approx(-1.8)


def test_broad_road_without_lane_cannot_brake_for_adjacent_motion(paired):
  edges = {'edge': boundaries(lines())['edge']}
  for i, offset in enumerate((2.5, 2.3, 2.1, 1.9)):
    t = paired(i, offset, data=edges)
    assert not t.longitudinalActive and not t.lateralActive
