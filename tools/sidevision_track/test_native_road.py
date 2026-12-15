"""YOLO26s-only wire observations with real local ModelDataV2 and camera clocks."""
import json
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.modeld.sidevision_track.native_road import SOURCE, ModelRoad, boundaries
from openpilot.selfdrive.modeld.sidevision_track.runtime import MAX_BYTES, atomic_json, config_id
from openpilot.selfdrive.modeld.sidevision_track.strength import NATIVE_DEFAULTS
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
def paired(setup, request):
  ingress, hook, arm = setup
  hashes = {k: v for k, v in CONFIG['perception_sha256'].items() if k != 'road_engine'}
  config = dict(CONFIG, perception_sha256=hashes)
  atomic_json(ingress.config_path, config)
  strength = dict(NATIVE_DEFAULTS, **getattr(request, 'param', {}))
  atomic_json(ingress.runtime/'arm.json', dict(arm, strength=strength, config_id=config_id(config)))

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
    step.model = model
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


def object_packet(i, y, score, cropped=False, tid=1):
  raw = raw_packet(i, BASE+i*50_000_000, object_y=y)
  d = raw['detections'][0]
  d.update(confidence=score, track_id=tid)
  if cropped:
    d['box'][0 if y < 0 else 2] = 0 if y < 0 else raw['width']
  return {'detections': [d]}


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('score, eligible', [(.499, False), (.50, True), (.59, True), (.60, True)])
def test_full_box_cutin_score_and_loss_of_hold(paired, side, score, eligible):
  for i, y in enumerate((2.55, 2.35, 2.15, 1.95)):
    t = paired(i, extra=object_packet(i, side*y, score))
    assert t.longitudinalActive == (eligible and i == 3)
  if eligible:
    assert t.reason == 'confirmed_cutin' and t.accelerationLimit < 0.
  # A sub-threshold sample must cancel any active hold and break the motion history.
  assert not paired(4, extra=object_packet(4, side*1.90, .499)).longitudinalActive
  assert not paired(5, extra=object_packet(5, side*1.85, .50)).longitudinalActive


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize(('paired', 'score', 'expected'), [
  ({}, .25, True), ({}, .249, False), ({'side_percent': 26}, .25, False),
  ({'side_percent': 60}, .60, True), ({'side_percent': 100}, .99, False), ({'entry': False}, .95, False),
], indirect=['paired'])
def test_native_side_score_requires_recovered_box_then_confirmed_motion(paired, side, score, expected):
  events = [paired(i, extra=object_packet(i, side*y, score, cropped=i < 2))
            for i, y in enumerate((2.95, 2.75, 2.55, 2.35, 2.15, 1.95))]
  assert not any(t.longitudinalActive and t.accelerationLimit < 0 for t in events[:-1])
  assert bool(events[-1].longitudinalActive and events[-1].accelerationLimit < 0) == expected
  assert not paired(6, extra=object_packet(6, side*1.85, .24)).longitudinalActive


@pytest.mark.parametrize('guard', ['no_crop', 'new_id', 'missing', 'pedal', 'lane_change', 'weak', 'stationary', 'no_lane'])
def test_no_low_score_shortcut(paired, guard):
  for i, y in enumerate((2.75, 2.55, 2.35, 2.15, 1.95)):
    box = object_packet(i, 2.05 if guard == 'stationary' else y, .24 if guard == 'weak' and i == 3 else .25,
                        cropped=(i == 0 and guard != 'no_crop'), tid=2 if guard == 'new_id' and i else 1)
    if guard == 'missing' and i == 1:
      box['detections'] = []
    data = boundaries(lines())
    if guard == 'no_lane':
      del data['lane']
    result = paired(i, extra=box, brake=guard == 'pedal' and i == 3, change=guard == 'lane_change' and i == 3, data=data)
    assert not result.longitudinalActive


@pytest.mark.parametrize('paired', [{'entry': False}], indirect=True)
def test_one_switch_stops_normal_entry_and_keeps_curve(paired):
  for i, y in enumerate((2.55, 2.35, 2.15, 1.95)):
    assert not paired(i, y).longitudinalActive
  assert [paired(i, curve=.01) for i in range(4, 9)][-1].lateralActive


def clipped_packet(i, side, inner, *, sensor='ox03c10', score=.25, distance=7.4, bottom=False, tid=1):
  from openpilot.selfdrive.modeld.sidevision_track.geometry import Geometry
  raw = raw_packet(i, BASE+i*50_000_000, sensor=sensor)
  w, h = raw['width'], raw['height']
  g = Geometry({'sensor': sensor, 'rpy': [0., 0., 0.], 'height': 1.2}, w, h)
  u, v = g.project(distance, side*inner, 0.)
  x1, x2 = (0., u) if side < 0 else (u, w)
  box = [x1, v-80, x2, h if bottom else v]
  return {'detections': [{'class_id': 2, 'track_id': tid, 'confidence': score, 'box': box}]}


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('sensor', ['ox03c10', 'ar0231', 'os04c10'])
def test_continuously_clipped_vehicle_reaches_bounded_final_target(paired, side, sensor):
  from openpilot.selfdrive.modeld.sidevision_track.control import LongitudinalAssist
  distance = 6.5 if sensor == 'os04c10' else 7.4
  for i, inner in enumerate((2.08, 1.96, 1.85, 1.70)):
    extra = clipped_packet(i, side, inner, sensor=sensor, distance=distance)
    result = paired(i, extra=extra, sensor=sensor)
    if i < 3:
      assert not result.longitudinalActive
  assert result.longitudinalActive and result.reason == 'confirmed_cutin' and result.accelerationLimit == -.25
  assist = LongitudinalAssist()
  now = BASE+250_000_000
  value, used = assist.apply(1., paired.model, vehicle(), now, active=True, healthy=True, dt=.05)
  assert used and value == pytest.approx(-.025)
  assert assist.apply(-1., paired.model, vehicle(), now, active=True, healthy=True, dt=.05) == (-1., False)
  # Withdrawal cancels the hold even though the box remains clipped.
  assert not paired(4, extra=clipped_packet(4, side, 1.89, sensor=sensor, distance=distance), sensor=sensor).longitudinalActive


@pytest.mark.parametrize(('paired', 'guard'), [
  ({'side_percent': 26}, 'threshold'), ({'entry': False}, 'switch'), ({}, 'bottom'), ({}, 'lost'),
  ({}, 'no_lane'), ({}, 'below'), ({}, 'stationary'), ({}, 'brake'), ({}, 'change'), ({}, 'reverse'), ({}, 'jitter'),
  ({}, 'distant'), ({}, 'id'), ({}, 'switch_side'), ({}, 'just_outside'), ({}, 'both_edges')
], indirect=['paired'])
def test_partial_vehicle_must_have_independent_entry_evidence(paired, guard):
  for i, inner in enumerate((2.04, 1.93, 1.82, 1.70)):
    data = boundaries(lines())
    if guard == 'no_lane':
      del data['lane']
    if guard == 'stationary':
      inner = 1.61
    elif guard == 'reverse':
      inner = (1.65, 1.75, 1.9, 2.05)[i]
    elif guard == 'jitter':
      inner = (1.65, 1.66, 1.64, 1.65)[i]
    elif guard == 'just_outside':
      inner += .14
    box = clipped_packet(i, -1 if guard == 'switch_side' and i >= 2 else 1, inner, bottom=guard == 'bottom',
                         distance=13. if guard == 'distant' else 7.4, tid=2 if guard == 'id' and i >= 2 else 1,
                         score=.24 if guard == 'below' and i == 2 else .25)
    if guard == 'both_edges':
      box['detections'][0]['box'][0] = 0.
    if guard == 'lost' and i == 2:
      box['detections'] = []
    result = paired(i, extra=box, data=data, brake=guard == 'brake' and i == 2, change=guard == 'change' and i == 2)
    assert not result.longitudinalActive
