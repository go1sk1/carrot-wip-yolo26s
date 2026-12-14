"""Closed-track camera observations through the actual model hook and planner cap."""
import base64
from types import SimpleNamespace

import pytest

from test_planner import planner_functions
from test_track import BASE, CONFIG, Subscriber, add_sources, native_model, raw_packet, vehicle
from test_track import setup as setup

from openpilot.selfdrive.modeld.sidevision_track.control import LongitudinalAssist
from openpilot.selfdrive.modeld.sidevision_track.runtime import MAX_DECEL


def poll(setup, ms, *, curve=0., speed=5., override=False, changing=False, enabled=True):
  now = BASE + ms*1_000_000
  model = native_model(now-40_000_000, curve)
  state = Subscriber(now-40_000_000, vehicle(speed))
  state['carState'].gasPressed = override
  state['carControl'].longActive = enabled
  if changing:
    model.meta.laneChangeState = 'laneChangeStarting'
  before = model.action.to_dict()
  setup[1].update(model, state, True, now)
  assert not list(model.leadsV3)
  assert model.action.to_dict() == before
  state['modelV2'] = model
  return model.sidevisionTrack, state, now


def observe(setup, ms, y, *, x=12., age=100, curve=0., confidence=.9, kind=2, other=None,
            tid=1, session='jetson-a', lane=True, road=True, horizon=None, shift=0., **kw):
  stamp, fid = BASE+ms*1_000_000, ms+1
  cache = setup[0].cache
  add_sources(cache, fid, stamp, curvature=curve)
  path = cache.models[fid]['value']['position']
  if horizon is not None:
    path['x'] = [horizon*i/32 for i in range(33)]
  path['y'] = [v+shift for v in path['y']]
  packet = raw_packet(fid, stamp, curvature=curve, object_y=y, object_x=x)
  packet['session'] = session
  if y is not None:
    packet['detections'][0].update(confidence=confidence, track_id=tid, class_id=kind)
  if other is not None:
    detection = raw_packet(fid, stamp, object_y=other, object_x=x)['detections'][0]
    packet['detections'].append(dict(detection, track_id=2))
  for name, enabled in [('road', road), ('lane', lane)]:
    if not enabled:
      layer = packet['masks'][name]
      packet['masks'][name] = base64.b64encode(bytes(len(base64.b64decode(layer)))).decode()
  setup[0].accept(packet, CONFIG['token'], stamp+age*1_000_000)
  return poll(setup, ms+age, curve=curve, **kw)


def planner():
  return SimpleNamespace(sidevision_track=LongitudinalAssist(), dt=.05,
    CP=SimpleNamespace(openpilotLongitudinalControl=True), coasting=SimpleNamespace(reset=lambda: None),
    a_desired=0., output_v_target_now=5., output_j_target_now=0.)


def consume(p, state, now, target):
  p.output_a_target = target
  planner_functions(now)['apply_sidevision_track'](p, state, False)
  return p.sidevision_track.application.value


@pytest.mark.parametrize('side', [-1, 1])
def test_approach_then_confirm_then_return_to_native_acceleration(setup, side):
  p = planner()
  for i, y in enumerate([3.1, 2.9, 2.7, 2.45, 2.2, 2.4]):
    track, sm, now = observe(setup, i*100, side*y, lane=False)
    assert not track.lateralActive
    # The same controller sees native cruising, a throttle trim, actual entry,
    # and the return of a positive native request after withdrawal.
    sample = consume(p, sm, now, .05)
    if i < 2 or i == 5:
      assert not track.longitudinalActive and not sample['applied']
      assert p.output_a_target == .05
    elif i == 2:
      assert track.reason == 'cutin_approach' and track.accelerationLimit == 0.
      assert 0. <= p.output_a_target < .05 and sample['applied']
      assert sample['requestReason'] == 'cutin_approach'
    else:
      assert track.reason == 'confirmed_cutin' and track.accelerationLimit == -MAX_DECEL
      assert sample['applied'] and sample['deltaValue'] < 0.
      if i == 4:
        assert p.output_a_target < 0.
  assert sample['appliedSampleCount'] == 3


@pytest.mark.parametrize('native', [-2., -.1, 0., .8])
def test_approach_cannot_add_braking_or_raise_native_target(setup, native):
  for i, y in enumerate((3.12, 2.94, 2.76)):
    track, sm, now = observe(setup, i*100, y)
  assert track.reason == 'cutin_approach'
  p = planner()
  sample = consume(p, sm, now, native)
  assert p.output_a_target == min(native, 0.)
  assert sample['applied'] == (native > 0.)


def test_150ms_sources_at_125ms_latency_do_not_need_an_unexpired_mailbox_between_images(setup):
  for i, y in enumerate([2.7, 2.4, 2.1]):
    track, _, _ = observe(setup, 150*i, y, age=125)
    assert track.longitudinalActive == (i == 2)
    assert poll(setup, 150*i+175)[0].longitudinalActive == (i == 2)
    for delay in [200, 225, 250]:
      expired, sm, now = poll(setup, 150*i+delay)
      assert not expired.active and expired.reason == 'stale_or_future_observation'
      assert not consume(planner(), sm, now, .45)['applied']
  # The last hold has expired. A fresh but stationary vehicle cannot revive it.
  assert not observe(setup, 450, 2.1, age=125)[0].longitudinalActive


@pytest.mark.parametrize('interrupt', ['change', 'driver', 'disabled', 'session', 'lost', 'class', 'id', 'gap', 'road', 'turn'])
def test_cutin_cannot_borrow_evidence_across_breaks(setup, interrupt):
  observe(setup, 0, 2.8)
  observe(setup, 100, 2.55)
  options = {'change': {'changing': True}, 'driver': {'override': True}, 'disabled': {'enabled': False},
             'session': {'session': 'jetson-b'}, 'class': {'kind': 5}, 'id': {'tid': 2},
             'road': {'road': False}, 'turn': {'curve': .03}}
  t = 300 if interrupt == 'gap' else 200
  track, _, _ = observe(setup, t, None if interrupt == 'lost' else 2.3, **options.get(interrupt, {}))
  assert not track.longitudinalActive
  assert not observe(setup, t+100, 2.1)[0].longitudinalActive


@pytest.mark.parametrize('motion', ['parallel', 'noise', 'jump', 'path_only', 'receding', 'low_confidence', 'far', 'outward', 'slow_approach'])
def test_non_entries_and_uncertain_projections(setup, motion):
  ys = {'parallel': [2.2]*4, 'noise': [2.23, 2.13, 2.23, 2.13], 'jump': [2.4, 2.4, 2.05, 2.05],
        'path_only': [2.4]*4, 'outward': [1.6, 1.8, 2., 2.2], 'low_confidence': [3.1, 2.9, 2.7],
        'slow_approach': [2.91, 2.84, 2.79]}.get(motion, [2.6, 2.35, 2.15])
  for i, y in enumerate(ys):
    x = 15. if motion == 'far' else 10.+.4*i if motion == 'receding' else 12.
    track, _, _ = observe(setup, 100*i, y, x=x, shift=.16*i if motion == 'path_only' else 0.,
                          confidence=.75 if motion == 'low_confidence' else .9)
    assert not track.longitudinalActive


@pytest.mark.parametrize('swap', [True, False])
def test_stronger_cutin_wins_regardless_of_detection_order(setup, swap):
  for i in range(3):
    a, b = 3.1-.2*i, -2.6+.2*i
    track, sm, now = observe(setup, 100*i, a if swap else b, other=b if swap else a)
  assert track.reason == 'confirmed_cutin' and track.accelerationLimit == -MAX_DECEL
  assert not consume(planner(), sm, now, -2.)['applied']


def test_near_vehicle_inside_native_path_does_not_require_lane_lookahead(setup):
  for i in range(3):
    track, _, _ = observe(setup, i*100, 1.85-.18*i, x=7., horizon=8., lane=False)
  assert track.reason == 'confirmed_cutin' and not track.lateralActive
  assert not observe(setup, 300, 1.3, x=7., horizon=6., lane=False)[0].active


def test_no_hold_extension_on_repeated_frames_or_steady_vehicle(setup):
  for i in range(3):
    track, _, _ = observe(setup, i*100, 2.7-.25*i)
  assert track.longitudinalActive
  for i in range(3, 10):
    track, _, _ = observe(setup, i*100, 2.2)
    assert track.longitudinalActive == (i <= 8)
    assert poll(setup, i*100+130)[0].longitudinalActive == (i <= 8)
  assert not track.active


def test_no_self_steering_in_laneless_cutin(setup):
  for i in range(3):
    track, _, _ = observe(setup, i*100, 2.5-.2*i, curve=.006, lane=False)
  assert track.longitudinalActive and not track.lateralActive
  assert track.curvatureDelta == 0.


@pytest.mark.parametrize('side', [-1, 1])
@pytest.mark.parametrize('step,velocity,first', [
  (100, .8, 200), (50, .8, 200), (100, 1.4, 200), (50, 1.4, 100),
  (50, .45, None), (100, .45, None),
])
def test_cutin_by_camera_time_through_mailbox(setup, side, step, velocity, first):
  found = []
  for ms in range(0, 501, step):
    y = side * (2.4 - velocity * ms / 1000.)
    track, _, _ = observe(setup, ms, y)
    if track.longitudinalActive:
      assert track.reason == 'confirmed_cutin' and track.accelerationLimit == -MAX_DECEL
      found.append(ms)
  assert next(iter(found), None) == first


@pytest.mark.parametrize('times', [(0, 49, 101, 151, 201), (0, 50, 100, 200), (0, 100, 150, 200)])
def test_cutin_survives_jitter_and_rate_changes(setup, times):
  for ms in times:
    track, _, _ = observe(setup, ms, 2.4-.8*ms/1000.)
  assert track.reason == 'confirmed_cutin'


@pytest.mark.parametrize('ys', [
  [2.4, 2.36, 2.37, 2.32, 2.27],
  [2.4, 2.36, None, 2.28, 2.24],
  [2.4, 2.36, 2.32, 2.4, 2.24],
])
def test_no_longer_window_across_reversal_or_missing_target(setup, ys):
  for i, y in enumerate(ys):
    assert not observe(setup, i*50, y)[0].longitudinalActive
