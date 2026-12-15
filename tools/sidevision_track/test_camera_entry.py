"""Calibrated camera-only entry to the final native target, without a selected lead."""
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.modeld.sidevision_track.control import LongitudinalAssist, visual_cutin_model
from openpilot.selfdrive.modeld.sidevision_track.geometry import Geometry
from openpilot.selfdrive.modeld.sidevision_track.native_road import boundaries
from test_cutin import planner
from test_native_road import lines, paired, setup  # noqa: F401 -- shared ingress fixtures
from test_planner import planner_functions
from test_track import BASE, Subscriber, vehicle


def boxes(i, sign, partial, fault=None):
  # A 1.9 m wide car, seen from a calibrated camera. The visible width
  # of a partial box changes with lateral position even at constant range.
  g = Geometry({'sensor': 'ox03c10', 'rpy': [0., 0., 0.], 'height': 1.2}, 526, 330)
  start = 8.4 if partial else 11.8
  x = start - .115*i
  if fault == 'recede':
    x = start + .07*i
  if fault in ('parallel_range', 'scale_only'):
    x = start
  if fault == 'outward' and i >= 7:
    x = start - .115*6 + .025*(i-6)
  if fault == 'jitter' and i == 8:
    x = start - .115*7 + .03
  if fault == 'last_jump' and i == 8:
    x += .53
  inner = 2.36-.085*i
  if fault == 'outside':
    inner = 2.36-.055*i
  if fault == 'born_inside':
    inner -= .85
  if fault == 'retreat' and i == 8:
    inner += .25
  u, v = g.project(x, sign*inner, 0.)
  other = g.project(x, sign*(inner+1.9), 0.)[0]
  if partial:
    other = 0. if sign < 0 else g.width
  height = 800./(start if fault == 'range_only' else x)
  if fault == 'scale_only':
    height += 2*i
  box = [min(u, other), v-height, max(u, other), v]
  if fault == 'roof' and i == 6:
    box[1] = 0.
  if fault == 'bottom' and i == 6:
    box[3] = g.height
  d = {'track_id': 3, 'class_id': 2, 'confidence': .25 if partial else .90, 'box': box}
  if i == 5:
    if fault == 'identity':
      d['track_id'] = 4
    if fault == 'class':
      d['class_id'] = 5
    if fault == 'weak':
      d['confidence'] = .249 if partial else .499
    if fault == 'lost':
      return {'detections': []}
  return {'detections': [d]}


def run_entry(step, sign, partial, fault=None):
  result = []
  for i in range(9):
    data = boundaries(lines())
    if i == 5 and fault == 'lane':
      data.pop('lane')
    item = step(i, extra=boxes(i, sign, partial, fault), data=data,
                brake=(fault == 'brake' and i == 5), change=(fault == 'change' and i == 5))
    result.append(item)
  return result


@pytest.mark.parametrize('sign', [-1, 1])
@pytest.mark.parametrize('partial', [False, True])
def test_confirmation_frame_includes_current_gap_evidence(paired, sign, partial):  # noqa: F811
  items = run_entry(paired, sign, partial)
  assert not any(t.visualEntries for t in items[:-1])
  t = items[-1]
  assert len(t.visualEntries) == 1
  entry = t.visualEntries[0]
  assert entry.clipped == partial and entry.trackId == 3
  assert entry.closingSpeed == pytest.approx(2.3, abs=.15)
  assert entry.distance == pytest.approx((8.4 if partial else 11.8)-.115*7, abs=.1)
  assert not paired(9, extra={'detections': []}).visualEntries


@pytest.mark.parametrize('score, eligible', [(.499, False), (.50, True), (.59, True), (.60, True)])
def test_full_box_camera_gap_confidence(paired, score, eligible):  # noqa: F811
  for i in range(9):
    extra = boxes(i, 1, False)
    extra['detections'][0]['confidence'] = score
    t = paired(i, extra=extra)
    assert bool(t.visualEntries) == (eligible and i == 8)
  if not eligible:
    assert not t.longitudinalActive


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('fault', ['recede', 'parallel_range', 'scale_only', 'range_only', 'outside', 'born_inside',
                                   'retreat', 'bottom', 'roof', 'outward', 'identity', 'class', 'weak', 'lost', 'lane', 'brake', 'change', 'last_jump'])
def test_ambiguous_motion_does_not_create_an_early_request(paired, partial, fault):  # noqa: F811
  assert not run_entry(paired, 1, partial, fault)[-1].visualEntries


@pytest.mark.parametrize('paired', [{'entry': False}, {'side_percent': 26}], indirect=True)
def test_partial_switch_and_threshold(paired):  # noqa: F811
  assert not run_entry(paired, -1, True)[-1].visualEntries


def source_model(paired, partial):  # noqa: F811
  run_entry(paired, 1, partial)
  model = paired.model
  # Exercise the additional path in isolation even if the original
  # geometric gate also confirmed a fast crossing in the synthetic scene.
  t = model.sidevisionTrack
  t.active = t.longitudinalActive = False
  t.accelerationLimit, t.reason = 0., 'observing'
  return model


def desired(v, other, comfort, stop, follow):
  return v*follow+stop+(v*v-other*other)/(2*comfort)


@pytest.mark.parametrize('partial', [False, True])
@pytest.mark.parametrize('native', [-1., -.10, .4])
def test_planner_applies_on_first_cycle_without_radar_or_lead(paired, partial, native):  # noqa: F811
  model = source_model(paired, partial)
  stamp = BASE+500_000_000
  state = Subscriber(stamp, vehicle(6.))
  state['modelV2'] = model.as_reader()
  assert 'radarState' not in state and 'liveTracks' not in state
  p = planner()
  p.mpc = SimpleNamespace(t_follow=1.2)
  p.output_a_target = p.sidevision_track.previous = native
  ns = planner_functions(stamp)
  ns.update(visual_cutin_model=visual_cutin_model, desired_follow_distance=desired)
  ns['apply_sidevision_track'](p, state, False, SimpleNamespace(comfort_brake=2.5, stop_distance=6.))
  sample = p.sidevision_track.application.value
  assert sample['requested'] and sample['requestedValue'] == (-.25 if partial else -.5)
  assert sample['applied'] == (native > -.25)
  assert p.output_a_target == pytest.approx(native if native < -.5 else native-.025)
  assert model.sidevisionTrack.reason == 'observing'  # shared message stays untouched
  if sample['applied']:
    assert sample['lastAppliedKind'] == ('cutin_ease_accel' if native > 0 else 'cutin_brake')


@pytest.mark.parametrize('guard', ['enough', 'equal', 'recede', 'nan', 'old', 'future', 'gas', 'brake', 'steer',
                                  'inactive', 'empty_session', 'stronger', 'missing_profile'])
def test_final_gate_and_native_priority(paired, guard):  # noqa: F811
  model = source_model(paired, True)
  t, cs, now = model.sidevisionTrack, vehicle(6.), BASE+500_000_000
  e = t.visualEntries[0]
  if guard == 'recede':
    e.closingSpeed = -.4
  if guard == 'nan':
    e.distance = float('nan')
  if guard in ('brake', 'gas'):
    setattr(cs, guard+'Pressed', True)
  if guard == 'steer':
    cs.steeringPressed = True
  if guard == 'old':
    now += 100_000_000
  if guard == 'future':
    now -= 1
  if guard == 'empty_session':
    t.sessionId = ''
  if guard == 'inactive':
    t.standaloneLateral = True
  if guard == 'stronger':
    t.longitudinalActive, t.active, t.accelerationLimit = True, True, -.5
  gap = (lambda *args: e.distance-(guard == 'enough')) if guard in ('equal', 'enough') else desired
  result = visual_cutin_model(model, cs, now, None if guard == 'missing_profile' else 1., 2.5, 6., gap)
  assert result is model
  if guard == 'stronger':
    assert LongitudinalAssist().apply(-1., result, cs, now, active=True, healthy=True, dt=.05) == (-1., False)


@pytest.mark.parametrize('partial', [False, True])
def test_single_noisy_range_does_not_defeat_sustained_closing(paired, partial):  # noqa: F811
  steps = run_entry(paired, -1, partial, 'jitter')
  assert len(steps[-1].visualEntries) == 1
  assert not any(s.visualEntries for s in steps[:-1])


@pytest.mark.parametrize('paired', [{'entry': False}], indirect=True)
def test_no_visual_extension_when_entry_disabled(paired):  # noqa: F811
  assert not run_entry(paired, 1, False)[-1].visualEntries
