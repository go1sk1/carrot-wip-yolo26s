"""Live mailbox races and final target deadlines, using production consumers."""
from types import SimpleNamespace

import pytest

from test_application import inputs, lateral_pipeline
from test_planner import planner_setup
from test_track import BASE, CONFIG, Subscriber, add_sources, cycle, native_model, raw_packet
from test_track import setup as setup

from openpilot.selfdrive.modeld.sidevision_track import hook as hook_module
from openpilot.selfdrive.modeld.sidevision_track.control import LateralAssist
from openpilot.selfdrive.modeld.sidevision_track.runtime import MAX_AGE_NS, atomic_json


def test_reader_cannot_see_a_rejected_candidate_even_with_previous_commit(setup):
  ingress, hook, _ = setup
  for i in range(3):
    cycle(setup, i, curvature=.01)
  stamp = BASE + 150_000_000
  add_sources(ingress.cache, 3, stamp, curvature=.01)
  model = native_model(stamp + 50_000_000, .01)
  path = ingress.runtime/'observation.json'
  previous = path.read_bytes()
  seen = []

  def clock():
    if path.exists() and path.read_bytes() != previous:
      hook.update(model, Subscriber(stamp), True, stamp + 191_793_000)
      seen.append((model.sidevisionTrack.active, model.sidevisionTrack.sourceTimestampNs))
      return stamp + 205_000_000
    return stamp + 189_000_000

  with pytest.raises(ValueError, match='stale_or_future_source'):
    ingress.accept(raw_packet(3, stamp, curvature=.01), CONFIG['token'], stamp + 185_000_000, clock=clock)
  assert seen == [(False, 0)]
  assert not path.exists() and not (ingress.runtime/'commit.json').exists()
  assert hook.policy.corridor_count == 0


@pytest.mark.parametrize('age', [MAX_AGE_NS-1, MAX_AGE_NS, MAX_AGE_NS+1])
def test_decision_uses_completion_time_and_resets_history(setup, monkeypatch, age):
  _, hook, _ = setup
  for i in range(3):
    model, sm, now, bound = cycle(setup, i, curvature=.01)
  assert model.sidevisionTrack.active
  clock = [now]
  original = hook.policy.update

  def update(*args, **kwargs):
    result = original(*args, **kwargs)
    clock[0] = bound['timestamp_ns'] + age
    return result

  monkeypatch.setattr(hook.policy, 'update', update)
  monkeypatch.setattr(hook_module, 'clock_ns', lambda: clock[0])
  hook.update(model, sm, True)
  assert model.sidevisionTrack.active == (age < MAX_AGE_NS)
  if age >= MAX_AGE_NS:
    assert hook.policy.corridor_count == 0 and hook.previous_steering is None


@pytest.mark.parametrize('action', ['revoke', 'rearm', 'replace'])
def test_changed_publication_or_arm_during_decision_is_never_applied(setup, action, monkeypatch):
  ingress, hook, arm = setup
  for i in range(3):
    model, sm, now, _ = cycle(setup, i, curvature=.01)
  assert model.sidevisionTrack.active
  original = hook.policy.update

  def update(*args, **kwargs):
    result = original(*args, **kwargs)
    if action == 'revoke':
      ingress.invalidate('test_revoke')
    elif action == 'rearm':
      atomic_json(ingress.runtime/'arm.json', dict(arm, epoch='c'*32))
    else:
      stamp = BASE + 150_000_000
      add_sources(ingress.cache, 3, stamp, curvature=.01)
      ingress.accept(raw_packet(3, stamp, curvature=.01), CONFIG['token'], now)
    return result

  monkeypatch.setattr(hook.policy, 'update', update)
  hook.update(model, sm, True, now)
  assert not model.sidevisionTrack.active and hook.previous_steering is None
  assert hook.policy.corridor_count == 0


@pytest.mark.parametrize('age', [MAX_AGE_NS-1, MAX_AGE_NS, MAX_AGE_NS+1])
def test_lateral_deadline_after_clipping(age):
  model, cs = inputs()
  code, ns = lateral_pipeline()
  assist = LateralAssist()
  holder = SimpleNamespace(sidevision_track=assist, desired_curvature=.01, sm=Subscriber(BASE, cs))
  times = iter([BASE+180_000_000, BASE+age])
  ns.update(self=holder, model_v2=model, CS=cs, CC=SimpleNamespace(latActive=True),
            lp=SimpleNamespace(roll=0.), new_desired_curvature=.01, track_clock_ns=lambda: next(times))
  exec(code, ns)
  assert assist.application.value['applied'] == (age < MAX_AGE_NS)
  if age >= MAX_AGE_NS:
    assert holder.desired_curvature == .01 and not assist.delta and assist.previous_steering is None
    assert assist.application.value['reason'] == 'stale_request'


@pytest.mark.parametrize('age', [MAX_AGE_NS-1, MAX_AGE_NS, MAX_AGE_NS+1])
def test_longitudinal_deadline_before_planner_state_change(age):
  model, cs = inputs()
  sm = Subscriber(BASE, cs)
  planner, _, ns = planner_setup(model, sm, BASE, 'acc')
  planner.output_a_target, planner.output_v_target_now, planner.output_j_target_now = .2, 5., 0.
  planner.coasting_target = 2.
  times = iter([BASE+180_000_000, BASE+age])
  ns['track_clock_ns'] = lambda: next(times)
  planner.apply_sidevision_track(sm, False)
  assert planner.sidevision_track.application.value['applied'] == (age < MAX_AGE_NS)
  if age >= MAX_AGE_NS:
    assert planner.output_a_target == planner.sidevision_track.previous == .2
    assert planner.coasting_target == 2. and planner.output_v_target_now == 5. and planner.output_j_target_now == 0.
    assert planner.sidevision_track.application.value['reason'] == 'stale_request'


@pytest.mark.parametrize('fault', ['no_marker', 'marker_only', 'wrong_epoch', 'data_changed', 'commit_changed', 'bare_legacy'])
def test_restart_and_incomplete_generations_fail_closed(setup, fault):
  from openpilot.selfdrive.modeld.sidevision_track.runtime import read_json
  ingress, hook, _ = setup
  for i in range(3):
    model, sm, now, bound = cycle(setup, i, curvature=.01)
  assert model.sidevisionTrack.active
  marker, data = ingress.runtime/'commit.json', ingress.runtime/'observation.json'
  assert 'epoch' not in read_json(data)
  if fault == 'no_marker':
    marker.unlink()
  elif fault == 'marker_only':
    data.unlink()
  elif fault == 'wrong_epoch':
    atomic_json(marker, dict(read_json(marker), epoch='b'*32))
  elif fault == 'data_changed':
    atomic_json(data, dict(read_json(data), session='other'))
  elif fault == 'commit_changed':
    atomic_json(marker, dict(read_json(marker), sha256='0'*64))
  else:
    atomic_json(data, bound)
  hook.update(model, sm, True, now)
  assert not model.sidevisionTrack.active and not hook.previous_steering and not hook.policy.corridor_count


def test_failed_commit_never_authorizes_staged_payload(setup, monkeypatch):
  from pathlib import Path
  ingress, hook, _ = setup
  for i in range(3):
    model, sm, now, _ = cycle(setup, i, curvature=.01)
  original = Path.replace

  def fail_marker(path, target):
    if target.name == 'commit.json':
      hook.update(model, sm, True, now)
      assert not model.sidevisionTrack.active
      raise OSError('test_interrupt')
    return original(path, target)

  monkeypatch.setattr(Path, 'replace', fail_marker)
  stamp = BASE + 150_000_000
  add_sources(ingress.cache, 3, stamp, curvature=.01)
  with pytest.raises(OSError, match='test_interrupt'):
    ingress.accept(raw_packet(3, stamp, curvature=.01), CONFIG['token'], now)
  assert not (ingress.runtime/'commit.json').exists()
  assert not (ingress.runtime/'observation.json').exists()
  assert not list(ingress.runtime.glob('*.pending'))


def test_can_context_excludes_future_peer_and_is_diagnostic_only():
  from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache
  app = ApplicationCache()
  app.observe_car(BASE, True, True, False)
  radar = SimpleNamespace(radarErrors=SimpleNamespace(canError=False))
  app.observe_health('radarState', BASE+140_000_000, True, radar)
  app.observe_car(BASE+115_000_000, False, False, True)
  car = app.can_faults[-1]
  assert car['previous_sample_ms'] == car['last_healthy_ms'] == 115.
  assert 'peer_healthy_ms' not in car
  radar.radarErrors.canError = True
  app.observe_health('radarState', BASE+155_000_000, False, radar)
  assert app.can_faults[-1]['last_healthy_ms'] == 15. and app.can_faults[-1]['peer_healthy_ms'] == 155.


def test_66_expired_ticks_count_once_and_clear_on_new_arm():
  from openpilot.selfdrive.modeld.sidevision_track.runtime import SourceCache
  cache = SourceCache()
  for i in range(66):
    t = BASE + i*50_000_000
    track = {'sessionId': 'a', 'decisionMonoTime': t, 'reason': 'stale_or_future_observation', 'validUntilNs': BASE}
    cache._observe_decision(track, True)
    cache._observe_decision(track, True)
  assert cache.supply['consecutive'] == cache.supply['expired'] == cache.supply['checks'] == 66
  assert cache.supply['longest_span_ms'] == 3250.
  cache._observe_decision(dict(track, decisionMonoTime=t+1, reason='observing'), True)
  assert cache.supply['longest'] == 66 and cache.supply['consecutive'] == 0
  cache._observe_decision(dict(track, sessionId='b', decisionMonoTime=t+2, reason='observing'), True)
  assert cache.supply['longest'] == cache.supply['expired'] == 0 and cache.supply['checks'] == 1


def test_repeated_tick_reuses_only_verified_decoding_and_never_renews_expiry(setup):
  ingress, hook, _ = setup
  for i in range(3):
    model, sm, now, _ = cycle(setup, i, curvature=.01)
  assert model.sidevisionTrack.active
  previous, deadline = hook.observation, model.sidevisionTrack.validUntilNs
  hook.update(model, sm, True, now + 1)
  assert hook.observation is previous and model.sidevisionTrack.validUntilNs == deadline
  hook.update(model, sm, True, deadline)
  assert not model.sidevisionTrack.active
  (ingress.runtime/'commit.json').unlink()
  hook.update(model, sm, True, deadline + 1)
  assert hook.observation is None and not model.sidevisionTrack.active and hook.previous_steering is None


def test_same_frame_in_two_generations_cannot_borrow_older_commit(setup):
  ingress, hook, _ = setup
  _, _, _, bound = cycle(setup, 0, curvature=.01)
  first = (ingress.runtime/'commit.json').read_bytes()
  # A server restart can forget last, but not authorize a different write.
  ingress.last = None
  ingress.accept(raw_packet(0, BASE, curvature=.01), CONFIG['token'], BASE + 100_000_000)
  marker = ingress.runtime/'commit.json'
  assert marker.read_bytes() != first
  marker.write_bytes(first)
  model = native_model(bound['timestamp_ns'] + 50_000_000, .01)
  hook.update(model, Subscriber(BASE), True, BASE + 120_000_000)
  assert model.sidevisionTrack.reason == 'observation_uncommitted' and not model.sidevisionTrack.active
