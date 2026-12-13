"""Lane-change load shedding and source timestamps, with ordinary cereal messages."""
import json
from types import SimpleNamespace

import pytest

from test_deferred_telemetry import feature
from test_track import BASE, Subscriber, cycle, native_model
from test_track import setup as setup

from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track import hook
from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache

MS = 1_000_000


@pytest.mark.parametrize('direction', ['left', 'right'])
@pytest.mark.parametrize('phase', ['laneChangeStarting', 'laneChangeFinishing'])
def test_atc_skips_unused_observation_before_pose_publication(setup, monkeypatch, direction, phase):
  for i in range(4):
    model, sm, now, _ = cycle(setup, i, curvature=.01)
  assert model.sidevisionTrack.lateralActive
  consumer = setup[1]
  model.meta.laneChangeState = phase
  model.meta.laneChangeDirection = direction
  model.meta.atcLaneChange = True
  before = model.action.to_dict(), model.meta.to_dict()
  with monkeypatch.context() as patch:
    patch.setattr(hook, 'read_observation', lambda *a: pytest.fail('camera work during an ATC lane change'))
    consumer.update(model, sm, True, now, atc_active=True)
  assert (model.action.to_dict(), model.meta.to_dict()) == before
  assert not model.sidevisionTrack.active and model.sidevisionTrack.reason == 'atc_lane_change'
  assert not consumer.policy.corridor_count and consumer.previous_steering is None
  assert consumer.observation is None and consumer.policy.tracks == {} and consumer.policy.cutin_limit is None
  # Releasing the maneuver cannot re-use an in-flight exposure from before it.
  after = native_model(now, .01)
  consumer.update(after, Subscriber(now), True, now+10*MS)
  assert not after.sidevisionTrack.active and not consumer.policy.corridor_count
  for i in range(6, 9):
    after, _, _, _ = cycle(setup, i, curvature=.01)
    assert after.sidevisionTrack.lateralActive == (i == 8)


def test_phase_history_uses_publisher_time_and_does_not_guess_initiator():
  api = feature('sidevision_track')
  cache = ApplicationCache()
  events = []
  for i, (phase, atc, valid) in enumerate([('off', False, True), ('preLaneChange', False, True),
      ('laneChangeStarting', True, True), ('laneChangeStarting', True, True), ('laneChangeFinishing', True, True),
      ('off', False, True), ('off', False, True), ('laneChangeStarting', False, True),
      ('laneChangeStarting', True, False)]):
    model = native_model(BASE + i*50*MS)
    model.frameId = i
    model.meta.laneChangeState, model.meta.laneChangeDirection, model.meta.atcLaneChange = phase, 'right', atc
    events.append(('modelV2', model.timestampEof+41*MS, valid, model))
  ingress = SimpleNamespace(application=cache, source_reader=SimpleNamespace(drain=lambda now: iter(events)),
                            cache=SimpleNamespace(add=lambda *args: None))
  api.poll_sources(ingress)
  rows = cache.health_snapshot(BASE+500*MS)['recent_lane_changes']
  assert [r['phase'] for r in rows] == ['preLaneChange', 'laneChangeStarting', 'laneChangeFinishing',
                                        'off', 'laneChangeStarting', 'unknown']
  assert rows[1]['start_ns'] == BASE+141*MS and rows[1]['mono_ns'] == BASE+191*MS
  assert [i for i,r in enumerate(rows) if r['atc']] == [1, 2]
  assert rows[1]['direction'] == 'right' and rows[-1]['direction'] == 'none'
  assert 'recent_lane_changes' not in cache.health_snapshot(BASE+601_000*MS)
  assert 'recent_lane_changes' not in cache.snapshot(BASE+500*MS)


def test_radar_subscriber_can_be_late_without_the_radars_car_state_being_late():
  cache = ApplicationCache()
  stamp = BASE+113*MS
  cache.observe_car(BASE, True, True, False)
  radar = log.RadarState.new_message(carStateMonoTime=stamp-11*MS, mdMonoTime=stamp-8*MS)
  radar.radarErrors.canError = True
  cache.observe_health('radarState', stamp, False, radar)
  fault, = cache.health_snapshot(stamp)['recent_can_faults']
  assert fault['peer_healthy_ms'] == 113 and fault['radar_car_age_ms'] == 11 and fault['radar_model_age_ms'] == 8
  cache.observe_health('radarState', stamp+50*MS, False, radar)
  assert len(cache.health_snapshot(stamp+51*MS)['recent_can_faults']) == 1
  radar.carStateMonoTime, radar.mdMonoTime = stamp+700*MS, 0
  cache.observe_health('radarState', stamp+600*MS, False, radar)
  f = cache.health_snapshot(stamp+600*MS)['recent_can_faults'][-1]
  assert 'radar_car_age_ms' not in f and 'radar_model_age_ms' not in f


def test_optional_lane_history_yields_space_to_handoff_before_other_history_is_lost():
  api = feature('sidevision_track')
  packet = {'other': 'x'*15700, 'comma_status': {'recent_lane_changes': [{'phase':'laneChangeStarting', 'start_ns':BASE,
    'mono_ns':BASE+5*MS, 'age_ms':0, 'direction':'right','atc':True}]*12,
    'recent_handoffs':[{'mono_ns':BASE+i,'alert_type':'canError/immediateDisable'} for i in range(5)]}}
  raw = api.status_bytes(packet)
  assert len(raw) <= 16384
  assert len(json.loads(raw)['comma_status']['recent_handoffs']) == 5
  assert len(packet['comma_status']['recent_lane_changes']) == 12
