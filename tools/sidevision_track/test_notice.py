"""A short target change remains visible across polls, not across sessions."""

from types import SimpleNamespace

import pytest
from test_application import BASE, capture, inputs

from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache, ApplicationMetrics
from openpilot.selfdrive.modeld.sidevision_track.notice import HOLD_NS, hud_notice, target_notice

NOW = BASE + 100_000_000


@pytest.mark.parametrize('steer, before, after, cutin, label', [
  (True, .3, .3, False, 'YOLO 조향 반영'),
  (True, -.1, -.3, False, 'YOLO 조향·감속 반영'),
  (False, -.1, -.3, False, 'YOLO 감속 반영'),
  (True, .1, .4, False, 'YOLO 조향·가속 반영'),
  (False, .1, .4, False, 'YOLO 가속 반영'),
  (True, .3, .1, False, 'YOLO 조향·가속 완화 반영'),
  (False, .3, .1, False, 'YOLO 가속 완화 반영'),
  (False, -1.38, -1.38, True, '끼어들기 감지'),
  (False, -.1, -.3, True, '끼어들기 감속 반영'),
  (True, -.1, -.3, True, '끼어들기 감속 반영'),
  (False, .3, .3, False, None),
])
def test_real_serialized_hud_matches_usb_after_unobserved_pulse(steer, before, after, cutin, label):
  model, cs = inputs()
  model.sidevisionTrack.reason = 'confirmed_cutin' if cutin else 'curve_speed'
  cache = ApplicationCache()
  later = NOW + 500_000_000

  class Sm(dict):
    valid, alive, logMonoTime = {}, {}, {}

  sm = Sm()
  for axis, service in (('lateral', 'controlsState'), ('longitudinal', 'longitudinalPlan')):
    metrics = ApplicationMetrics(axis)
    if axis == 'lateral':
      capture(metrics, model, cs, NOW, after=.011 if steer else .01)
    else:
      capture(metrics, model, cs, NOW, before, after)
    metrics.capture(model, cs, later, before=.5, after=.5, requested_active=False, requested_value=0.,
                    active=True, healthy=True, dt=.01)
    assert not metrics.value['applied']
    event = log.Event.new_message()
    sm[service] = event.init(service)
    sm[service].sidevisionApplication = metrics.value
    sm.valid[service] = sm.alive[service] = True
    sm.logMonoTime[service] = later
    cache.add(axis, later, True, sm[service].sidevisionApplication.to_dict())
  notice = hud_notice(sm, later)
  assert cache.snapshot(later)['notice'] == notice
  assert (notice['label'] if notice else None) == label
  assert hud_notice(sm, later + 800_000_000) is None
  sm.valid = dict.fromkeys(sm.valid, False)
  assert hud_notice(sm, later) is None


def test_expiry_and_session_identity():
  model, cs = inputs()
  lat, lon = ApplicationMetrics('lateral'), ApplicationMetrics('longitudinal')
  capture(lat, model, cs, NOW)
  model.sidevisionTrack.sourceTimestampNs = BASE + 20_000_000
  model.sidevisionTrack.reason = 'curve_speed'
  capture(lon, model, cs, NOW+10_000_000, .1, -.1)
  assert target_notice(NOW+10_000_000, SimpleNamespace(**lat.value), SimpleNamespace(**lon.value))['label'] == 'YOLO 감속 반영'
  for dt in (HOLD_NS-1, HOLD_NS):
    capture(lat, model, cs, NOW + dt, after=.01)
    assert bool(target_notice(NOW+dt, SimpleNamespace(**lat.value), None)) == (dt < HOLD_NS)
  model.sidevisionTrack.sessionId = 'new'
  capture(lon, model, cs, NOW+20_000_000, .1, .1)
  assert target_notice(NOW+20_000_000, None, SimpleNamespace(**lon.value)) is None
  assert lon.value['lastAppliedMonoTime'] == 0
  assert target_notice(NOW, SimpleNamespace(formatVersion=1), None) is None
