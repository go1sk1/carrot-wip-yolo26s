"""A short target change remains visible across polls, not across sessions."""

import sys
from types import SimpleNamespace

import pytest
from test_application import BASE, capture, inputs

from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache, ApplicationMetrics
from openpilot.selfdrive.modeld.sidevision_track.notice import HOLD_NS, hud_notice, target_notice
from openpilot.selfdrive.ui.onroad import sidevision_hud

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


def test_detection_and_steering_have_independent_expiry():
  model, cs = inputs()
  lat, lon = ApplicationMetrics('lateral'), ApplicationMetrics('longitudinal')
  capture(lon, model, cs, NOW, -.3, -.3)
  capture(lat, model, cs, NOW)
  notice = target_notice(NOW, SimpleNamespace(**lat.value), SimpleNamespace(**lon.value))
  assert notice['label'] == 'YOLO 조향 반영'
  assert notice['cutin_age_ms'] == 50
  for later, expected in [(NOW + HOLD_NS - 51_000_000, True), (NOW + HOLD_NS - 50_000_000, False)]:
    for metrics in (lat, lon):
      metrics.capture(model, cs, later, before=.5, after=.5, requested_active=False, requested_value=0.,
                      active=True, healthy=True, dt=.01)
    notice = target_notice(later, SimpleNamespace(**lat.value), SimpleNamespace(**lon.value))
    assert notice['label'] == 'YOLO 조향 반영'
    assert ('cutin_age_ms' in notice) is expected


@pytest.mark.parametrize('width,height,compact', [(2100, 1020, False), (1400, 900, False), (760, 480, True), (470, 400, True)])
def test_render_both_labels_with_live_file_on_both_layouts(tmp_path, monkeypatch, width, height, compact):
  hud = sidevision_hud.SidevisionHud()
  marker = hud.cutin.path = tmp_path/'display-cutin.json'
  marker.write_text(str(NOW))
  monkeypatch.setattr(sidevision_hud, 'clock_ns', lambda: NOW)
  notice = {'label': 'YOLO 조향·가속 완화 반영'}
  monkeypatch.setattr(sidevision_hud, 'hud_notice', lambda *_: notice)
  boxes, labels = [], []
  def rectangle(x, y, w, h):
    return SimpleNamespace(x=x, y=y, width=w, height=h)
  def measure(_font, text, size):
    return SimpleNamespace(x=len(text)*size*1.2, y=size*1.2)
  rl = SimpleNamespace(Rectangle=rectangle, Vector2=lambda x, y: (x, y), Color=lambda *rgba: rgba,
                       draw_rectangle_rounded=lambda box, *_: boxes.append(box),
                       draw_rectangle_rounded_lines_ex=lambda *_: None,
                       draw_text_ex=lambda _, text, pos, size, spacing, color: labels.append((text, color)))
  monkeypatch.setitem(sys.modules, 'pyray', rl)
  monkeypatch.setitem(sys.modules, 'openpilot.system.ui.lib.text_measure', SimpleNamespace(measure_text_cached=measure))
  right = width - (24 if compact else 246)
  hud.draw(None, rectangle(0, 0, width, height), None, right, compact=compact)
  assert [s for s, _ in labels] == [notice['label'], '끼어들기 감지']
  assert labels[0][1] != labels[1][1]
  assert all(0 <= b.x and b.x + b.width <= right + .001 and b.y + b.height <= height for b in boxes)
  assert boxes[0].y + boxes[0].height < boxes[1].y
  notice = {'label': '끼어들기 감속 반영'}
  assert hud.labels(None, NOW) == ('끼어들기 감속 반영',)
  notice = None
  assert hud.labels(None, NOW) == ('끼어들기 감지',)
  assert hud.labels(None, NOW + HOLD_NS) == ()
