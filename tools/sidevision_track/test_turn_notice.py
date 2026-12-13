"""Only controller-confirmed intersection turns get directional display history."""
from types import SimpleNamespace

import pytest
from test_application import capture, inputs
from test_track import BASE, CONFIG
from test_track import setup as setup
from test_turn_guidance import final_target, sample

from openpilot.cereal import log
from openpilot.selfdrive.modeld.sidevision_track.application import ApplicationCache, ApplicationMetrics
from openpilot.selfdrive.modeld.sidevision_track.notice import HOLD_NS, target_notice
from openpilot.selfdrive.modeld.sidevision_track.session import Sessions
from openpilot.selfdrive.ui.onroad import sidevision_hud

NOW = BASE + 100_000_000


@pytest.mark.parametrize('mode', ['driver', 'atc', 'noo', 'atc_noo', 'native'])
@pytest.mark.parametrize('sign,label', [(-1, '좌회전 보정'), (1, '우회전 보정')])
@pytest.mark.parametrize('drift', [-.2, .2])
def test_clipped_target_uses_maneuver_not_delta(setup, mode, sign, label, drift):
  for i in range(3):
    m, sm, now, _ = sample(setup, i, mode=mode, sign=sign, kind='both', drift=drift)
    if i < 2:
      assert not m.sidevisionTrack.displayTurnDirection
  with log.ModelDataV2.from_bytes(m.to_bytes()) as model:
    result = final_target(model, sm, now)
  assert result['applied'] and result['deltaValue'] * drift > 0
  assert m.sidevisionTrack.driverTurnDirection == (sign if mode == 'driver' else 0)
  event = log.Event.new_message()
  event.init('controlsState').sidevisionApplication = result
  with log.Event.from_bytes(event.to_bytes()) as output:
    lat = output.controlsState.sidevisionApplication
    cache = ApplicationCache()
    cache.add('lateral', now, True, lat)
    wire = cache.snapshot(now)['notice']
    assert wire['label'] == 'YOLO 조향 반영'
    if mode == 'native':
      assert target_notice(now, lat, None)['label'] == wire['label']
      assert 'turn_label' not in wire
    else:
      assert target_notice(now, lat, None)['label'] == wire['turn_label'] == label
      assert wire['turn_age_ms'] == 0


def test_suppressed_turn_has_no_applied_notice(setup):
  Sessions(setup[0]).set_driver_turn(CONFIG['token'], True, False)
  for i in range(3):
    m, sm, now, _ = sample(setup, i, mode='driver', kind='both')
  assert m.sidevisionTrack.driverTurnSuppressed and not m.sidevisionTrack.displayTurnDirection
  assert target_notice(now, SimpleNamespace(**final_target(m, sm, now)), None) is None


def test_direction_tracks_only_applied_pulses():
  model, cs = inputs()
  lat = ApplicationMetrics('lateral')
  t = model.sidevisionTrack
  t.displayTurnDirection = -1
  capture(lat, model, cs, NOW, after=.01)
  assert target_notice(NOW, SimpleNamespace(**lat.value), None) is None
  capture(lat, model, cs, NOW+1)
  t.displayTurnDirection = 1
  capture(lat, model, cs, NOW+2, after=.01)
  assert target_notice(NOW+2, SimpleNamespace(**lat.value), None)['label'] == '좌회전 보정'
  capture(lat, model, cs, NOW+3)
  assert target_notice(NOW+3, SimpleNamespace(**lat.value), None)['label'] == '우회전 보정'
  t.displayTurnDirection = 0
  capture(lat, model, cs, NOW+4)
  assert target_notice(NOW+4, SimpleNamespace(**lat.value), None)['label'] == 'YOLO 조향 반영'
  t.sessionId = 'next'
  capture(lat, model, cs, NOW+5, after=.01)
  assert target_notice(NOW+5, SimpleNamespace(**lat.value), None) is None


@pytest.mark.parametrize('reason,extra', [('confirmed_cutin', '끼어들기 감속'), ('curve_speed', '커브 가속 완화')])
def test_turn_and_speed_badges_expire_independently(monkeypatch, reason, extra):
  model, cs = inputs()
  model.sidevisionTrack.displayTurnDirection = 1
  model.sidevisionTrack.reason = reason
  lat, lon = ApplicationMetrics('lateral'), ApplicationMetrics('longitudinal')
  capture(lat, model, cs, NOW)
  capture(lon, model, cs, NOW+10_000_000, .3, .1)
  hud = sidevision_hud.SidevisionHud()
  monkeypatch.setattr(hud.cutin, 'detected', lambda now: True)

  def notice(_, now, *, usb=False):
    return target_notice(now, SimpleNamespace(**lat.value), SimpleNamespace(**lon.value), for_viewer=usb)

  monkeypatch.setattr(sidevision_hud, 'hud_notice', notice)
  wire = notice(None, NOW+20_000_000, usb=True)
  assert (wire['turn_label'], wire['turn_age_ms']) == ('우회전 보정', 20.)
  assert (wire['speed_label'], wire['speed_age_ms']) == (extra, 10.)
  detection = ('끼어들기 감지',) if reason == 'curve_speed' else ()
  assert hud.labels(None, NOW+20_000_000) == ('우회전 보정', extra) + detection
  for axis in (lat, lon):
    capture(axis, model, cs, NOW+HOLD_NS, after=.01)
  assert hud.labels(None, NOW+HOLD_NS) == (extra,) + detection
  assert hud.labels(None, NOW+HOLD_NS+10_000_000) == ('끼어들기 감지',)
