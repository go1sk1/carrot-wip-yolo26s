import json
import sys
from types import SimpleNamespace as NS

import pytest

from openpilot.selfdrive.ui import steering_badge as badge


class Messages(dict):
  pass


@pytest.fixture
def live(tmp_path, monkeypatch):
  monkeypatch.setattr(badge, 'RECEIPT', tmp_path / 'application.json')
  monkeypatch.setattr(badge, 'OWNER', tmp_path / 'owner.json')
  monkeypatch.setattr(badge, '_boot_id', lambda: 'boot')
  monkeypatch.setattr(badge, 'time', NS(monotonic_ns=lambda: 20_000_000_000, CLOCK_BOOTTIME=1,
                                       clock_gettime_ns=lambda _: 30_000_000_000))
  cs = NS(latEnabled=True, leftBlinker=True, rightBlinker=False, steeringPressed=False, gasPressed=False, brakePressed=False)
  sm = Messages(carState=cs, carControl=NS(latActive=True), lateralPlan=NS(modelMonoTime=19_955_000_000, useLaneLines=True))
  sm.valid = {k: True for k in sm}
  sm.alive = sm.valid.copy()
  sm.logMonoTime = {'lateralPlan': 19_979_500_000}
  ui = NS(started=True, started_time=10., sm=sm)
  lease = dict(at=29_990_000_000, relay_id='a'*32, cfg=dict(turn_enabled=True, control_enabled=True, max_source_age_ms=200))
  app = dict(stage='lateralPlan', hold=None, lateral_applied=True, longitudinal_applied=False, turn='left', mode='right',
             model_mono_ns=sm['lateralPlan'].modelMonoTime, plan_start_ns=19_979_000_000, plan_end_ns=19_980_000_000,
             source_timestamp_ns=29_911_000_000, timestamp_ns=29_980_000_000, candidate_sequence=5,
             session='boot', relay_id=lease['relay_id'])
  def check(alert=False):
    badge.RECEIPT.write_text(json.dumps(app))
    badge.OWNER.write_text(json.dumps(lease))
    return badge.current(ui, alert=alert)
  return ui, app, lease, check


def test_only_the_received_correction_controls_the_arrow(live):
  ui, app, _, check = live
  assert check() == 'left'  # The observed guide is on the opposite side.
  assert check(alert=True) is None
  app['turn'] = 'right'
  assert check() is None
  cs = ui.sm['carState']
  cs.rightBlinker = True
  assert check() is None
  cs.leftBlinker = False
  assert check() == 'right'
  ui.sm.logMonoTime['lateralPlan'] = app['plan_start_ns'] - 1  # same-frame native plan
  assert check() is None
  ui.sm.logMonoTime['lateralPlan'] = app['plan_end_ns'] + 1
  assert check() is None


@pytest.mark.parametrize('key,value', [
  ('stage', 'lateralHold'), ('hold', 'turn_evaluation'), ('lateral_applied', False), ('longitudinal_applied', True),
  ('timestamp_ns', 29_920_000_000), ('timestamp_ns', 30_000_000_001), ('source_timestamp_ns', 29_800_000_000),
  ('source_timestamp_ns', 29_981_000_000), ('plan_end_ns', 20_000_000_001), ('model_mono_ns', 19_951_000_000),
  ('candidate_sequence', True), ('candidate_sequence', 0), ('relay_id', 'b'*32), ('session', 'other'), ('turn', 'none'),
])
def test_wrong_or_expired_receipt(live, key, value):
  _, app, _, check = live
  app[key] = value
  assert check() is None


def test_project_selection_drive_and_control_gates(live):
  ui, _, owner, check = live
  for target, key, value in [(owner, 'at', 29_000_000_000), (owner['cfg'], 'max_source_age_ms', 80),
                             (owner['cfg'], 'turn_enabled', False), (owner['cfg'], 'control_enabled', False),
                             (vars(ui), 'started', False), (vars(ui), 'started_time', 19.98),
                             (ui.sm.valid, 'carState', False), (ui.sm.alive, 'lateralPlan', False),
                             (vars(ui.sm['carControl']), 'latActive', False), (vars(ui.sm['lateralPlan']), 'useLaneLines', False),
                             (vars(ui.sm['carState']), 'latEnabled', False), (vars(ui.sm['carState']), 'steeringPressed', True),
                             (vars(ui.sm['carState']), 'brakePressed', True), (vars(ui.sm['carState']), 'gasPressed', True)]:
    old, target[key] = target[key], value
    assert check() is None
    target[key] = old
    assert check() == 'left'


def test_missing_incomplete_and_oversized_records(live):
  ui, _, _, check = live
  assert badge.current(ui, alert=False) is None
  for file in (badge.OWNER, badge.RECEIPT):
    check()
    data = file.read_bytes()
    for raw in (b'{', b'[]', b'null', b'{}', data + b' '*4096):
      file.write_bytes(raw)
      assert badge.current(ui, alert=False) is None


@pytest.mark.parametrize('width,height,compact', [(2100, 1020, False), (1400, 1020, False), (1050, 1020, False), (476, 240, True)])
def test_c3x_and_c4_clear_wheel_indicators_panel_and_driver(monkeypatch, width, height, compact):
  boxes, texts, lines = [], [], []
  rl = NS(Rectangle=lambda x, y, w, h: NS(x=x, y=y, width=w, height=h), Vector2=lambda *a: a, Color=lambda *a: a,
          draw_rectangle_rounded=lambda box, *_: boxes.append(box), draw_rectangle_rounded_lines_ex=lambda *_: None,
          draw_text_ex=lambda *a: texts.append(a), draw_line_ex=lambda *a: lines.append(a), draw_circle_v=lambda *_: None)
  monkeypatch.setitem(sys.modules, 'pyray', rl)
  monkeypatch.setitem(sys.modules, 'openpilot.system.ui.lib.application', NS(gui_app=NS(font=lambda _: None), FontWeight=NS(DISPLAY=1)))
  scale = 1.16 if compact else 1.242
  monkeypatch.setitem(sys.modules, 'openpilot.system.ui.lib.text_measure',
                      NS(measure_text_cached=lambda _, s, size: NS(x=len(s)*size*scale, y=size*scale)))
  rect = rl.Rectangle(30, 30, width, height)
  inset = 24 if compact else 30
  badge.draw(rect, None)
  assert not boxes
  for turn in ('left', 'right'):
    lines.clear()
    badge.draw(rect, turn, compact=compact, inset=inset, min_top=0 if compact else 246)
    box = boxes[-1]
    assert texts[-1][1] == '조향보정중'
    assert box.x >= rect.x + width / 2 + (8 if compact else 24)
    assert box.x + box.width == pytest.approx(rect.x + width - inset)
    assert (lines[0][0][0] > lines[5][1][0]) == (turn == 'left')
    if compact:
      assert box.y == rect.y + 9 and box.y + box.height + 2 < rect.y + 52 and texts[-1][3] == 25
      badge.draw(rect, turn, compact=True, top_free=False)
      assert boxes[-1].y >= rect.y + height * .16 + 54
      assert boxes[-1].y + boxes[-1].height < rect.y + height - 96
    else:
      assert box.y >= rect.y + height * .16 + 71
      assert box.y >= rect.y + 246 and box.y + box.height < rect.y + height / 2
      if width == 2100:
        assert texts[-1][3] == 96


def test_c4_preserves_connection_faults_and_updates():
  ui = NS(usbgpu_active=False, usbgpu_loading=False, usbgpu_startup_failed=False, usbgpu_present=False,
          usbgpu_recovery_badge=None, usbgpu_delivery_badge=None, jetlink_badge=None)
  assert badge.c4_top_free(ui)
  ui.jetlink_badge = ('jetSON', 'active')
  assert badge.c4_top_free(ui)
  ui.usbgpu_recovery_badge = ('복구 중', 'loading')
  assert not badge.c4_top_free(ui)
  ui.usbgpu_recovery_badge = None
  for status in [('jetSON HOT', 'loading'), ('ERROR', 'error'), ('Jetson 업데이트 중', 'loading')]:
    ui.jetlink_badge = status
    assert not badge.c4_top_free(ui)
