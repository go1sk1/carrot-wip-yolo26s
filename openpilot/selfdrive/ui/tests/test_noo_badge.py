"""Model input, published capability and HUD must agree on the same frame."""
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.common import big_model_catalog as catalog
from openpilot.selfdrive.navigation.map_client import MapInput
from openpilot.selfdrive.navigation.noo import fill_noo_metadata, nav_inputs
from openpilot.selfdrive.ui import noo_badge
from openpilot.selfdrive.ui.noo_badge import NooState, status


class Messages(dict):
  pass


def display(model, inputs):
  msg = log.ModelDataV2.new_message()
  fill_noo_metadata(msg.meta, model, inputs)
  with log.ModelDataV2.from_bytes(msg.to_bytes()) as frame:
    sm = Messages(modelV2=frame)
    sm.valid, sm.alive = {'modelV2': True}, {'modelV2': True}
    sm.recv_frame = {'modelV2': 11}
    return NS(started=True, started_frame=10, sm=sm)


def joined(key='n16'):
  shapes = catalog.model_spec(key)['input_shapes']
  return NS(active=True, small=NS(input_shapes={'img': (1, 12, 128, 256)}),
            client=NS(jetson=True, noo_v8=key == 'springbock-noo-v8', spec=NS(input_shapes=shapes)), views=shapes)


@pytest.mark.parametrize('key', sorted(catalog.available()))
def test_only_running_noo_models_have_a_display(key):
  model = joined(key)
  inputs = {'nav_map': np.ones((256, 256), np.uint8)}
  assert status(display(model, inputs), alert=False) is (NooState.ACTIVE if catalog.noo(key) else None)
  # An internal CD210 fallback must immediately hide both indicators, even
  # with the remote map and views still present from the failed inference.
  model.active = False
  assert status(display(model, inputs), alert=False) is None
  assert status(display(model.small, inputs), alert=False) is None


def test_blocked_unknown_and_missing_connections_are_hidden():
  model = joined()
  model.client.jetson = False
  assert status(display(model, {}), alert=False) is None
  model.client = None
  assert status(display(model, {}), alert=False) is None
  assert status(display(NS(), {}), alert=False) is None


def test_live_map_loss_and_recovery(monkeypatch):
  monkeypatch.setattr('openpilot.selfdrive.navigation.map_client.time.monotonic', lambda: 10.)
  model = joined()
  tracker = MapInput()
  tracker.client = NS(is_connected=lambda: True, recv=lambda _: None)
  tracker.image = np.zeros((256, 256), np.uint8)
  tracker.image_time, tracker.route_time = 9.8, 123
  sm = Messages(navRoute=NS(carrotRouteId=123),
                navInstructionCarrot=NS(allManeuvers=[NS(type='turn', modifier='left', distance=100)]))
  sm.valid = {'navRoute': True, 'navInstructionCarrot': True}
  sm.recv_time = {'navInstructionCarrot': 9.9}

  def current():
    inputs = nav_inputs(tracker, model, sm, 10.)
    return status(display(model, inputs), alert=False)

  assert current() is NooState.INACTIVE  # Black image, even with a turn command.
  tracker.image[100, 128] = 255
  assert current() is NooState.ACTIVE
  assert tracker.image.sum() == 255
  tracker.route_time = 122
  assert current() is NooState.INACTIVE
  tracker.route_time, tracker.image_time = 123, 9.5
  assert current() is NooState.INACTIVE
  tracker.image_time = 9.9
  sm.valid['navInstructionCarrot'] = False
  assert current() is NooState.INACTIVE
  sm.valid['navInstructionCarrot'] = True
  assert current() is NooState.ACTIVE


def test_suppress_alerts_and_prior_drives_and_gray_unhealthy_output():
  ui = display(joined(), {'nav_map': np.ones((256, 256), np.uint8)})
  assert status(ui, alert=True) is None
  ui.started = False
  assert status(ui, alert=False) is None
  ui.started, ui.started_frame = True, 12
  assert status(ui, alert=False) is None
  ui.started_frame = 10
  ui.sm.valid = {'modelV2': False}
  assert status(ui, alert=False) is NooState.INACTIVE
  ui.sm.valid, ui.sm.alive = {'modelV2': True}, {'modelV2': False}
  assert status(ui, alert=False) is NooState.INACTIVE


@pytest.mark.parametrize('state,rgb,label', [
  (NooState.ACTIVE, (32, 133, 255), '경로 안내'),
  (NooState.INACTIVE, (148, 157, 170), '미작동'),
  (NooState.CHECKING, (196, 202, 214), '경로 신호 확인 중'),
])
def test_c3x_badge_only_and_matching_full_c4_frame(monkeypatch, state, rgb, label):
  frames, badges, labels, dots = [], [], [], []
  def record(target):
    return lambda *args: target.append(args)

  rl = NS(Rectangle=lambda *args: args, Vector2=lambda *args: args, Color=lambda *args: args, WHITE=(255,) * 4,
          draw_rectangle_lines_ex=record(frames), draw_rectangle_rounded=record(badges), draw_circle=record(dots),
          draw_rectangle=lambda *_: None, draw_rectangle_rounded_lines_ex=lambda *_: None, draw_text_ex=record(labels))
  monkeypatch.setitem(sys.modules, 'pyray', rl)
  monkeypatch.setitem(sys.modules, 'openpilot.system.ui.lib.application', NS(gui_app=NS(font=lambda _: None), FontWeight=NS(DISPLAY=1)))
  monkeypatch.setitem(sys.modules, 'openpilot.system.ui.lib.text_measure',
                      NS(measure_text_cached=lambda *_: NS(x=20, y=10)))
  c3x = NS(x=30, y=30, width=2100, height=1020)
  c4 = NS(x=0, y=0, width=536, height=240)
  noo_badge.draw_c3x(c3x, None)
  noo_badge.draw_c4_frame(c4, None)
  assert noo_badge.c4_panel_rect(c4, None) is c4
  assert not (frames or badges or labels or dots)
  noo_badge.draw_c3x(c3x, state)
  assert not frames
  assert dots[0][-1] == (*rgb, 255)
  assert [args[1] for args in labels] == ['NOO', label]
  assert noo_badge.c4_panel_rect(c4, state) == (0, 5, 531, 230)
  noo_badge.draw_c4_frame(c4, state)
  noo_badge.draw_c4(c4, state, object(), 66, 20)
  assert frames == [(c4, 5, (*rgb, 255))]
  assert badges[-1][-1] == (*rgb, 255)
  assert labels[-1][1] == ('NOO?' if state is NooState.CHECKING else 'NOO')


def test_c4_tag_fits_between_wheel_mode_and_speed():
  assert noo_badge.c4_placement(0, 1., False, 91) == (66, 20, 91)
  for angle, scale, lanes, bottom in ((0, 1., True, 64), (15, 1., False, 64), (-45, 1.5, False, 81)):
    top, height, mode = noo_badge.c4_placement(angle, scale, lanes, 91)
    assert 2 <= top - bottom == mode - (top + height)
    assert 15 <= height <= 20 and mode <= 100


def test_v8_permission_tracks_the_active_socket_and_clears_on_fallback():
  model = joined('springbock-noo-v8')
  model.small.k_navigation = True
  calls = []
  tracker = NS(update=lambda owner, _sm, _speed: calls.append(owner) or {})
  model.set_nav_metadata = lambda value: setattr(model, 'lease', value)
  model.lease = (3, 1, 2)
  nav_inputs(tracker, model, {}, 1.)
  assert calls[-1] is model
  model.client.jetson = False
  nav_inputs(tracker, model, {}, 1.)
  assert calls[-1] is None and model.lease is None
  model.client.jetson, model.client.noo_v8 = True, False
  nav_inputs(tracker, model, {}, 1.)
  assert calls[-1] is None
  model.active, model.client.noo_v8 = False, True
  nav_inputs(tracker, model, {}, 1.)
  assert calls[-1] is model.small
  assert status(display(model, {'nav_map': np.ones((256, 256), np.uint8)}), alert=False) is None


def test_transient_map_loss_is_neutral_and_recovery_uses_distinct_frames(monkeypatch):
  clock = [10.]
  monkeypatch.setattr(noo_badge.time, 'monotonic', lambda: clock[0])
  ui = display(joined(), {'nav_map': np.ones((256, 256), np.uint8)})
  def update(map_present=True, *, step=.05, frame_delta=1):
    clock[0] += step
    ui.sm['modelV2'] = NS(meta=NS(nooBackend='jetsonNative', nooMapPresent=map_present))
    ui.sm.recv_frame['modelV2'] += frame_delta
    return status(ui, alert=False)
  assert status(ui, alert=False) is NooState.ACTIVE
  assert update(False) is NooState.CHECKING
  assert update() is NooState.CHECKING
  assert update(frame_delta=0) is NooState.CHECKING
  assert update() is NooState.CHECKING
  assert update() is NooState.ACTIVE
  assert update(False) is NooState.CHECKING
  assert update(False, step=1.1) is NooState.INACTIVE
  assert update() is NooState.INACTIVE
  assert update(step=.3) is NooState.INACTIVE  # Gap invalidates recovery streak.
  assert update() is NooState.INACTIVE
  assert update() is NooState.ACTIVE
  assert update(False) is NooState.CHECKING
  ui.sm.alive['modelV2'] = False
  assert status(ui, alert=False) is NooState.INACTIVE
  ui.sm.alive['modelV2'] = True
  assert status(ui, alert=True) is None
  assert status(ui, alert=False) is NooState.INACTIVE  # Alert cleared history.
  assert update() is NooState.ACTIVE
  assert update(False) is NooState.CHECKING
  ui.sm['modelV2'] = NS(meta=NS(nooBackend='none', nooMapPresent=True))
  assert status(ui, alert=False) is None
  assert update() is NooState.ACTIVE
  assert update(False) is NooState.CHECKING
  ui.started_frame = ui.sm.recv_frame['modelV2']
  assert status(ui, alert=False) is NooState.INACTIVE
