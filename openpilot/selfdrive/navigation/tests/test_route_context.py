from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.selfdrive.navigation.context import instruction_matches_route, map_frame_route_id
from openpilot.selfdrive.navigation.map_client import MapInput


class SM(dict):
  def __init__(self):
    super().__init__(navRoute=NS(carrotRouteId=123),
                     navInstructionCarrot=NS(carrotRouteId=123, allManeuvers=[NS(type='turn', modifier='right', distance=100)]))
    self.valid = dict.fromkeys(self, True)
    self.recv_time = dict.fromkeys(self, 9.9)


@pytest.mark.parametrize('service', ['navRoute', 'navInstructionCarrot'])
def test_invalid_future_or_expired_context_rejects_both_inputs(service, monkeypatch):
  from openpilot.selfdrive.navigation import map_client
  monkeypatch.setattr(map_client.time, 'monotonic', lambda: 10.)
  sm = SM()
  notes = []
  model = NS(views={'nav_map': None}, set_nav_metadata=notes.append)
  client = MapInput()
  client.client = NS(is_connected=lambda: True, recv=lambda _: None)
  client.image, client.image_time, client.route_time = np.ones((256, 256), np.uint8), 9.9, 123
  client.image_time_ns = 9_900_000_000
  assert instruction_matches_route(sm, 10.)
  assert 'nav_map' in client.update(model, sm, 10.)
  for stamp in (0., 10.01):
    sm.recv_time[service] = stamp
    assert not instruction_matches_route(sm, 10.)
    assert client.update(model, sm, 10.) == {} and notes[-1] is None
  sm.recv_time[service] = 9.9
  sm.valid[service] = False
  assert client.update(model, sm, 10.) == {} and notes[-1] is None


@pytest.mark.parametrize('instruction_id', [0, 122, 124])
def test_async_route_instruction_delivery_never_mixes_generations(instruction_id):
  sm = SM()
  sm['navInstructionCarrot'].carrotRouteId = instruction_id
  assert not instruction_matches_route(sm, 10.)


def test_rejected_render_frame_revokes_cached_map_metadata(monkeypatch):
  from openpilot.selfdrive.navigation import map_client
  monkeypatch.setattr(map_client.time, 'monotonic', lambda: 10.)
  notes = []
  model = NS(views={'nav_map': None}, set_nav_metadata=notes.append)
  sm = SM()
  client = MapInput()
  ipc = NS(is_connected=lambda: True, timestamp_sof=map_frame_route_id(123, True), timestamp_eof=9_900_000_000,
           recv=lambda _: NS(width=256, height=256, data=bytes([128]) * 65536))
  client.client = ipc
  assert 'nav_map' in client.update(model, sm, 10.)
  assert notes[-1][0] == 123
  ipc.timestamp_sof = map_frame_route_id(123, False)
  ipc.recv = lambda _: NS(width=256, height=256, data=bytes(65536))
  assert 'nav_map' not in client.update(model, sm, 10.)
  assert notes[-1] is None


def test_cd210_does_not_connect_to_map_stream():
  client = MapInput()
  assert client.update(NS(views={}), SM(), 10.) == {}
  assert client.client is None


def test_phone_route_requires_usable_map_for_turn_command_too(monkeypatch):
  from openpilot.selfdrive.navigation import map_client
  monkeypatch.setattr(map_client.time, 'monotonic', lambda: 10.)
  sm = SM()
  sm['navRoute'].carrotRouteSource = 'carrot_navi'
  client = MapInput()
  client.client = NS(is_connected=lambda: True, recv=lambda _: None)
  model = NS(views={'nav_map': None})
  assert client.update(model, sm, 10.) == {}
  client.image, client.image_time, client.route_time = np.ones((256, 256), np.uint8), 9.9, 123
  assert client.update(model, sm, 10.)['navigation'][10] == 1
  client.route_time = 0  # renderer rejects the next map, even though TBT is fresh
  assert client.update(model, sm, 10.) == {}
  # Preserve upstream's independent TBT support for stock/legacy navigation.
  sm['navRoute'].carrotRouteSource = 'vehicle_navi'
  assert client.update(model, sm, 10.)['navigation'][10] == 1
