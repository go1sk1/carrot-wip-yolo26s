"""Synthetic CommaPatch54 v2 samples through the real route/renderer/N16 input path.

No network, Params writes, GPU inference or vehicle actuation. Road tiles are
an in-memory fixture; the external polyline is never sent to a route planner.
"""
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.cereal import log
from openpilot.selfdrive.carrot.carrot_man import CarrotMan
from openpilot.selfdrive.carrot.carrot_navi import CATALOG, CarrotNaviReceiver
from openpilot.selfdrive.carrot.carrot_navi_cereal import build_carrot_navi_payload
from openpilot.selfdrive.carrot.carrot_navi_control import parse_carrot_navi_control
from openpilot.selfdrive.carrot.tests.test_carrot_navi_route_bridge import _man
from openpilot.selfdrive.carrot.tests.test_carrot_navi_serv import _serv
from openpilot.selfdrive.modeld.generic_model_runtime import host_input_layout, model_metadata
from openpilot.selfdrive.modeld.jetlink.inputs import fill_inputs
from openpilot.selfdrive.navigation.context import map_frame_route_id
from openpilot.selfdrive.navigation.map_client import MapInput
from openpilot.selfdrive.navigation.renderer import MapRenderer, Position
from openpilot.selfdrive.navigation.route import RouteTracker, route_coordinates
from openpilot.selfdrive.navigation.tests.test_rendering import METER, local_archive, make_archive


class SM(dict):
  def __init__(self):
    super().__init__()
    self.alive, self.valid, self.updated, self.recv_time = {}, {}, {}, {}

  def receive(self, name, event):
    with log.Event.from_bytes(event.to_bytes()) as decoded:
      self[name] = getattr(decoded, name).as_builder()
      self.valid[name] = decoded.valid
    self.alive[name] = self.updated[name] = True
    self.recv_time[name] = 9.9


@pytest.mark.parametrize('package,turn,command,sign', [
  ('com.skt.tmap.ku', 13, 10, 1),
  ('com.nhn.android.nmap', 12, 15, -1),
])
def test_phone_original_route_to_n16_and_clear(package, turn, command, sign, monkeypatch):
  from openpilot.selfdrive.navigation import map_client
  monkeypatch.setattr(map_client.time, 'monotonic', lambda: 10.)
  receiver = CarrotNaviReceiver()
  receiver.control_connected()
  manifest = receiver.negotiate({
    'type': 'requirements_query', 'protocol_version': 2, 'catalog_revision': 1,
    'streams': [{'kind': kind, 'name': name, 'schema_version': 1} for kind, name in CATALOG],
  }, 'CommaPatch54')
  streams = {stream['name']: stream for stream in manifest['streams'] if stream['kind'] == 'json'}
  sequences = dict.fromkeys(streams, 0)

  def record(name, value, stamp=1000):
    sequences[name] += 1
    receiver.record_json(manifest['session_id'], name, {
      'type': 'item_update', 'protocol_version': 2, 'session_id': manifest['session_id'],
      'manifest_revision': manifest['revision'], 'schema_version': 1, 'kind': 'json', 'name': name,
      'stream_handle': streams[name]['stream_handle'], 'sequence': sequences[name],
      'source_timestamp_ms': stamp, 'sent_at_ms': stamp, 'present': value is not None,
      'value': value, 'reason': 'source_absent',
    }, '192.168.0.2')

  points = [{'lat': .0002 + min(n - 64, 0) * 2 * METER,
             'lon': sign * max(n - 64, 0) * 2 * METER} for n in range(4096)]
  record('route', {'polyline': points, 'polyline_offset': 2048, 'polyline_total': 9000, 'polyline_index': 2064,
                   'remain_distance_m': 8000, 'remain_time_sec': 600})
  record('navigation_status', {'guidance_active': True, 'route_present': True, 'off_route': False, 'source_package': package})
  record('guidance_current', {'turn_type': turn, 'distance_m': 96, 'main_text': package})
  record('guidance_next', None)

  sm = SM()
  man, serv = _man(), _serv()
  man.carrot_serv = serv
  man.pm = NS(send=sm.receive)
  serv.active_carrot = 2
  serv.vehicle_navi_guidance = None
  assert not man.route_source.mapbox  # no Carrot Web destination is needed

  def publish():
    message = log.Event.new_message(valid=True, carrotNavi=build_carrot_navi_payload(receiver.cereal_snapshot()))
    sm.receive('carrotNavi', message)
    control = parse_carrot_navi_control(sm['carrotNavi'])
    CarrotMan._select_navigation_route(man, control)
    serv._update_carrot_navi(sm)
    serv._update_navigation_source()
    serv._publish_nav_instruction(sm, man.pm, route_context=(
      man.nav_route_id, man.route_source.selected[0], man.route_source.model_guidance_allowed))

  publish()
  nav = sm['navRoute']
  assert nav.carrotRouteSource == 'carrot_navi'
  assert (nav.carrotRouteOffset, nav.carrotRouteTotal, nav.carrotRouteIndex) == (2048, 9000, 2064)
  geometry = route_coordinates(nav)
  # navRoute's existing Float32 ABI rounds values, but keeps every vertex in order.
  expected = np.array([(point['lon'], point['lat']) for point in points], np.float32)
  np.testing.assert_array_equal(geometry, expected)
  assert sm['navInstructionCarrot'].carrotRouteId == nav.carrotRouteId
  assert sm.valid['navInstructionCarrot']
  route_id = nav.carrotRouteId
  man.route_source.mapbox = ((37.5, 127.), (37.6, 127.1))
  publish()  # a late, different Mapbox route cannot replace the phone route
  assert sm['navRoute'].carrotRouteId == route_id
  np.testing.assert_array_equal(route_coordinates(sm['navRoute']), expected)

  tracker = RouteTracker(geometry, initial_index=nav.carrotRouteIndex - nav.carrotRouteOffset)
  lon, lat, bearing = tracker.update_pose(*geometry[16])
  with local_archive(make_archive()) as archive:
    rendered = MapRenderer(archive).render(Position(lat, lon, bearing), geometry)
  assert rendered.valid and rendered.image.shape == (256, 256)
  assert (rendered.image == 128).any()  # original route stroke
  notes = []
  model = NS(views={'nav_map': None}, set_nav_metadata=notes.append)
  client = MapInput()
  client.client = NS(is_connected=lambda: True, recv=lambda _: NS(width=256, height=256, data=rendered.image.tobytes()),
                     timestamp_sof=map_frame_route_id(nav.carrotRouteId, rendered.valid), timestamp_eof=9_900_000_000)
  inputs = client.update(model, sm, 0.)
  assert inputs['navigation'][command] == 1
  np.testing.assert_array_equal(inputs['nav_map'], rendered.image)
  assert notes[-1][0] == nav.carrotRouteId

  artifact = json.loads((Path(__file__).parents[2] / 'modeld/tests/fixtures/nav_rl_metadata.json').read_text())
  _, _, pairs, _ = model_metadata(artifact)
  _, views, _ = host_input_layout(artifact['input_specs'], 1234, pairs)
  base = {'desire_pulse': np.zeros(8, np.float32), 'traffic_convention': np.array([1, 0], np.float32),
          'action_t': np.zeros(2, np.float32)}
  previous_desire = np.zeros(8, np.float32)
  fill_inputs(views, {**base, **inputs}, previous_desire)
  assert views['nav_map'].dtype == np.float32 and views['navigation'].size == 47
  np.testing.assert_array_equal(views['nav_map'][0, 0], rendered.image)
  assert views['navigation'][0, command] == 1

  # New turn arrives ahead of its route/status: do not feed a mixed sample.
  record('guidance_current', {'turn_type': 12 if turn == 13 else 13, 'distance_m': 80}, stamp=1001)
  publish()
  assert not sm.valid['navInstructionCarrot']
  assert client.update(model, sm, 0.) == {} and notes[-1] is None

  # Cancel arrives while the old route item is still present. Clear both model
  # arrays, rather than using the saved Mapbox route or the previous map image.
  record('navigation_status', {'guidance_active': False, 'route_present': False, 'off_route': False}, stamp=1002)
  publish()
  assert len(sm['navRoute'].coordinates) == 0 and not sm.valid['navInstructionCarrot']
  fill_inputs(views, {**base, **client.update(model, sm, 0.)}, previous_desire)
  assert not views['nav_map'].any() and not views['navigation'].any()
