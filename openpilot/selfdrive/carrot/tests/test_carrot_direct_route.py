import copy
import math

import pytest

from openpilot.selfdrive.carrot.carrot_navi_cereal import build_carrot_navi_payload
from openpilot.selfdrive.carrot.carrot_navi_control import parse_carrot_navi_control
from openpilot.selfdrive.navigation.source import RouteSource


def route(count=4096, offset=0):
  return {
    "polyline": [{"lat": 37.5 + n * 0.000001, "lon": 127.0 + n * 0.000002} for n in range(count)],
    "polyline_offset": offset, "polyline_total": offset + count + 100, "polyline_index": offset + 16,
  }


def payload(value):
  return build_carrot_navi_payload({
    "schema_version": 1, "connected": True, "session_id": "direct-route-test",
    "items": {"route": {"present": True, "sequence": 1, "value": value}},
  }, publish_mono_ns=123)


def test_all_vertices_survive_receiver_parser_and_route_selection():
  source = route(offset=2048)
  received = payload(source)
  assert len(received["route"]["polyline"]) == 4096
  control = parse_carrot_navi_control(received)
  assert len(control.route.polyline) == 4096
  assert control.route.window == (2048, 6244, 2064)
  selected = RouteSource().select(True, control)
  assert [(p["latitude"], p["longitude"]) for p in selected] == [(p["lat"], p["lon"]) for p in source["polyline"]]


@pytest.mark.parametrize("bad", [None, {}, {"lat": math.nan, "lon": 127}, {"lat": 37, "lon": math.inf},
                                  {"lat": 91, "lon": 127}, {"lat": 37, "lon": 181},
                                  {"lat": True, "lon": 127}, {"lat": "37.5", "lon": 127}, {"lat": 0, "lon": 0}])
def test_bad_middle_point_clears_whole_geometry(bad):
  source = route(300)
  source["polyline"][150] = bad
  assert payload(source)["route"]["polyline"] == []


@pytest.mark.parametrize("key,value", [("polyline_offset", -1), ("polyline_total", 200),
                                      ("polyline_index", 500), ("polyline_index", True), ("polyline_total", 3.5)])
def test_inconsistent_window_is_not_published(key, value):
  source = route(300)
  source[key] = value
  assert payload(source)["route"]["polyline"] == []


def test_oversize_is_rejected_without_silent_truncation():
  assert payload(route(4097))["route"]["polyline"] == []
  source = payload(route())
  source["route"]["polyline"].append(copy.deepcopy(source["route"]["polyline"][-1]))
  assert parse_carrot_navi_control(source).route.polyline == ()


def test_legacy_geometry_without_window_metadata_still_works():
  source = route(300)
  for key in ("polyline_offset", "polyline_total", "polyline_index"):
    del source[key]
  assert len(payload(source)["route"]["polyline"]) == 300


def test_new_route_and_expiry_replace_previous_geometry():
  chooser = RouteSource()
  first = parse_carrot_navi_control(payload(route(300)))
  assert len(chooser.select(True, first)) == 300
  changed = route(400, 2000)
  changed["polyline"][0]["lon"] += 0.00001
  assert len(chooser.select(True, parse_carrot_navi_control(payload(changed)))) == 400
  assert chooser.select(True, parse_carrot_navi_control(payload({}))) == []


def test_coordinate_jump_is_not_joined():
  source = route(300)
  source["polyline"][150]["lat"] += 1
  assert payload(source)["route"]["polyline"] == []


def test_window_survives_real_cereal_serialization():
  from openpilot.cereal import log
  message = log.Event.new_message(carrotNavi=payload(route(4096, 2048)))
  with log.Event.from_bytes(message.to_bytes()) as wire:
    control = parse_carrot_navi_control(wire.carrotNavi)
    assert control.route.window == (2048, 6244, 2064)
    assert len(control.route.polyline) == 4096


@pytest.mark.parametrize('key,value', [('polylineIndex', 99999), ('polylineOffset', -1), ('polylineTotal', 10)])
def test_invalid_cereal_window_clears_geometry(key, value):
  received = payload(route(300))
  received['route'][key] = value
  control = parse_carrot_navi_control(received)
  assert not control.route.polyline and control.route.window is None


def test_guidance_cancel_and_off_route_clear_even_before_route_item_expires():
  chooser = RouteSource()
  received = payload(route(300))
  assert len(chooser.select(True, parse_carrot_navi_control(received))) == 300
  received['navigationStatus'].update(meta={'present': True, 'sequence': 2}, guidanceActive=False)
  assert chooser.select(True, parse_carrot_navi_control(received)) == []
  received['navigationStatus'].update(guidanceActive=True)
  assert len(chooser.select(True, parse_carrot_navi_control(received))) == 300
  received['navigationStatus']['offRoute'] = True
  assert chooser.select(True, parse_carrot_navi_control(received)) == []


def test_same_geometry_new_session_or_window_resets_but_progress_update_does_not():
  chooser = RouteSource()
  received = payload(route(300))
  assert chooser.select(True, parse_carrot_navi_control(received))
  assert chooser.select(True, parse_carrot_navi_control(received)) is None
  received['route']['polylineIndex'] += 1
  assert chooser.select(True, parse_carrot_navi_control(received)) is None
  assert chooser.window == (0, 400, 17)
  received['sessionId'] = 'another-phone-session'
  assert chooser.select(True, parse_carrot_navi_control(received))
  received['route']['polylineOffset'] = 1
  assert chooser.select(True, parse_carrot_navi_control(received))


@pytest.mark.parametrize('name', ['route', 'navigationStatus', 'guidanceCurrent', 'guidanceNext'])
@pytest.mark.parametrize('stamp', [999, 1001])
def test_partial_delivery_of_new_phone_sample_cannot_feed_noo(name, stamp):
  received = payload(route(300))
  for key in ('route', 'navigationStatus', 'guidanceCurrent', 'guidanceNext'):
    received[key]['meta'].update(present=True, sourceTimestampMillis=1000)
  received['navigationStatus']['guidanceActive'] = True
  control = parse_carrot_navi_control(received)
  assert control.noo_snapshot_coherent
  chooser = RouteSource()
  assert chooser.select(True, control) and chooser.model_guidance_allowed
  received[name]['meta']['sourceTimestampMillis'] = stamp
  control = parse_carrot_navi_control(received)
  assert not control.noo_snapshot_coherent
  assert chooser.select(True, control) is None  # no geometry churn while a packet is in flight
  assert not chooser.model_guidance_allowed
  received[name]['meta']['sourceTimestampMillis'] = 1000
  chooser.select(True, parse_carrot_navi_control(received))
  assert chooser.model_guidance_allowed


def test_absent_turn_can_stay_absent_across_phone_samples_but_new_clear_waits_for_route():
  received = payload(route(300))
  received['route']['meta']['sourceTimestampMillis'] = 1000
  received['navigationStatus'].update(meta={'present': True, 'sourceTimestampMillis': 1000}, guidanceActive=True)
  assert parse_carrot_navi_control(received).noo_snapshot_coherent
  received['guidanceCurrent']['meta']['sourceTimestampMillis'] = 1001
  assert not parse_carrot_navi_control(received).noo_snapshot_coherent
