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
