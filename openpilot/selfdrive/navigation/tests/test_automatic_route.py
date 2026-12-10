import json
import os
from pathlib import Path

import numpy as np

from openpilot.selfdrive.navigation.jetlink_demand import jetlink_map_demand
from openpilot.selfdrive.navigation.preview import preview_route_status, write_preview


def test_active_n16_requests_map_without_web_or_mapbox_destination(tmp_path):
  catalog_dir = Path(__file__).parents[2] / 'modeld/model_catalog'
  status = tmp_path / 'model.json'
  for name, expected in [('n16', True), ('cd210-research', False)]:
    spec = json.loads((catalog_dir / f'{name}.json').read_text())
    nav_model = 'nav_map' in spec['input_shapes']
    status.write_text(json.dumps({'active': True, 'nav_model': nav_model, 'updated': 10.}))
    assert jetlink_map_demand(path=status, now=10.1) is expected
    assert not jetlink_map_demand(path=status, now=12.5)
    assert not jetlink_map_demand(path=status, now=9.9)
  status.write_text(json.dumps({'active': False, 'nav_model': True, 'updated': 10.}))
  assert not jetlink_map_demand(path=status, now=10.1)


def test_external_map_status_expires_and_never_writes_destination(tmp_path):
  preview = tmp_path / 'map.png'
  status = tmp_path / 'carrot_nav_status.json'
  write_preview(np.ones((256, 256), np.uint8), preview, reason='ready', route_source='carrot_navi', route_points=4096)
  assert preview_route_status(status) == {'source': 'carrot_navi', 'points': 4096}
  assert {path.name for path in tmp_path.iterdir()} == {'map.png', 'carrot_nav_status.json'}
  os.utime(status, (0, 0))
  assert preview_route_status(status) is None
  status.write_text('{broken')
  assert preview_route_status(status) is None
  status.write_text(json.dumps({'route_source': 'carrot_navi', 'route_points': 4097}))
  assert preview_route_status(status) is None
