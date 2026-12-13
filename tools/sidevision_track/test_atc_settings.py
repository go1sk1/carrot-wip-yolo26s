"""Keep both native ATC opt-ins when syncing the vehicle branch with upstream."""
import json
from pathlib import Path

import pytest

from openpilot.selfdrive.carrot.server.services.settings import build_menu_categories, group_index

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(('group_id', 'key'), [
  ('ATC_GENERAL', 'AtcPreLaneChange'),
  ('ATC_VNAVI', 'VehicleNaviAtcPreLaneChange'),
])
def test_native_atc_preparation_remains_available_and_opt_in(group_id, key):
  catalog = json.loads((ROOT / 'openpilot/selfdrive/carrot_settings.json').read_text(encoding='utf-8'))
  _, params, _ = group_index(catalog)
  atc = next(c for c in build_menu_categories(catalog, params) if c['id'] == 'ATC')
  group = next(g for g in atc['groups'] if g['id'] == group_id)
  assert any(key in section['items'] for section in group['sections'])
  assert params[key]['default'] == 0
  registry = (ROOT / 'openpilot/common/params_keys.h').read_text(encoding='utf-8')
  assert f'{{"{key}", {{PERSISTENT, BOOL, "0"}}}}' in registry
