"""The actual web broker must include every input of the maintenance reader."""

import ast
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
import unittest  # noqa: TID251


class ViewerMaintenanceTest(unittest.TestCase):
  def test_vehicle_control_is_subscribed_and_must_be_fresh(self):
    root = Path(__file__).resolve().parents[2] / 'openpilot/selfdrive/carrot/server'
    tree = ast.parse((root / 'app.py').read_bytes())
    broker, = (node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, 'id', '') == 'RealtimeBroker')
    args = {kw.arg: ast.literal_eval(kw.value) for kw in broker.keywords if kw.arg in ('include_optional', 'exclude_services')}
    services = runpy.run_path(str(root / 'live_runtime/services.py'))
    names = services['build_service_list'](args['include_optional'], args['exclude_services'])
    reader = runpy.run_path(str(root / 'features/sidevision_maintenance.py'))
    self.assertFalse(set(reader['FIELDS']) - set(names))

    class SM(dict):
      pass

    sm = SM.fromkeys(names, NS())
    sm['carControl'] = NS(latActive=True, longActive=False, enabled=False)
    sm['carState'] = NS(gearShifter='drive', vEgo=0.22)
    sm.logMonoTime = dict.fromkeys(names, 10_000_000_000)
    sm.recv_time = dict.fromkeys(names, 10.0)
    sm.seen = sm.alive = sm.valid = dict.fromkeys(names, True)
    live = NS(sm=sm, params=NS(get_bool=lambda name: name == 'IsOnroad'))
    result = reader['snapshot'](live, 'js78', clock=lambda: 10.05)
    self.assertFalse(reader['freshness_failures'](result))
    self.assertTrue(result['services']['carControl']['values']['latActive'])
    self.assertEqual(result['services']['carState']['values']['gearShifter'], 'drive')
    sm.logMonoTime['carControl'] = 9_750_000_000
    self.assertIn('carControl', reader['freshness_failures'](reader['snapshot'](live, 'js78', clock=lambda: 10.05)))
