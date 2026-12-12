"""Model switching and original vehicle gates, without an attached vehicle."""
import asyncio
import copy
import importlib.util
import json
import os
import sys
import subprocess
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from openpilot.common import big_model_catalog as C
from openpilot.selfdrive.modeld.model_switch import vehicle_facts

sys.path.insert(0, str(C.ROOT/'third_party/jetlink'))
sys.path.insert(0, str(C.ROOT/'tools/jetlink'))
package = ModuleType('model_switch_features')
package.__path__ = [str(C.ROOT/'openpilot/selfdrive/carrot/server/features')]
sys.modules[package.__name__] = package
api = importlib.import_module('model_switch_features.sidevision_model')


def facts():
  values = {'carState': {'vEgo': 0., 'gasPressed': False, 'canValid': True, 'canTimeout': False},
            'selfdriveState': {'enabled': False, 'active': False},
            'carControl': {'enabled': False, 'latActive': False, 'longActive': False}}
  return {'device': {'is_offroad': False, 'is_onroad': True}, 'services': {
    name: dict(subscribed=True, seen=True, alive=True, valid=True, receive_age_ms=10, event_age_ms=20, values=value)
    for name, value in values.items()}}


class GateTests(unittest.TestCase):
  def test_stop_and_offroad(self):
    self.assertEqual(vehicle_facts(facts()), 'stationary_disengaged')
    self.assertEqual(vehicle_facts({'device': {'is_offroad': True, 'is_onroad': False}}), 'offroad')

  def test_motion_nonfinite_can_gas_and_unknown_fail(self):
    for key, value in [('vEgo', .01), ('vEgo', -.01), ('vEgo', 12), ('vEgo', float('nan')),
                       ('vEgo', True), ('vEgo', None), ('gasPressed', True), ('canValid', False), ('canTimeout', True)]:
      with self.subTest(key=key, value=value):
        body = facts(); body['services']['carState']['values'][key] = value
        with self.assertRaises(ValueError): vehicle_facts(body)
    for body in ({}, {'device': {'is_offroad': True, 'is_onroad': True}}, {'device': {'is_offroad': None, 'is_onroad': None}}):
      with self.assertRaises(ValueError): vehicle_facts(body)

  def test_each_engagement_and_freshness_field(self):
    for name in facts()['services']:
      for key, value in [('subscribed', False), ('seen', False), ('valid', False), ('alive', False),
                         ('receive_age_ms', 250), ('event_age_ms', -1), ('event_age_ms', None)]:
        body = facts(); body['services'][name][key] = value
        with self.assertRaises(ValueError): vehicle_facts(body)
    for name in ('carControl', 'selfdriveState'):
      for key in facts()['services'][name]['values']:
        for value in (True, None):
          body = facts(); body['services'][name]['values'][key] = value
          with self.assertRaisesRegex(ValueError, 'disengaged'): vehicle_facts(body)


class CatalogTests(unittest.TestCase):
  def test_nested_guarded_save_exits_and_survives_fresh_process_boot(self):
    with tempfile.TemporaryDirectory() as temp:
      env = {**os.environ, 'CARROT_BIG_MODEL_DIR': temp}
      program = '''from openpilot.common import big_model_catalog as c
c.boot_id = lambda: 'boot-a'
assert c.freeze_boot() == 'cd210-research'
with c.library_lock():
  c.select('n16')
assert c.preferences()['selected'] == 'n16'
assert c.effective_id() == 'cd210-research'
'''
      # A subprocess timeout catches a kernel flock deadlock; an asyncio
      # timeout cannot interrupt a synchronous lock in its own event loop.
      subprocess.run([sys.executable, '-c', program], cwd=C.ROOT, env=env, check=True, timeout=10)
      subprocess.run([sys.executable, '-c', '''from openpilot.common import big_model_catalog as c
c.boot_id = lambda: 'boot-b'
assert c.freeze_boot() == c.effective_id() == 'n16'
'''], cwd=C.ROOT, env=env, check=True, timeout=10)

  @unittest.skipIf(os.name == 'nt', 'Linux device file locks')
  def test_nested_lock_keeps_other_processes_excluded_and_releases_after_error(self):
    with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ', CARROT_BIG_MODEL_DIR=temp):
      probe = '''import fcntl,sys
from openpilot.common import big_model_catalog as c
with (c.storage()/'.library.lock').open('a') as f:
  try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
  except BlockingIOError: sys.exit(23)
'''
      with self.assertRaisesRegex(ValueError, 'release'):
        with C.library_lock():
          with C.library_lock():
            pass
          self.assertEqual(subprocess.run([sys.executable, '-c', probe], cwd=C.ROOT, timeout=5).returncode, 23)
          raise ValueError('release')
      self.assertEqual(subprocess.run([sys.executable, '-c', probe], cwd=C.ROOT, timeout=5).returncode, 0)

  def test_all_models_keep_cd210_default_and_only_change_on_new_boot(self):
    with tempfile.TemporaryDirectory() as temp, patch.dict('os.environ', CARROT_BIG_MODEL_DIR=temp), patch.object(C, 'boot_id', return_value='boot-a') as boot:
      self.assertEqual(C.freeze_boot(), 'cd210-research')
      self.assertEqual(set(C.available()), {'cd210-research', 'n16', 'flip-flop', 'light-speed', 'light-speed-2'})
      for index, key in enumerate(C.available()):
        before = C.effective_id()
        C.select(key)
        self.assertEqual(C.effective_id(), before)
        self.assertEqual(C.freeze_boot(), before)
        boot.return_value = 'boot-'+str(index)
        self.assertEqual(C.freeze_boot(), key)
      C.select('cd210-research'); boot.return_value = 'return-cd210'
      self.assertEqual(C.freeze_boot(), 'cd210-research')
      self.assertTrue(C.noo('n16'))
      self.assertFalse(any(C.noo(key) for key in C.available() if key != 'n16'))

  def test_all_models_parse_to_same_33_point_path_for_yolo_hook(self):
    import numpy as np
    from jetlink.spec import ModelSpec
    from openpilot.selfdrive.modeld.jetlink.contracts import parse_outputs, validate_model_spec
    from openpilot.selfdrive.modeld.parse_model_outputs import Parser
    from update_host import validate_manifest, verify_signature
    from local_release import validate_selection
    for key, entry in C.available().items():
      with self.subTest(model=key):
        spec = validate_model_spec(ModelSpec.from_dict(C.model_spec(key)))
        result = parse_outputs(Parser(), spec, np.zeros(spec.output_nelem, dtype=np.float32))
        self.assertEqual(result['plan'].shape, (1, 33, 15))
        self.assertTrue(np.isfinite(result['plan']).all())
        manifest = json.loads((C.DIRECTORY/entry['jetson_release']).read_text())
        if key == 'cd210-research': validate_selection(manifest)
        else: validate_manifest(manifest); verify_signature(manifest)
        self.assertEqual(manifest['model']['sha256'], spec.sha256)


class ApiTests(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.vehicle = facts(); self.writes = []
    params = ModuleType('openpilot.common.params')
    params.Params = lambda: SimpleNamespace(put_bool=lambda *args: self.writes.append(args))
    self.patches = [patch.dict('os.environ', CARROT_BIG_MODEL_DIR=self.temp.name), patch.object(C, 'boot_id', return_value='boot-a'),
                    patch.dict(sys.modules, {'openpilot.common.params': params}), patch.object(api, 'private_usb'),
                    patch.object(api, 'poll_snapshot', side_effect=lambda *args: dict(copy.deepcopy(self.vehicle), source_now_ns=time.monotonic_ns()))]
    for item in self.patches: item.start()
    C.freeze_boot()
    app = web.Application()
    app['realtime_broker'] = object(); app['realtime_broker_poll_lock'] = asyncio.Lock()
    api.register(app)
    self.client = TestClient(TestServer(app)); await self.client.start_server()

  async def asyncTearDown(self):
    await self.client.close()
    for item in reversed(self.patches): item.stop()
    self.temp.cleanup()

  async def post(self, action='select', model='n16', **changes):
    value = dict(schema=1, nonce='a'*32, action=action, model=model, boot_id='boot-a', selected=C.preferences()['selected'])
    return await self.client.post('/api/sidevision/model', json={**value, **changes})

  async def test_selection_does_not_hot_swap_and_reboot_is_explicit(self):
    self.assertEqual((await self.post()).status, 200)
    self.assertEqual(C.effective_id(), 'cd210-research'); self.assertEqual(self.writes, [])
    self.assertEqual((await self.post('reboot')).status, 200)
    self.assertEqual(self.writes, [('DoReboot', True)])
    self.assertEqual((await self.post('reboot')).status, 409)
    self.assertEqual((await self.post(model='cd210-research')).status, 409)

  async def test_motion_between_selection_and_reboot_aborts(self):
    await self.post()
    self.vehicle['services']['carState']['values']['vEgo'] = 2.
    self.assertEqual((await self.post('reboot')).status, 409)
    self.assertEqual((await self.post(model='flip-flop')).status, 409)
    self.assertEqual(C.preferences()['selected'], 'n16'); self.assertEqual(self.writes, [])

  async def test_http_saved_choice_is_loaded_on_next_boot_for_every_model(self):
    for key in C.available():
      response = await self.post(model=key)
      self.assertEqual(response.status, 200)
      self.assertEqual((await response.json())['selected'], key)
      with patch.object(C, 'boot_id', return_value='next-'+key):
        self.assertEqual(C.freeze_boot(), key)
        result = await (await self.client.get('/api/sidevision/model?nonce='+'b'*32)).json()
        self.assertEqual(result['selected'], key)
        self.assertEqual(result['effective'], key)

  async def test_changed_boot_selection_and_bad_schema_are_rejected(self):
    for changes in ({'boot_id': 'old'}, {'selected': 'old'}, {'schema': True}, {'model': 'md-v3'}, {'nonce': 'bad'}, {'force': True}):
      self.assertEqual((await self.post(**changes)).status, 409)
    self.assertEqual(C.preferences()['selected'], 'cd210-research')

  async def test_two_stale_clicks_do_not_overwrite_each_other(self):
    replies = await asyncio.gather(self.post(model='n16', selected='cd210-research'), self.post(model='flip-flop', selected='cd210-research'))
    self.assertEqual(sorted(r.status for r in replies), [200, 409])

  async def test_status_never_claims_missing_state_is_stopped(self):
    self.vehicle = {}
    response = await self.client.get('/api/sidevision/model?nonce='+'b'*32)
    value = await response.json()
    self.assertFalse(value['eligible']); self.assertEqual(value['effective'], 'cd210-research')

  async def test_lock_delay_revokes_an_otherwise_good_snapshot(self):
    body = dict(facts(), source_now_ns=time.monotonic_ns()-240_000_000)
    with self.assertRaisesRegex(ValueError, 'fresh_vehicle'):
      api.fresh_facts(body)


if __name__ == '__main__': unittest.main()
