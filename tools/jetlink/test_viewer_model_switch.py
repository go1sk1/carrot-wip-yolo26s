"""Model switching and original vehicle gates, without an attached vehicle."""
import asyncio
import copy
import importlib.util
import json
import os
import sys
import subprocess
import tempfile
from pathlib import Path
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from openpilot.common import big_model_catalog as C
from openpilot.selfdrive.modeld.model_switch import vehicle_facts

sys.path.insert(0, str(C.ROOT/'third_party/jetlink'))
sys.path.insert(0, str(C.ROOT/'tools/jetlink'))
server = ModuleType('model_switch_server')
server.__path__ = [str(C.ROOT/'openpilot/selfdrive/carrot/server')]
sys.modules[server.__name__] = server
package = ModuleType('model_switch_server.features')
package.__path__ = [str(C.ROOT/'openpilot/selfdrive/carrot/server/features')]
sys.modules[package.__name__] = package
api = importlib.import_module('model_switch_server.features.sidevision_model')
picker = importlib.import_module('model_switch_server.features.egpu_model')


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
      self.assertEqual(set(C.available()), {'cd210-research', 'n16', 'flip-flop', 'light-speed', 'light-speed-2', 'springbok'})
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
        if key in ('cd210-research', 'springbok'): validate_selection(manifest)
        else: validate_manifest(manifest); verify_signature(manifest)
        self.assertEqual(manifest['model']['sha256'], spec.sha256)


class LocalDrivingTests(unittest.TestCase):
  def test_builtin_source_and_heartbeat_must_be_current(self):
    from openpilot.common import sidevision_split as split
    import hashlib
    model_file = C.ROOT/'openpilot/selfdrive/modeld/models/driving_supercombo.onnx'
    if model_file.stat().st_size > 1024:  # Actions checkout may only have the LFS pointer.
      self.assertEqual(hashlib.sha256(model_file.read_bytes()).hexdigest(),split.MODEL_SHA256)
    with tempfile.TemporaryDirectory() as tmp, patch.object(split,'STATUS',Path(tmp)/'drive.json'):
      self.assertFalse(split.local_running())
      split.report_local_output(101, time.monotonic_ns())
      self.assertTrue(split.library()['local_running'])
      self.assertEqual(split.library()['effective'],'comma-internal')
      self.assertNotIn('models',split.library())
      split.report_local_output(102,time.monotonic_ns()-3_000_000_000)
      self.assertFalse(split.local_running())
      split.STATUS.write_text('invalid')
      self.assertFalse(split.local_running())

  def test_mixed_version_keeps_private_update_link_without_starting_inference(self):
    from openpilot.selfdrive.modeld.jetlink import daemon
    from openpilot.common.sidevision_split import MODE
    peer = {'sidevision_mode': MODE, 'carrot_host': 'jetson'}
    client = Mock(spec=['state','last_state'])
    client.state.return_value = {'sidevision_mode':None, 'engine_state':'disabled'}
    with patch.object(daemon, 'host_attached', side_effect=[True, True, False]), patch.object(daemon, 'publish') as publish, \
         patch.object(daemon.time, 'sleep'), patch.object(daemon, 'serve_local') as primary:
      daemon.wait_for_companion_update(client, peer)
      self.assertEqual(client.state.call_count, 2)
      self.assertEqual([args.args[0] for args in publish.call_args_list], ['incompatible', 'incompatible'])
      primary.assert_not_called()

  def test_usb_status_requires_both_endpoints_and_no_engine(self):
    from openpilot.selfdrive.modeld.jetlink import daemon
    from openpilot.common.sidevision_split import MODE
    params=Mock()
    with patch.dict(sys.modules,{'openpilot.common.params':SimpleNamespace(Params=lambda:params)}):
      for state,expected in (({'sidevision_mode':MODE,'loaded':None},'auxiliary'),
                             ({'sidevision_mode':MODE,'loaded':'legacy'},'incompatible'),({},'incompatible')):
        client=Mock(spec=['state','last_state'])
        client.state.return_value=state
        with patch.object(daemon,'host_attached',side_effect=[True,False]), patch.object(daemon,'publish') as publish, \
             patch.object(daemon,'display_publisher',return_value=None), patch('blink_protocol.Sender',return_value=SimpleNamespace(enabled=False,close=lambda:None)):
          daemon.serve_auxiliary(client,{'sidevision_mode':MODE},None)
          self.assertEqual(publish.call_args.args[0],expected)
          client.state.assert_called_once_with()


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
    self.params = SimpleNamespace(get_bool=lambda k: (k, True) in self.writes, put_bool=lambda *args: self.writes.append(args))
    self.update = SimpleNamespace(task=None)
    app['sidevision_update_job'] = self.update
    app['realtime_broker'] = SimpleNamespace(params=self.params)
    app['realtime_broker_poll_lock'] = asyncio.Lock()
    api.register(app)
    picker.register(app)
    self.client = TestClient(TestServer(app)); await self.client.start_server()

  async def asyncTearDown(self):
    await self.client.close()
    for item in reversed(self.patches): item.stop()
    self.temp.cleanup()

  async def post(self, action='select', model='n16', **changes):
    value = dict(schema=1, nonce='a'*32, action=action, model=model, boot_id='boot-a', selected=C.preferences()['selected'])
    return await self.client.post('/api/sidevision/model', json={**value, **changes})

  async def test_springbok_requires_private_viewer_and_matching_local_release(self):
    from openpilot.common import sidevision_split as split
    self.assertEqual(split.freeze_boot(), split.LOCAL_ID)
    with patch.object(api, 'private_usb', side_effect=web.HTTPForbidden()):
      self.assertEqual((await self.choose('springbok')).status, 403)
      self.assertEqual(split.selected(), split.LOCAL_ID)
    self.assertEqual(split.library()['springbok_sha256'], C.model_spec('springbok')['sha256'])
    self.assertEqual((await self.choose('springbok')).status, 200)
    self.assertEqual(split.freeze_boot(), split.LOCAL_ID)
    C.boot_id.return_value = 'new-boot'
    self.assertEqual(split.freeze_boot(), 'springbok')
    from openpilot.common import jetson_model
    original = Path.is_file
    with patch.object(Path, 'is_file', lambda path: path.as_posix() == '/TICI' or original(path)):
      release = jetson_model.selected_release(C.DIRECTORY / '../jetlink/host_release.json', required=True)
      self.assertEqual(release['profile'], 'springbok-32768-v1')
      self.assertEqual(release['model']['sha256'], split.library()['sha256'])
      self.assertEqual(release['model']['size'], jetson_model.read_spec()['nbytes'])

  async def choose(self, key, **kwargs):
    return await self.client.post('/api/egpu/model/library', json={'action': 'select', 'model': key}, **kwargs)

  async def test_carrot_web_round_trip_and_frozen_jetson_pins(self):
    from openpilot.common import sidevision_split as split, jetson_model
    C.select('n16')  # Legacy preference must neither migrate nor change.
    self.assertEqual(split.freeze_boot(), split.LOCAL_ID)
    current = await (await self.client.get('/api/egpu/model')).json()
    lib = current['library']
    keys = [split.LOCAL_ID, split.SCARAB, *C.available()]
    self.assertEqual([entry['id'] for entry in lib['models']], keys)
    self.assertFalse(lib['read_only'])
    self.assertEqual(lib['selected'], split.LOCAL_ID)
    self.assertFalse(lib['reboot_required'])
    before = split.LOCAL_ID
    for index, key in enumerate([*C.available(), split.SCARAB, split.LOCAL_ID]):
      response = await self.choose(key)
      self.assertEqual(response.status, 200)
      lib = (await response.json())['library']
      self.assertEqual((lib['selected'], lib['effective']), (key, before))
      self.assertTrue(lib['reboot_required'])
      self.assertEqual(split.freeze_boot(), before)
      C.boot_id.return_value = f'boot-{index}'
      self.assertEqual(split.freeze_boot(), key)
      if key in (split.LOCAL_ID, split.SCARAB):
        self.assertIsNone(C.hybrid_external())
        self.assertEqual(split.local_id(), key)
        self.assertEqual(split.library()['sha256'], split.SCARAB_SHA256 if key == split.SCARAB else split.MODEL_SHA256)
      else:
        self.assertEqual(C.effective_id(), key)
        with patch.object(Path, 'is_file', return_value=True):
          self.assertEqual(jetson_model.read_spec(), C.model_spec(key))
      self.assertFalse(split.library()['reboot_required'])
      before = key
    self.assertIsNone(C.hybrid_external())
    self.assertEqual(C.preferences()['selected'], 'n16')
    self.assertEqual(self.writes, [])

  async def test_carrot_web_rejects_invalid_untrusted_or_moving_requests(self):
    from openpilot.common import sidevision_split as split
    for choice in ['md-v3', '', 'unsupported', {}, False, None]:
      self.assertEqual((await self.choose(choice)).status, 409)
    self.assertEqual((await self.choose('n16', headers={'Origin':'https://other.example'})).status, 403)
    for service, field, value in [('carState','vEgo', 2.), ('carControl','latActive', True),
                                  ('selfdriveState','enabled', True)]:
      self.vehicle = facts()
      self.vehicle['services'][service]['values'][field] = value
      self.assertEqual((await self.choose('n16')).status, 409)
    self.vehicle = {}
    self.assertEqual((await self.choose('n16')).status, 409)
    self.assertFalse((C.storage()/split.PREFERENCE_FILE).exists())

  async def test_offroad_save_cancel_and_corrupt_choice_fail_local(self):
    from openpilot.common import sidevision_split as split
    self.vehicle = {'device': {'is_offroad': True, 'is_onroad': False}}
    split.freeze_boot()
    self.assertEqual((await self.choose('n16')).status, 200)
    self.assertTrue(split.library()['reboot_required'])
    self.assertEqual((await self.choose(split.LOCAL_ID)).status, 200)
    self.assertFalse(split.library()['reboot_required'])
    for key in ('md-v3', 'invalid', [], None):
      C.atomic_json(C.storage()/split.PREFERENCE_FILE, {'selected':key})
      C.boot_id.return_value += 'x'
      self.assertEqual(split.freeze_boot(), split.LOCAL_ID)

  async def test_remote_selection_and_reboot_retired_including_offroad(self):
    for vehicle in (facts(), {'device': {'is_offroad': True, 'is_onroad': False}}, {}):
      self.vehicle = vehicle
      for key in (*C.available(), 'comma-internal'):
        for action in ('select', 'reboot'):
          response = await self.post(action, model=key)
          self.assertEqual(response.status, 409)
          self.assertEqual((await response.json())['error_code'], 'local_only')
    self.assertEqual(C.preferences()['selected'], 'cd210-research')
    self.assertEqual(self.writes, [])

  async def test_hybrid_status_preserves_cd210_preference_without_selecting_it(self):
    self.assertEqual(C.preferences()['selected'], 'cd210-research')
    status = await (await self.client.get('/api/sidevision/model?nonce='+'a'*32)).json()
    self.assertEqual(status['mode'], 'comma-local-yolo-v1')
    self.assertEqual((status['selected'], status['effective']), ('comma-internal', 'comma-internal'))
    self.assertTrue(status['read_only'])
    self.assertEqual(C.preferences()['selected'], 'cd210-research')
    self.assertEqual(self.writes, [])

  async def test_archived_preference_cannot_change_active_backend(self):
    C.select('n16')
    with patch.object(C, 'boot_id', return_value='next'):
      C.freeze_boot()
      v = await (await self.client.get('/api/sidevision/model?nonce='+'b'*32)).json()
    self.assertTrue(v['read_only'])
    self.assertEqual(v['mode'], 'comma-local-yolo-v1')
    self.assertEqual(v['effective'], 'comma-internal')
    self.assertNotIn('models', v)
    self.assertEqual(C.preferences()['selected'], 'n16')

  async def test_status_never_claims_missing_state_is_stopped(self):
    self.vehicle = {}
    response = await self.client.get('/api/sidevision/model?nonce='+'b'*32)
    value = await response.json()
    self.assertFalse(value['eligible']); self.assertEqual(value['effective'], 'comma-internal')

  async def test_lock_delay_revokes_an_otherwise_good_snapshot(self):
    body = dict(facts(), source_now_ns=time.monotonic_ns()-240_000_000)
    with self.assertRaisesRegex(ValueError, 'fresh_vehicle'):
      api.fresh_facts(body)


  async def ticket(self):
    res = await self.client.get('/api/sidevision/model?nonce='+'c'*32)
    return await res.json()

  async def pair(self, status, **changes):
    body = dict(protocol=api.REBOOT_PROTOCOL, ticket=status['reboot_ticket'], nonce='d'*32, model=status['selected'])
    return await self.client.post('/api/sidevision/model/reboot', json={**body, **changes})

  async def test_pending_reboot_acknowledged_once_and_does_not_activate_model_inline(self):
    from openpilot.common import sidevision_split as split
    split.freeze_boot()
    self.assertNotIn('reboot_ticket', await self.ticket())
    self.assertEqual((await self.choose('n16')).status, 200)
    status = await self.ticket()
    self.assertFalse(self.writes)
    replies = await asyncio.gather(self.pair(status), self.pair(status))
    self.assertEqual(sorted(r.status for r in replies), [200,409])
    answer = await next(r for r in replies if r.status == 200).json()
    self.assertEqual(answer, dict(protocol=api.REBOOT_PROTOCOL, ok=True, nonce='d'*32, boot_id='boot-a',
                                  reboot_requested=True, selected='n16'))
    self.assertEqual(self.writes, [('DoReboot', True)])
    self.assertEqual(split.freeze_boot(), 'comma-internal')
    self.assertEqual((await self.choose('flip-flop')).status, 409)
    current = await self.ticket()
    self.assertTrue(current['reboot_requested'])
    self.assertNotIn('reboot_ticket', current)

  async def test_reboot_last_moment_vehicle_failures_and_offroad_transition(self):
    await self.choose('n16')
    for service, key, value in [('carState','vEgo',1.), ('carState','vEgo',-.1), ('carState','gasPressed',True),
                                ('carState','canTimeout',True), ('carControl','longActive',True),
                                ('carControl','latActive',True), ('selfdriveState','enabled',True)]:
      self.vehicle = facts()
      status = await self.ticket()
      self.vehicle['services'][service]['values'][key] = value
      self.assertEqual((await self.pair(status)).status, 409)
      self.assertNotIn('reboot_ticket', await self.ticket())
    self.vehicle = facts()
    status = await self.ticket()
    self.vehicle['services']['carState']['event_age_ms'] = 250
    self.assertEqual((await self.pair(status)).status, 409)
    self.vehicle = facts()
    status = await self.ticket()
    self.vehicle = {'device':{'is_offroad':True,'is_onroad':False}}
    self.assertEqual((await self.pair(status)).status, 409)
    self.assertFalse(self.writes)
    self.assertEqual((await self.pair(await self.ticket())).status, 200)

  async def test_old_ticket_edited_selection_wrong_boot_and_bad_fields_never_reboot(self):
    await self.choose('n16')
    status = await self.ticket()
    self.assertEqual((await self.pair(status, force=True)).status, 400)
    self.assertEqual((await self.pair(status, model='light-speed')).status, 409)
    self.assertEqual((await self.pair(status)).status, 409)
    status = await self.ticket()
    await self.choose('flip-flop')
    await self.choose('n16')
    self.assertEqual((await self.pair(status)).status, 409)
    status = await self.ticket()
    with patch.object(C,'boot_id',return_value='boot-b'):
      self.assertEqual((await self.pair(status)).status, 409)
    status = await self.ticket()
    self.client.app['sidevision_model_reboot']['tickets'][status['reboot_ticket']] = (0., 'boot-a', 'comma-internal', 'n16', 'offroad')
    self.assertEqual((await self.pair(status)).status, 409)
    self.assertFalse(self.writes)

  async def test_model_reboot_excludes_other_power_commands_and_requires_param_confirmation(self):
    await self.choose('n16')
    for name in ('DoReboot','DoShutdown','DoUninstall'):
      self.params.get_bool = lambda k: k == name
      self.assertEqual((await self.pair(await self.ticket())).status, 409)
    self.params.get_bool = lambda k: False
    self.assertFalse(self.writes)
    self.assertEqual((await self.pair(await self.ticket())).status, 409)
    self.assertEqual(self.writes,[('DoReboot', True)])

  async def test_model_reboot_excludes_active_comma_update(self):
    await self.choose('n16')
    self.update.task = asyncio.get_running_loop().create_future()
    try:
      response = await self.pair(await self.ticket())
      self.assertEqual(response.status, 409)
      self.assertIn('업데이트', (await response.json())['error'])
      self.assertFalse(self.writes)
    finally:
      self.update.task.cancel()

  async def test_model_reboot_is_private_usb_only(self):
    self.patches[3].stop()
    self.assertEqual((await self.client.post('/api/sidevision/model/reboot', json={})).status,403)
    with patch.object(api, 'is_usb_peer',return_value=True):
      self.assertEqual((await self.client.post('/api/sidevision/model/reboot',json={},headers={'Origin':'http://other'})).status,403)
    self.assertFalse(self.writes)


if __name__ == '__main__': unittest.main()
