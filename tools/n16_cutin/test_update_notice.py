"""Use the packaged viewer's real maintenance and Git validators with mock devices."""
import json
import os
from pathlib import Path
import unittest  # noqa: TID251
from unittest.mock import patch  # noqa: TID251

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from . import viewer


@unittest.skipUnless(os.environ.get('N16_PRESERVED_SOURCE'), 'archived Jetson viewer required')
class NoticeTest(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    import tools  # noqa: TID251  Package path on the Jetson.
    tools.__path__.append(str(Path(os.environ['N16_PRESERVED_SOURCE']) / 'tools'))
    from tools.sidevision import comma_pull, mobile_manager  # noqa: TID251  Actual archived validators.
    self.manager = mobile_manager
    self.git = comma_pull

  async def test_only_verified_park_can_display_the_prompt(self):
    app = web.Application()
    app.router.add_get('/park', viewer.notice_park)
    car = {'gearShifter': 'park', 'vEgo': 0., 'standstill': True, 'gasPressed': False, 'canValid': True, 'canTimeout': False}
    drive = {'active': False, 'enabled': False}
    controls = {'enabled': False, 'latActive': False, 'longActive': False}

    def signal(values):
      return {'values': values, 'subscribed': True, 'valid': True, 'alive': True, 'seen': True, 'receive_age_ms': 5, 'event_age_ms': 10}

    services = {'carState': signal(car), 'selfdriveState': signal(drive), 'carControl': signal(controls)}
    mode = {'is_onroad': True, 'is_offroad': False}
    facts = {'schema': 'sidevision-maintenance-v1', 'services': services, 'device': mode}
    with patch.object(self.manager.urllib.request, 'build_opener') as opener:
      def reply(request, timeout):
        self.assertTrue(request.full_url.startswith(self.manager.MAINTENANCE_URL + '?nonce='))
        self.assertEqual(request.get_method(), 'GET')
        value = dict(facts, nonce=request.full_url.split('=')[-1])
        response = opener.return_value.open.return_value
        response.__enter__.return_value.read.return_value = json.dumps(value).encode()
        return response

      opener.return_value.open.side_effect = reply
      async with TestClient(TestServer(app)) as client:
        async def check(expected):
          r = await client.get('/park', headers={'X-N16-View': 'update-notice'})
          self.assertEqual(r.headers['Cache-Control'], 'no-store')
          self.assertEqual(await r.json(), {'parked': expected})

        self.assertEqual((await client.get('/park')).status, 403)
        opener.assert_not_called()
        await check(True)
        for row, name, value in (
          (car, 'gearShifter', 'drive'), (car, 'gearShifter', 'neutral'), (car, 'gearShifter', 'reverse'),
          (car, 'standstill', False), (car, 'vEgo', .1), (car, 'canValid', False), (car, 'canTimeout', True),
          (car, 'gasPressed', True), (drive, 'enabled', True), (drive, 'active', True), (controls, 'enabled', True),
          (controls, 'longActive', True), (controls, 'latActive', True), (services['selfdriveState'], 'event_age_ms', 251),
          (services['carState'], 'subscribed', False), (services['carControl'], 'alive', False),
        ):
          with self.subTest(name=name, value=value), patch.dict(row, {name: value}):
            await check(False)
        with patch.dict(mode, is_onroad=False, is_offroad=True), patch.dict(services, clear=True):
          await check(False)
        opener.return_value.open.side_effect = TimeoutError()
        await check(False)

  async def test_comma_branch_must_be_a_verified_fast_forward(self):
    state = {'available': True, 'state': 'ok', 'branch': 'current', 'remote_branch': 'current',
                 'head': '1'*40, 'target_head': '2'*40, 'ahead': 0, 'behind': 2}
    with patch.object(self.git, '_get', return_value=state) as read:
      self.assertEqual(self.git.git_status(refresh=True), {'branch': 'current', 'head': '1'*40, 'target': '2'*40, 'behind': 2})
      self.assertIn('?force=1', read.call_args.args[0])
      for invalid in ({'ahead': 1}, {'behind': 0}, {'target_head': '1'*40}, {'remote_branch': 'other'},
                      {'state': 'fetch_error'}, {'fetch_error': 'offline'}, {'head': 'bad'}):
        with patch.dict(state, invalid), self.assertRaises(ValueError):
          self.git.git_status(refresh=True)
