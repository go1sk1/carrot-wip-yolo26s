"""Real temporary Git remotes: no devices, live checkouts or shell commands."""

import importlib.util
from pathlib import Path
import subprocess
import tempfile
import unittest  # noqa: TID251 -- IsolatedAsyncioTestCase owns real HTTP server and process lifetimes.
from unittest.mock import AsyncMock, patch  # noqa: TID251

from openpilot.common import jetson_update as update
from openpilot.selfdrive.carrot.server.services.git_config import prepare_git_pull


class PullTests(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.temp = tempfile.TemporaryDirectory()
    self.addCleanup(self.temp.cleanup)
    self.root = Path(self.temp.name)
    self.remote, self.seed, self.device = [self.root / name for name in ('remote', 'seed', 'device')]
    self.git(self.root, 'init', '--bare', str(self.remote))
    self.git(self.root, 'clone', str(self.remote), str(self.seed))
    self.git(self.seed, 'config', 'user.name', 'Test')
    self.git(self.seed, 'config', 'user.email', 'test@example.invalid')
    (self.seed / 'version').write_text('old')
    self.git(self.seed, 'add', 'version')
    self.git(self.seed, 'commit', '-m', 'old')
    self.git(self.seed, 'push', 'origin', 'HEAD')
    self.git(self.root, 'clone', str(self.remote), str(self.device))
    self.before = self.git(self.device, 'rev-parse', 'HEAD')
    (self.seed / 'version').write_text('new')
    self.git(self.seed, 'commit', '-am', 'new')
    self.git(self.seed, 'push', 'origin', 'HEAD')
    self.target = self.git(self.seed, 'rev-parse', 'HEAD')
    self.gate = AsyncMock(return_value='offroad')
    self.job = update.PullJob(self.gate, prepare_git_pull, str(self.device), str(self.root / 'receipt.json'))
    self.job.stopped = AsyncMock(side_effect=self.gate)
    for context in (patch.object(update, 'boot_id', return_value='boot-a'), patch('openpilot.common.repo_update.LOCK_PATH', str(self.root / 'repo.lock'))):
      context.start()
      self.addCleanup(context.stop)

  def git(self, cwd, *args):
    return subprocess.check_output(['git', *args], cwd=cwd, stderr=subprocess.STDOUT, text=True).strip()

  async def run_job(self):
    await self.job.start('a' * 32, 'v1')
    await self.job.task
    return await self.job.status()

  def test_paired_background_fetch_preserves_upstream(self):
    from openpilot.system.updated.process import update_remote
    branch = 'carrot-wip-hybrid'
    local = str(self.device)
    self.git(self.device, 'checkout', '-b', branch)
    self.assertEqual(update_remote(local, branch), 'origin')
    self.git(self.device, 'remote', 'add', 'go1sk1', 'https://github.com/go1sk1/carrot-wip-yolo26s.git')
    self.git(self.device, 'update-ref', 'refs/remotes/go1sk1/' + branch, self.before)
    self.git(self.device, 'branch', '--set-upstream-to', 'go1sk1/' + branch)
    self.assertEqual(update_remote(local, branch), 'go1sk1')
    self.assertEqual(update_remote(local, 'carrot-wip'), 'origin')
    self.assertEqual(update_remote(local, 'cd210-native-research'), 'origin')
    self.assertEqual(update_remote(local, 'other'), 'origin')
    self.assertEqual(self.git(self.device, 'remote', 'get-url', 'origin'), str(self.remote))
    self.git(self.device, 'remote', 'set-url', 'go1sk1', 'https://example.invalid/other')
    with self.assertRaises(ValueError):
      update_remote(local, branch)
    self.git(self.device, 'checkout', '--detach')
    self.assertEqual(update_remote(local, branch), 'origin')

  async def test_renamed_hybrid_checkout_pulls_only_from_paired_remote(self):
    branch = 'carrot-wip-hybrid'
    self.git(self.device, 'branch', '-m', 'cd210-native-research')
    self.git(self.device, 'remote', 'add', 'go1sk1', str(self.remote))
    self.git(self.seed, 'push', 'origin', 'HEAD:refs/heads/' + branch)
    self.git(self.device, 'fetch', 'go1sk1', branch)
    self.git(self.device, 'branch', '-m', branch)
    self.git(self.device, 'branch', '--set-upstream-to=go1sk1/' + branch)
    self.git(self.device, 'remote', 'set-url', 'origin', str(self.root / 'unused'))
    result = await self.run_job()
    self.assertTrue(result['verified'])
    self.assertEqual((result['branch'], result['head']), (branch, self.target))
    self.assertEqual(self.git(self.device, 'rev-parse', '--abbrev-ref', '@{upstream}'), 'go1sk1/' + branch)

  async def test_verified_fast_forward_and_durable_idempotency(self):
    result = await self.run_job()
    self.assertEqual(result['state'], 'complete')
    self.assertTrue(result['verified'])
    self.assertEqual(result['head'], self.target)
    self.assertEqual((self.device / 'version').read_text(), 'new')
    self.job = update.PullJob(self.gate, lambda repo: self.fail('Repeated pull'), str(self.device), str(self.root / 'receipt.json'))
    await self.job.start('a' * 32, 'v1')
    self.assertIsNone(self.job.task)

  async def test_motion_after_download_prevents_checkout_change(self):
    self.job.stopped.side_effect = [None, ValueError('moving')]
    result = await self.run_job()
    self.assertEqual(result['state'], 'failed')
    self.assertEqual(self.git(self.device, 'rev-parse', 'HEAD'), self.before)

  async def test_dirty_source_is_preserved_and_fails(self):
    (self.device / 'version').write_text('owner edit')
    self.assertEqual((await self.run_job())['state'], 'failed')
    self.assertEqual((self.device / 'version').read_text(), 'owner edit')

  async def test_fetch_failure_never_merges(self):
    self.job.prepare = lambda repo: (1, 'offline', '')
    self.assertEqual((await self.run_job())['state'], 'failed')
    self.assertEqual(self.git(self.device, 'rev-parse', 'HEAD'), self.before)

  async def test_success_receipt_is_invalid_after_manual_checkout_change(self):
    await self.run_job()
    self.git(self.device, 'reset', '--hard', self.before)
    self.assertEqual((await self.job.status())['state'], 'unverified')

  async def test_success_receipt_is_invalid_after_reboot_or_dirty_edit(self):
    await self.run_job()
    with patch.object(update, 'boot_id', return_value='boot-b'):
      self.assertEqual((await self.job.status())['state'], 'unverified')
    (self.device / 'version').write_text('edit')
    self.assertEqual((await self.job.status())['state'], 'unverified')

  async def test_moving_before_start_does_not_persist_or_fetch(self):
    self.gate.side_effect = ValueError('moving')
    with self.assertRaises(ValueError):
      await self.job.start('a' * 32, 'v1')
    self.assertFalse(self.job.receipt.exists())

  async def test_id_reuse_for_different_release_is_rejected(self):
    await self.run_job()
    with self.assertRaises(ValueError):
      await self.job.start('a' * 32, 'v2')

  async def test_restart_during_job_never_returns_success(self):
    self.job.save(state='running', request_id='a' * 32, version='v1')
    restarted = update.PullJob(self.gate, self.job.prepare, str(self.device), str(self.job.receipt))
    self.assertEqual((await restarted.status())['state'], 'interrupted')

  async def test_git_lock_excludes_parallel_jobs(self):
    from openpilot.common.repo_update import repo_lock

    with repo_lock():
      self.assertEqual((await self.run_job())['state'], 'failed')
    self.assertEqual(self.git(self.device, 'rev-parse', 'HEAD'), self.before)


class HttpTests(unittest.IsolatedAsyncioTestCase):
  async def asyncSetUp(self):
    from aiohttp import web
    from aiohttp.test_utils import TestClient, TestServer

    path = Path(__file__).parents[2] / 'selfdrive/carrot/server/features/sidevision_update.py'
    spec = importlib.util.spec_from_file_location('update_endpoint_test', path)
    self.api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(self.api)
    self.job = type('Job', (), {'start': AsyncMock(), 'status': AsyncMock(return_value={}), 'task': None})()
    app = web.Application()
    app['sidevision_update_job'] = self.job
    self.api.register(app)
    self.client = TestClient(TestServer(app))
    await self.client.start_server()
    self.peer = patch.object(self.api, 'private_peer', return_value=True)
    self.peer.start()
    self.body = {'nonce': 'a' * 32, 'request_id': 'b' * 32, 'version': 'v1'}

  async def asyncTearDown(self):
    self.peer.stop()
    await self.client.close()

  async def test_read_only_status_echoes_fresh_nonce(self):
    response = await self.client.get('/api/sidevision/update?nonce=' + 'a' * 32)
    self.assertEqual(response.status, 200)
    self.assertEqual((await response.json())['nonce'], 'a' * 32)
    self.job.start.assert_not_called()

  async def test_post_only_accepts_fixed_version_and_request_identity(self):
    response = await self.client.post('/api/sidevision/update', json=self.body)
    self.assertEqual(response.status, 200)
    self.job.start.assert_awaited_once_with('b' * 32, 'v1')

  async def test_commands_bad_nonces_and_large_bodies_are_rejected(self):
    for data in (
      [],
      {**self.body, 'command': 'reboot'},
      {**self.body, 'nonce': 'bad'},
      {**self.body, 'version': '../bad'},
      {**self.body, 'version': 'x' * 3000},
    ):
      response = await self.client.post('/api/sidevision/update', json=data)
      self.assertEqual(response.status, 409)
    self.job.start.assert_not_called()

  async def test_lan_and_browser_requests_are_not_usb_authority(self):
    with patch.object(self.api, 'private_peer', return_value=False):
      response = await self.client.post('/api/sidevision/update', json=self.body)
      self.assertEqual(response.status, 403)
    self.job.start.assert_not_called()

  async def test_vehicle_rejection_is_not_reported_as_success(self):
    self.job.start.side_effect = ValueError('stationary_vehicle_required')
    response = await self.client.post('/api/sidevision/update', json=self.body)
    self.assertEqual(response.status, 409)
    self.assertFalse((await response.json())['ok'])

  def test_actual_usb_peer_policy(self):
    self.assertTrue(update.private_peer('192.168.60.2', '192.168.60.1', None))
    for remote, local, origin in (
      ('10.0.0.2', '192.168.60.1', None),
      ('192.168.60.2', '10.0.0.1', None),
      ('192.168.60.2', '192.168.60.1', 'http://192.168.60.2:8787'),
      ('192.168.60.1', '192.168.60.1', None),
      ('192.168.60.255', '192.168.60.1', None),
      (None, None, None),
    ):
      self.assertFalse(update.private_peer(remote, local, origin))


if __name__ == '__main__':
  unittest.main()
