import asyncio
import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from .github_diagnostics import Reports, GitHubError, REPOSITORY, bundle, add_routes, configuration


class FakeGitHub:
    def __init__(self):
        self.files = {}; self.issues = []; self.posts = 0; self.puts = 0
        self.fail_put_after_commit = False; self.fail_post_after_commit = False; self.reject_post = False

    async def request(self, method, suffix, payload=None):
        if suffix.startswith('/contents/'):
            if method == 'GET':
                if suffix not in self.files: raise GitHubError(404)
                return self.files[suffix]
            self.puts += 1
            data = base64.b64decode(payload['content'])
            value = {'sha': hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest(),
                     'html_url': 'https://github.com/' + REPOSITORY + '/blob/main/' + suffix[10:]}
            self.files[suffix] = value
            if self.fail_put_after_commit:
                self.fail_put_after_commit = False; raise TimeoutError()
            return {'content': value}
        if method == 'GET' and suffix.startswith('/issues/'):
            return next(x for x in self.issues if x['number'] == int(suffix.rsplit('/', 1)[-1]))
        if method == 'GET': return self.issues
        self.posts += 1
        if self.reject_post:
            self.reject_post = False; raise GitHubError(403)
        value = {'number': 123, 'body': payload['body']}; self.issues.append(value)
        if self.fail_post_after_commit:
            self.fail_post_after_commit = False; raise TimeoutError()
        return value


class ReportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.github = FakeGitHub()
        async def collect(): return {'wait_code': 'gpu_window_wait', 'trial_capture': {'enabled': True}, 'token': 'private'}
        self.collect = collect
        self.reports = Reports(self.root, collect, lambda: {'token': 'test'}, lambda c: self.github)
        self.id = 'a' * 32

    async def asyncTearDown(self): self.tmp.cleanup()

    async def run_report(self, request_id=None):
        await self.reports.start(request_id or self.id)
        await self.reports.task
        return self.reports.status()

    async def test_upload_file_then_actual_issue_number_and_repeat(self):
        state = await self.run_report()
        self.assertEqual(state['number'], 123); self.assertEqual(state['state'], 'complete')
        self.assertNotIn('token', json.dumps(state))
        raw = (self.reports.directory / 'report.json').read_bytes()
        self.assertNotIn(b'private', raw)
        self.assertIn(b'trial_capture', raw)
        await self.run_report()
        self.assertEqual((self.github.puts, self.github.posts), (1, 1))

    async def test_lost_file_response_recovers_without_second_upload(self):
        self.github.fail_put_after_commit = True
        state = await self.run_report(); self.assertEqual(state['state'], 'failed')
        self.assertNotIn('number', state)
        state = await self.run_report()
        self.assertEqual(state['number'], 123); self.assertEqual(self.github.puts, 1)

    async def test_lost_issue_response_restart_reconciles_without_duplicate(self):
        self.github.fail_post_after_commit = True
        state = await self.run_report(); self.assertEqual(state['state'], 'failed')
        self.reports = Reports(self.root, self.collect, lambda: {'token': 'test'}, lambda c: self.github)
        state = await self.run_report()
        self.assertEqual(state['number'], 123); self.assertEqual(self.github.posts, 1)

    async def test_unknown_post_result_does_not_blindly_resubmit(self):
        self.github.fail_post_after_commit = True; await self.run_report()
        self.github.issues = []
        state = await self.run_report()
        self.assertEqual(state['state'], 'failed'); self.assertEqual(self.github.posts, 1)
        self.assertNotIn('number', state)

    async def test_known_rejection_can_retry(self):
        self.github.reject_post = True
        state = await self.run_report(); self.assertEqual(state['state'], 'failed')
        state = await self.run_report(); self.assertEqual(state['number'], 123)
        self.assertEqual(self.github.puts, 1)

    async def test_pending_report_cannot_be_replaced_and_tampering_rejected(self):
        self.github.reject_post = True; await self.run_report()
        with self.assertRaises(ValueError): await self.reports.start('b' * 32)
        (self.reports.directory / 'report.json').write_text('{}')
        state = await self.run_report(); self.assertEqual(state['state'], 'failed')
        self.assertEqual(self.github.posts, 1)

    async def test_file_mismatch_does_not_create_issue(self):
        self.github.fail_put_after_commit = True; await self.run_report()
        next(iter(self.github.files.values()))['sha'] = 'bad'
        state = await self.run_report()
        self.assertEqual(state['state'], 'failed'); self.assertEqual(self.github.posts, 0)

    async def test_simultaneous_submissions_share_one_task(self):
        await asyncio.gather(self.reports.start(self.id), self.reports.start(self.id))
        await self.reports.task
        self.assertEqual((self.github.puts, self.github.posts), (1, 1))

    async def test_export_includes_real_observations_bounded_and_redacted(self):
        spool = self.root / 'candidates'; spool.mkdir()
        with zipfile.ZipFile(spool / 'trial.zip', 'w') as z:
            z.writestr('event.json', json.dumps({'frames': 30, 'recording_mode': 'continuous'}))
            z.writestr('observations.jsonl', '\n'.join(json.dumps({'index': i, 'latitude': 37.5,
                'shadow_decision': {'reason': 'original_model'}, 'message': 'github_pat_abc123'}) for i in range(30)))
        data = json.loads(bundle(self.root, await self.collect(), self.id))
        item = data['driving_model_trials']['records'][0]
        self.assertEqual(len(item['observations']), 20); self.assertTrue(item['observations_truncated'])
        self.assertEqual(item['observations'][0]['latitude'], '[redacted]')
        self.assertNotIn('github_pat_', json.dumps(data)); self.assertIn('original_model', json.dumps(data))

    async def test_routes_reject_cross_origin_and_export_without_credentials(self):
        app = web.Application(); add_routes(app, self.root, self.collect)
        async with TestClient(TestServer(app)) as client:
            r = await client.post('/api/diagnostic-report', json={'request_id': self.id})
            self.assertEqual(r.status, 403)
            r = await client.get('/api/diagnostic-report/export')
            self.assertEqual(r.status, 200); self.assertIn('driving_model_trials', await r.json())
            r = await client.post('/api/diagnostic-report', headers={'Origin': str(client.make_url('/')).rstrip('/')},
                                  json={'request_id': '../bad'})
            self.assertEqual(r.status, 409)

    async def test_configuration_fixed_target_and_no_browser_token(self):
        path = self.root / 'config.json'
        path.write_text(json.dumps({'repository': 'other/repo', 'token': 'private'})); path.chmod(0o600)
        with self.assertRaises(ValueError): configuration(path)

    async def test_browser_mode_prepares_without_device_token_and_verifies_receipt(self):
        def absent(): raise FileNotFoundError()
        self.reports = Reports(self.root, self.collect, absent)
        state = await self.reports.start(self.id)
        self.assertTrue(state['browser_upload']); self.assertTrue(state['configured'])
        p = self.reports.payload()
        await self.github.request('PUT', '/contents/' + p['path'], {'content': p['content']})
        self.assertTrue((await self.reports.claim(self.id))['claimed'])
        self.assertFalse((await self.reports.claim(self.id))['claimed'])
        await self.github.request('POST', '/issues', {'body': '<!-- sidevision-report:' + self.id + ' -->'})
        result = await self.reports.finish(self.id, 123, self.github)
        self.assertEqual(result['state'], 'complete'); self.assertEqual(result['number'], 123)

    async def test_browser_receipt_cannot_claim_unrelated_issue(self):
        def absent(): raise FileNotFoundError()
        self.reports = Reports(self.root, self.collect, absent)
        await self.reports.start(self.id); p = self.reports.payload()
        await self.github.request('PUT', '/contents/' + p['path'], {'content': p['content']})
        await self.github.request('POST', '/issues', {'body': 'unrelated'})
        with self.assertRaises(ValueError): await self.reports.finish(self.id, 123, self.github)
        self.assertNotEqual(self.reports.status()['state'], 'complete')


if __name__ == '__main__': unittest.main()
