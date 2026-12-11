"""Explicit, resumable GitHub diagnostic submission; no inference/control calls."""
import asyncio
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import uuid
import zipfile

from aiohttp import ClientSession, ClientTimeout, web
from .app_update_ui import same_origin
from .diagnostics import clean

REPOSITORY = 'go1sk1/carrot-wip-yolo26s'
CONFIG = Path('/etc/sidevision/github-diagnostics.json')
MAX_REPORT = 768 * 1024
ID = re.compile(r'[a-f0-9]{32}')


def configuration(path=CONFIG):
    """Administrator-provisioned credential; never accepted from the LAN API."""
    path = Path(path)
    if path.is_symlink() or path.stat().st_size > 8192:
        raise ValueError('GitHub 인증 설정 파일을 확인해 주세요.')
    if os.name != 'nt' and path.stat().st_mode & (stat.S_IROTH | stat.S_IWOTH | stat.S_IWGRP):
        raise ValueError('GitHub 인증 파일의 다른 사용자 읽기 권한을 제거해 주세요.')
    value = json.loads(path.read_text(encoding='utf-8'))
    if value.get('repository') != REPOSITORY or not isinstance(value.get('token'), str) or not value['token'].strip():
        raise ValueError('GitHub 저장소와 인증 설정을 확인해 주세요.')
    return value


def redact(value):
    value = clean(value)
    def visit(v):
        if isinstance(v, dict):
            return {k: '[redacted]' if re.search(r'latitude|longitude|gps|device.?id|dongle.?id|vin|ssid|serial', k, re.I)
                    else visit(x) for k, x in v.items()}
        if isinstance(v, list): return [visit(x) for x in v]
        if isinstance(v, str):
            return re.sub(r'\b(?:github_pat_[A-Za-z0-9_]+|gh[pousr]_[A-Za-z0-9]+)\b', '[redacted]', v)
        return v
    return visit(value)


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2).encode('utf-8')


def trial_records(root):
    """Read bounded metadata/observations, never video, rlog or model binaries."""
    spool = Path(root) / 'candidates'
    result = {'scope': 'latest 3 completed ZIPs; first 20 observations each; 128 KiB per member',
              'records': [], 'omitted': [], 'raw_video_and_rlog_included': False}
    if spool.is_symlink():
        result['omitted'].append('linked recording directory'); return result
    paths = sorted((p for p in spool.glob('*.zip') if not p.is_symlink()),
                   key=lambda p: p.stat().st_mtime_ns, reverse=True)
    result['completed_packages'] = len(paths)
    for path in paths[:3]:
        item = {'file': path.name, 'observations': []}
        try:
            with zipfile.ZipFile(path) as archive:
                if len(archive.infolist()) > 20000: raise ValueError('too many members')
                info = archive.getinfo('event.json')
                if info.file_size > 131072: raise ValueError('manifest exceeds limit')
                item['manifest'] = redact(json.loads(archive.read(info)))
                with archive.open('observations.jsonl') as stream:
                    data = stream.read(131073)
                lines = data[:131072].splitlines()
                if len(data) > 131072: lines = lines[:-1]
                for line in lines[:20]:
                    item['observations'].append(redact(json.loads(line)))
                item['observations_truncated'] = len(data) > 131072 or len(lines) > 20
        except (OSError, ValueError, KeyError, zipfile.BadZipFile, RuntimeError):
            item['read_error'] = '시험 기록을 읽지 못했거나 크기 제한을 초과했습니다.'
        result['records'].append(item)
    return result


def bundle(root, snapshot, request_id):
    result = {'schema': 'sidevision-github-diagnostics-v1', 'request_id': request_id,
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'diagnostics': redact(snapshot), 'driving_model_trials': trial_records(root),
              'redaction': 'credentials and named GPS/device identifiers removed; lists limited to 100 items'}
    # Keep snapshot and an explicit omission notice if observations are unusually large.
    if len(encode(result)) > MAX_REPORT:
        for record in result['driving_model_trials']['records']:
            record['observations'] = []
            record['observations_truncated'] = True
        result['driving_model_trials']['omitted'].append('observations exceeded report size limit')
    raw = encode(result)
    if len(raw) > MAX_REPORT: raise ValueError('진단 파일 크기 제한을 초과했습니다.')
    return raw


class GitHubError(Exception):
    def __init__(self, status):
        self.status = status
        super().__init__('GitHub 요청 실패 (HTTP %s). 인증·권한·인터넷 연결을 확인한 뒤 재시도해 주세요.' % status)


class GitHub:
    def __init__(self, config):
        self.config = config

    async def request(self, method, suffix, payload=None):
        headers = {'Accept': 'application/vnd.github+json',
                   'X-GitHub-Api-Version': '2026-03-10', 'User-Agent': 'SideVision-Diagnostics'}
        if self.config.get('token'): headers['Authorization'] = 'Bearer ' + self.config['token']
        async with ClientSession(timeout=ClientTimeout(total=30)) as session:
            async with session.request(method, 'https://api.github.com/repos/' + REPOSITORY + suffix,
                                       json=payload, headers=headers, allow_redirects=False) as response:
                if response.status >= 300: raise GitHubError(response.status)
                data = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    data.extend(chunk)
                    if len(data) > 2 * 1024 * 1024: raise ValueError('GitHub 응답 크기 제한 초과')
                return json.loads(data)


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    if path.is_symlink() or tmp.is_symlink(): raise ValueError('Linked report path refused')
    with tmp.open('wb') as stream:
        stream.write(encode(value)); stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


class Reports:
    def __init__(self, root, collect, config=configuration, client=GitHub):
        self.root, self.collect, self.config, self.client = Path(root), collect, config, client
        self.directory = self.root / 'candidates' / '.github-reports'
        self.lock = asyncio.Lock()
        self.task = None

    def load(self):
        path = self.directory / 'current.json'
        if path.is_symlink(): raise ValueError('Linked report path refused')
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

    def save(self, value):
        atomic(self.directory / 'current.json', value)

    def status(self):
        value = self.load()
        try: self.config(); configured = True
        except (OSError, ValueError, TypeError): configured = False
        return {**value, 'configured': True, 'browser_upload': not configured, 'repository': REPOSITORY,
                'busy': self.task is not None and not self.task.done()}

    async def start(self, request_id):
        async with self.lock:
            if self.task is not None and not self.task.done(): return self.status()
            try: config = self.config()
            except (OSError, ValueError, TypeError): config = None
            for path in (self.directory, *self.directory.parents):
                if path.is_symlink(): raise ValueError('Linked report directory refused')
            self.directory.mkdir(parents=True, exist_ok=True)
            state = self.load()
            if state and state['request_id'] != request_id and state['state'] != 'complete':
                raise ValueError('이전 접수가 남아 있습니다. 기존 접수 재시도를 먼저 완료해 주세요.')
            if state.get('request_id') == request_id and state.get('state') == 'complete': return self.status()
            if state.get('request_id') != request_id:
                snapshot = await self.collect()
                raw = await asyncio.to_thread(bundle, self.root, snapshot, request_id)
                report = self.directory / 'report.json'
                atomic(report, json.loads(raw))
                state = {'request_id': request_id, 'state': 'prepared', 'sha256': hashlib.sha256(raw).hexdigest(),
                         'bytes': len(raw), 'created_utc': datetime.now(timezone.utc).isoformat()}
                self.save(state)
            if config is None: return self.status()
            self.task = asyncio.create_task(self.submit(state, self.client(config)))
            return self.status()

    def payload(self):
        state = self.load()
        raw = (self.directory / 'report.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != state['sha256']: raise ValueError('진단 파일 무결성 확인 실패')
        return {'request_id': state['request_id'], 'content': base64.b64encode(raw).decode(),
                'path': 'diagnostic-reports/' + state['created_utc'][:10] + '/' + state['request_id'] + '.json',
                'git_sha': hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest(),
                'sha256': state['sha256'], 'issue_attempted': state.get('issue_attempted', False)}

    async def claim(self, request_id):
        async with self.lock:
            state = self.load()
            if state.get('request_id') != request_id or state.get('state') == 'complete': raise ValueError('접수 상태가 변경됐습니다.')
            if state.get('issue_attempted'): return {'claimed': False}
            state.update(issue_attempted=True, state='creating_issue'); self.save(state)
            return {'claimed': True}

    async def finish(self, request_id, number, github=None):
        async with self.lock:
            state = self.load()
            if state.get('request_id') != request_id: raise ValueError('접수 상태가 변경됐습니다.')
            github = github or GitHub({})
            issue = await github.request('GET', '/issues/' + str(number))
            marker = '<!-- sidevision-report:' + request_id + ' -->'
            payload = self.payload()
            remote = await github.request('GET', '/contents/' + payload['path'])
            if issue.get('number') != number or 'pull_request' in issue or marker not in (issue.get('body') or '') or remote.get('sha') != payload['git_sha']:
                raise ValueError('GitHub 접수·파일 검증 실패')
            state.update(state='complete', number=number, error=None,
                         issue_url='https://github.com/' + REPOSITORY + '/issues/' + str(number))
            self.save(state)
            return self.status()

    async def submit(self, state, github):
        try:
            raw = (self.directory / 'report.json').read_bytes()
            if hashlib.sha256(raw).hexdigest() != state['sha256']: raise ValueError('저장된 진단 파일 무결성 확인 실패')
            request_id = state['request_id']
            path = 'diagnostic-reports/' + state['created_utc'][:10] + '/' + request_id + '.json'
            state.update(state='uploading', error=None); self.save(state)
            if not state.get('file_url'):
                # Lookup first also recovers a PUT committed before a lost response.
                try:
                    found = await github.request('GET', '/contents/' + path)
                except GitHubError as error:
                    if error.status != 404: raise
                    found = await github.request('PUT', '/contents/' + path,
                        {'message': 'Add Jetson diagnostic ' + request_id,
                         'content': base64.b64encode(raw).decode('ascii')})
                    found = found['content']
                blob_sha = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
                if found.get('sha') != blob_sha: raise ValueError('GitHub 진단 파일 무결성 확인 실패')
                url = found.get('html_url', '')
                if not url.startswith('https://github.com/' + REPOSITORY + '/blob/'):
                    raise ValueError('GitHub 파일 주소 확인 실패')
                state['file_url'] = url; self.save(state)
            marker = '<!-- sidevision-report:' + request_id + ' -->'
            issue = None
            if state.get('issue_attempted'):
                # Never blindly repeat POST after ambiguous network failure.
                for page in range(1, 11):
                    rows = await github.request('GET', '/issues?state=all&sort=created&direction=desc&per_page=100&page=' + str(page))
                    issue = next((r for r in rows if 'pull_request' not in r and marker in (r.get('body') or '')), None)
                    if issue or len(rows) < 100: break
                if issue is None:
                    raise ValueError('이슈 생성 응답을 확인하지 못했습니다. GitHub 접수 목록을 확인한 뒤 재시도해 주세요. 중복 접수는 만들지 않습니다.')
            else:
                state.update(state='creating_issue', issue_attempted=True); self.save(state)
                snapshot = json.loads(raw)['diagnostics']
                body = (marker + '\n## 젯슨뷰어 진단 접수\n\n' +
                        '대기 코드: `' + str(snapshot.get('wait_code', 'unknown'))[:80].replace('`', '') + '`\n\n' +
                        '[진단 파일](' + state['file_url'] + ')\n\nSHA-256: `' + state['sha256'] + '`\n\n' +
                        '인식 대기 원인, 상세 진단, 주행모델 시험 상태와 최근 완료 기록의 판단 데이터를 포함합니다. ' +
                        '영상·원본 rlog는 포함하지 않으며 수집 범위와 누락은 파일에 기록됩니다.')
                try:
                    issue = await github.request('POST', '/issues',
                        {'title': '[젯슨뷰어 진단] ' + state['created_utc'][:19] + ' ' + request_id[:8], 'body': body})
                except GitHubError as error:
                    if error.status in (400, 401, 403, 404, 410, 422):
                        state['issue_attempted'] = False; self.save(state)
                    raise
            number = issue.get('number')
            if type(number) is not int or number <= 0: raise ValueError('GitHub 접수번호 확인 실패')
            state.update(state='complete', number=number, issue_url='https://github.com/' + REPOSITORY + '/issues/' + str(number), error=None)
            self.save(state)
        except Exception as error:
            message = str(error) if isinstance(error, (GitHubError, ValueError)) else '전송 연결 실패. 저장된 진단 파일로 재시도할 수 있습니다.'
            state.update(state='failed', error=redact(message)[:300]); self.save(state)


def add_routes(app, root, collect):
    reports = Reports(root, collect)
    async def status(request):
        return web.json_response(reports.status())
    async def submit(request):
        if not same_origin(request): raise web.HTTPForbidden()
        try:
            data = await request.json()
            if not isinstance(data, dict) or set(data) != {'request_id'} or not isinstance(data['request_id'], str) or not ID.fullmatch(data['request_id']):
                raise ValueError('잘못된 접수 요청입니다.')
            return web.json_response(await reports.start(data['request_id']), status=202)
        except (OSError, ValueError, TypeError):
            return web.json_response({'error': '접수를 시작할 수 없습니다. GitHub 인증 설정 또는 이전 접수 상태를 확인해 주세요.'}, status=409)
    async def download(request):
        path = reports.directory / 'report.json'
        if not path.is_file() or path.is_symlink(): raise web.HTTPNotFound()
        return web.FileResponse(path, headers={'Content-Disposition': 'attachment; filename="jetson-diagnostics.json"'})
    async def export(request):
        raw = await asyncio.to_thread(bundle, root, await collect(), uuid.uuid4().hex)
        return web.Response(body=raw, content_type='application/json',
                            headers={'Content-Disposition': 'attachment; filename="jetson-diagnostics.json"'})
    async def payload(request):
        try: return web.json_response(reports.payload())
        except (OSError, ValueError, KeyError): raise web.HTTPNotFound()
    async def browser_action(request):
        if not same_origin(request): raise web.HTTPForbidden()
        try:
            data = await request.json()
            if not isinstance(data, dict) or not isinstance(data.get('request_id'), str) or not ID.fullmatch(data['request_id']):
                raise ValueError('잘못된 접수 요청')
            if request.match_info['action'] == 'claim' and set(data) == {'request_id'}:
                return web.json_response(await reports.claim(data['request_id']))
            if request.match_info['action'] == 'finish' and set(data) == {'request_id', 'number'} and type(data['number']) is int and data['number'] > 0:
                return web.json_response(await reports.finish(data['request_id'], data['number']))
            if request.match_info['action'] == 'reject' and set(data) == {'request_id', 'status'} and data['status'] in (400, 401, 403, 404, 410, 422):
                async with reports.lock:
                    state = reports.load()
                    if state.get('request_id') != data['request_id'] or state.get('state') == 'complete': raise ValueError('접수 상태 변경')
                    state.update(issue_attempted=False, state='failed', error='GitHub 인증·쓰기 권한을 확인한 뒤 재시도해 주세요.')
                    reports.save(state)
                return web.json_response(reports.status())
            raise ValueError('잘못된 접수 요청')
        except Exception:
            return web.json_response({'error': 'GitHub 접수 확인 실패. 같은 접수를 재시도해 주세요.'}, status=409)
    async def cleanup(app):
        if reports.task is not None and not reports.task.done():
            reports.task.cancel(); await asyncio.gather(reports.task, return_exceptions=True)
    app.on_cleanup.append(cleanup)
    app.router.add_get('/api/diagnostic-report', status)
    app.router.add_post('/api/diagnostic-report', submit)
    app.router.add_get('/api/diagnostic-report/file', download)
    app.router.add_get('/api/diagnostic-report/export', export)
    app.router.add_get('/api/diagnostic-report/payload', payload)
    app.router.add_post('/api/diagnostic-report/{action:claim|finish|reject}', browser_action)
