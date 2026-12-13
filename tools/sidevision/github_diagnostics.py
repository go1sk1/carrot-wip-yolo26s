"""Explicit, resumable GitHub diagnostic submission; no inference/control calls."""
import asyncio
from collections import deque
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import uuid
import zipfile

from aiohttp import ClientSession, ClientTimeout, web
from .app_update_ui import same_origin
from .diagnostics import clean

REPOSITORY = 'go1sk1/carrot-wip-yolo26s'
ENDPOINT = 'https://script.google.com/macros/s/AKfycbxYAVtuha7McEk7FXYR16dqROU3MgDhBuyTR4LvgAxIh-6urwNkjrjcbYs0_ApXyJtJ/exec'
MAX_REPORT = 768 * 1024
ID = re.compile(r'[a-f0-9]{32}')


def redact(value):
    value = clean(value)
    # "driving_model" contains "vin". Keep the VIN filter intact, and export
    # only the two reviewed, public catalog IDs under independent field names.
    if isinstance(value, dict) and isinstance(value.get('comma'), dict):
        from .driving_models import MODELS
        comma = value['comma']
        model = comma.get('driving_model')
        if isinstance(model, dict):
            for field in ('selected', 'effective'):
                key = model.get(field)
                if isinstance(key, str) and key in MODELS:
                    comma['model_' + field] = key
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


def observation_summary(value):
    if not isinstance(value, dict): raise ValueError('Invalid observation')
    # Never export display images. Older archives also duplicated the full
    # receipt history and controller telemetry inside every track session.
    value = {k:v for k,v in value.items() if k not in ('road_layers','jpeg')}
    if isinstance(value.get('track_session'),dict):
        value['track_session'] = {k:v for k,v in value['track_session'].items()
            if k not in ('application','recent_deliveries','input_diagnostics')}
        strength = value['track_session'].pop('strength',None)
        if isinstance(strength,dict):
            from .track_bridge import strength_levels
            value['track_strength'] = {k:strength[k] for k in ('saved','session') if strength_levels(strength.get(k))}
    value = redact(value)
    if len(encode(value)) <= 8192: return value
    result = dict(value)
    context = result.get('context')
    if isinstance(context, dict):
        fields = {'roadCameraState': ('frameId','timestampEof','sensor'),
                  'liveCalibration': ('calStatus','rpyCalib','height'),
                  'modelV2': ('frameId','timestampEof')}
        result['context'] = {k:v for k,v in context.items() if not isinstance(v,(dict,list))}
        for service, names in fields.items():
            source = context.get(service)
            if isinstance(source, dict):
                result['context'][service] = {k:v for k,v in source.items() if k != 'value'}
                result['context'][service]['value'] = {k:v for k,v in source.get('value',{}).items() if k in names}
    omitted = []
    for key in sorted(result, key=lambda k:len(encode(result[k])), reverse=True):
        if len(encode(result)) <= 7500: break
        item = result[key]
        if isinstance(item, dict):
            result[key] = {k:v for k,v in item.items() if isinstance(v,(bool,int,float)) or v is None
                           or isinstance(v,str) and len(v) <= 300}
        elif isinstance(item, list):
            result[key] = item[:3]
        elif isinstance(item, str):
            result[key] = item[:300]
        omitted.append(key)
    result['diagnostic_detail_omitted'] = omitted or ['full source context']
    if len(encode(result)) > 8192:
        result = {k:v for k,v in value.items() if k in ('index','source_frame_id','processing_ms',
                  'receive_to_result_ms','source_timestamp_eof_ns','observation_timing','observer_counters','track_strength')}
        result['diagnostic_detail_omitted'] = ['oversized observation details']
        if len(encode(result)) > 8192: raise ValueError('Observation summary exceeds limit')
    return result


def trial_records(root):
    """Read bounded metadata/observations, never video, rlog or model binaries."""
    spool = Path(root) / 'candidates'
    result = {'scope': 'latest 3 completed ZIPs; last 20 observations each; summaries <=8 KiB; scan <=8 MiB per member',
              'records': [], 'omitted': [], 'raw_video_and_rlog_included': False}
    if spool.is_symlink():
        result['omitted'].append('linked recording directory'); return result
    paths = sorted((p for p in spool.glob('*.zip') if not p.is_symlink()),
                   key=lambda p: p.stat().st_mtime_ns, reverse=True)
    result['completed_packages'] = len(paths)
    for path in paths[:3]:
        item = {'file': path.name, 'observations': []}
        stage = 'open_archive'
        try:
            with zipfile.ZipFile(path) as archive:
                if len(archive.infolist()) > 20000: raise ValueError('too many members')
                stage = 'manifest'
                info = archive.getinfo('event.json')
                if info.file_size > 131072: raise ValueError('manifest exceeds limit')
                manifest_raw = archive.read(info)
                manifest = json.loads(manifest_raw)
                members = manifest.pop('files', {})
                item['manifest'] = redact(manifest)
                item['manifest_sha256'] = hashlib.sha256(manifest_raw).hexdigest()
                item['manifest_file_count'] = len(members)
                stage = 'observation_member'
                info = archive.getinfo('observations.jsonl')
                item['observation_bytes'] = info.file_size
                if info.file_size > 8*1024*1024: raise ValueError('observations exceed scan limit')
                stage = 'read_observations'
                rows = deque(maxlen=20)
                count = 0
                skipped = {}
                # Keep the 8 MiB member cap. An oversized or damaged line in
                # an older event must not erase all its other valid rows.
                limit = 512 * 1024
                with archive.open('observations.jsonl') as stream:
                    while line := stream.readline(limit+1):
                        count += 1
                        if len(line) > limit:
                            while line and not line.endswith(b'\n'):
                                line = stream.readline(limit+1)
                            skipped['line_size'] = skipped.get('line_size',0)+1
                            continue
                        try:
                            rows.append(observation_summary(json.loads(line)))
                        except (ValueError,TypeError,RecursionError,AttributeError):
                            skipped['invalid_row'] = skipped.get('invalid_row',0)+1
                item['observations'] = list(rows)
                if skipped:item['skipped_observations'] = skipped
                item['observations_total'] = count
                item['observations_truncated'] = count > len(rows)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile, RuntimeError) as exc:
            item['read_error'] = '시험 기록을 읽지 못했거나 크기 제한을 초과했습니다.'
            item['error_stage'] = stage
            item['error_type'] = type(exc).__name__
        result['records'].append(item)
    return result


def bundle(root, snapshot, request_id):
    result = {'schema': 'sidevision-github-diagnostics-v1', 'request_id': request_id,
              'created_utc': datetime.now(timezone.utc).isoformat(),
              'diagnostics': redact(snapshot), 'driving_model_trials': trial_records(root),
              'redaction': 'credentials and named GPS/device identifiers removed; lists limited to 100 items'}
    current = (snapshot.get('camera_detections') or {}).get('session')
    if current:
        for item in result['driving_model_trials']['records']:
            item['current_camera_session'] = (item.get('manifest') or {}).get('session') == current
    # Preserve the rejection snapshot and newest evidence. Never discard every
    # observation merely because one old package has large model context.
    while len(encode(result)) > MAX_REPORT:
        records = [r for r in result['driving_model_trials']['records'] if len(r['observations']) > 1]
        if not records: break
        record = max(records, key=lambda r:len(encode(r['observations'])))
        record['observations'].pop(0)
        record['observations_truncated'] = True
        result['driving_model_trials']['omitted'] = ['older observations omitted to fit report size limit']
    raw = encode(result)
    if len(raw) > MAX_REPORT: raise ValueError('진단 파일 크기 제한을 초과했습니다.')
    return raw


class IntakeError(Exception):
    pass


ERRORS = {'BUSY': '접수 서버가 처리 중입니다. 잠시 후 같은 접수를 재시도해 주세요.',
          'RATE_LIMIT': '접수 서버의 전송 한도에 도달했습니다. 잠시 후 재시도해 주세요.',
          'RECEIPT_PENDING': '서버에서 기존 접수번호를 확인 중입니다. 같은 접수를 재시도해 주세요.',
          'NOT_CONFIGURED': '접수 서버 설정을 확인 중입니다. 잠시 후 재시도해 주세요.',
          'INVALID_REPORT': '진단 파일 형식을 확인하지 못했습니다. 저장된 파일을 확인해 주세요.',
          'FILE_MISMATCH': '기존 접수 파일과 내용이 다릅니다. 저장된 진단 파일을 확인해 주세요.'}


class Intake:
    async def submit(self, raw, digest):
        payload = {'schema': 12, 'id': digest, 'report_json': raw.decode('utf-8')}
        # Apps Script replies through one Google-owned content redirect. No credentials
        # travel with this request, and redirects cannot choose an upload destination.
        async with ClientSession(timeout=ClientTimeout(total=100),
                                 json_serialize=lambda v: json.dumps(v, ensure_ascii=False)) as session:
            response = await session.post(ENDPOINT, json=payload, allow_redirects=False)
            try:
                if response.status in (302, 303):
                    from urllib.parse import urlsplit
                    url = response.headers.get('Location', '')
                    parsed = urlsplit(url)
                    if parsed.scheme != 'https' or parsed.hostname != 'script.googleusercontent.com' or parsed.username or parsed.password or parsed.port not in (None, 443):
                        raise IntakeError('접수 서버 응답 주소를 확인하지 못했습니다.')
                    response.release()
                    response = await session.get(url, allow_redirects=False)
                if response.status != 200: raise IntakeError('접수 서버 연결 실패. 같은 접수를 재시도해 주세요.')
                data = bytearray()
                async for chunk in response.content.iter_chunked(4096):
                    data.extend(chunk)
                    if len(data) > 16384: raise IntakeError('접수 서버 응답이 너무 큽니다.')
                value = json.loads(data)
                if not isinstance(value, dict) or value.get('ok') is not True:
                    raise IntakeError(ERRORS.get(value.get('code') if isinstance(value, dict) else None,
                                                  '접수 서버에서 처리하지 못했습니다. 같은 접수를 재시도해 주세요.'))
                return value
            finally:
                response.release()


def atomic(path, value):
    tmp = path.with_suffix('.tmp')
    if path.is_symlink() or tmp.is_symlink(): raise ValueError('Linked report path refused')
    with tmp.open('wb') as stream:
        stream.write(encode(value)); stream.flush(); os.fsync(stream.fileno())
    tmp.replace(path)


class Reports:
    def __init__(self, root, collect, client=None):
        self.root, self.collect = Path(root), collect
        self.client = client or Intake()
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
        # Preserve prior receipts but do not expose old credential-related fields.
        value = self.load()
        return {**{k: v for k, v in value.items() if k in ('request_id', 'state', 'sha256', 'bytes', 'created_utc',
                'number', 'receipt', 'issue_url', 'file_url', 'error')},
                'configured': True, 'token_required': False, 'repository': REPOSITORY,
                'busy': self.task is not None and not self.task.done()}

    async def start(self, request_id):
        async with self.lock:
            if self.task is not None and not self.task.done(): return self.status()
            for path in (self.directory, *self.directory.parents):
                if path.is_symlink(): raise ValueError('Linked report directory refused')
            self.directory.mkdir(parents=True, exist_ok=True)
            state = self.load()
            if state and state['request_id'] != request_id and state['state'] != 'complete':
                raise ValueError('이전 접수가 남아 있습니다. 기존 접수 재시도를 먼저 완료해 주세요.')
            if state.get('request_id') == request_id and state.get('state') == 'complete': return self.status()
            if state.get('request_id') != request_id:
                raw = await asyncio.to_thread(bundle, self.root, await self.collect(), request_id)
                atomic(self.directory / 'report.json', json.loads(raw))
                state = {'request_id': request_id, 'state': 'prepared', 'sha256': hashlib.sha256(raw).hexdigest(),
                         'bytes': len(raw), 'created_utc': datetime.now(timezone.utc).isoformat()}
                self.save(state)
            self.task = asyncio.create_task(self.submit(state))
            return self.status()

    async def submit(self, state):
        try:
            path = self.directory / 'report.json'
            if path.is_symlink() or path.stat().st_size > MAX_REPORT: raise ValueError('진단 파일 크기·경로 확인 실패')
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != state['sha256']: raise ValueError('저장된 진단 파일 무결성 확인 실패')
            state.update(state='uploading', error=None); self.save(state)
            receipt = await self.client.submit(raw, state['sha256'])
            number = receipt.get('number')
            url = 'https://github.com/' + REPOSITORY + '/issues/' + str(number)
            if (receipt.get('schema') != 12 or receipt.get('id') != state['sha256'] or receipt.get('sha256') != state['sha256']
                    or receipt.get('repository') != REPOSITORY or type(number) is not int or number <= 0
                    or receipt.get('issue_url') != url or receipt.get('receipt') != 'JS-' + str(number)
                    or not isinstance(receipt.get('file_url'), str)
                    or not receipt['file_url'].startswith('https://github.com/' + REPOSITORY + '/blob/')):
                raise IntakeError('접수 서버의 파일·접수번호 확인 실패. 같은 접수를 재시도해 주세요.')
            state.update(state='complete', number=number, receipt=receipt['receipt'], issue_url=url,
                         file_url=receipt['file_url'], error=None)
            self.save(state)
        except Exception as error:
            message = str(error) if isinstance(error, (IntakeError, ValueError)) else '전송 연결 실패. 저장된 진단 파일로 재시도할 수 있습니다.'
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
            return web.json_response({'error': '접수를 시작할 수 없습니다. 저장 공간 또는 이전 접수 상태를 확인해 주세요.'}, status=409)
    async def download(request):
        path = reports.directory / 'report.json'
        if not path.is_file() or path.is_symlink(): raise web.HTTPNotFound()
        return web.FileResponse(path, headers={'Content-Disposition': 'attachment; filename="jetson-diagnostics.json"'})
    async def export(request):
        raw = await asyncio.to_thread(bundle, root, await collect(), uuid.uuid4().hex)
        return web.Response(body=raw, content_type='application/json',
                            headers={'Content-Disposition': 'attachment; filename="jetson-diagnostics.json"'})
    async def cleanup(app):
        if reports.task is not None and not reports.task.done():
            reports.task.cancel(); await asyncio.gather(reports.task, return_exceptions=True)
    app.on_cleanup.append(cleanup)
    app.router.add_get('/api/diagnostic-report', status)
    app.router.add_post('/api/diagnostic-report', submit)
    app.router.add_get('/api/diagnostic-report/file', download)
    app.router.add_get('/api/diagnostic-report/export', export)
