"""Manual fast-forward of the paired comma's own tracking branch."""
import asyncio
import json
from pathlib import Path
import re
import time
import urllib.request
import uuid

from aiohttp import web

from . import mobile_manager as manager
from .app_update_ui import same_origin
from .model_switch import _exchange

GIT_STATUS = 'http://192.168.60.1:7000/api/tools/git_status'
COMMA_REBOOT = 'http://192.168.60.1:7000/api/reboot'
SHA = re.compile(r'[0-9a-f]{40}(?:[0-9a-f]{24})?')
REQUEST_ID = re.compile(r'[0-9a-f]{32}')
MANUAL = 'viewer-git-pull'


def _get(url, timeout=6):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), manager.NoRedirect())
    with opener.open(urllib.request.Request(url, headers={'Cache-Control':'no-cache'}), timeout=timeout) as response:
        raw = response.read(65537)
    if len(raw)>65536:
        raise ValueError('콤마 응답 크기를 확인하세요.')
    data = json.loads(raw)
    if not isinstance(data,dict) or data.get('ok') is not True:
        raise ValueError('콤마 업데이트 정보를 확인할 수 없습니다.')
    return data


def git_status(refresh=False):
    data = _get(GIT_STATUS+('?force=1' if refresh else ''), 35 if refresh else 8)
    if data.get('available') is not True or data.get('state')!='ok' or data.get('fetch_error'):
        raise ValueError('원격 브랜치 확인 실패 · 콤마 인터넷 연결을 확인하세요.')
    branch = data.get('branch')
    if (not isinstance(branch,str) or not branch or len(branch)>256 or
            branch!=data.get('remote_branch') or not branch.isprintable()):
        raise ValueError('현재 브랜치와 연결된 원격 브랜치를 확인하세요.')
    head, target = data.get('head'), data.get('target_head')
    behind, ahead = data.get('behind'), data.get('ahead')
    if (any(not isinstance(v,str) or not SHA.fullmatch(v) for v in (head,target)) or
            any(type(n) is not int or n<0 for n in (ahead,behind))):
        raise ValueError('커밋 정보를 확인할 수 없습니다.')
    if ahead or ((behind==0)!=(head==target)):
        raise ValueError('콤마에 별도 커밋이 있거나 기록이 갈라져 깃풀을 중단했습니다.')
    return dict(branch=branch, head=head, target=target, behind=behind)


def job_status(request_id):
    nonce = uuid.uuid4().hex
    data = _get(manager.COMMA_UPDATE_URL+'?nonce='+nonce)
    job = data.get('job')
    if (data.get('protocol')!='sidevision-update-v1' or data.get('nonce')!=nonce or
            not isinstance(job,dict) or job.get('request_id')!=request_id or job.get('version')!=MANUAL):
        raise ValueError('요청한 깃풀 결과와 일치하지 않습니다. 브랜치를 다시 확인하세요.')
    if job.get('state')=='running':
        return dict(state='running',phase=job.get('phase'))
    if (job.get('state')=='complete' and job.get('verified') is True and
            job.get('head')==job.get('target') and SHA.fullmatch(str(job.get('head'))) and job.get('branch')):
        return dict(state='verified',head=job['head'],branch=job['branch'])
    raise ValueError('깃풀 결과를 검증하지 못했습니다. '+str(job.get('error') or '브랜치를 다시 확인하세요.')[:240])


def require_idle(root):
    state = manager.state(root)
    if state.get('transaction') or manager.completion_pending(state) or manager.updater_running(root):
        raise ValueError('젯슨 업데이트를 마친 뒤 다시 시도하세요.')


def submit(root, expected):
    def admission():
        require_idle(root)
        manager.parked_sample()

    admission()
    current = git_status(refresh=True)
    if current!=expected or current['behind']<=0:
        raise ValueError('브랜치나 커밋이 바뀌었습니다. 다시 확인하세요.')
    admission()
    # Neither a shell command, branch nor ref from the browser reaches git.
    # Comma checks a clean tree and parked state, then performs --ff-only.
    request_id = uuid.uuid4().hex
    manager.comma_update(dict(request_id=request_id,version=MANUAL))
    return dict(request_id=request_id,state='running')


def reboot_after_pull(root, request_id, expected):
    # Comma rechecks its boot, branch, clean tree and HEAD for each receipt.
    def verified():
        require_idle(root)
        if job_status(request_id) != expected:
            raise ValueError('깃풀 완료와 대상 커밋을 다시 확인하세요.')

    verified()
    mode = manager.park_sample(allow_offroad=True)

    def stationary():
        if manager.park_sample(allow_offroad=True) != mode:
            raise ValueError('차량 상태가 변경되어 재부팅을 중단했습니다.')
        return mode

    try:
        with manager.idle_backup(root):
            gate = manager.MaintenanceGate(sample=stationary)
            gate()
            verified()
            gate()
            _exchange(COMMA_REBOOT, b'{}')
    except BlockingIOError as exc:
        raise ValueError('USB 백업을 마친 뒤 다시 시도하세요.') from exc
    return dict(reboot_requested=True)


def add_routes(app, root):
    action = None
    pending = None

    async def api(request):
        nonlocal action, pending
        def reply(data, status=200):
            return web.json_response(data,status=status,headers={'Cache-Control':'no-store'})

        try:
            if request.method=='GET':
                if not request.query:
                    return reply(await asyncio.to_thread(git_status))
                rid=request.query.get('request_id','')
                if len(request.query)!=1 or not REQUEST_ID.fullmatch(rid):
                    raise web.HTTPBadRequest()
                return reply(await asyncio.to_thread(job_status,rid))
            if not same_origin(request):
                raise web.HTTPForbidden()
            if request.query or not 0<(request.content_length or 0)<=1024:
                raise web.HTTPBadRequest()
            body=await request.json()
            if not isinstance(body,dict):
                raise web.HTTPBadRequest()
            if action is not None and not action.done():
                return reply({'error':'다른 깃풀 요청이 진행 중입니다.'},409)
            if body=={'action':'check'}:
                def run():
                    manager.parked_sample()
                    return git_status(refresh=True)
            elif set(body)=={'action','expected'} and body['action']=='pull' and isinstance(body['expected'],dict):
                def run():
                    nonlocal pending
                    expected = body['expected']
                    result = submit(Path(root), expected)
                    receipt = dict(state='verified', branch=expected['branch'], head=expected['target'])
                    pending = result['request_id'], receipt, time.monotonic() + 600
                    return result
            elif (set(body)=={'action','request_id','confirm'} and body['action']=='reboot'
                  and body['confirm']=='yes' and isinstance(body['request_id'],str)
                  and REQUEST_ID.fullmatch(body['request_id'])):
                if not pending or pending[0]!=body['request_id'] or time.monotonic()>=pending[2]:
                    return reply({'error':'이번 깃풀의 재부팅 요청이 아니거나 확인 시간이 지났습니다.'},409)
                # Consume before dispatch. Never repeat a power request on a lost response.
                rid, expected, _ = pending
                pending = None
                def run():
                    return reboot_after_pull(Path(root), rid, expected)
            else:
                raise web.HTTPBadRequest()
            action=asyncio.create_task(asyncio.to_thread(run))
            return reply(await asyncio.shield(action))
        except (json.JSONDecodeError,UnicodeError):
            return reply({'error':'응답 형식을 확인할 수 없습니다.'},400)
        except (ValueError,manager.UpdateBlocked) as exc:
            return reply({'error':str(exc)[:320]},409)
        except (OSError,TimeoutError,TypeError,KeyError):
            return reply({'error':'콤마 USB 연결 및 인터넷 상태를 확인하세요.'},503)

    app.router.add_get('/api/comma-git',api)
    app.router.add_post('/api/comma-git',api)
