"""Bounded private-USB model requests; no shell, arbitrary host or hot swaps."""
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

from .driving_models import MODELS, SOURCES, identity

URL = 'http://192.168.60.1:7000/api/sidevision/model'
PROTOCOL = 'sidevision-driving-model-v1'
HOST = Path('/opt/carrot-jetlink')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request(action=None, expected=None, model=None):
    nonce = uuid.uuid4().hex
    data = None
    if action is not None:
        data = json.dumps({'schema': 1, 'nonce': nonce, 'action': action, 'model': model,
                           'boot_id': expected['boot_id'], 'selected': expected['selected']}).encode()
    req = urllib.request.Request(URL + ('?nonce='+nonce if data is None else ''), data=data,
                                 headers={'Cache-Control': 'no-cache', 'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    started = time.monotonic()
    try:
        try:
            response = opener.open(req, timeout=1.5)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise ValueError('콤마 테스트 브랜치를 먼저 업데이트하세요. 주행 모델 변경 API가 필요합니다.') from error
            response = error
        with response:
            raw = response.read(16385)
        if len(raw) > 16384 or time.monotonic()-started >= 1:
            raise ValueError('콤마의 응답이 지연됐습니다. 차량 상태를 다시 확인하세요.')
        value = json.loads(raw)
        if not isinstance(value, dict) or value.get('protocol') != PROTOCOL or value.get('nonce') != nonce:
            raise ValueError('콤마 응답을 확인할 수 없습니다.')
        if value.get('ok') is not True:
            raise ValueError(value.get('error', '콤마가 요청을 거절했습니다.'))
        if action is None:
            if value.get('effective') not in MODELS or value.get('selected') not in MODELS:
                raise ValueError('지원하지 않는 모델입니다. 양쪽 소프트웨어를 업데이트하세요.')
            rows = value.get('models')
            if not isinstance(rows, list) or len(rows) != len(MODELS) or {r.get('id') for r in rows} != set(MODELS):
                raise ValueError('콤마의 모델 목록이 젯슨뷰어와 다릅니다.')
            for row in rows:
                identity(row['id'], row.get('sha256'))
            if not isinstance(value.get('boot_id'), str) or not 1 <= len(value['boot_id']) <= 64 or type(value.get('eligible')) is not bool:
                raise ValueError('콤마 상태가 완전하지 않습니다.')
        elif value.get('action') != action or value.get('boot_id') != expected['boot_id'] or value.get('selected') != model:
            raise ValueError('요청한 모델 선택을 확인하지 못했습니다. 상태를 다시 확인하세요.')
        return value
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ValueError('콤마 USB 연결을 확인하세요. 연결 불명 상태에서는 모델을 바꾸거나 재부팅하지 않습니다.') from error


def compatibility(root, host=HOST, verify_models=False):
    from . import cooperative
    config = cooperative.load_config(root, host/'current', verify_models=verify_models)
    if not config or config['sources'] != SOURCES:
        raise ValueError('검증된 주행 모델 우선 YOLO 스케줄 설정이 필요합니다.')
    runtime = (host/'current/SOURCE_COMMIT').read_text().strip()
    spec = json.loads((host/'current/openpilot/selfdrive/modeld/jetlink/jetson_model.json').read_text())
    active = next((key for key, (_, sha, commit) in MODELS.items() if sha == spec.get('sha256') and commit == runtime), None)
    if active is None:
        raise ValueError('현재 젯슨 호스트·모델 조합은 검증 목록에 없습니다.')
    # Preserve a usable return path. Never replace or delete the local CD210 profile.
    directory = host/'local-releases/cd210-fp32-boundaries-v1'
    record = json.loads((directory/'record.json').read_text())
    if (record.get('selection', {}).get('model', {}).get('sha256') != MODELS['cd210-research'][1]
            or record.get('source_commit') != MODELS['cd210-research'][2]
            or any(not (directory/name).is_file() or (directory/name).is_symlink() for name in ('model.onnx', 'host.tar.gz'))):
        raise ValueError('CD210 복귀용 원본 프로필을 확인할 수 없습니다.')
    return {'runtime_model': active, 'runtime_commit': runtime, 'yolo_schedule': 'primary_first', 'cd210_preserved': True}


def require_expected(current, expected):
    if not isinstance(expected, dict) or set(expected) != {'boot_id', 'selected'} or any(
            current.get(key) != expected[key] for key in expected):
        raise ValueError('모델 선택 또는 콤마 부팅 상태가 바뀌었습니다. 상태를 새로 확인하세요.')
    if current.get('eligible') is not True:
        raise ValueError(current.get('reason', '정차·주행보조 해제 상태가 필요합니다.'))


def reboot(root, manager, expected, *, send=request, compatible=compatibility):
    """Privileged fixed action: final comma gate precedes the two reboot requests."""
    with manager.update_lock(root):
        if manager.state(root).get('transaction'):
            raise ValueError('앱 업데이트가 끝난 뒤 적용하세요.')
        completion = manager.state(root).get('completion')
        if completion and completion.get('stage') != 'complete':
            raise ValueError('필수 콤마 Git Pull·젯슨 재부팅을 먼저 완료하세요.')
        runtime = compatible(root, verify_models=True)
        def sample():
            current = send()
            require_expected(current, expected)
            return current.get('vehicle_mode')
        gate = manager.MaintenanceGate(sample=sample)
        gate()  # Three seconds of continuously confirmed stop and disengagement.
        from . import model_recovery
        if (expected['selected'] == model_recovery.KEY and runtime
                and runtime['runtime_model'] != model_recovery.KEY and model_recovery.unmarked(HOST)):
            model_recovery.before_reboot(gate)
        record = {'state': 'requesting', 'model': expected['selected'], 'comma_boot_id': expected['boot_id'],
                  'boot_id': manager.boot_id(), 'time': time.time()}
        manager.durable(root/'model-reboot.json', record)
        gate()  # Freshly sample after the durable write; never queue a later reboot.
        # Comma checks fresh original vehicle facts and compare-and-set itself.
        send('reboot', expected, expected['selected'])
        record['state'] = 'comma_reboot_requested'
        manager.durable(root/'model-reboot.json', record)
        try:
            manager.command('systemctl', 'reboot')
        except Exception:
            manager.durable(root/'model-reboot.json', {**record, 'state': 'jetson_reboot_failed'})
            raise ValueError('콤마 재부팅을 요청했으나 젯슨 재부팅이 실패했습니다. 정차 상태에서 젯슨을 재부팅하세요.') from None
    return {'reboot_requested': True, 'model': expected['selected']}
