"""Fixed private USB endpoints for status and the Carrot Web next-boot choice."""
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import uuid

from .gpu_schedule import MODE, EXTERNAL_MODE
from .driving_models import MODELS, SCARAB, SCARAB_NAME, SCARAB_SHA256, SPRINGBOK, SPRINGBOK_SHA256, identity
from . import springbok

URL = 'http://192.168.60.1:7000/api/sidevision/model'
LIBRARY = 'http://192.168.60.1:7000/api/egpu/model'
PROTOCOL = 'sidevision-driving-model-v1'
REBOOT_PROTOCOL = 'sidevision-pending-model-reboot-v1'
HOST = Path('/opt/carrot-jetlink')
LOCAL = 'comma-internal'
CHOICES = (LOCAL, SCARAB, *MODELS)


def choices(current):
    # Backward-compatible with a comma that has not pulled the new policy yet.
    return tuple(key for key in CHOICES
                 if (key != SCARAB or current.get('scarab_sha256') == SCARAB_SHA256)
                 and (key != SPRINGBOK or current.get('springbok_sha256') == SPRINGBOK_SHA256))

CHANGED = '모델 선택 또는 콤마 부팅 상태가 바뀌었습니다. 다시 확인하세요.'
INCOMPATIBLE = '콤마와 젯슨의 주행 모델 목록이 다릅니다. 업데이트를 확인하세요.'
_SAVE = threading.Lock()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _exchange(url, data=None):
    req = urllib.request.Request(url, data=data, headers={'Cache-Control': 'no-cache'})
    if data is not None:
        req.add_header('Content-Type', 'application/json')
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    started = time.monotonic()
    try:
        try:
            response = opener.open(req, timeout=1.5)
        except urllib.error.HTTPError as error:
            with error:
                if error.code == 404:
                    raise ValueError('콤마 분산 처리 버전을 확인하세요.') from error
                if error.code == 409 and data is not None:
                    reason = json.loads(error.read(16385))
                    if isinstance(reason, dict) and isinstance(reason.get('error'), str):
                        raise ValueError(reason['error'][:160]) from error
                raise ValueError('콤마가 요청을 거절했습니다.') from error
        with response:
            raw = response.read(16385)
        if len(raw) > 16384 or time.monotonic()-started >= 1:
            raise ValueError('콤마의 응답이 지연됐습니다. 차량 상태를 다시 확인하세요.')
        value = json.loads(raw)
        if not isinstance(value, dict) or value.get('ok') is not True:
            raise ValueError('콤마 응답을 확인할 수 없습니다.')
        return value
    except (json.JSONDecodeError, UnicodeError) as error:
        raise ValueError('콤마 응답을 확인할 수 없습니다.') from error
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ValueError('콤마 USB 연결을 확인하세요.') from error


def request():
    nonce = uuid.uuid4().hex
    value = _exchange(URL + '?nonce='+nonce)
    if value.get('protocol') != PROTOCOL or value.get('nonce') != nonce:
        raise ValueError('콤마 응답을 확인할 수 없습니다.')
    effective, pending = value.get('effective'), value.get('selected')
    if (value.get('read_only') is not True or type(value.get('local_running')) is not bool
            or pending not in choices(value) or effective not in choices(value)
            or value.get('reboot_required', False) is not (pending != effective)
            or value.get('mode') != (MODE if effective in (LOCAL, SCARAB) else EXTERNAL_MODE)):
        raise ValueError('콤마 분산 처리 버전을 확인하세요.')
    if effective == SCARAB:
        if value.get('sha256') != SCARAB_SHA256:
            raise ValueError(INCOMPATIBLE)
        value['effective_name'] = SCARAB_NAME
    elif effective != LOCAL:
        value['effective_name'] = identity(effective, value.get('sha256'))['name']
    return value


def revision(status):
    # Bind the displayed choice to this boot without exposing the boot identifier.
    boot = status.get('boot_id')
    if not isinstance(boot, str) or not boot or len(boot) > 64:
        return None
    return hashlib.sha256(json.dumps([boot, status['effective'], status['selected']]).encode()).hexdigest()


def eligible(status):
    return (status.get('eligible') is True and status.get('vehicle_mode') in ('offroad', 'stationary_disengaged')
            and revision(status) is not None)


def _check_library(response, current, key, expected):
    library = response.get('library')
    if not isinstance(library, dict) or library.get('read_only') is not False or not isinstance(library.get('models'), list):
        raise ValueError(INCOMPATIBLE)
    if (library.get('selected') != expected or library.get('effective') != current['effective']
            or library.get('mode') != current['mode'] or library.get('sha256') != current.get('sha256')
            or library.get('reboot_required') is not (expected != current['effective'])):
        raise ValueError(CHANGED)
    entries = [m for m in library['models'] if isinstance(m, dict) and m.get('id') == key]
    if len(entries) != 1:
        raise ValueError(INCOMPATIBLE)
    entry = entries[0]
    if key in (LOCAL, SCARAB):
        if key == SCARAB and (key not in choices(current) or entry.get('sha256') != SCARAB_SHA256):
            raise ValueError(INCOMPATIBLE)
        if entry.get('internal') is not True or entry.get('jetson_only'):
            raise ValueError(INCOMPATIBLE)
    elif entry.get('jetson_only') is not True or entry.get('jetson_sha256') != MODELS[key][1]:
        raise ValueError(INCOMPATIBLE)


def save(key, expected):
    """Save through Carrot Web's guarded selector. Never switch or reboot a running device."""
    if key not in CHOICES or not isinstance(expected, str) or len(expected) != 64:
        raise ValueError('지원하지 않는 모델 선택입니다.')
    if not _SAVE.acquire(blocking=False):
        raise ValueError('다른 모델 선택을 저장하고 있습니다.')
    try:
        current = request()
        if revision(current) != expected or current['selected'] == key:
            raise ValueError(CHANGED)
        if not eligible(current):
            raise ValueError(current.get('reason') or '정차 후 주행보조를 해제하세요.')
        if key == SPRINGBOK and (key not in choices(current) or not springbok.ready()):
            raise ValueError('젯슨뷰어에서 Springbok 설치를 먼저 완료하세요.')
        _check_library(_exchange(LIBRARY), current, key, current['selected'])
        # select_guarded on comma rechecks fresh vehicle state under the catalog lock.
        data = json.dumps({'action': 'select', 'model': key}).encode()
        saved = _exchange(LIBRARY+'/library', data)
        _check_library(saved, current, key, key)
        after = request()
        if revision(after) != revision({**current, 'selected': key}):
            raise ValueError(CHANGED)
        return after
    finally:
        _SAVE.release()


def pending(current, key, expected):
    if (revision(current) != expected or key != current['selected'] or key == current['effective']
            or current.get('reboot_required') is not True):
        raise ValueError(CHANGED)
    if current.get('reboot_protocol') != REBOOT_PROTOCOL:
        raise ValueError('콤마를 업데이트하고 다시 시작하세요.')
    if current.get('reboot_requested') is not False:
        raise ValueError('콤마 재부팅을 이미 요청했습니다. 다시 연결될 때까지 기다리세요.')
    if not eligible(current) or not current.get('reboot_ticket'):
        raise ValueError(current.get('reason') or '콤마 연결과 정차·주행보조 해제 상태를 확인하세요.')
    return current


def request_pair(manager, key, expected, started):
    """Sample comma throughout the hold. Never wait for a moving vehicle to stop."""
    if key == SPRINGBOK and not springbok.ready():
        raise ValueError('Springbok 설치와 젯슨 업데이트 상태를 확인하세요.')
    current = pending(request(), key, expected)
    last = time.monotonic()
    _check_library(_exchange(LIBRARY), current, key, key)

    def sample():
        nonlocal last
        value = pending(request(), key, expected)
        now = time.monotonic()
        if not 0 <= now-started < 8 or now-last >= 1 or value['vehicle_mode'] != current['vehicle_mode']:
            raise ValueError('연결 또는 차량 상태가 변경됐습니다. 정차 상태를 다시 확인하세요.')
        last = now
        return value

    final = manager.MaintenanceGate(sample=sample)()
    nonce = uuid.uuid4().hex
    data = json.dumps({'protocol': REBOOT_PROTOCOL, 'model': key, 'ticket': final['reboot_ticket'], 'nonce': nonce}).encode()
    # No retry. A lost reply may mean that comma has already started rebooting.
    reply = _exchange(URL+'/reboot', data)
    if (reply.get('protocol') != REBOOT_PROTOCOL or reply.get('nonce') != nonce
            or reply.get('boot_id') != current['boot_id'] or reply.get('selected') != key
            or reply.get('reboot_requested') is not True):
        raise ValueError('콤마의 재부팅 응답을 확인할 수 없습니다. 두 기기 상태를 확인하세요.')
