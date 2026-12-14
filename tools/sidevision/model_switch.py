"""Bounded private-USB model requests; no shell, arbitrary host or hot swaps."""
import json
from pathlib import Path
import time
import urllib.error
import urllib.request
import uuid

from .gpu_schedule import MODE, EXTERNAL_MODE
from .driving_models import MODELS, identity

URL = 'http://192.168.60.1:7000/api/sidevision/model'
PROTOCOL = 'sidevision-driving-model-v1'
HOST = Path('/opt/carrot-jetlink')


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request():
    nonce = uuid.uuid4().hex
    req = urllib.request.Request(URL + '?nonce='+nonce, headers={'Cache-Control': 'no-cache'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    started = time.monotonic()
    try:
        try:
            response = opener.open(req, timeout=1.5)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise ValueError('콤마 분산 처리 버전을 확인하세요.') from error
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
        effective, pending = value.get('effective'), value.get('selected')
        if (value.get('read_only') is not True or type(value.get('local_running')) is not bool
                or not isinstance(pending, str) or pending not in (*MODELS, 'comma-internal')
                or not isinstance(effective, str) or effective not in (*MODELS, 'comma-internal')
                or value.get('reboot_required', False) is not (pending != effective)
                or value.get('mode') != (MODE if effective == 'comma-internal' else EXTERNAL_MODE)):
            raise ValueError('콤마 분산 처리 버전을 확인하세요.')
        if effective != 'comma-internal':
            value['effective_name'] = identity(effective, value.get('sha256'))['name']
        return value
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise ValueError('콤마 USB 연결을 확인하세요.') from error
