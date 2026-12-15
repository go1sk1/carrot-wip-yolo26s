"""Signed viewer and perception updates with next-boot activation and model rollback.

The stable copy lives in DATA/app-updater. Only the observer uses a versioned
source tree; perception artifacts have separate hashes, staging and rollback.
"""
import argparse
import asyncio
import base64
from contextlib import contextmanager
import hashlib
import gzip
import io
import ipaddress
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import runpy
import shutil
import stat
import subprocess
import sys
import time
import types
import urllib.parse
import urllib.request
import urllib.error
import uuid

ROOT = Path('/run/carrot-data/sidevision-learning')
UNIT = 'sidevision-review-observer.service'
WORKER = 'sidevision-review-app-update.service'
PUBLIC_KEY = 'e79c8d3948950b5c911757b385d56c0aa41ebd9b2bc23e33ffd679916bdd3db0'
BASE_URL = 'https://raw.githubusercontent.com/go1sk1/carrot-wip-yolo26s/jetson-updates/'
TRANSITION_BASE_URL = 'https://raw.githubusercontent.com/go1sk1/carrot-wip-yolo26s/sidevision-updates/'
LEGACY_BASE_URL = 'https://raw.githubusercontent.com/go1sk1/carrot-jetson-yolo26s/sidevision-updates/'
# Only these two pinned origins; legacy signed cached metadata remains usable.
UPDATE_BASE_URLS = (BASE_URL, TRANSITION_BASE_URL, LEGACY_BASE_URL)
CHANNEL_URL = BASE_URL + 'updates/channel.json'
PERCEPTION_CHANNEL_URL = BASE_URL + 'updates/perception-channel.json'
MAX_BYTES = 8 << 20
VERSION = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z')
PLATFORM = {'architecture': 'aarch64', 'l4t': '36.4.7', 'python': '3.10'}
MANAGER_VERSION = '2026.12.15.mobile18'
MAINTENANCE_URL = 'http://192.168.60.1:7000/api/sidevision/maintenance'
COMPLETION_POLICY = 'comma-pull-request-jetson-reboot-v1'
BOOT_POLICY = 'install-now-activate-next-boot-v1'
LEGACY_COMPLETION_POLICY = 'comma-pull-jetson-reboot-v1'
COMMA_UPDATE_URL = 'http://192.168.60.1:7000/api/sidevision/update'


class UpdateBlocked(RuntimeError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def vehicle_signal_problem(name, row):
    """Explain the failed original fact; diagnostics never substitute a value."""
    labels = {'carState': '차량 속도', 'selfdriveState': '주행보조 상태', 'carControl': '제어 상태'}
    if not isinstance(row, dict):
        return labels[name] + ': 상태 응답 형식 오류'
    reasons = []
    if row.get('subscribed') is False:
        reasons.append('콤마 수신 항목 누락 — sidevision-review 업데이트 필요')
    elif row.get('seen') is not True:
        reasons.append('아직 수신하지 못함')
    else:
        if row.get('valid') is not True:
            reasons.append('콤마가 유효하지 않은 신호로 보고함')
        if row.get('alive') is not True:
            reasons.append('수신 중단')
        for key, label in [('receive_age_ms', '마지막 수신'), ('event_age_ms', '신호 생성')]:
            value = row.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                reasons.append(label + ' 시각 없음')
            elif not 0 <= value < 250:
                reasons.append(label + ' 경과 ' + format(value, '.1f') + 'ms')
    return labels[name] + ' (' + name + '): ' + ', '.join(reasons or ['상태를 확인할 수 없음'])


def maintenance_facts(body, nonce):
    """Require original healthy signals; missing/ambiguous fields never mean stopped."""
    if not isinstance(body, dict) or body.get('schema') != 'sidevision-maintenance-v1' or body.get('nonce') != nonce:
        raise UpdateBlocked('invalid_vehicle_state', '차량 상태 응답을 확인할 수 없습니다.')
    device = body.get('device', {})
    if not isinstance(device, dict):
        device = {}
    if device.get('is_offroad') is True and device.get('is_onroad') is False:
        return 'offroad'
    # Onroad means the vehicle runtime is active, not that it is moving.
    # Fresh original vehicle facts decide parked admission independently.
    services = body.get('services', {})
    if not isinstance(services, dict):
        raise UpdateBlocked('invalid_vehicle_state', '차량 상태 응답을 확인할 수 없습니다.')
    failures = []
    for name in ('carState', 'selfdriveState', 'carControl'):
        row = services.get(name, {})
        if not isinstance(row, dict):
            failures.append(vehicle_signal_problem(name, row))
            continue
        ages = [row.get('receive_age_ms'), row.get('event_age_ms')]
        if (any(row.get(key) is not True for key in ('seen', 'valid', 'alive')) or
                any(type(age) not in (int, float) or not math.isfinite(age) or not 0 <= age < 250 for age in ages)):
            failures.append(vehicle_signal_problem(name, row))
    if failures:
        raise UpdateBlocked('stale_vehicle_state', '차량 상태 확인 실패 — ' + '; '.join(failures))
    car = services['carState'].get('values', {})
    if not isinstance(car, dict):
        raise UpdateBlocked('invalid_vehicle_state', '차량 속도·기어 응답을 확인할 수 없습니다.')
    speed = car.get('vEgo')
    speed_known = type(speed) in (int, float) and math.isfinite(speed)
    if speed is not None and not speed_known:
        raise UpdateBlocked('invalid_vehicle_speed', '차량 속도 값이 유효하지 않습니다.')
    # Preserve the existing near-zero tolerance. A Park signal never overrides
    # positive or reverse motion reported by the same current carState event.
    if speed_known and abs(speed) >= .01:
        raise UpdateBlocked('vehicle_moving', '차량이 움직이고 있습니다. 완전히 정지해 주세요.')
    zero_speed = speed_known and abs(speed) < .01
    park = car.get('gearShifter') == 'park'
    if not zero_speed and not park:
        raise UpdateBlocked('stationary_unconfirmed', '속도 0 또는 P단 정차가 확인되지 않습니다.')
    if park and not speed_known and car.get('standstill') is not True:
        raise UpdateBlocked('stationary_unconfirmed', 'P단이지만 정지 상태를 함께 확인할 수 없습니다.')
    if car.get('gasPressed') is not False:
        raise UpdateBlocked('accelerator_pressed', '가속페달에서 발을 떼어 주세요.' if car.get('gasPressed') is True
                            else '가속페달 해제 신호를 확인할 수 없습니다.')
    for name, fields in [('selfdriveState', ('enabled', 'active')),
                         ('carControl', ('enabled', 'latActive', 'longActive'))]:
        values = services[name].get('values', {})
        for key in fields:
            flag = values.get(key) if isinstance(values, dict) else None
            if flag is not False:
                label = '주행보조' if name == 'selfdriveState' else {'enabled':'차량 제어','latActive':'조향 제어','longActive':'가감속 제어'}[key]
                detail = ' 작동 중' if flag is True else ' 해제 신호 미확인'
                raise UpdateBlocked('assistance_engaged', label + detail + ' (' + name + '.' + key + ')')
    return 'parked_gear' if park else 'stationary_speed'


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def standalone_decision(addresses, carriers, schedule, observer, observer_active, observer_age, now):
    """An absent USB transport is separate from verified vehicle Offroad data."""
    if not isinstance(addresses, list) or not addresses:
        raise UpdateBlocked('standalone_network_unknown', '젯슨의 USB 연결 상태를 확인할 수 없습니다.')
    comma_network = ipaddress.ip_network('192.168.60.0/24')
    for interface in addresses:
        if not isinstance(interface, dict) or not isinstance(interface.get('addr_info'), list):
            raise UpdateBlocked('standalone_network_unknown', '네트워크 상태 형식을 확인할 수 없습니다.')
        for address in interface['addr_info']:
            try:
                local = ipaddress.ip_address(address.get('local', ''))
            except (ValueError, AttributeError):
                raise UpdateBlocked('standalone_network_unknown', '네트워크 주소를 확인할 수 없습니다.')
            if local in comma_network and interface.get('ifname') != 'lo':
                if carriers.get(interface.get('ifname')) != 0:
                    raise UpdateBlocked('comma_link_present', '콤마 USB 연결이 남아 있습니다. 콤마 차량 상태를 확인한 뒤 다시 시도하세요.')
    if schedule is not None:
        updated = schedule.get('updated') if isinstance(schedule, dict) else None
        frames = schedule.get('frames') if isinstance(schedule, dict) else None
        if (not isinstance(schedule, dict) or schedule.get('schema') != 1 or
                type(updated) not in (int, float) or not math.isfinite(updated) or not 0 <= updated <= now + .5 or
                type(frames) is not int or frames < 0 or type(schedule.get('busy')) is not bool):
            raise UpdateBlocked('standalone_gpu_unknown', '주행 GPU 상태를 확인할 수 없습니다.')
        if schedule['busy'] or frames > 0 and now - updated < 15:
            raise UpdateBlocked('primary_gpu_active', '주행 GPU 작업이 확인되어 업데이트를 보류합니다.')
    if observer_active == 'active':
        if (not isinstance(observer, dict) or observer.get('state') not in ('starting', 'connection_waiting', 'camera_waiting') or
                type(observer_age) not in (int, float) or not math.isfinite(observer_age) or not 0 <= observer_age < 20):
            raise UpdateBlocked('standalone_video_unknown', '영상 수신 중이거나 인식 대기 상태가 최신인지 확인되지 않습니다.')
    elif observer_active not in ('inactive', 'failed'):
        raise UpdateBlocked('standalone_observer_unknown', '인식 서비스 상태를 확인할 수 없습니다.')
    return 'standalone_usb_disconnected'


def observer_snapshot(root, main_pid, proc=Path('/proc')):
    pending=[int(main_pid)];seen=set();outputs=[]
    while pending and len(seen)<64:
        pid=pending.pop()
        if pid in seen:continue
        seen.add(pid);base=proc/str(pid)
        try:
            args=[os.fsdecode(arg) for arg in (base/'cmdline').read_bytes().split(b'\0') if arg]
            if '--output' in args:
                path=Path(args[args.index('--output')+1])
                if path.parent==root/'sessions':outputs.append(plain(path/'status.json'))
            pending.extend(int(value) for value in (base/'task'/str(pid)/'children').read_text().split())
        except (OSError,ValueError,IndexError):continue
    if len(outputs)!=1:return None,None
    path=outputs[0]
    return read_json(path,65536),time.time()-path.stat().st_mtime


def standalone_sample(root=ROOT):
    try:
        network = subprocess.run(['ip', '-j', '-4', 'address', 'show'], capture_output=True, text=True, timeout=2, check=True)
        addresses = json.loads(network.stdout)
        carriers = {}
        for interface in addresses:
            name = interface.get('ifname', '')
            if not re.fullmatch(r'[A-Za-z0-9_.:-]{1,64}', name):
                raise ValueError('Invalid interface')
            try:
                carriers[name] = int((Path('/sys/class/net') / name / 'carrier').read_text().strip())
            except (OSError, ValueError):
                carriers[name] = None
        schedule_path = Path('/run/carrot-jetlink/sidevision-window.json')
        schedule = read_json(schedule_path, 4096) if schedule_path.exists() else None
        result = subprocess.run(['systemctl','show',UNIT,'-p','ActiveState','-p','MainPID'], capture_output=True, text=True, timeout=2, check=True)
        service = dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
        active=service.get('ActiveState');observer,age=(None,None)
        if active=='active':observer,age=observer_snapshot(root,service.get('MainPID','0'))
        return standalone_decision(addresses, carriers, schedule, observer, active, age, time.monotonic())
    except UpdateBlocked:
        raise
    except (OSError, ValueError, TypeError, AttributeError, subprocess.SubprocessError) as error:
        raise UpdateBlocked('standalone_probe_failed', '콤마 미연결 상태를 확인하지 못했습니다. 연결 상태와 진단 정보를 확인하세요.') from error


def maintenance_sample(connected=False, *, park_only=False):
    nonce = uuid.uuid4().hex
    request = urllib.request.Request(MAINTENANCE_URL + '?nonce=' + nonce, headers={'Cache-Control': 'no-cache'})
    start = time.monotonic()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        with opener.open(request, timeout=1) as response:
            raw = response.read(16385)
        if len(raw) > 16384 or time.monotonic() - start >= .5:
            raise UpdateBlocked('slow_vehicle_state', '차량 상태 응답이 지연됐습니다. 다시 시도해 주세요.')
        body = json.loads(raw)
        try:
            mode = maintenance_facts(body, nonce)
        except UpdateBlocked as error:
            if park_only and error.code in ('assistance_engaged','accelerator_pressed','vehicle_moving'):
                car = body['services']['carState']['values']
                if car.get('gearShifter') == 'park':
                    raise UpdateBlocked(error.code, 'P단 수신 · ' + str(error)) from error
            raise
        if park_only:
            if mode == 'offroad':
                # The native maintenance endpoint returns an empty services
                # object ONLY after checking both device flags. A failed or
                # contradictory sample cannot stand in for that response.
                if body.get('services') != {}:
                    raise UpdateBlocked('unknown_vehicle_mode','콤마 오프로드 응답과 차량 신호가 일치하지 않습니다.')
                return mode
            device = body.get('device')
            if not isinstance(device,dict) or device.get('is_onroad') is not True or device.get('is_offroad') is not False:
                raise UpdateBlocked('unknown_vehicle_mode','콤마의 주행 상태를 확인할 수 없습니다.')
            for name in ('carState','selfdriveState','carControl'):
                if body['services'][name].get('subscribed') is not True:
                    raise UpdateBlocked('park_subscription', name + ' 수신 항목을 확인할 수 없습니다.')
            car = body['services']['carState']['values']
            if mode != 'parked_gear':
                gear = {'drive':'D단','reverse':'R단','neutral':'N단'}.get(car.get('gearShifter'), '기어 미확인')
                raise UpdateBlocked('park_gear', gear + ' · 콤마에서 P단 신호를 기다립니다.')
            if car.get('standstill') is not True:
                raise UpdateBlocked('park_standstill','P단 수신 · 차량 정지 신호(standstill)를 기다립니다.')
            if car.get('canValid') is not True or car.get('canTimeout') is not False:
                raise UpdateBlocked('park_can','P단 수신 · 차량 통신(CAN)이 유효하지 않거나 응답이 끊겼습니다.')
            if car.get('vEgo') is None:
                raise UpdateBlocked('park_speed','P단 수신 · 현재 속도 신호를 기다립니다.')
        if connected and mode != 'offroad':
            car = body['services']['carState']['values']
            speed = car.get('vEgo')
            if (type(speed) not in (int, float) or not math.isfinite(speed) or abs(speed) >= .01
                    or car.get('canValid') is not True or car.get('canTimeout') is not False):
                raise UpdateBlocked('stationary_unconfirmed', '최신 차량 정차 신호가 필요합니다.')
        return mode
    except urllib.error.HTTPError as error:
        if error.code == 404:
            if connected:
                raise UpdateBlocked('comma_update_required', '콤마를 먼저 Git Pull 후 재시작해 업데이트 연동 기능을 설치하세요.') from error
            # Old comma software retains the previous Offroad-only path. Never
            # interpret an absent API as evidence that the vehicle is parked.
            try:
                offroad()
                return 'offroad_legacy'
            except Exception:
                raise UpdateBlocked('comma_update_required', '정차 중 Onroad 업데이트에는 콤마의 유지보수 상태 기능도 필요합니다.') from error
        raise UpdateBlocked('vehicle_api_error', '콤마 상태 확인 기능이 오류를 반환했습니다 (HTTP '+str(error.code)+'). 콤마 sidevision-review를 최신으로 업데이트해 주세요.') from error
    except (urllib.error.URLError, OSError) as error:
        if connected:
            raise UpdateBlocked('park_link' if park_only else 'vehicle_state_unavailable',
                                '콤마 연결과 정차 상태 확인을 기다립니다.') from error
        return standalone_sample()
    except (ValueError, TypeError, KeyError, AttributeError) as error:
        raise UpdateBlocked('vehicle_state_unavailable', '콤마 차량 상태를 읽을 수 없습니다. USB 연결을 확인하세요.') from error


def park_sample(*, allow_offroad=False):
    # connected=True excludes the standalone fallback even on a timeout.
    mode = maintenance_sample(connected=True, park_only=True)
    if mode == 'offroad' and not allow_offroad:
        raise UpdateBlocked('park_offroad','안드로이드 앱만 예약돼 있습니다. 콤마 오프로드에서는 직접 재부팅할 수 있습니다.')
    if mode not in ('parked_gear','offroad'):
        raise UpdateBlocked('stationary_unconfirmed','P단 정차와 주행보조 해제를 기다립니다.')
    return mode


def parked_sample():
    """Unattended work must not begin at a traffic light or on a lost link."""
    mode = maintenance_sample(connected=True)
    if mode not in ('offroad', 'parked_gear'):
        raise UpdateBlocked('stationary_unconfirmed', 'P단 정차와 주행보조 해제를 기다립니다.')
    return mode


class MaintenanceGate:
    def __init__(self, sample=maintenance_sample, clock=time.monotonic, sleep=time.sleep):
        self.sample, self.clock, self.sleep = sample, clock, sleep
        self.last = None

    def __call__(self):
        start = self.clock()
        # Re-establish a continuous 3-second stationary interval after a slow
        # download/staging interval. Every destructive step also re-reads facts.
        hold = self.last is None or start - self.last > 1
        try:
            while True:
                mode = self.sample()
                now = self.clock()
                if not hold or now - start >= 3:
                    self.last = now
                    return mode
                self.sleep(.2)
        except BaseException:
            self.last = None
            raise


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


def digest(data): return hashlib.sha256(data).hexdigest()


def plain(path):
    path = Path(path).absolute()
    for p in [path, *path.parents]:
        if p.is_symlink() or getattr(p, 'is_junction', lambda: False)(): raise ValueError('Unexpected linked path')
    if path.exists() and path.is_file() and path.stat().st_nlink != 1: raise ValueError('Unexpected hard links')
    return path


def durable(path, value):
    path = plain(path); data = value if isinstance(value, bytes) else canonical(value)
    pending = plain(path.with_name(path.name + '.' + uuid.uuid4().hex + '.pending'))
    with pending.open('xb') as stream:
        os.fchmod(stream.fileno(), 0o644)
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    os.replace(pending, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)


def read_json(path, limit=MAX_BYTES):
    with plain(path).open('rb') as f: data = f.read(limit + 1)
    if len(data) > limit: raise ValueError('Oversized metadata')
    return json.loads(data)


PHASES = {
    'update': [('metadata','새 버전 확인',0,5,1),
        ('download','다운로드',5,55,3),('verify','서명·파일 검증',55,60,1),
        ('admission','정차 상태 확인',60,65,3),
        ('stage','설치 파일 준비',65,85,4),('activate','인식 앱 전환',85,90,3),
        ('health','화면 재연결 확인',90,99,8),('finalize','완료 기록',99,100,1)],
    'rollback': [('admission','정차 상태 확인',0,10,3),('verify','복구 파일 검증',10,65,1),
        ('activate','이전 인식 앱 전환',65,85,3),('health','화면 재연결 확인',85,99,8),('finalize','완료 기록',99,100,1)],
    'setup': [('verify','설치 상태 확인',0,20,2),('admission','정차 상태 확인',20,30,3),
        ('backup','기존 설정 보관',30,40,1),('install','설정 파일 적용',40,85,2),
        ('service','업데이트 서비스 확인',85,99,3),('finalize','완료 기록',99,100,1)],
}


def process_identity(pid):
    """Linux start ticks, so a reused PID cannot keep old progress 'running'."""
    try:
        raw=(Path('/proc')/str(pid)/'stat').read_text()
        return raw.rsplit(')',1)[1].split()[19]
    except (OSError,IndexError,ValueError):
        return None


class Progress:
    """Completed bytes/files plus weighted stages; estimates are never deadlines."""
    def __init__(self, root, action, clock=time.monotonic):
        import fcntl
        self.lock=plain(home(root)/'progress.lock').open('a')
        try:
            os.fchmod(self.lock.fileno(),0o644)
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:
            self.lock.close();raise
        self.root,self.action,self.clock=root,action,clock
        self.phases=PHASES[action];self.started=clock();self.phase_started=self.started
        self.index=0;self.fraction=0.;self.percent=0.;self.last_emit=-math.inf
        self.durations={};self.history={};self.run_id=uuid.uuid4().hex
        self.pid=os.getpid();self.identity=process_identity(self.pid);self.boot=boot_id()
        try:
            value=read_json(home(root)/'progress-timing.json',65536).get(action,{})
            if isinstance(value,dict):self.history={k:v for k,v in value.items() if type(v) in (int,float) and math.isfinite(v) and .05<=v<=300}
        except (OSError,ValueError,TypeError,AttributeError):pass
        self.step(self.phases[0][0],force=True)

    def expected(self, phase):
        value=self.history.get(phase[0],phase[4])
        return value if type(value) in (int,float) and math.isfinite(value) and .05<=value<=300 else phase[4]

    def step(self, key, completed=0, total=None, force=False):
        now=self.clock();index=next(i for i,p in enumerate(self.phases) if p[0]==key)
        if index<self.index:raise ValueError('Progress phase moved backwards')
        if index!=self.index:
            self.durations[self.phases[self.index][0]]=max(0,now-self.phase_started)
            self.index=index;self.phase_started=now;self.fraction=0.;force=True
        fraction=0. if total is None or total<=0 else min(1.,max(0.,completed/total))
        self.fraction=max(self.fraction,fraction)
        phase=self.phases[self.index]
        self.percent=max(self.percent,min(99.,phase[2]+(phase[3]-phase[2])*self.fraction))
        if force or now-self.last_emit>=.35:
            elapsed=max(0,now-self.started);phase_elapsed=max(0,now-self.phase_started)
            basis='history' if self.history else 'initial_estimate'
            duration=self.expected(phase)
            if .1<=self.fraction<1 and phase_elapsed>=.1:
                duration=phase_elapsed/self.fraction;basis='measured_rate'
            remaining=(max(0,duration-phase_elapsed)+sum(self.expected(p) for p in self.phases[self.index+1:]))
            if phase_elapsed>duration*1.5+3 and self.fraction==0:remaining=None
            record={'schema':1,'id':self.run_id,'action':self.action,'state':'running',
                'phase':key,'label':phase[1],'percent':round(self.percent,1),'completed':completed,'total':total,
                'elapsed_s':round(elapsed,1),'remaining_s':None if remaining is None else round(remaining,1),
                'estimated_total_s':None if remaining is None else round(elapsed+remaining,1),
                'estimate_basis':basis,'started_monotonic':self.started,'updated_monotonic':now,
                'boot_id':self.boot,'pid':self.pid,'process_identity':self.identity}
            durable(home(self.root)/'progress.json',record);self.last_emit=now

    def finish(self, error=None, waiting=False, installed=False):
        try:
            now=self.clock();record=read_json(home(self.root)/'progress.json',65536)
            if record.get('id')!=self.run_id:raise RuntimeError('Progress belongs to another operation')
            elapsed=max(0,now-self.started)
            record.update(state='failed' if error else 'complete',percent=self.percent if error else 100,
                elapsed_s=round(elapsed,1),remaining_s=None if error else 0,estimated_total_s=None if error else round(elapsed,1),
                updated_monotonic=now,label='중단됨' if error else '완료',error=str(error)[:400] if error else None)
            if waiting:
                record.update(state='waiting_reboot' if installed else 'waiting_vehicle', percent=85 if installed else 60,
                              label='파일 설치 완료 · P단 정차 후 자동 재부팅 대기' if installed else '다운로드·서명 확인 완료 · 주차 대기',
                              remaining_s=None, estimated_total_s=None)
            durable(home(self.root)/'progress.json',record)
            if not error and not waiting:
                self.durations[self.phases[self.index][0]]=max(.05,now-self.phase_started)
                try:
                    try:history=read_json(home(self.root)/'progress-timing.json',65536)
                    except (OSError,ValueError):history={}
                    if not isinstance(history,dict):history={}
                    history[self.action]={k:round(min(300,max(.05,(self.history.get(k,v)+v)/2)),3) for k,v in self.durations.items()}
                    durable(home(self.root)/'progress-timing.json',history)
                except OSError:
                    # Optional timing history cannot turn a completed update
                    # into a failed installation. Do not retry another route.
                    pass
        finally:
            self.lock.close()


def progress_status(root, clock=time.monotonic):
    try:
        result=read_json(home(root)/'progress.json',65536)
        if result.get('schema')!=1:return None
        if result.get('state')=='running':
            same=(result.get('boot_id')==boot_id() and result.get('process_identity') is not None and
                  process_identity(result.get('pid'))==result['process_identity'])
            if same:
                now=clock();delta=max(0,now-result['updated_monotonic'])
                result['elapsed_s']=round(max(0,now-result['started_monotonic']),1)
                remaining=result.get('remaining_s')
                result['remaining_s']=None if remaining is None or delta>remaining+3 else round(max(0,remaining-delta),1)
                result['estimated_total_s']=None if result['remaining_s'] is None else round(result['elapsed_s']+result['remaining_s'],1)
            else:
                result.update(state='interrupted',label='작업 중단 · 상태 확인 필요',remaining_s=None,estimated_total_s=None)
        return {k:v for k,v in result.items() if k not in ('pid','process_identity','boot_id','started_monotonic','updated_monotonic')}
    except (OSError,ValueError,TypeError,KeyError):
        return None


def decode_release(data):
    if len(data) > MAX_BYTES: raise ValueError('Oversized release')
    if data.startswith(b'\x1f\x8b'):
        with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream: data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES: raise ValueError('Oversized expanded release')
    return json.loads(data)


def signed(envelope, key=PUBLIC_KEY):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    body = envelope['body']
    Ed25519PublicKey.from_public_bytes(bytes.fromhex(key)).verify(
        base64.b64decode(envelope['signature'], validate=True), canonical(body))
    return body


def code_path(name):
    p = PurePosixPath(name)
    if p.is_absolute() or any(x in ('', '.', '..') for x in name.split('/')) or '\\' in name:
        raise ValueError('Unsafe source path')
    if name in ('tools/__init__.py', 'LICENSE'): return True
    if not name.startswith('tools/sidevision/'): raise ValueError('Only Sidevision application sources are accepted')
    if p.suffix not in ('.py', '.html') and p.name != 'requirements-live.txt' and not p.name.startswith('LICENSE'):
        raise ValueError('Models, settings, recordings and binaries are excluded')
    return True


def validate_release(envelope, key=PUBLIC_KEY):
    body = signed(envelope, key)
    if body.get('schema') != 'sidevision-app-release-v1' or not VERSION.fullmatch(body.get('version', '')):
        raise ValueError('Invalid application release')
    if type(body.get('sequence')) is not int or body['sequence'] < 1 or body.get('platform') != PLATFORM:
        raise ValueError('Incompatible application release')
    if body.get('vehicle_control_enabled') is not False or type(body.get('changes_models')) is not bool:
        raise ValueError('Only observation updates are supported')
    files = body.get('files', {})
    needed = {'tools/__init__.py', 'tools/sidevision/__init__.py', 'tools/sidevision/device_setup.py',
              'tools/sidevision/live.py', 'tools/sidevision/wifi_view.py', 'tools/sidevision/wifi_view.html',
              'tools/sidevision/requirements-live.txt', 'LICENSE'}
    if not needed <= set(files) or len(files) > 200: raise ValueError('Incomplete or oversized application')
    decoded = {}; total = 0
    for name, entry in files.items():
        code_path(name); data = base64.b64decode(entry['data'], validate=True); total += len(data)
        if total > MAX_BYTES or len(data) != entry['bytes'] or digest(data) != entry['sha256']:
            raise ValueError('Source checksum/size mismatch')
        if name.endswith('.py'): compile(data, name, 'exec')
        decoded[name] = data
    if body['changes_models']:
        if body.get('resident_protocol') != 'sidevision-resident-v1' or body.get('completion_policy') != COMPLETION_POLICY:
            raise ValueError('Perception updates require resident boot completion')
        if 'tools/sidevision/perception_benchmark.py' not in decoded:
            raise ValueError('Perception benchmark is missing')
        perception_helper(files=decoded).validate_spec(body.get('perception'), checked_url)
    elif 'perception' in body:
        raise ValueError('Perception payload must declare changes_models')
    return body, decoded


def perception_helper(root=None, files=None):
    """The manager's sidecar is installed from the same verified signed release."""
    name = 'tools/sidevision/perception_updates.py'
    source = files[name] if files is not None else plain(home(root)/'perception_updates.py').read_bytes()
    module = types.ModuleType('signed_perception_updates')
    exec(compile(source, name, 'exec'), module.__dict__)
    return module


def recover_perception(root):
    if (home(root)/'perception-transaction.json').exists():
        return perception_helper(root).recover(root)
    return False


def checked_url(url):
    p = urllib.parse.urlsplit(url)
    if not url.startswith(UPDATE_BASE_URLS) or p.scheme != 'https' or p.username or p.password or p.query or p.fragment:
        raise ValueError('Unexpected update location')
    if urllib.parse.unquote(p.path) != p.path or any(x in ('.', '..') for x in p.path.split('/')): raise ValueError('Unsafe update location')
    return url


def fetch(url, limit, progress=None):
    checked_url(url)
    with urllib.request.urlopen(url, timeout=20) as response:
        checked_url(response.url)
        if progress is None:data = response.read(limit + 1)
        else:
            data=bytearray()
            while len(data)<=limit:
                chunk=response.read(min(65536,limit+1-len(data)))
                if not chunk:break
                data.extend(chunk);progress(len(data),limit)
            data=bytes(data)
    if len(data) > limit: raise ValueError('Oversized update download')
    return data


def channel(envelope, key=PUBLIC_KEY):
    body = signed(envelope, key)
    if body.get('schema') != 'sidevision-app-channel-v1': raise ValueError('Unknown update channel')
    item = body['release']; checked_url(item['url'])
    if (not VERSION.fullmatch(item.get('version', '')) or type(item.get('sequence')) is not int or item['sequence'] < 1
            or type(item.get('bytes')) is not int or not 0 < item['bytes'] <= MAX_BYTES
            or not re.fullmatch('[0-9a-f]{64}', item.get('sha256', ''))): raise ValueError('Invalid update identity')
    return body


def home(root): return plain(root / 'app-updater')
def state(root): return read_json(home(root) / 'selection.json', 65536)
def boot_id(): return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


@contextmanager
def update_lock(root, *, viewer=False):
    import fcntl
    with plain(home(root) / ('viewer-park.lock' if viewer else 'update.lock')).open('a') as f:
        os.fchmod(f.fileno(), 0o644); fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def updater_running(root):
    import fcntl
    try:
        with plain(home(root) / 'update.lock').open('rb') as f:
            try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError: return True
    except FileNotFoundError: pass
    return False


def selected(root, current_boot=None, running=None):
    value = state(root); pending = value.get('transaction')
    if pending:
        alive = updater_running(root) if running is None else running
        if pending['boot_id'] != (current_boot or boot_id()) or not alive:
            return pending['before']['active']
    return value['active']


def folder(root, version):
    if not VERSION.fullmatch(version): raise ValueError('Invalid source version')
    return plain(home(root) / 'releases' / version)


def verified_folder(root, version, key=PUBLIC_KEY):
    target = folder(root, version); metadata = read_json(target / 'release.json')
    if version == state(root)['baseline']:
        body = metadata
        if body.get('version') != version or body.get('local_baseline') is not True: raise ValueError('Invalid baseline')
        expected = body['hashes']
    else:
        body, files = validate_release(metadata, key)
        if body['version'] != version: raise ValueError('Version mismatch')
        expected = {n: digest(data) for n, data in files.items()}
    for n, value in expected.items():
        code_path(n)
        if digest(plain(target / n).read_bytes()) != value: raise ValueError('Installed source changed')
    return target, body


def check_imports(root, target):
    subprocess.run([str(root/'venv/bin/python'), '-B', '-c',
                    'import tools.sidevision.device_setup, tools.sidevision.wifi_view'],
                   cwd=target, check=True, timeout=30, capture_output=True)


def stage(root, envelope, key=PUBLIC_KEY, progress=None, files_only=False):
    body, files = validate_release(envelope, key)
    requirements = 'tools/sidevision/requirements-live.txt'
    def dependencies(data):
        return sorted(line.strip() for line in data.decode().splitlines() if line.strip() and not line.lstrip().startswith('#'))
    if dependencies(files[requirements]) != dependencies(plain(root / requirements).read_bytes()):
        raise ValueError('Python dependency changes need a separately tested installer')
    target = folder(root, body['version'])
    if target.exists():
        if read_json(target / 'release.json') != envelope: raise ValueError('Release version conflict')
        verified_folder(root, body['version'], key)
        if not files_only:
            check_imports(root, target)
        if progress:progress.step('stage',1,1,force=True)
        return body
    temporary = plain(home(root) / 'releases' / ('staging-' + uuid.uuid4().hex)); temporary.mkdir()
    for index,(n, data) in enumerate(files.items(),1):
        path = temporary / n; path.parent.mkdir(parents=True, exist_ok=True); durable(path, data)
        if progress:progress.step('stage',index,len(files)+1)
    durable(temporary / 'release.json', envelope)
    # A manual install can populate an inactive version directory at any time.
    # Run new code only on the activation path after maintenance admission.
    if not files_only:
        check_imports(root, temporary)
    temporary.rename(target)
    fd = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
    try: os.fsync(fd)
    finally: os.close(fd)
    if progress:progress.step('stage',1,1,force=True)
    return body


def command(*args): return subprocess.check_output(list(map(str, args)), text=True, stderr=subprocess.STDOUT).strip()


def offroad():
    with urllib.request.urlopen('http://192.168.60.1:7000/api/vision_test/status', timeout=4) as f:
        device = json.load(f)['device']
    if device.get('is_offroad') is not True or device.get('is_onroad') is not False:
        raise RuntimeError('정차·주행보조 해제 상태를 확인할 수 없습니다. 기존 버전을 유지합니다.')


def protected_state(root):
    return {'primary': command('systemctl', 'show', 'carrot-jetlink.service', '-p', 'MainPID', '-p', 'NRestarts', '-p', 'ActiveState'),
            'mounts': {p: command('findmnt', '-n', '-o', 'OPTIONS', '-T', p) for p in ('/', '/boot/efi')},
            'settings': {n: digest((root/n).read_bytes()) for n in ('wifi-view.json', 'cooperative-config.json', 'collection-enabled.json') if (root/n).exists()}}


def observer_process(pid, main_pid):
    """device_setup is the unit MainPID; the HTTP observer is its direct child."""
    if type(pid) is not int or type(main_pid) is not int or pid <= 0 or main_pid <= 0:
        return False
    if pid == main_pid:
        return True
    try:
        status = (Path('/proc')/str(pid)/'status').read_text()
        if len(status) > 16384:
            return False
        parent = next(line.split(':', 1)[1].strip() for line in status.splitlines() if line.startswith('PPid:'))
        if parent != str(main_pid):
            return False
        child_group = (Path('/proc')/str(pid)/'cgroup').read_text()
        main_group = (Path('/proc')/str(main_pid)/'cgroup').read_text()
        return (len(child_group) <= 16384 and child_group == main_group and
                any(line.endswith('/'+UNIT) for line in child_group.splitlines()))
    except (OSError, ValueError, StopIteration):
        return False


def restart_check(root, active, check=None, progress=None):
    check = check or MaintenanceGate()
    check(); started = time.time()
    if not active: return
    if progress:progress.step('health',force=True)
    command('systemctl', 'restart', UNIT)
    healthy_since = None
    health_pid = None
    until = time.monotonic() + 60
    while time.monotonic() < until:
        if progress:progress.step('health')
        check()
        if command('systemctl', 'is-active', UNIT) != 'active': raise RuntimeError('인식 서비스가 시작되지 않았습니다.')
        statuses = sorted((root/'sessions').glob('*/status.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        if statuses and statuses[0].stat().st_mtime >= started:
            record = read_json(statuses[0], 65536)
            try:
                port = read_json(root/'wifi-view.json', 4096)['port']
                pid = int(command('systemctl', 'show', UNIT, '-p', 'MainPID', '--value'))
                base = 'http://127.0.0.1:' + str(port)
                healthy = False
                try:
                    with urllib.request.urlopen(base+'/api/diagnostics', timeout=2) as f:
                        data = f.read(65537)
                    diagnostic = json.loads(data) if len(data) <= 65536 else {}
                    healthy = (observer_process(diagnostic.get('observer_pid'), pid) and
                               diagnostic.get('viewer_revision') == state(root)['active'])
                except urllib.error.HTTPError as error:
                    if error.code != 404: raise
                    # Pre-diagnostics releases keep their original preparation
                    # health criterion. New diagnostics distinguish a healthy
                    # viewer waiting for models from a failed app installation.
                    healthy = record.get('cooperative_prepared') is True and pid > 0
                with urllib.request.urlopen(base+'/api/frame', timeout=2) as f:
                    healthy = healthy and f.status == 200
                if healthy:
                    if healthy_since is None or pid != health_pid:
                        healthy_since = time.monotonic(); health_pid = pid
                    if progress:progress.step('health',time.monotonic()-healthy_since,2)
                    if time.monotonic() - healthy_since >= 2:
                        return
                else:
                    healthy_since = None
            except (OSError, ValueError, TypeError, KeyError):
                healthy_since = None
        time.sleep(.5)
    raise RuntimeError('새 인식 앱의 실행 버전 또는 Wi-Fi 화면 확인에 실패했습니다.')


def learning_data_preflight(root, source, target):
    """Data stays inside its application version; only the active copy moves."""
    origin = plain(folder(root, source)/'sidevision-data')
    destination = plain(folder(root, target)/'sidevision-data')
    allowed = plain(home(root)/'releases')
    if allowed not in origin.parents or allowed not in destination.parents:
        raise ValueError('Learning data move escaped application folders')
    if destination.exists():
        raise ValueError('Target application already contains learning data; preserve both copies for inspection')
    if origin.exists():
        if not origin.is_dir(): raise ValueError('Learning data is not a directory')
        for directory, folders, files in os.walk(origin, followlinks=False):
            for name in folders + files: plain(Path(directory)/name)


def move_learning_data(root, source, target, create=False):
    """An atomic directory rename preserves revisions without per-update copies."""
    origin = plain(folder(root, source)/'sidevision-data')
    destination = plain(folder(root, target)/'sidevision-data')
    if not origin.exists():
        if create and not destination.exists():
            destination.mkdir(mode=0o700)
            if os.name != 'nt': os.chown(destination, root.stat().st_uid, root.stat().st_gid)
        return {'files': 0, 'created': bool(create)}
    learning_data_preflight(root, source, target)
    identities = {}
    for directory, _, files in os.walk(origin, followlinks=False):
        for name in files:
            p = plain(Path(directory)/name); s = p.stat()
            identities[p.relative_to(origin).as_posix()] = (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_nlink)
    origin.rename(destination)
    for name, expected in identities.items():
        s = plain(destination/name).stat()
        if (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_nlink) != expected:
            raise ValueError('Learning data changed during application move')
    if os.name != 'nt':
        for parent in (origin.parent, destination.parent):
            fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
            try: os.fsync(fd)
            finally: os.close(fd)
    return {'files': len(identities), 'from': source, 'to': target, 'identity_verified': True}


def activate(root, version, sequence, restart, check=None, clock=boot_id, *, completion=None):
    """Caller holds update_lock. Durable pointer, verified rollback and boot recovery."""
    check = check or MaintenanceGate()
    before = state(root)
    if before.get('transaction'): raise RuntimeError('이전 중단 작업을 먼저 복구하세요.')
    if before['active'] == version: return before
    check()
    learning_data_preflight(root, before['active'], version)
    pending = {**before, 'active': version, 'transaction': {'before': before, 'boot_id': clock(), 'learning_data_move': True}}
    durable(home(root)/'selection.json', pending)
    try:
        move_learning_data(root, before['active'], version, create=True)
        check(); restart(); check()
    except BaseException as error:
        move_learning_data(root, version, before['active'])
        durable(home(root)/'selection.json', before)
        recovered = False
        try: check(); restart(); recovered = True
        except Exception: pass
        durable(home(root)/'last-result.json', {'state': 'rolled_back', 'error': str(error),
            'restored': before['active'], 'restarted': recovered, 'time': time.time()})
        raise
    after = {**before, 'active': version, 'previous': before['active'],
             'highest_sequence': max(before['highest_sequence'], sequence), 'completion': completion or new_completion(version)}
    durable(home(root)/'selection.json', after)
    durable(home(root)/'last-result.json', {'state': 'pending_completion', 'version': version, 'time': time.time()})
    return after


def recover(root):
    value = state(root)
    recover_perception(root)
    if value.get('transaction'):
        old = value['transaction']['before']; verified_folder(root, old['active'])
        if value['transaction'].get('learning_data_move'):
            move_learning_data(root, value['active'], old['active'])
        durable(home(root)/'selection.json', old)
        durable(home(root)/'last-result.json', {'state': 'interrupted_recovered', 'restored': old['active'], 'time': time.time()})


def check_update(root):
    # Legacy managers keep the code-only gateway. Capable managers also see the
    # learning feed, so an offline legacy device can always bootstrap first.
    candidates = [json.loads(fetch(CHANNEL_URL, 65536))]
    try: candidates.append(json.loads(fetch(PERCEPTION_CHANNEL_URL, 65536)))
    except (urllib.error.URLError, TimeoutError, OSError):
        cached = home(root)/'channel.json'
        if cached.exists(): candidates.append(read_json(cached, 65536))
    verified = [(channel(item)['release']['sequence'], item) for item in candidates]
    _, envelope = max(verified, key=lambda item: item[0]); body = channel(envelope)
    if body['release']['sequence'] < state(root)['highest_sequence']: raise ValueError('Older channel metadata rejected')
    durable(home(root)/'channel.json', envelope)
    durable(home(root)/'check.json', {'checked_at': time.time(), 'error': None})
    return body


PARK_WAIT = '설치 완료 · 다음 젯슨 부팅 때 적용'
# Display only. The singleton worker updates this from its own poll, without
# writing an SSD journal on each sample. Never use the hint for power admission.
_park_hint = None


def park_blocker(root, target, error):
    global _park_hint
    if error.code == 'park_link':
        try:
            if standalone_sample(root) == 'standalone_usb_disconnected':
                error = UpdateBlocked('park_standalone','젯슨 단독 연결 · 차량 신호가 없습니다.')
        except UpdateBlocked as reason:
            if reason.code != 'comma_link_present':
                error = reason
    _park_hint = (root, target, time.monotonic(), error.code, str(error)[:320])


def manual_update_mode(root):
    # Only called after explicit confirmation. Do not equate a missing
    # maintenance response, a stale CAN frame or zero speed in D with Park.
    try:
        return park_sample(allow_offroad=True)
    except UpdateBlocked as error:
        if error.code == 'park_link':
            if standalone_sample(root) == 'standalone_usb_disconnected':
                return 'standalone_usb_disconnected'
        raise


def confirm_manual_update(root, target):
    if park_status(root, target)['phase'] in ('notice','requested'):
        raise UpdateBlocked('update_in_progress','이미 젯슨 재부팅을 진행하고 있습니다.')
    if target['jetson']:
        queued = pending_install(root)
        if queued and queued.get('request_id') == target['jetson']:
            verified_install(root, queued)
        else:
            verified_folder(root, state(root)['active'])
    mode = manual_update_mode(root)
    start = last = time.monotonic()
    while True:
        time.sleep(.25)
        current = standalone_sample(root) if mode == 'standalone_usb_disconnected' else manual_update_mode(root)
        now = time.monotonic()
        if current != mode or now - last > 1:
            raise UpdateBlocked('vehicle_state_changed','연결 또는 차량 상태가 변경됐습니다. 다시 확인하세요.')
        last = now
        if now - start >= PARK_HOLD_S:
            break
    return mode


PARK_HOLD_S = 5
PARK_MESSAGES = {
    'waiting': 'P단 정차와 주행보조 해제를 기다립니다.',
    'usb': 'USB 백업 완료 후 재부팅 조건을 다시 확인합니다.',
    'notice': 'P단 정차 확인 중 · 5초간 유지되면 젯슨이 재부팅됩니다.',
    'requested': '젯슨 재부팅 요청 완료 · 재연결 대기 중입니다.',
    'failed': '자동 재부팅을 확인하지 못했습니다. 주차 후 직접 재부팅하세요.',
    'invalid': '설치 파일 재검증 실패 · 자동 재부팅을 보류합니다.',
}


def optional_record(path):
    try:
        return read_json(path, 4096)
    except FileNotFoundError:
        return {}


def viewer_release(envelope):
    """A viewer can reserve a parked reboot only for a publisher-signed APK."""
    from cryptography.exceptions import InvalidSignature
    try:
        body = signed(envelope)
        if (set(body) == {'schema','package','version','versionCode','bytes','sha256'}
                and body['schema'] == 'carrot-jetson-android-update-v1'
                and body['package'] == 'kr.carrot.jetsonviewer'
                and re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+', body['version'])
                and type(body['versionCode']) is int and 16 < body['versionCode'] <= 2147483647
                and type(body['bytes']) is int and 1024 <= body['bytes'] <= 16 << 20
                and re.fullmatch('[a-f0-9]{64}',body['sha256'])):
            return body
    except (InvalidSignature, KeyError, TypeError, ValueError):
        pass
    raise ValueError('Invalid signed viewer update')


def reserve_viewer(root, data):
    if not isinstance(data,dict) or set(data) != {'viewer_id','boot_id','installed','release','paused'}:
        raise ValueError('Invalid viewer request')
    app = viewer_release(data['release'])
    if (type(data['installed']) is not int or not 16 <= data['installed'] < app['versionCode']
            or type(data['paused']) is not bool):
        raise ValueError('Invalid viewer upgrade')
    # Allow a viewer to pause its own reservation while Park is still being sampled.
    with update_lock(root,viewer=True):
        device = plain(root/'sessions/viewer-installation-id').read_text(encoding='ascii')
        if not re.fullmatch('[0-9a-f]{32}', device) or data['viewer_id'] != device or data['boot_id'] != boot_id():
            raise ValueError('Different viewer or boot')
        path = home(root)/'viewer-park.json'
        prior = optional_record(path)
        if prior:
            code = viewer_release(prior['release'])['versionCode']
            if code > app['versionCode'] or (code == app['versionCode'] and
                    (prior['boot_id'] != data['boot_id'] or prior['release'] != data['release'])):
                raise ValueError('Viewer update already handled')
        if data['paused'] and (not prior or prior['release'] != data['release']):
            raise ValueError('No matching reservation')
        if data != prior:
            durable(path,data)
    return {'accepted': True, 'boot_id':data['boot_id'], 'paused':data['paused']}


def park_target(root):
    """Coalesce eligible updates. A plain download, an old boot or a paused policy cannot request power."""
    value = state(root)
    if value.get('transaction'):
        return None
    boot = boot_id()
    queued = pending_install(root)
    jetson = viewer = None
    if completion_pending(value):
        # A legacy install can already be selected but still await its first boot.
        c = value['completion']
        if (c.get('activation_policy') != BOOT_POLICY or c.get('stage') != 'awaiting_boot'
                or c.get('boot_id') != boot or c.get('version') != value['active']):
            return None
        jetson = c['request_id']
    elif queued and queued.get('boot_id') and (queued['manual'] or automatic_enabled(root)):
        jetson = queued['request_id']
    phone = optional_record(home(root)/'viewer-park.json')
    if phone.get('boot_id') == boot and phone.get('paused') is False:
        viewer = viewer_release(phone['release'])['versionCode']
    if not jetson and not viewer:
        return None
    return {'boot_id':boot,'jetson':jetson,'viewer':viewer}


def park_status(root, target):
    if not target:
        return None
    saved = optional_record(home(root)/'park-reboot.json')
    same_boot = saved.get('boot_id') == target['boot_id']
    phase = 'waiting'
    if saved.get('phase') in ('requested','failed') and (same_boot or
            target['jetson'] and saved.get('jetson') == target['jetson']):
        phase = saved['phase']
        if not same_boot or time.monotonic() - saved['at'] >= 60:
            phase = 'failed'
    elif all(saved.get(k) == v for k,v in target.items()) and saved.get('phase') in ('notice','usb','invalid'):
        if time.monotonic() - saved['at'] < 12:
            phase = saved['phase']
    result = {'phase':phase, 'message':PARK_MESSAGES[phase], 'viewer':bool(target['viewer'])}
    if target['jetson']:
        result['offroad_supported'] = True
        if phase == 'waiting':
            result['message'] = '콤마 오프로드 또는 P단 정차와 주행보조 해제를 기다립니다.'
        elif phase == 'notice' and saved.get('mode') == 'offroad':
            result.update(mode='offroad', message='콤마 오프로드 확인 중 · 5초간 유지되면 젯슨이 재부팅됩니다.')
    hint = _park_hint
    if phase == 'waiting' and hint and hint[:2] == (root, target) and 0 <= time.monotonic() - hint[2] < 12:
        manual = hint[3] in ('park_offroad','park_standalone')
        result.update(reason=hint[3], manual_available=manual, message=hint[4])
    return result


@contextmanager
def idle_backup(root):
    # The updater is a standalone DATA helper. Share the kernel lease used
    # by usb_activity.backup_window without importing any staged program.
    import fcntl
    spool = plain(root/'candidates')
    if not spool.is_dir():
        yield
        return
    path = plain(spool/'.usb-active.lock')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CREAT, 0o644)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError('Invalid backup lock')
        fcntl.flock(fd,fcntl.LOCK_SH | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def park_tick(root):
    """One reboot attempt per boot and reservation, independent of GitHub and the viewer."""
    target = park_target(root)
    if not target or park_status(root,target)['phase'] in ('requested','failed','invalid'):
        return
    path = home(root)/'park-reboot.json'
    # Only an eligible Jetson install can add Offroad to automatic power.
    # A phone-only reservation keeps its original parked-only contract.
    allow_offroad = bool(target['jetson'])
    def record(phase):
        durable(path,{**target,'phase':phase,'at':time.monotonic(),'mode':mode})
    def recheck():
        if park_sample(allow_offroad=allow_offroad) != mode:
            raise UpdateBlocked('vehicle_state_changed','콤마 상태가 바뀌어 재부팅 조건을 처음부터 다시 확인합니다.')
    try:
        mode = park_sample(allow_offroad=allow_offroad)
    except UpdateBlocked as error:
        park_blocker(root,target,error)
        return
    with update_lock(root):
        if target != park_target(root) or park_status(root,target)['phase'] in ('requested','failed'):
            return
        for filename in ('mobile-reboot.json','mobile-shutdown.json'):
            other = optional_record(root/filename)
            if other.get('boot_id') == target['boot_id'] and other.get('state') == 'requested':
                return
        if target['jetson']:
            try:
                queued = pending_install(root)
                if queued and queued.get('request_id') == target['jetson']:
                    verified_install(root,queued)
                else:
                    verified_folder(root,state(root)['active'])
            except Exception:
                record('invalid')
                return
        try:
            with idle_backup(root):
                recheck()
                record('notice')
                start = last = time.monotonic()
                while last - start < PARK_HOLD_S:
                    time.sleep(.25)
                    recheck()
                    now = time.monotonic()
                    if now - last > 1:
                        raise UpdateBlocked('slow_vehicle_state','재부팅 조건을 다시 확인합니다.')
                    last = now
                with update_lock(root,viewer=True):
                    if park_target(root) != target:
                        record('waiting')
                        return
                    # Persist first so a killed worker cannot repeat a power command.
                    record('requested')
                    if park_target(root) != target:
                        record('waiting')
                        return
                    recheck()
                    if time.monotonic() - last > 1:
                        record('waiting')
                        return
                    try:
                        subprocess.run(['systemctl','reboot'],check=True,timeout=15,capture_output=True)
                    except (OSError,subprocess.SubprocessError):
                        record('failed')
        except UpdateBlocked as error:
            record('waiting')
            park_blocker(root,target,error)
        except BlockingIOError:
            if park_status(root,target)['phase'] != 'usb':
                record('usb')


def automatic_enabled(root):
    # Owner-controlled preference; malformed or unreadable data never enables it.
    try:
        record = read_json(root/'sessions/app-auto-policy.json',4096)
        return record.get('schema') == 1 and record.get('enabled') is True
    except FileNotFoundError:
        return True
    except (OSError,ValueError,TypeError,AttributeError):
        return False


def auto_record(root, phase, message, version=None):
    record = {'phase':phase,'message':message,'version':version}
    path = home(root)/'auto-status.json'
    try:
        old = read_json(path,65536)
        if all(old.get(k)==v for k,v in record.items()):return old
    except FileNotFoundError:pass
    record['time']=time.time();durable(path,record)
    return record


def automatic_status(root):
    result={'enabled':automatic_enabled(root),'supported':True,
            'phase':'waiting','message':'인터넷 연결 시 다운로드·설치 · P단 정차와 주행보조 해제 후 자동 재부팅'}
    try:result.update(read_json(home(root)/'auto-status.json',65536))
    except FileNotFoundError:pass
    if not result['enabled']:result.update(phase='disabled',message='자동 업데이트 꺼짐')
    return result


def cached_update(root, version=None, pinned=None):
    try:
        item=channel(pinned if pinned is not None else read_json(home(root)/'channel.json',65536))['release']
        if version is not None and version!=item['version']:return None
        path=plain(home(root)/'pending-release.json.gz')
        with path.open('rb') as stream:raw=stream.read(MAX_BYTES+1)
    except FileNotFoundError:return None
    if len(raw)!=item['bytes'] or digest(raw)!=item['sha256']:return None
    envelope=decode_release(raw);body,_=validate_release(envelope)
    if (body['version']!=item['version'] or body['sequence']!=item['sequence'] or
            body['sequence']<state(root)['highest_sequence']):raise ValueError('Cached release mismatch')
    return envelope


def prepare_update(root, version, progress=None):
    # Only signed bytes are downloaded. No import, pointer or service changes.
    envelope=cached_update(root,version)
    if envelope is None:
        if progress:progress.step('metadata',force=True)
        item=check_update(root)['release']
        if version!=item['version']:raise ValueError('새 버전 정보가 바뀌었습니다. 다시 확인하세요.')
        if progress:progress.step('download',0,item['bytes'],force=True)
        callback=(lambda done,total:progress.step('download',done,total)) if progress else None
        raw=fetch(item['url'],item['bytes'],progress=callback)
        if len(raw)!=item['bytes'] or digest(raw)!=item['sha256']:raise ValueError('Download integrity mismatch')
        envelope=decode_release(raw);body,_=validate_release(envelope)
        if (body['sequence']!=item['sequence'] or body['version']!=item['version'] or
                body['sequence']<state(root)['highest_sequence']):raise ValueError('Channel/release mismatch')
        # One replaceable cache file bounds disk use; originals/releases stay.
        durable(home(root)/'pending-release.json.gz',raw)
    if progress:progress.step('verify',force=True)
    return envelope


def hold_automatic(root, sequence, version, reason):
    durable(home(root)/'auto-hold.json',{'sequence':sequence,'version':version,'reason':reason,'time':time.time()})


def new_completion(version):
    return {'schema': 1, 'request_id': uuid.uuid4().hex, 'version': version,
            'stage': 'comma_pending', 'message': '젯슨 업데이트 적용 · 정차 후 콤마 Git Pull 명령 전송 대기',
            'boot_id': boot_id(), 'time': time.time()}


def completion_pending(value):
    return bool(value.get('completion') and value['completion'].get('stage') != 'complete')


def ensure_completion(root, *, migration=False):
    """Bootstrap the signed policy even when an old manager installed this release."""
    value = state(root)
    prior = value.get('completion') or {}
    if value.get('transaction') or (prior and (not migration or prior.get('activation_policy') or
            prior.get('stage') not in ('comma_pending','waiting','reboot_notice','reboot_failed'))):
        return
    _, body = verified_folder(root, value['active'])
    if body.get('activation_policy') == BOOT_POLICY:
        # An older installer already selected this version. Only wait for the
        # resident service to catch up on boot. The independent Park monitor handles power.
        c = dict(prior or new_completion(value['active']), activation_policy=BOOT_POLICY,
                 stage='awaiting_boot', message=PARK_WAIT)
        durable(home(root)/'selection.json', {**value,'completion':c})
        return
    if not prior and body.get('completion_policy') in (COMPLETION_POLICY, LEGACY_COMPLETION_POLICY):
        durable(home(root)/'selection.json', {**value, 'completion': new_completion(value['active'])})


def comma_update(completion):
    """Submit the fixed background command once; never poll Git outcome or HEAD."""
    nonce = uuid.uuid4().hex
    payload = canonical({'nonce': nonce, 'request_id': completion['request_id'], 'version': completion['version']})
    request = urllib.request.Request(COMMA_UPDATE_URL, data=payload,
        headers={'Cache-Control': 'no-cache', 'Content-Type': 'application/json'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    try:
        try:
            response = opener.open(request, timeout=5)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                raise UpdateBlocked('comma_update_required', '콤마를 먼저 Git Pull 후 재시작해 업데이트 연동 기능을 설치하세요.') from error
            response = error
        with response:
            raw = response.read(16385)
        if len(raw) > 16384:
            raise ValueError('Oversized comma receipt')
        value = json.loads(raw)
        if not isinstance(value, dict) or value.get('protocol') != 'sidevision-update-v1' or value.get('nonce') != nonce:
            raise ValueError('Invalid comma response')
        if value.get('ok') is not True:
            raise UpdateBlocked('comma_command_rejected', str(value.get('error', '콤마 Git Pull 명령을 접수하지 못했습니다.'))[:400])
        job = value.get('job')
        if (not isinstance(job, dict) or job.get('request_id') != completion['request_id']
                or job.get('version') != completion['version']):
            raise ValueError('Invalid command acknowledgement')
        return {'request_id': completion['request_id'], 'version': completion['version'], 'sent_at': time.time()}
    except (OSError, ValueError, TypeError) as error:
        raise UpdateBlocked('comma_unavailable', '콤마 Git Pull 명령을 전송하지 못했습니다. 연결 후 재시도합니다.') from error


def observer_ready(root, version):
    """Read the new boot's live process and its selected viewer, never a timer alone."""
    try:
        port = read_json(root/'wifi-view.json', 4096)['port']
        if type(port) is not int or not 1024 <= port <= 65535:
            return False
        pid = int(command('systemctl', 'show', UNIT, '-p', 'MainPID', '--value'))
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
        with opener.open('http://127.0.0.1:'+str(port)+'/api/diagnostics', timeout=2) as response:
            raw = response.read(65537)
        if len(raw) > 65536:
            return False
        data = json.loads(raw)
        if (root/'resident-inference.json').is_file():
            resident = data.get('resident', {})
            running = resident.get('running_revision')
            if 'running_revision' not in resident:
                # Older rollback targets lack revision telemetry. Verify the
                # running service's actual source directory, never the pointer.
                worker_pid = int(command('systemctl', 'show', 'sidevision-review-inference.service', '-p', 'MainPID', '--value'))
                if worker_pid > 0 and Path(os.readlink('/proc/'+str(worker_pid)+'/cwd')) == folder(root, version):
                    running = version
            if (resident.get('enabled') is not True or running != version
                    or resident.get('restart_required') is True or resident.get('error')):
                return False
            perception = root/'models/perception-version.json'
            if perception.exists():
                expected = read_json(perception)
                if (resident.get('engine_sha256') != expected['engine_sha256']
                        or resident.get('profile_sha256') != expected['profile_sha256']):
                    return False
        return observer_process(data.get('observer_pid'), pid) and data.get('viewer_revision') == version
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError):
        return False


def rollback_failed_perception_boot(root):
    """One guarded model recovery after a failed new boot; caller holds the lock."""
    value = state(root); target = value.get('previous')
    if not target or not (root/'models/perception-version.json').is_file(): return None
    helper = perception_helper(root)
    staged = helper.rollback_stage(root, target)
    if staged is None: return None
    _, body = verified_folder(root, target)
    gate = MaintenanceGate(); gate()
    failed = value['active']
    try:
        helper.swap(root, staged, failed, target)
        result = activate(root, target, body.get('sequence', 0), lambda: None, check=gate)
        helper.settle(root, True)
    except BaseException:
        helper.recover(root)
        raise
    result['completion']['message'] = '학습 모델 실행 확인 실패 · 이전 모델 복원 후 재부팅 대기'
    result['completion']['model_rollback_from'] = failed
    result['previous'] = None  # Do not offer the failed model as the next recovery target.
    durable(home(root)/'selection.json', result)
    hold_automatic(root, value['highest_sequence'], failed, 'perception_boot_failed')
    return result['completion']


def finish_update(root, retry=False):
    """One durable step per tick. Required completion is independent of auto-update preference."""
    with update_lock(root):
        ensure_completion(root)
        value = state(root)
        c = value.get('completion')
        if not c or c['stage'] == 'complete':
            return c
        if value.get('transaction') or c['version'] != value['active']:
            raise UpdateBlocked('update_in_progress', '앱 적용 또는 복구가 끝날 때까지 기다립니다.')
        c = dict(c)
        def save(stage, message, **fields):
            c.update(stage=stage, message=message, time=time.time(), **fields)
            durable(home(root)/'selection.json', {**state(root), 'completion': c})
            return dict(c)
        current_boot = boot_id()
        if c.get('activation_policy') == BOOT_POLICY and c['boot_id'] == current_boot:
            return c
        if c['stage'] in ('awaiting_boot', 'verification_failed', 'reboot_requested', 'verifying_boot') and c['boot_id'] != current_boot:
            if not observer_ready(root, c['version']):
                started = c.get('verify_started') if c.get('verify_boot') == current_boot else time.monotonic()
                if time.monotonic()-started >= 90:
                    if c['stage'] == 'verification_failed':return c
                    if c.get('activation_policy') == BOOT_POLICY:
                        if not c.get('selected_boot'):
                            return save('verification_failed','이전 관리자에서 전환한 서비스의 실행을 확인할 수 없습니다. 재부팅 후 다시 확인하세요.')
                        return save('verification_failed','새 버전 응답 확인 실패 · 다음 부팅 때 이전 버전으로 복구합니다.',
                                    healthy_since=None, verify_started=started, verify_boot=current_boot)
                    try:
                        restored = rollback_failed_perception_boot(root)
                        if restored: return restored
                    except UpdateBlocked as error:
                        return save('verifying_boot', str(error), healthy_since=None,
                                    verify_started=started, verify_boot=current_boot)
                return save('verifying_boot', '새 부팅의 젯슨뷰어·학습 모델 응답 확인 중', healthy_since=None,
                            verify_started=started, verify_boot=current_boot)
            if c.get('healthy_boot') != current_boot or c.get('healthy_since') is None:
                return save('verifying_boot', '새 부팅의 젯슨뷰어 응답 확인 중', healthy_boot=current_boot, healthy_since=time.monotonic())
            if time.monotonic() - c['healthy_since'] < 2:
                return c
            done = save('complete', '재부팅을 완료했습니다', completed_boot_id=current_boot, error=None)
            if c.get('activation_policy') == BOOT_POLICY:
                hold_automatic(root,-1,c['version'],'complete')
                durable(home(root)/'progress.json', {'schema':1,'action':'update','state':'complete','percent':100,
                        'label':'적용 완료','remaining_s':0})
            durable(home(root)/'last-result.json', {'state':'complete', 'version':c['version'], 'time':time.time()})
            durable(home(root)/'operation.json', {'action':'update', 'state':'complete', 'time':time.time()})
            return done
        if c['stage'] == 'reboot_requested':
            if time.monotonic() - c.get('requested_monotonic', 0) < 60:
                return c
            return save('reboot_failed', '젯슨 재부팅을 확인하지 못했습니다. 정차 후 필수 작업을 다시 시도하세요.')
        if c['stage'] == 'reboot_failed' and not retry:
            return c
        if not retry and c.get('retry_boot') == current_boot and time.monotonic() < c.get('retry_after', 0):
            return c
        gate = MaintenanceGate(sample=parked_sample)
        try:
            gate()
            if not c.get('comma_command'):
                receipt = comma_update(c)
                # Persist delivery before any subsequent gate can defer the reboot.
                # Retries/restarts must not submit another Git job or wait for it.
                save('comma_pending', '콤마 Git Pull 명령 전송 완료 · 젯슨 재부팅 준비',
                     comma_command=receipt, error=None)
            gate()
            if c['stage'] != 'reboot_notice' or c.get('boot_id') != current_boot:
                return save('reboot_notice', '재부팅합니다.', boot_id=current_boot,
                            notice_monotonic=time.monotonic(), error=None)
            if time.monotonic() - c['notice_monotonic'] < 5:
                return c
            save('reboot_requested', '재부팅합니다.', requested_monotonic=time.monotonic(), error=None)
            try:
                gate()  # Recheck immediately after persistence and before the fixed power action.
            except UpdateBlocked:
                save('comma_pending', '정차·주행보조 해제 후 재부팅을 진행합니다.')
                raise
            try:
                subprocess.run(['systemctl', 'reboot'], check=True, timeout=15, capture_output=True)
            except (OSError, subprocess.SubprocessError):
                return save('reboot_failed', '젯슨 재부팅 요청이 실패했습니다. 정차 후 필수 작업을 다시 시도하세요.')
            return c
        except UpdateBlocked as error:
            return save('waiting', str(error), error=error.code, retry_boot=current_boot, retry_after=time.monotonic()+30)


def pending_install(root):
    """One persistent reservation, bound to the signed channel and installed base."""
    try:
        queued = read_json(home(root)/'queued-install.json', 131072)
    except FileNotFoundError:
        return None
    if not queued:
        return None
    item = channel(queued['channel'])['release']
    current = state(root)
    if 'boot_id' in queued and (not isinstance(queued['boot_id'],str) or not queued['boot_id'] or
            not re.fullmatch('[a-f0-9]{32}',queued.get('request_id','')) or
            not re.fullmatch('[a-f0-9]{64}',queued.get('manifest_sha256',''))):
        raise ValueError('Invalid boot reservation')
    if (queued.get('schema') != 1 or type(queued.get('manual')) is not bool or
            item['version'] != queued['version'] or item['sequence'] != queued['sequence']):
        raise ValueError('Invalid queued installation')
    if (queued['base'] != current['active'] or item['version'] == current['active']
            or item['sequence'] < current['highest_sequence'] or current.get('transaction')):
        return None
    return queued


def prepare_inactive(root, queued, envelope, progress=None):
    """Write only inactive files. A new executable is never imported here."""
    version = queued['version']
    stage(root, envelope, progress=progress, files_only=True)
    body = envelope['body']
    verified_folder(root, version)
    if (root/'resident-inference.json').is_file() and body.get('resident_protocol') != 'sidevision-resident-v1':
        raise ValueError('Incompatible resident protocol')
    slot = dict(queued, manifest_sha256=digest(canonical(envelope)))
    if body.get('changes_models'):
        models = perception_helper(root)
        spec = body['perception']
        if not models.installed(root, spec):
            # Never run a new GPU engine build alongside live inference.
            def guard():
                if spec['kind'] == 'detector' and maintenance() not in ('offroad','standalone_usb_disconnected'):
                    raise UpdateBlocked('model_build_waiting', '새 인식 엔진 준비는 시동을 끈 뒤 진행합니다.')
            maintenance = MaintenanceGate()
            guard()
            model_dir = models.stage(root, folder(root,version), spec, checked_url, guard)
            slot.update(model_stage=model_dir.name, model_receipt=digest(plain(model_dir/'receipt.json').read_bytes()))
    slot.update(boot_id=boot_id(), request_id=uuid.uuid4().hex, time=time.time())
    durable(home(root)/'queued-install.json', slot)
    return slot


def queue_update(root, version, *, manual, progress=None):
    with update_lock(root):
        current = state(root)
        if current.get('transaction') or completion_pending(current) or version == current['active']:
            raise UpdateBlocked('update_in_progress', '설치 버전과 진행 중인 작업을 먼저 확인하세요.')
        prior = pending_install(root)
        if prior and prior['manual'] and prior['version'] != version:
            raise UpdateBlocked('already_queued', '먼저 예약한 업데이트가 있습니다.')
        if prior and prior['version'] == version and prior.get('boot_id'):
            if manual and not prior['manual']:
                prior.update(manual=True,boot_id=boot_id(),time=time.time())
                durable(home(root)/'queued-install.json', prior)
            return prior
        envelope = prepare_update(root, version, progress)
        signed_channel = read_json(home(root)/'channel.json', 65536)
        item = channel(signed_channel)['release']
        if version != item['version'] or envelope['body']['sequence'] != item['sequence']:
            raise ValueError('Channel changed during download')
        if prior and item['sequence'] <= prior['sequence'] and prior['version'] != version:
            raise ValueError('Older installation cannot replace a newer reservation')
        queued = {'schema':1, 'manual':manual, 'version':version, 'sequence':item['sequence'],
                  'channel':signed_channel, 'base':current['active'], 'time':time.time()}
        try:
            return prepare_inactive(root, queued, envelope, progress)
        except UpdateBlocked:
            # Detector builds keep their maintenance gate, including on retries.
            durable(home(root)/'queued-install.json', queued)
            return queued


def wait_for_boot(root, queued):
    version = queued['version']
    if not queued['manual'] and not automatic_enabled(root):
        return auto_record(root, 'disabled', '자동 업데이트 꺼짐 · 다음 부팅 적용 보류', version)
    if not queued.get('boot_id'):
        # Also migrate the previous manager's download-only reservation offline.
        with update_lock(root):
            if pending_install(root) != queued:
                raise ValueError('Queued update changed')
            envelope = cached_update(root, version, pinned=queued['channel'])
            if envelope is None:
                raise ValueError('Queued download failed integrity check')
            try:
                queued = prepare_inactive(root, queued, envelope)
            except UpdateBlocked as error:
                return auto_record(root,'waiting_vehicle',str(error),version)
    return auto_record(root, 'waiting_reboot', PARK_WAIT, version)


def verified_install(root,queued):
    version = queued['version']
    path, body = verified_folder(root, version)
    if (body['sequence'] != queued['sequence'] or
            digest(canonical(read_json(path/'release.json'))) != queued.get('manifest_sha256')):
        raise ValueError('Installed release differs from the verified download')
    if (root/'resident-inference.json').is_file() and body.get('resident_protocol') != 'sidevision-resident-v1':
        raise ValueError('Incompatible resident protocol')
    models = perception_helper(root) if body.get('changes_models') else None
    model_dir = None
    if models and not models.installed(root, body['perception']):
        name = queued.get('model_stage','')
        if not re.fullmatch('[a-f0-9]{32}', name):
            raise ValueError('Missing staged model')
        model_dir = plain(home(root)/'perception-staging'/name)
        if digest(plain(model_dir/'receipt.json').read_bytes()) != queued['model_receipt']:
            raise ValueError('Staged model identity changed')
    return path,body,models,model_dir


def boot_guard(root):
    # Run only from the bootstrap before the service units are started. A worker
    # restart, a repeated restore or a normal update job is not a boot event.
    if (os.uname().machine != PLATFORM['architecture'] or
            '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text()):
        raise ValueError('Unsupported Jetson runtime')
    for unit in (UNIT, 'sidevision-review-inference.service', WORKER):
        status = subprocess.run(['systemctl','show',unit,'-p','ActiveState','--value'],
                                text=True, capture_output=True, timeout=3)
        if status.returncode not in (0,4) or status.stdout.strip() not in ('inactive','failed'):
            raise UpdateBlocked('services_running','이미 실행 중인 서비스는 다음 부팅까지 유지합니다.')
    if any('ro' not in command('findmnt','-n','-o','OPTIONS','-T',p).split(',') for p in ('/','/boot/efi')):
        raise ValueError('Protected filesystems must remain read-only')


def restore_unhealthy_boot(root, value):
    # No worker health tick is possible if the viewer itself failed to start.
    # A second boot without confirmation is the recovery boundary.
    c = value['completion']
    if (c.get('activation_policy') != BOOT_POLICY or c.get('stage') == 'awaiting_boot'
            or c.get('selected_boot') in (None,boot_id()) or not value.get('previous')):
        return
    boot_guard(root)
    target = value['previous']
    _, body = verified_folder(root, target)
    models = perception_helper(root) if c.get('model_swap') else None
    if models:
        staged = models.rollback_stage(root, target)
        if not staged:raise ValueError('Missing rollback snapshot')
        models.swap(root, staged, value['active'], target)
    try:
        restored = activate(root, target, body.get('sequence',0), lambda:None, check=lambda:boot_guard(root),
            completion=dict(new_completion(target), stage='complete', message='이전 버전 복구', recovered=True))
        if models:models.settle(root, True)
    except BaseException:
        recover(root)
        raise
    hold_automatic(root,value['highest_sequence'],value['active'],'boot_health_failed')
    durable(home(root)/'selection.json', {**restored,'previous':None})
    durable(home(root)/'last-result.json', {'state':'rolled_back','restored':target,'time':time.time()})
    action_error(root,'update',UpdateBlocked('boot_health_failed','새 버전 응답을 확인하지 못해 이전 버전으로 복구했습니다.'))
    durable(home(root)/'progress.json', {'schema':1,'action':'update','state':'failed','percent':0,'label':'이전 버전 복구'})


def boot_activate(root):
    """Select a fully installed release offline before either service sees it."""
    with update_lock(root):
        value = state(root)
        if value.get('transaction'):
            boot_guard(root)
            recover(root)
            return
        if completion_pending(value):
            restore_unhealthy_boot(root, value)
            return
        queued = None
        try:
            queued = pending_install(root)
            if not queued or queued.get('boot_id') == boot_id():
                return
            if 'boot_id' not in queued:
                # mobile13 wrote a verified inactive folder for manual installs
                # but no boot reservation. A bootstrap can adopt it, never an
                # automatic download, an unbuilt model or a worker restart.
                if not queued['manual'] or not folder(root,queued['version']).is_dir():
                    return
                boot_guard(root)
                envelope = cached_update(root, queued['version'], pinned=queued['channel'])
                if envelope is None:
                    raise ValueError('Legacy download failed integrity check')
                body = envelope['body']
                if body.get('changes_models') and not perception_helper(root).installed(root, body['perception']):
                    return
                queued = dict(queued, manifest_sha256=digest(canonical(envelope)),
                              boot_id=None, request_id=uuid.uuid4().hex)
            if not queued['manual'] and not automatic_enabled(root):
                return
            boot_guard(root)
            version = queued['version']
            path,body,models,model_dir = verified_install(root,queued)
            check_imports(root,path)
            boot_guard(root)
            if not queued['manual'] and not automatic_enabled(root):
                return
            # Consume before touching live data. A power cut cannot re-arm this
            # version. recover() restores both journals before service startup.
            hold_automatic(root,queued['sequence'],version,'activation_started')
            durable(home(root)/'queued-install.json', {})
            if model_dir:
                models.swap(root, model_dir, value['active'], version)
                if not models.installed(root, body['perception']):
                    raise ValueError('Perception snapshot did not verify')
            completion = {**new_completion(version), 'stage':'verifying_boot',
                          'message':'새 부팅의 뷰어와 인식 서비스 확인 중', 'boot_id':queued['boot_id'],
                          'activation_policy':BOOT_POLICY, 'request_id':queued['request_id'],
                          'selected_boot':boot_id(), 'model_swap':bool(model_dir)}
            activate(root, version, queued['sequence'], lambda:None, check=lambda:boot_guard(root),
                     completion=completion)
            if model_dir:
                models.settle(root, True)
        except UpdateBlocked:
            if not (home(root)/'perception-transaction.json').exists() and not state(root).get('transaction'):
                return
            recover(root)
            raise
        except Exception as error:
            # Failed validation keeps the working version. Do not hide a failure
            # to restore the old data: services must not start on a mixed pair.
            recover(root)
            if queued:
                hold_automatic(root,queued['sequence'],queued['version'],'boot_verification_failed')
            durable(home(root)/'queued-install.json', {})
            action_error(root,'update',error)
            durable(home(root)/'progress.json', {'schema':1,'action':'update','state':'failed',
                    'percent':0,'label':'부팅 중 업데이트 검증 실패 · 설치 상태를 확인하세요.'})


def _release_idle(paths):
    # Include CWD and open descriptors, not just executable files.
    result = subprocess.run(['fuser', '-s', *map(str, paths)], capture_output=True, timeout=10)
    return result.returncode == 1 and not result.stdout and not result.stderr


def _release_identity(path, directory=False):
    info = path.lstat()
    if (info.st_uid != os.geteuid() or info.st_mode & 0o022 or
            (not stat.S_ISDIR(info.st_mode) or path.is_mount() if directory
             else not stat.S_ISREG(info.st_mode) or info.st_nlink != 1)):
        raise ValueError('Unrecognized release entry')
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def _retire_release(path, version, highest, key):
    # Only publisher-signed application files belong to the updater. A
    # sidevision-data directory, extra file, link or changed byte vetoes removal.
    plain(path)
    parent = path.parent
    identity = _release_identity(path, True)
    retiring = parent / ('.retiring-' + version)
    manifest = path/'release.json'
    if path == retiring and re.fullmatch(r'\d{4}\.\d{2}\.\d{2}\.\d+', version) and not any(path.iterdir()):
        path.rmdir()
        return 0
    metadata = _release_identity(manifest)
    body = signed(read_json(manifest), key)
    if (body.get('schema') != 'sidevision-app-release-v1' or body.get('version') != version
            or not 0 < body['sequence'] <= highest or not 0 < len(body['files']) <= 200):
        raise ValueError('Unrecognized release identity')
    expected = body['files']
    dirs = set()
    for name in expected:
        code_path(name)
        dirs.update(Path(name).parents)
    files, folders = {}, []
    def inspect(directory):
        for entry in directory.iterdir():
            if entry == manifest: continue
            relative = entry.relative_to(path)
            if relative in dirs:
                _release_identity(entry, True)
                inspect(entry)
                folders.append(relative)
            else:
                item = expected.get(relative.as_posix())
                if not item: raise ValueError('Untracked release data')
                info = _release_identity(entry)
                if info[2] != item['bytes'] or digest(entry.read_bytes()) != item['sha256']:
                    raise ValueError('Changed release source')
                files[relative] = info
    inspect(path)
    if path != retiring and len(files) != len(expected):
        raise ValueError('Incomplete release')
    if not _release_idle([path, manifest, *(path/p for p in folders), *(path/p for p in files)]):
        raise BlockingIOError('Release in use')
    if _release_identity(path, True) != identity or _release_identity(manifest) != metadata:
        raise ValueError('Release changed during check')
    if path != retiring:
        if retiring.exists() or retiring.is_symlink(): raise BlockingIOError('Interrupted retirement')
        path.rename(retiring)
    # Keep the signed inventory until the end so a power loss can safely resume.
    for relative, info in files.items():
        entry = plain(retiring/relative)
        if _release_identity(entry) != info: raise ValueError('Release member changed')
        entry.unlink()
    for relative in folders: (retiring/relative).rmdir()
    if _release_identity(retiring/'release.json') != metadata: raise ValueError('Release manifest changed')
    (retiring/'release.json').unlink()
    retiring.rmdir()
    return metadata[2] + sum(item[2] for item in files.values())


def prune_releases(root, key=PUBLIC_KEY):
    """Run once after verified activation, including upgrades from older managers."""
    with update_lock(root):
        base = home(root)
        value = state(root)
        current, previous = value['active'], value.get('previous')
        done = value.get('completion') or {}
        if (value.get('transaction') or not previous or previous == current
                or done.get('stage') != 'complete' or done.get('version') != current
                or not done.get('completed_boot_id') or (base/'perception-transaction.json').exists()):
            return
        stamp = [current, previous, done['completed_boot_id']]
        notice = base/'release-retention.json'
        prior = optional_record(notice)
        if prior.get('selection') == stamp and prior.get('complete'): return
        # An unactivated release and its reusable offline cache must survive.
        try:
            if read_json(base/'queued-install.json', 131072): return
        except FileNotFoundError: pass
        if maintenance_sample() not in ('offroad','offroad_legacy','parked_gear','standalone_usb_disconnected'): return
        active_dir, _ = verified_folder(root, current, key)
        verified_folder(root, previous, key)
        keep = {current, previous, value['baseline']}
        releases = plain(base/'releases')
        _release_identity(releases, True)
        count = size = cache_size = deferred = preserved = 0
        if prior.get('selection') == stamp:
            count, size, cache_size = prior['removed'], prior['bytes'], prior['cache_bytes']
        cache = base/'pending-release.json.gz'
        if cache.is_file() and not cache.is_symlink():
            info = _release_identity(cache)
            if info[2] <= MAX_BYTES and decode_release(cache.read_bytes()) == read_json(active_dir/'release.json'):
                if _release_idle([cache]) and _release_identity(cache) == info:
                    cache.unlink()
                    cache_size = info[2]
                else: deferred += 1
        last = time.monotonic()
        for path in sorted(releases.iterdir()):
            version = path.name.removeprefix('.retiring-')
            if version in keep or not VERSION.fullmatch(version) or version.startswith('staging-'): continue
            if time.monotonic() - last >= 2:
                if maintenance_sample() not in ('offroad','offroad_legacy','parked_gear','standalone_usb_disconnected'):
                    deferred += 1
                    break
                last = time.monotonic()
            try:
                size += _retire_release(path, version, value['highest_sequence'], key)
                count += 1
            except (BlockingIOError, subprocess.TimeoutExpired):
                deferred += 1
            except Exception:
                # Corrupt, locally modified and unrelated directories are preserved.
                preserved += 1
        record = dict(selection=stamp, complete=not deferred, removed=count, bytes=size, cache_bytes=cache_size,
                      preserved=preserved, deferred=deferred, time=time.time())
        durable(notice, record)
        return record


def auto_tick(root):
    completion = finish_update(root)
    if completion and completion['stage'] != 'complete':
        return auto_record(root, 'completion_pending', completion['message'], completion['version'])
    if completion and completion.get('completed_boot_id'):
        try: prune_releases(root)
        except Exception as error:
            # Housekeeping cannot fail boot verification or block the next update.
            print('Release cleanup deferred:', type(error).__name__, file=sys.stderr)
    queued = pending_install(root)
    if queued is not None and (queued['manual'] or not automatic_enabled(root) or not queued.get('boot_id')):
        # An explicit one-off reservation survives viewer exit, offline operation
        # and worker restarts without enabling automatic future downloads.
        return wait_for_boot(root, queued)
    if not automatic_enabled(root):return auto_record(root,'disabled','자동 업데이트 꺼짐')
    current=state(root)
    if current.get('transaction'):
        return auto_record(root,'review_required','중단된 업데이트가 있습니다. 수동 복구가 필요합니다.')
    online_error=None
    try:
        try:last=read_json(home(root)/'auto-check.json',4096).get('time',0)
        except FileNotFoundError:last=0
        if not 0<=time.time()-last<60:
            durable(home(root)/'auto-check.json',{'time':time.time()})
            check_update(root)
        item=channel(read_json(home(root)/'channel.json',65536))['release']
    except (urllib.error.URLError,TimeoutError,OSError) as error:
        if isinstance(error,PermissionError):raise
        online_error=error
        try:item=channel(read_json(home(root)/'channel.json',65536))['release']
        except FileNotFoundError:return auto_record(root,'waiting_internet','인터넷 연결 대기 · 자동 재시도합니다.')
    if queued and item['sequence'] <= queued['sequence']:
        return wait_for_boot(root, queued)
    if item['version']==current['active']:
        return auto_record(root,'waiting_internet' if online_error else 'current',
                           '인터넷 연결 대기 · 현재 버전을 유지합니다.' if online_error else '최신 프로그램 사용 중',item['version'])
    if item['sequence']<current['highest_sequence']:raise ValueError('Older automatic release rejected')
    try:hold=read_json(home(root)/'auto-hold.json',4096)
    except FileNotFoundError:hold={}
    if item['sequence']<=hold.get('sequence',-1):
        return auto_record(root,'review_required','실패·복구한 버전의 자동 재설치를 보류합니다. 수동 재시도 또는 다음 버전을 기다립니다.',item['version'])
    auto_record(root,'downloading','업데이트 다운로드·서명 확인 중',item['version'])
    try:
        progress = Progress(root,'update')
        try:
            queued = queue_update(root,item['version'],manual=False,progress=progress)
        except Exception as error:
            progress.finish(error)
            raise
        progress.finish(waiting=True, installed=bool(queued.get('boot_id')))
    except (urllib.error.URLError,TimeoutError):
        return auto_record(root,'waiting_internet','다운로드 대기 · 인터넷 연결 후 자동 재시도합니다.',item['version'])
    except Exception as error:
        hold_automatic(root,item['sequence'],item['version'],'installation_failed')
        action_error(root,'update',error)
        return auto_record(root,'review_required','설치 실패 · 기존 버전을 유지합니다.',item['version'])
    return wait_for_boot(root, queued)


def status(root):
    value = state(root); active = selected(root)
    result = {'installed': active, 'available': False, 'version': None, 'notes': '',
              'manager_version': MANAGER_VERSION, 'activation_policy': BOOT_POLICY,
              'standalone_updates_supported': False, 'deferred_install_supported': True,
              'rollback_available': bool(value.get('previous')), 'updating': updater_running(root),
              'progress_supported': True, 'progress': progress_status(root), 'automatic': automatic_status(root)}
    result['perception_updates_supported'] = (home(root)/'perception_updates.py').is_file()
    if result['perception_updates_supported']:
        result['perception'] = perception_helper(root).status(root)
    try:
        body = channel(read_json(home(root)/'channel.json', 65536)); item = body['release']
        if item['sequence'] >= value['highest_sequence']:
            result.update(available=item['version'] != active, version=item['version'], notes=body.get('notes', '')[:1000])
    except FileNotFoundError: pass
    for file, key in [('check.json', 'check'), ('last-result.json', 'last_result'), ('operation.json', 'operation')]:
        if (home(root)/file).exists(): result[key] = read_json(home(root)/file, 65536)
    result['completion_supported'] = True
    result['completion_policy'] = COMPLETION_POLICY
    result['park_reboot_supported'] = True
    result['park_reboot'] = park_status(root,park_target(root))
    c = value.get('completion')
    result['completion'] = c
    if completion_pending(value):
        result['last_result'] = {'state':'pending_completion', 'version':c['version']}
        result['operation'] = {'action':'update', 'state':'pending_completion', 'error':c['message'], 'time':c['time']}
        result['progress'] = {**(result['progress'] or {}), 'action':'update', 'state':'pending_completion',
                              'percent':99, 'label':c['message'], 'remaining_s':None, 'estimated_total_s':None}
    elif (queued := pending_install(root)) is not None:
        paused = not queued['manual'] and not automatic_enabled(root)
        ready = bool(queued.get('boot_id'))
        phase = 'waiting_reboot' if ready else 'waiting_vehicle'
        message = ('자동 적용 보류 · 자동 업데이트를 켜거나 수동 설치를 선택하세요.' if paused else
                   PARK_WAIT if ready else '다운로드 완료 · 설치 준비 대기')
        park = result.get('park_reboot')
        if ready and not paused and park:
            if park.get('manual_available'):
                message = '다음 부팅 때 적용됩니다. 지금 적용하려면 젯슨을 직접 재부팅하세요.'
            elif park['phase'] != 'waiting' or park.get('reason'):
                message = park['message']
        result['queued'] = {'version':queued['version'], 'manual':queued['manual'], 'paused':paused, 'installed':ready}
        if not result['updating']:
            result['operation'] = {'action':'update','state':phase,'error':message,'time':queued['time']}
            result['progress'] = {'action':'update','state':phase,'label':message,'percent':85 if ready else 60}
    elif c and c['stage'] == 'complete' and result['progress'] and result['progress'].get('state') in ('complete', 'waiting_reboot'):
        result['progress'].update(state='complete', percent=100, label='완료')
    return result


def require_setup_boot(root):
    receipt = plain(root/'mobile-setup.json')
    if receipt.exists():
        record = read_json(receipt, 65536)
        if record.get('state') == 'complete' and record.get('reboot_required_at_install',True) and record.get('boot_id') == boot_id():
            raise UpdateBlocked('setup_reboot_required', '최초 설정을 마치려면 먼저 이 화면에서 젯슨을 재부팅하세요.')


def apply(root, version=None, archive=None, rollback=False, progress=None):
    if os.geteuid() != 0: raise PermissionError('관리자 업데이트 서비스가 필요합니다.')
    if os.uname().machine != PLATFORM['architecture'] or '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text():
        raise ValueError('Unsupported Jetson runtime')
    with update_lock(root):
        require_setup_boot(root)
        if completion_pending(state(root)):
            raise UpdateBlocked('completion_required', '먼저 진행 중인 업데이트를 마쳐 주세요.')
        if not rollback:
            envelope=prepare_update(root,version,progress) if archive is None else read_json(archive)
            if progress:progress.step('verify',force=True)
            body,_=validate_release(envelope)
            if body['sequence']<state(root)['highest_sequence']:raise ValueError('Use explicit rollback for an older release')
        # Update progress starts with download; rollback retains admission first.
        if progress:progress.step('admission',force=True)
        admission=MaintenanceGate()
        def gate():
            return admission()
        gate(); recover(root); original=protected_state(root)
        if any('ro' not in v.split(',') for v in original['mounts'].values()):raise ValueError('Protected filesystems must remain read-only')
        if rollback:
            if progress:progress.step('verify',force=True)
            target=state(root).get('previous')
            if not target:raise ValueError('복구할 이전 버전이 없습니다.')
            _,body=verified_folder(root,target);sequence=body.get('sequence',0)
        else:
            if progress:progress.step('stage',force=True)
            body=stage(root,envelope,progress=progress) if progress else stage(root,envelope)
            target=body['version'];sequence=body['sequence']
        model_api = perception_helper(root) if (home(root)/'perception_updates.py').is_file() else None
        model_stage = None
        if rollback and model_api:
            model_stage = model_api.rollback_stage(root, target)
        elif body.get('changes_models'):
            if model_api is None: raise ValueError('Install the perception-capable update manager first')
            def build_gate():
                mode = gate()
                if mode not in ('offroad', 'standalone_usb_disconnected'):
                    raise UpdateBlocked('model_build_waiting', '학습 모델 엔진 준비는 콤마 Offroad 또는 젯슨 단독 연결 상태에서 진행합니다.')
                return mode
            model_gate = build_gate if body['perception']['kind'] == 'detector' else gate
            if not model_api.installed(root, body['perception']):
                model_gate()
                model_stage = model_api.stage(root, folder(root, target), body['perception'], checked_url,
                    model_gate, (lambda:progress.step('stage')) if progress else None)
        if plain(root/'resident-inference.json').is_file() and body.get('resident_protocol')!='sidevision-resident-v1':
            raise UpdateBlocked('incompatible_previous_version','이전 버전은 새 모델 서비스를 지원하지 않아 복구할 수 없습니다. 현재 버전을 유지합니다.')
        active=subprocess.run(['systemctl','is-active','--quiet',UNIT]).returncode==0
        gate()
        # A crash or failed health check must never create an automatic restart loop.
        hold_automatic(root,max(sequence,state(root)['highest_sequence']),target,'rollback' if rollback else 'activation_started')
        # Consume before activation, so a crash or a rollback cannot rearm it.
        durable(home(root)/'queued-install.json', {})
        if progress:progress.step('activate',force=True)
        def restart_with_models():
            if model_stage and state(root)['active'] != target:
                model_api.recover(root)
            return restart_check(root, active, gate, progress=progress)
        try:
            if model_stage:
                gate()
                record = model_api.swap(root, model_stage, state(root)['active'], target)
                if record['cooperative_after'] is not None and 'cooperative-config.json' in original['settings']:
                    expected = json.dumps(record['cooperative_after'], sort_keys=True, ensure_ascii=True, allow_nan=False)
                    original['settings']['cooperative-config.json'] = digest(expected.encode())
            result=activate(root,target,sequence,restart_with_models,check=gate)
            if model_stage: model_api.settle(root, True)
        except BaseException:
            if model_stage:
                model_api.recover(root)
                try: restart_check(root, active, gate)
                except Exception: pass
            raise
        if progress:progress.step('finalize',force=True)
        if protected_state(root)!=original:raise RuntimeError('Protected service/settings changed independently; inspect evidence')
        if not rollback:hold_automatic(root,-1,target,'complete')
        return result


def worker_unit(root):
    return f'''[Unit]
Description=Sidevision manual application update service
RequiresMountsFor={root}
[Service]
Type=simple
User=root
ExecStart={root}/venv/bin/python -B {home(root)}/app_updater.py serve
WorkingDirectory={root}
Restart=on-failure
RestartSec=10
Nice=19
MemoryMax=256M
UMask=0022
'''


def ensure_worker(root):
    if state(root).get('transaction') and not updater_running(root):
        with update_lock(root): recover(root)
    path = plain(root/'systemd'/WORKER)
    if path.read_text() != worker_unit(root): raise ValueError('Update worker unit differs')
    runtime = Path('/run/systemd/system')/WORKER
    if runtime.is_symlink():
        if runtime.resolve() != path: raise ValueError('Unexpected worker unit')
    elif runtime.exists(): raise ValueError('Unexpected worker registration')
    else:
        command('systemctl', 'link', '--runtime', path); command('systemctl', 'daemon-reload')
    command('systemctl', 'start', '--no-block', WORKER)


def run_inference(root):
    version=selected(root);target,body=verified_folder(root,version)
    if body.get('resident_protocol')!='sidevision-resident-v1':
        raise ValueError('Selected app does not provide the resident protocol')
    os.chdir(target);sys.path.insert(0,str(target))
    from tools.sidevision.resident_inference import serve
    serve(root)


def run_observer(root):
    version = selected(root); target, _ = verified_folder(root, version)
    os.chdir(target); sys.path.insert(0, str(target))
    os.environ['PYTHONPATH'] = str(target)
    sys.argv = ['tools.sidevision.device_setup', 'observe', '--root', str(root)]
    runpy.run_module('tools.sidevision.device_setup', run_name='__main__')


async def serve(root):
    import pwd
    socket = home(root)/'control.sock'
    if socket.exists():
        if not stat.S_ISSOCK(socket.lstat().st_mode): raise ValueError('Unexpected worker socket path')
        socket.unlink()  # A stale socket owned by this singleton service, never a data file.
    task = None
    automatic_halted = False
    async def launch(action, version=None):
        nonlocal task
        if task and not task.done(): raise RuntimeError('업데이트 작업이 진행 중입니다.')
        command = [str(root/'venv/bin/python'), '-B', str(home(root)/'app_updater.py'), action]
        if version: command += ['--version', version]
        async def job():
            nonlocal automatic_halted
            log = home(root)/('automatic-latest.log' if action=='auto' else 'job-'+str(time.time_ns())+'.log')
            started = time.time()
            if action!='auto':durable(home(root)/'operation.json', {'action': action, 'state': 'running', 'time': started})
            with plain(log).open('wb' if action=='auto' else 'xb') as stream:
                process = await asyncio.create_subprocess_exec(*command, stdout=stream, stderr=stream)
                rc = await process.wait()
            if action=='auto':
                if rc:raise RuntimeError('Automatic update stopped; inspect automatic-latest.log')
                return
            if rc:
                result = read_json(home(root)/'operation.json', 65536)
                if result.get('state') == 'running':
                    durable(home(root)/'operation.json', {'action': action, 'state': 'failed',
                        'error_code': 'worker_interrupted', 'error': '업데이트 작업이 중단됐습니다. 다시 시도해 주세요.',
                        'time': time.time(), 'log': log.name})
            else:
                if action == 'update':
                    automatic_halted = False
                durable(home(root)/'operation.json', {'action': action, 'state': 'waiting_reboot' if action == 'update' else 'complete', 'time': time.time()})
        task = asyncio.create_task(job())
    async def handle(reader, writer):
        try:
            raw = await asyncio.wait_for(reader.readline(), 5)
            if len(raw) > 4096: raise ValueError('Request too large')
            request = json.loads(raw); action = request.get('action')
            if action == 'status':
                result = status(root)
                result['updating'] = bool(result['updating'] or (task and not task.done()))
            elif action == 'viewer-ready':
                result = reserve_viewer(root,request.get('data'))
            elif action in ('check', 'update', 'rollback', 'finish'):
                version = request.get('version')
                if action == 'update' and (not isinstance(version, str) or not VERSION.fullmatch(version)): raise ValueError('Invalid version')
                await launch(action, version if action == 'update' else None); result = {'accepted': True}
            else: raise ValueError('Unsupported action')
            writer.write(canonical({'ok': True, 'result': result})+b'\n')
        except Exception as error: writer.write(canonical({'ok': False, 'error': str(error)})+b'\n')
        finally:
            await writer.drain(); writer.close(); await writer.wait_closed()
    server = await asyncio.start_unix_server(handle, path=str(socket), limit=4097)
    os.chown(socket, 0, pwd.getpwnam('jetlink').pw_gid); os.chmod(socket, 0o660)
    async def periodic():
        nonlocal automatic_halted
        next_check = time.monotonic() + 15
        while True:
            await asyncio.sleep(2)
            if task and not task.done() or updater_running(root):
                continue
            if not automatic_halted and time.monotonic() >= next_check:
                await launch('auto')
                try:await task
                except Exception:
                    # A failed download must not disable a previously verified
                    # reservation or an independent Android update.
                    automatic_halted = True
                next_check = time.monotonic() + 15
            if task and not task.done():
                continue
            try:
                await asyncio.to_thread(park_tick,root)
            except BlockingIOError:
                pass
            except Exception as error:
                print('Park verification deferred:',type(error).__name__,file=sys.stderr,flush=True)
    periodic_task = asyncio.create_task(periodic())
    try:
        async with server: await server.serve_forever()
    finally: periodic_task.cancel()


def install(root, source, initial):
    """One-time opt-in for SSD users. No root/EFI mounts or primary service changes."""
    if os.geteuid() != 0: raise PermissionError('Run the installation with sudo')
    offroad(); root = plain(root)
    if read_json(root/'install-state.json').get('state') != 'complete': raise ValueError('Complete Sidevision installation required')
    if os.uname().machine != PLATFORM['architecture'] or '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text():
        raise ValueError('Unsupported Jetson runtime')
    body, _ = validate_release(read_json(initial))  # Before any device mutation.
    unit = plain(root/'systemd'/UNIT); current_unit = unit.read_bytes()
    base = home(root)
    old = plain(base/'observer.service.before').read_bytes() if base.exists() else current_unit
    expected = f'ExecStart={root}/venv/bin/python -B -m tools.sidevision.device_setup observe --root {root}'
    if expected.encode() not in old or b'User=jetlink\n' not in old: raise ValueError('Unrecognized observer unit; retained')
    new = old.decode().replace(expected, f'ExecStartPre=+{root}/venv/bin/python -B {base}/app_updater.py ensure-worker\nExecStart={root}/venv/bin/python -B {base}/app_updater.py run-observer')
    if current_unit not in (old, new.encode()): raise ValueError('Observer unit changed independently')
    if base.exists():
        if plain(base/'app_updater.py').read_bytes() != Path(source).read_bytes(): raise ValueError('Different updater already installed')
        verified_folder(root, state(root)['baseline'])
    else:
        base.mkdir(mode=0o755); (base/'releases').mkdir()
        durable(base/'app_updater.py', Path(source).read_bytes()); durable(base/'observer.service.before', old)
        baseline = base/'releases'/'baseline-installed'; baseline.mkdir()
        hashes = {}
        for p in plain(root/'tools').rglob('*'):
            if p.is_symlink(): raise ValueError('Linked baseline source')
            if not p.is_file(): continue
            name = p.relative_to(root).as_posix()
            try: code_path(name)
            except ValueError: continue
            data = p.read_bytes(); target = baseline/name; target.parent.mkdir(parents=True, exist_ok=True)
            durable(target, data); hashes[name] = digest(data)
        durable(baseline/'release.json', {'local_baseline': True, 'version': 'baseline-installed', 'hashes': hashes})
        durable(base/'selection.json', {'active': 'baseline-installed', 'baseline': 'baseline-installed', 'previous': None, 'highest_sequence': 0})
        durable(base/'update.lock', b'')
    stage(root, read_json(initial))
    durable(root/'systemd'/WORKER, worker_unit(root).encode())
    offroad(); durable(unit, new.encode()); command('systemctl', 'daemon-reload')
    try: return apply(root, archive=initial)
    except BaseException:
        # Restore the prior service definition. Original sources were never edited.
        durable(unit, current_unit); command('systemctl', 'daemon-reload')
        try: offroad(); command('systemctl', 'restart', UNIT)
        except Exception: pass
        raise


def action_error(root, action, error):
    if isinstance(error, UpdateBlocked):
        code, message = error.code, str(error)
    elif isinstance(error, (urllib.error.URLError, TimeoutError)):
        code, message = 'download_failed', '배포 서버에 연결하지 못했습니다. 인터넷 연결 후 다시 확인해 주세요.'
    elif isinstance(error, ValueError):
        code, message = 'verification_failed', '업데이트 검증에 실패했습니다. 기존 버전과 진단 기록을 보존했습니다.'
    else:
        code, message = 'application_update_failed', '인식 앱 업데이트를 완료하지 못했습니다. 업데이트 진단 기록을 확인해 주세요.'
    record = {'action': action, 'state': 'failed', 'error_code': code, 'error': message, 'time': time.time()}
    durable(home(root)/'operation.json', record)
    # Existing installed viewer versions only render check.error. Keep that
    # compatibility field precise, while the new UI uses operation.action.
    durable(home(root)/'check.json', {'checked_at': time.time(), 'action': action, 'error_code': code, 'error': message})


def main():
    p = argparse.ArgumentParser(); p.add_argument('action', choices=['install', 'check', 'status', 'update', 'rollback', 'serve', 'ensure-worker', 'run-observer', 'run-inference', 'auto', 'finish', 'recover-models', 'activate-boot'])
    p.add_argument('--root', type=Path, default=ROOT); p.add_argument('--version'); p.add_argument('--archive', type=Path)
    args = p.parse_args(); root = plain(args.root)
    if args.action == 'activate-boot':
        if os.geteuid() != 0: raise PermissionError('Boot activation requires root')
        boot_activate(root)
        return
    if args.action == 'recover-models':
        if os.geteuid() != 0: raise PermissionError('Model recovery requires root')
        with update_lock(root): recover_perception(root)
        return
    if args.action == 'run-observer': run_observer(root); return
    if args.action == 'run-inference': run_inference(root); return
    if args.action == 'ensure-worker': ensure_worker(root); return
    if args.action == 'serve': asyncio.run(serve(root)); return
    progress=None
    try:
        if args.action == 'status': result = status(root)
        elif args.action == 'check': result = check_update(root)
        elif args.action == 'auto': result = auto_tick(root)
        elif args.action == 'finish': result = finish_update(root, retry=True)
        elif args.action == 'install': result = install(root, Path(__file__), args.archive)
        elif args.action == 'update' and args.archive is None:
            progress = Progress(root,'update')
            slot = queue_update(root,args.version,manual=True,progress=progress)
            progress.finish(waiting=True, installed=bool(slot.get('boot_id')))
            result = {'state':'waiting_reboot' if slot.get('boot_id') else 'waiting_vehicle','version':args.version}
        else:
            progress=Progress(root,args.action)
            result = apply(root, args.version, args.archive, args.action == 'rollback',progress=progress)
            progress.finish()
    except Exception as error:
        if progress:
            try:progress.finish(error)
            except (OSError,ValueError,RuntimeError):pass
        if args.action in ('check', 'update', 'rollback'):
            action_error(root, args.action, error)
        elif args.action=='auto' and not isinstance(error,PermissionError):
            auto_record(root,'review_required','자동 업데이트를 중단했습니다: '+type(error).__name__+'. 수동 확인이 필요합니다.')
        raise
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__': main()
