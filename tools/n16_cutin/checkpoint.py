"""Paired, operator-pinned recovery. No commit name, path, or command comes from the browser."""
from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import time

from .wire import dumps, mac, read_key, verify

COMMA = Path('/data/n16-cutin')
PARAMS = Path('/data/params/d')
REPO = Path('/data/openpilot')
RUNTIME = Path('/run/n16-cutin')
BRANCH = 'refs/heads/carrot-wip-hybrid'
HEX = re.compile('[a-f0-9]{40}')
ID = re.compile('[0-9]{8}-[0-9]{6}-[a-f0-9]{8}')
DOMAIN = b'carrot-pair-restore-v1\0'


def digest(path):
  h = hashlib.sha256()
  with path.open('rb') as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
      h.update(chunk)
  return h.hexdigest()


def store(path, value):
  temp = path.with_name('.' + path.name + '.' + secrets.token_hex(8))
  try:
    with temp.open('xb') as f:
      f.write(dumps(value))
      f.flush()
      os.fsync(f.fileno())
    os.replace(temp, path)
    if os.name == 'nt':
      return
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
      os.fsync(fd)
    finally:
      os.close(fd)
  finally:
    temp.unlink(missing_ok=True)


def plain(path):
  if not path.is_file() or path.resolve() != path:
    raise ValueError('복구 파일 경로를 확인해 주세요.')
  return path


def pinned(root):
  try:
    pin = json.loads(plain(root / 'checkpoint.json').read_bytes())
    if (isinstance(pin, dict) and ID.fullmatch(pin['id']) and HEX.fullmatch(pin['comma']) and HEX.fullmatch(pin['jetson'])
        and type(pin['saved']) is int and re.fullmatch(r'[0-9.]{8,40}', pin['version'])
        and all(re.fullmatch('[a-f0-9]{64}', pin[k]) for k in ('comma_hash', 'jetson_hash'))):
      return pin
  except (OSError, TypeError, KeyError, ValueError):
    pass
  return None


def record(root, pin, device):
  if not pin or pin != pinned(root):
    raise ValueError('저장 지점이 변경됐습니다. 화면을 새로 열어 주세요.')
  directory = root / 'checkpoints' / pin['id']
  path = plain(directory / 'state.json')
  if not hmac.compare_digest(digest(path), pin[device + '_hash']):
    raise ValueError('저장 기록의 무결성 확인 실패')
  state = json.loads(path.read_bytes())
  if state['source'] != pin[device] or state['device'] != device or state['id'] != pin['id']:
    raise ValueError('두 기기의 저장 기록이 다릅니다.')
  return directory, state


def git(*args, stdin=None, repo=None):
  return subprocess.run(['git', '--no-optional-locks', '-c', 'maintenance.auto=false', '-c', 'gc.auto=0', *args],
                        cwd=repo or REPO, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        timeout=40, check=True).stdout.decode().strip()


def clean_head():
  if git('symbolic-ref', 'HEAD') != BRANCH or git('status', '--porcelain', '-uno'):
    raise ValueError('콤마의 브랜치 또는 수정된 파일을 먼저 확인해 주세요.')
  # --no-optional-locks status does not persist refreshed timestamps.
  git('update-index', '-q', '--refresh')
  return git('rev-parse', 'HEAD')


def checkout(previous, target, guard):
  # Two-tree checkout refuses untracked collisions. Never clean, force, reset,
  # or discard local changes. The ref update is compare-and-swap.
  if clean_head() != previous or not HEX.fullmatch(target):
    raise ValueError('복구 도중 콤마 코드가 변경됐습니다.')
  if previous == target:
    return
  git('read-tree', '--dry-run', '-m', '-u', previous, target)
  guard()
  git('read-tree', '-m', '-u', previous, target)
  try:
    git('update-ref', '-m', 'restore verified viewer checkpoint', BRANCH, target, previous)
  except Exception:
    git('read-tree', '-m', '-u', target, previous)
    raise
  if clean_head() != target:
    raise ValueError('콤마 복구 결과 확인 실패')


def check_ignition():
  from openpilot.cereal import log, messaging
  sm = messaging.SubMaster(['pandaStates', 'deviceState'], poll='pandaStates')
  until = time.monotonic() + 4
  since = None
  while time.monotonic() < until:
    sm.update(200)
    if not sm.updated['pandaStates'] or not sm.valid['pandaStates'] or not len(sm['pandaStates']):
      since = None
      continue
    if any(p.ignitionLine or p.ignitionCan or p.pandaType == log.PandaState.PandaType.unknown for p in sm['pandaStates']):
      raise ValueError('시동 상태를 확인해 주세요.')
    now = time.monotonic()
    if since is None:
      since = now
    if sm.seen['deviceState'] and sm.valid['deviceState'] and sm['deviceState'].started:
      raise ValueError('콤마가 주행 상태입니다.')
    if (now - since >= .5 and sm.valid['deviceState'] and sm.seen['deviceState'] and
        0 <= now - sm.logMonoTime['deviceState'] * 1e-9 < 3 and
        0 <= now - sm.logMonoTime['pandaStates'] * 1e-9 < .4):
      return
  raise ValueError('시동 및 콤마 상태 확인 시간 초과')


def parked_comma(relay):
  def param(key):
    return (PARAMS / key).read_bytes()
  if (not relay.parked() or param('IsOffroad') != b'1' or param('IsOnroad') != b'0'
      or param('IsEngaged') != b'0' or param('UpdaterState') != b'idle'
      or Path('/dev/shm/n16-cutin-preview-until').exists()):
    raise ValueError('시동과 주행보조를 끄고 콤마 업데이트 종료 후 다시 시도해 주세요.')
  check_ignition()


def local_restore(relay, request):
  from openpilot.common.repo_update import repo_lock
  with repo_lock():
    return restore_locked(relay, request)


def restore_locked(relay, request):
  action = request['action']
  pin = pinned(COMMA)
  if not pin or request.get('pin') != pin:
    raise ValueError('콤마 저장 지점 불일치')
  token = request['token']
  if not re.fullmatch('[a-f0-9]{32}', token):
    raise ValueError('복구 번호 확인 실패')
  guard = lambda: parked_comma(relay)
  if action not in ('prepare', 'commit', 'abort', 'finish'):
    raise ValueError('지원하지 않는 복구 명령입니다.')
  guard()
  folder, state = record(COMMA, pin, 'comma')
  head, target = clean_head(), state['source']
  receipt = COMMA / 'restore-job.json'
  if action == 'prepare':
    if head != (PARAMS / 'GitCommit').read_text().strip():
      raise ValueError('콤마에 재부팅 대기 중인 코드가 있습니다.')
    pack = plain(folder / 'source.pack')
    if digest(pack) != state['pack_sha256']:
      raise ValueError('콤마 소스 백업 해시 불일치')
    try:
      git('cat-file', '-e', target + '^{commit}')
    except subprocess.CalledProcessError:
      with pack.open('rb') as f:
        git('index-pack', '--stdin', stdin=f)
    if git('rev-parse', target + '^{tree}') != state['tree']:
      raise ValueError('콤마 저장 소스 트리 불일치')
    if head != target:
      git('read-tree', '--dry-run', '-m', '-u', head, target)
    guard()
    git('update-ref', 'refs/n16-recovery/' + token, head)
    store(receipt, {'id': pin['id'], 'session': relay.session, 'token': token, 'previous': head,
                    'state': 'prepared', 'expires': time.monotonic() + 120})
  else:
    job = json.loads(plain(receipt).read_bytes())
    if (job['id'] != pin['id'] or job['session'] != relay.session or job['token'] != token
        or time.monotonic() >= job['expires']):
      raise ValueError('복구 요청이 만료됐습니다.')
    old = job['previous']
    if action == 'commit' and job['state'] in ('prepared', 'committed'):
      if head != target:
        checkout(old, target, guard)
      job['state'] = 'committed'
    elif action == 'abort' and job['state'] in ('prepared', 'committed', 'cancelled'):
      if head != old:
        checkout(target, old, guard)
      job['state'] = 'cancelled'
    elif action == 'finish' and head == target and job['state'] == 'committed':
      guard()
      job['state'] = 'reboot'
    else:
      raise ValueError('복구 순서 확인 실패')
    store(receipt, job)
  return {'head': clean_head(), 'id': pin['id'], 'state': json.loads(receipt.read_bytes())['state']}


def handle(relay, raw, signature):
  if not verify(relay.key, DOMAIN + raw, signature):
    raise ValueError('Invalid recovery signature')
  q = json.loads(raw)
  if (not isinstance(q, dict) or q.get('session') != relay.session or type(q.get('at')) is not int or
      not 0 <= relay.clock_ns() - q['at'] < 3_000_000_000 or not isinstance(q.get('nonce'), str)
      or not re.fullmatch('[a-f0-9]{32}', q['nonce'])):
    raise ValueError('Expired recovery request')
  with relay.lock:
    if q['at'] <= getattr(relay, 'last_recovery', 0):
      raise ValueError('Repeated recovery request')
    relay.last_recovery = q['at']
  try:
    answer = local_restore(relay, q)
  except (ValueError, OSError, KeyError, RuntimeError, subprocess.SubprocessError, TypeError) as exc:
    answer = {'error': str(exc)[:150] if isinstance(exc, ValueError) else '콤마 복구 검증 실패 · 변경 파일과 저장소 잠금 확인'}
  payload = dumps(dict(answer, nonce=q['nonce']))
  return payload, mac(relay.key, DOMAIN + payload), answer.get('state') == 'reboot'


def reboot_after_reply(relay):
  from openpilot.common.params import Params
  parked_comma(relay)
  Params().put_bool('DoReboot', True)


def peer(root, pin, token, action):
  link = json.loads((RUNTIME / 'link.json').read_bytes())
  if not (link.get('connected') and link.get('parked') and 0 <= time.monotonic() - link['updated'] < .5 and link.get('checkpoint_id') == pin['id']):
    raise ValueError('연결된 콤마의 저장 지점을 확인해 주세요.')
  secret = read_key(root / 'link.key')
  nonce = secrets.token_hex(16)
  raw = dumps(dict(session=link['session'], at=link['peer_ns'], nonce=nonce, pin=pin, token=token, action=action))
  conn = http.client.HTTPConnection('192.168.60.1', 7018, timeout=48)
  try:
    conn.request('POST', '/n16-cutin/checkpoint', raw, {'X-N16-MAC': mac(secret, DOMAIN + raw)})
    response = conn.getresponse()
    data = response.read(4097)
    if response.status != 200 or len(data) > 4096 or not verify(secret, DOMAIN + data, response.getheader('X-N16-MAC')):
      raise ValueError('콤마 복구 응답 검증 실패')
    result = json.loads(data)
    if result.get('nonce') != nonce or result.get('id') != pin['id'] or not result.get('head'):
      raise ValueError(result.get('error') or '다른 복구 요청의 응답입니다.')
    return result
  finally:
    conn.close()


def destination(root, pin):
  from . import update
  folder, state = record(root, pin, 'jetson')
  target = root / 'releases' / pin['jetson'][:12]
  source = folder / 'source'
  manifest = json.loads(plain(source / 'manifest.json').read_bytes())
  if (manifest.get('source_commit') != pin['jetson'] or manifest.get('component_version') != pin['version']
      or digest(source / 'manifest.json') != state['files']['source/manifest.json']
      or digest(plain(root / 'models/cutin-384x256.plan')) != manifest['engine_sha256']):
    raise ValueError('젯슨 복구본 또는 엔진이 일치하지 않습니다.')
  update.verify_release(source, manifest)
  if not target.exists():
    import shutil
    stage = target.with_name('.recovery-' + secrets.token_hex(8))
    stage.mkdir(mode=0o700)
    try:
      for name in ('manifest.json', *manifest['files']):
        (stage / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(plain(source / name), stage / name)
      update.verify_release(stage, manifest)
      stage.rename(target)
    finally:
      if stage.is_dir() and stage.resolve() == stage:
        shutil.rmtree(stage)
  if digest(plain(target / 'manifest.json')) != digest(source / 'manifest.json'):
    raise ValueError('젯슨 설치 기록이 변경됐습니다.')
  update.verify_release(target, manifest)
  return target


def restore(root, expected):
  from . import update
  if root.resolve(strict=True) != update.ROOT:
    raise ValueError('Unexpected restore directory')
  update.stable_parked()
  pin = pinned(root)
  if not pin or pin['id'] != expected:
    raise ValueError('저장 지점이 달라졌습니다.')
  target = destination(root, pin)
  current = (root / 'current').resolve(strict=True)
  update.verify_release(current, update.installed(root))
  if current.parent != root / 'releases':
    raise ValueError('Unexpected previous release')
  token = secrets.token_hex(16)
  update.job_state(root, 'running', 'rollback', checkpoint=expected)
  prev = peer(root, pin, token, 'prepare')
  if prev.get('state') != 'prepared' or not HEX.fullmatch(prev.get('head', '')):
    raise ValueError('콤마 복구 준비 확인 실패')
  update.stable_parked()
  if pin != pinned(root):
    raise ValueError('저장 지점이 변경됐습니다.')
  journal = root / 'restore-job.json'
  old_session = json.loads((RUNTIME / 'link.json').read_bytes())['session']
  note = dict(checkpoint=pin, token=token, previous=current.name, comma_before=prev['head'])
  store(journal, dict(note, state='prepared'))
  config = update.read(root / 'update-config.json', {'enabled': update.automatic(root)})
  store(root / 'update-config.json', {'enabled': False})
  try:
    update.parked()
    applied = peer(root, pin, token, 'commit')
    if applied['head'] != pin['comma'] or applied['state'] != 'committed':
      raise ValueError('콤마 커밋 확인 실패')
    update.parked()
    update.switch(root, target)
    if update.installed(root).get('source_commit') != pin['jetson']:
      raise ValueError('젯슨 복구 확인 실패')
    store(journal, dict(note, state='committed'))
  except Exception as exc:
    recovered = False
    try:
      if (root / 'current').resolve() == target and current != target:
        update.switch(root, current)
      old = peer(root, pin, token, 'abort')
      recovered = old['head'] == prev['head']
      if recovered:
        store(root / 'update-config.json', config)
    finally:
      store(journal, dict(note, state='cancelled' if recovered else 'needs_review'))
      update.job_state(root, 'failed', 'rollback', error=str(exc)[:200], recovered=recovered)
    raise
  # Restart only after both exact checkouts have been verified. A lost final
  # acknowledgement is not authority to undo either checkout during reboot.
  try:
    update.parked()
    result = peer(root, pin, token, 'finish')
    if result.get('state') != 'reboot':
      raise ValueError('콤마 재부팅 확인 필요')
  except Exception as exc:
    store(journal, dict(note, state='restart_required'))
    raise ValueError('저장 코드 확인 완료 · 시동을 끈 상태에서 콤마와 젯슨 재부팅 필요') from exc
  # Expect USB to disappear during the comma reboot.
  until = time.monotonic() + 95
  while time.monotonic() < until:
    link = update.read(RUNTIME / 'link.json', {})
    if link.get('session') and link['session'] != old_session and update.parking_state() is True:
      break
    time.sleep(.5)
  else:
    store(journal, dict(note, state='restart_required'))
    raise ValueError('콤마 재연결을 확인하지 못했습니다. 정차 후 두 기기를 재부팅해 주세요.')
  update.stable_parked()
  update.restart_release(target)
  store(journal, dict(note, state='restored'))
  update.job_state(root, 'complete', 'rollback', source=pin['jetson'], checkpoint=expected)
