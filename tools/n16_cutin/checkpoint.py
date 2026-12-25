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


# The only commands accepted from the live link write a small signed intention.
# No pack hashing, Git checkout, service restart or power operation runs there.
TICKET = 'restore-on-boot.json'
SIGN = b'carrot-pair-startup-v1\0'
TOKEN = re.compile('[a-f0-9]{32}')


def boot():
  return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def ticket(root):
  path = root / TICKET
  if not path.exists():
    return {}
  data = json.loads(plain(path).read_bytes())
  sig = data.pop('mac', None)
  if not verify(read_key(root / 'link.key'), SIGN + dumps(data), sig):
    raise ValueError('재부팅 복구 기록 확인 실패')
  if (data.get('state') not in ('scheduled', 'cancelled', 'restored', 'failed', 'requesting', 'cancelling')
      or not TOKEN.fullmatch(data.get('token', '')) or not data.get('boot')):
    raise ValueError('잘못된 복구 예약')
  return data


def persist(root, data, state, **fields):
  value = dict(data, state=state, **fields)
  store(root / TICKET, dict(value, mac=mac(read_key(root / 'link.key'), SIGN + dumps(value))))
  return value


def reservation(root, pin):
  try:
    job = ticket(root)
    if not job or job['state'] in ('restored', 'cancelled'):
      return None
    if job.get('pin') != pin:
      return 'changed'
    return job['state']
  except (OSError, TypeError, KeyError, ValueError):
    return 'invalid'


def local_restore(relay, request):
  import fcntl
  # Serialize only booking and cancellation. The driving socket never waits
  # on Git, the startup repository lock or the other device's reply.
  with (COMMA / '.reservation.lock').open('a') as fd:
    fcntl.flock(fd, fcntl.LOCK_EX)
    return reserve_comma(request)


def reserve_comma(request):
  pin = pinned(COMMA)
  action, token = request.get('action'), request.get('token')
  if not pin or pin != request.get('pin') or not TOKEN.fullmatch(token or ''):
    raise ValueError('콤마 저장 지점 불일치')
  if action not in ('reserve', 'cancel'):
    raise ValueError('복구 예약과 취소만 가능합니다.')
  folder, state = record(COMMA, pin, 'comma')
  if plain(folder / 'source.pack').stat().st_size != state['pack_size']:
    raise ValueError('콤마 복구본 크기 불일치')
  job = ticket(COMMA)
  if job.get('state') == 'scheduled' and job['pin'] == pin:
    if job['token'] != token or job['boot'] != boot():
      raise ValueError('기존 복구 예약을 확인해 주세요.')
  if action == 'cancel':
    if job and (job['token'] != token or job['pin'] != pin or job['state'] not in ('scheduled', 'cancelled')):
      raise ValueError('기존 복구 예약을 확인해 주세요.')
    status = 'cancelled'
  else:
    if job.get('token') == token and job['state'] != 'scheduled':
      raise ValueError('끝난 복구 요청입니다.')
    status = 'scheduled'
  persist(COMMA, dict(pin=pin, token=token, boot=boot(), device='comma'), status)
  return {'token': token, 'id': pin['id'], 'state': status}


def schedule(root, expected, cancel=False):
  import fcntl
  with (root / '.reservation.lock').open('a') as fd:
    fcntl.flock(fd, fcntl.LOCK_EX)
    pin = pinned(root)
    if not pin or pin['id'] != expected:
      raise ValueError('저장 지점이 변경됐습니다. 화면을 새로 열어 주세요.')
    folder, state = record(root, pin, 'jetson')
    if digest(plain(folder / 'source/manifest.json')) != state['files']['source/manifest.json']:
      raise ValueError('젯슨 저장 기록을 확인해 주세요.')
    job = ticket(root)
    same = job.get('pin') == pin and job.get('state') in ('requesting', 'scheduled', 'cancelling')
    if cancel and not same:
      raise ValueError('취소할 예약이 없습니다.')
    if same and job['state'] == 'cancelling' and not cancel:
      raise ValueError('예약 취소를 완료해 주세요.')
    if not same:
      job = dict(pin=pin, token=secrets.token_hex(16), boot=boot(), device='jetson')
    if job['boot'] != boot():
      # Never activate an unacknowledged request. An explicit retry after
      # a Jetson restart needs a new boot boundary, with the same peer token.
      if job['state'] not in ('requesting', 'cancelling'):
        raise ValueError('이전 부팅의 복구 기록을 확인해 주세요.')
      job = dict(job, boot=boot())
    pending, final, command = ('cancelling', 'cancelled', 'cancel') if cancel else ('requesting', 'scheduled', 'reserve')
    if job.get('state') == final:
      return
    # Reuse a durable transaction ID if an acknowledgement was lost.
    persist(root, job, pending)
    last = None
    for _ in range(2):
      try:
        reply = peer(root, pin, job['token'], command)
        if reply.get('state') != final or reply.get('token') != job['token']:
          raise ValueError('복구 예약 응답 불일치')
        if pinned(root) != pin:
          raise ValueError('저장 지점 변경')
        persist(root, job, final)
        return
      except (OSError, ValueError, http.client.HTTPException) as exc:
        last = exc
        time.sleep(.12)
    raise ValueError('양쪽 확인 미완료 · 재부팅 전 다시 눌러 주세요. ' + str(last)[:95])


def comma_at_boot(pin, guard):
  folder, state = record(COMMA, pin, 'comma')
  pack = plain(folder / 'source.pack')
  if digest(pack) != state['pack_sha256']:
    raise ValueError('콤마 소스 백업 해시 불일치')
  old, target = clean_head(), state['source']
  try:
    git('cat-file', '-e', target + '^{commit}')
  except subprocess.CalledProcessError:
    with pack.open('rb') as stream:
      git('index-pack', '--stdin', stdin=stream)
  if git('rev-parse', target + '^{tree}') != state['tree']:
    raise ValueError('콤마 저장 소스 트리 불일치')
  guard()
  git('update-ref', 'refs/n16-recovery/before-boot-' + pin['id'] + '-' + old[:12], old)
  checkout(old, target, guard)
  return old


def jetson_at_boot(root, pin, guard):
  from . import update
  target = destination(root, pin)
  current = (root / 'current').resolve(strict=True)
  if current.parent != root / 'releases':
    raise ValueError('잘못된 설치 경로')
  update.verify_release(current, update.installed(root))
  config = update.read(root / 'update-config.json', {'enabled': update.automatic(root)})
  guard()
  store(root / 'update-config.json', {'enabled': False})
  try:
    if current != target:
      update.switch(root, target)
    if update.installed(root).get('source_commit') != pin['jetson']:
      raise ValueError('젯슨 복구 확인 실패')
    from .project_manager import restore_project
    restore_project(pin, guard)
  except Exception:
    if (root / 'current').resolve() == target and target != current:
      update.switch(root, current)
    store(root / 'update-config.json', config)
    raise
  return current.name


def activate(root, device):
  """Called by the existing startup path before the manager or viewer starts."""
  job = ticket(root)
  if not job or job['state'] != 'scheduled' or job['boot'] == boot():
    return False
  pin = job['pin']

  def guard():
    if (job.get('device') != device or job != ticket(root) or pin != pinned(root)
        or job['boot'] == boot() or device not in ('comma', 'jetson')):
      raise ValueError('저장 지점 또는 부팅 기록 불일치')

  try:
    guard()
    previous = comma_at_boot(pin, guard) if device == 'comma' else jetson_at_boot(root, pin, guard)
  except Exception as exc:
    persist(root, job, 'failed', error=type(exc).__name__)
    raise
  persist(root, job, 'restored', previous=previous, applied_boot=boot())
  return True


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
  return payload, mac(relay.key, DOMAIN + payload)


def peer(root, pin, token, action):
  link = json.loads((RUNTIME / 'link.json').read_bytes())
  if not (link.get('connected') and 0 <= time.monotonic() - link['updated'] < .5 and link.get('checkpoint_id') == pin['id']):
    raise ValueError('연결된 콤마의 저장 지점을 확인해 주세요.')
  secret = read_key(root / 'link.key')
  nonce = secrets.token_hex(16)
  raw = dumps(dict(session=link['session'], at=link['peer_ns'], nonce=nonce, pin=pin, token=token, action=action))
  conn = http.client.HTTPConnection('192.168.60.1', 7018, timeout=2)
  try:
    conn.request('POST', '/n16-cutin/checkpoint', raw, {'X-N16-MAC': mac(secret, DOMAIN + raw)})
    response = conn.getresponse()
    data = response.read(4097)
    if response.status != 200 or len(data) > 4096 or not verify(secret, DOMAIN + data, response.getheader('X-N16-MAC')):
      raise ValueError('콤마 복구 응답 검증 실패')
    result = json.loads(data)
    if result.get('nonce') != nonce or result.get('id') != pin['id'] or result.get('token') != token:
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


if __name__ == '__main__':
  import sys
  if sys.argv[1:] == ['comma']:
    # launch_chffrplus owns the startup flock before performing an overlay swap.
    lock = os.environ.get('CARROT_REPO_LOCK_PATH', '')
    if (os.environ.get('CARROT_BOOT_LOCK_FD') != '9' or not os.path.samestat(os.fstat(9), os.stat(lock))
        or Path.cwd() != REPO):
      raise RuntimeError('Missing startup lock')
    if activate(COMMA, 'comma'):
      print('reload-launcher')
  elif sys.argv[1:] == ['jetson']:
    from .update import ROOT
    if Path.cwd() != (ROOT / 'current').resolve() or os.geteuid() != ROOT.stat().st_uid:
      raise RuntimeError('Unexpected viewer startup')
    activate(ROOT, 'jetson')
  else:
    raise SystemExit(2)
