"""Automatic service updates in confirmed Park or offroad, and manual reboots."""

from __future__ import annotations

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid

from .wire import atomic, dumps, N16

ROOT = Path('/run/carrot-data/n16-cutin')
LAUNCH_LOCK = threading.Lock()
LINKS = Path('/run/n16-cutin')
CHANNEL = 'https://raw.githubusercontent.com/go1sk1/carrot-wip-yolo26s/jetson-updates/updates/n16-cutin/channel.json'
RAW = 'https://raw.githubusercontent.com/go1sk1/carrot-wip-yolo26s/'
ENGINE = '6d92d8853731f78395f1ff8f0f2fe0406f6072ef88cae725f057ba6653d67033'
VIEWER = '2026.12.16.16'
HEX = re.compile('[a-f0-9]{40}\\Z')
DIGEST = re.compile('[a-f0-9]{64}\\Z')


def wall_stamp():
  return time.time()  # noqa: TID251  Persistent update audit timestamps displayed as calendar time.


def boot_id():
  return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def read(path, default=None):
  try:
    return json.loads(path.read_bytes())
  except (OSError, ValueError):
    return default


def validate(value, complete=True):
  if not isinstance(value, dict) or value.get('schema') != 1 or value.get('model') != N16 or value.get('engine_sha256') != ENGINE:
    raise ValueError('Incompatible detector release')
  commit, files = value.get('source_commit'), value.get('files')
  if not isinstance(commit, str) or not HEX.fullmatch(commit) or not isinstance(files, dict) or not 20 <= len(files) <= 50:
    raise ValueError('Invalid source manifest')
  if not isinstance(value.get('version'), str) or not re.fullmatch(r'[0-9.]{8,40}', value['version']):
    raise ValueError('Invalid release version')
  for name, digest in files.items():
    if (
      not isinstance(name, str)
      or not re.fullmatch(r'tools/n16_cutin/[A-Za-z0-9_.-]+', name)
      or '..' in name
      or Path(name).suffix not in ('.py', '.css', '.js', '.sh', '.md')
      or not isinstance(digest, str)
      or not DIGEST.fullmatch(digest)
    ):
      raise ValueError('Invalid source member')
  required = ('bootstrap.py', 'observe.py', 'wire.py', 'comma.py', 'consumer.py', 'viewer.py')
  for needed in required + (('update.py', 'proxy.py', 'network.py') if complete else ()):
    if 'tools/n16_cutin/' + needed not in files:
      raise ValueError('Incomplete release')
  return value


def parking_state(root=Path('/run/n16-cutin'), clock=time.monotonic):
  value = read(root / 'link.json', {})
  stamp = value.get('updated')
  if not (value.get('connected') is True and type(stamp) in (int, float) and 0 <= clock() - stamp < 0.3):
    return None
  return value.get('parked') is True


def parked(root=Path('/run/n16-cutin'), clock=time.monotonic):
  if parking_state(root, clock) is not True:
    raise ValueError('시동을 끄고 콤마 연결을 확인해 주세요')


def stable_parked():
  for _ in range(30):
    parked()
    time.sleep(0.1)


@lru_cache(maxsize=1)
def vehicle_schema():
  from .observe import load_schema
  return load_schema()


def car_in_park(root, session, peer_ns):
  # Decode only in the update job, after fresh telemetry already says P.
  # control_enabled is the user's cut-in preference, not engagement.
  from .snapshot import Events, read_packet
  received, packet = read_packet(root / 'input.packet')
  link = packet['cutin_link']
  if (packet.get('preview_only') is not False or link['session'] != session
      or not 0 <= time.monotonic() - received < .2 or abs(peer_ns - link['now_ns']) >= 200_000_000):
    return False
  events = Events(vehicle_schema(), packet)
  car, drive, control = (events.get(k) for k in ('carState', 'selfdriveState', 'carControl'))
  return (car['canValid'] is True and car['canTimeout'] is False and car['gearShifter'] == 'park'
          and abs(car['vEgo']) < .05 and drive['active'] is False and drive['enabled'] is False
          and control['longActive'] is False)


def auto_position(root=LINKS, clock=time.monotonic, *, confirm=False, wait_preview=False):
  """Return a stable mode and session, or None. Never used to authorize a restore."""
  link = read(root / 'link.json', {})
  if not isinstance(link, dict) or link.get('connected') is not True:
    return None
  session = link.get('session')
  stamp = link.get('updated')
  now = clock()
  if not session or not isinstance(session, str) or type(stamp) not in (int, float) or not 0 <= now - stamp < .3:
    return None
  if link.get('parked') is True:
    # A parked preview also reports ignition off. Keep the services that
    # deliver it running. A short pause between camera packets is normal.
    if wait_preview:
      frames = (link.get('video_at'), link.get('road_at'))
      if link.get('state') == 'receiving' or any(type(t) in (int, float) and 0 <= now - t < 1. for t in frames):
        return None
    return 'offroad', session
  app = link.get('application')
  vehicle = app.get('vehicle') if isinstance(app, dict) else None
  if (link.get('parked') is not False or not isinstance(vehicle, dict) or vehicle.get('fresh') is not True
      or vehicle.get('gear') != 'park' or app.get('long_active') is not False or app.get('applied') is not False):
    return None
  speed, age, delay = vehicle.get('speed_kph'), vehicle.get('age_ms'), link.get('roundtrip_ms')
  sample, peer = app.get('sampled_ns'), link.get('peer_ns')
  # vehicle.age_ms is captured at sampling time. Include time spent in
  # the comma relay as well, even if the USB link kept refreshing.
  if (not all(type(v) in (int, float) and v >= 0 for v in (age, delay, app.get('age_ms')))
      or type(speed) not in (int, float) or speed != 0 or type(sample) is not int or type(peer) is not int
      or not 0 < sample <= peer or not max(age + (peer - sample) * 1e-6, app['age_ms']) + delay + (now - stamp) * 1000 < 300):
    return None
  if confirm and not car_in_park(root, session, peer):
    return None
  return 'park', session


def recording_idle(root=LINKS):
  record = read(root / 'recording.json', {})
  return (isinstance(record, dict) and record.get('boot_id') == boot_id()
          and record.get('state') in ('waiting', 'complete'))


def fetch(url, maximum):
  if not url.startswith(RAW) or not url.startswith('https://'):
    raise ValueError('Untrusted release origin')
  request = urllib.request.Request(url, headers={'User-Agent': 'Carrot-N16-Cutin', 'Accept-Encoding': 'identity'})
  with urllib.request.urlopen(request, timeout=8) as response:
    if not response.url.startswith(RAW):
      raise ValueError('Unexpected release redirect')
    data = response.read(maximum + 1)
  if len(data) > maximum:
    raise ValueError('Source exceeds limit')
  return data


def installed(root=ROOT):
  return read(root / 'install.json', {})


def prepared_release(root=ROOT):
  # Preserve a completed download across loss of internet. A partial cache,
  # a different selected source or a failed verification cannot qualify.
  try:
    value = validate(read(root / 'update-check.json', {})['release'])
    sha = value['source_commit']
    current = installed(root)
    if sha == current.get('source_commit') or not newer(value['version'], current.get('component_version')):
      return None
    manifest = read(root / 'releases' / sha[:12] / 'manifest.json')
    if (isinstance(manifest, dict) and manifest.get('source_commit') == sha
        and manifest.get('component_version') == value['version'] and manifest.get('files') == value['files']):
      return value
  except (KeyError, TypeError, ValueError):
    pass
  return None


def check(root=ROOT, download=fetch):
  try:
    value = validate(json.loads(download(CHANNEL, 32 * 1024)))
    atomic(root / 'update-check.json', dumps({'checked_at': wall_stamp(), 'release': value, 'error': None}))
    return value
  except Exception as exc:
    cached = prepared_release(root) if isinstance(exc, OSError) else None
    atomic(root / 'update-check.json', dumps({'checked_at': wall_stamp(), 'release': cached, 'error': str(exc)[:250]}))
    raise


def automatic(root=ROOT):
  from .project_manager import selected
  if selected() != 'yolo26s':
    return False
  return read(root / 'update-config.json', {'enabled': True}).get('enabled') is True


def status(root=ROOT):
  from .project_manager import selected
  from .checkpoint import pinned, reservation
  pin = pinned(root)
  booking = reservation(root, pin)
  current = installed(root)
  checked = read(root / 'update-check.json', {})
  release = checked.get('release') or {}
  job = read(root / 'update-job.json', {})
  link = read(Path('/run/n16-cutin/link.json'), {})
  latest = release.get('source_commit')
  native = current.get('component_version') or (release.get('version') if latest == current.get('source_commit') else current.get('source_commit', '')[:12])
  return {
    'installed': current.get('component_version') or VIEWER,
    'version': current.get('component_version') or VIEWER,
    'native_installed': native,
    'native_latest': release.get('version'),
    'source_commit': current.get('source_commit'),
    'notes': 'YOLO26s 감지·뷰어 연결 프로그램 업데이트',
    'available': bool(selected() == 'yolo26s' and latest and latest != current.get('source_commit')
                      and newer(release.get('version'), current.get('component_version'))),
    'unavailable': False,
    'updating': job.get('state') in ('queued', 'running', 'rebooting') and job.get('boot_id') == boot_id() and 0 <= time.monotonic() - job.get('updated', 0) < 180,
    'check': checked,
    'operation': job,
    'last_result': job if job.get('state') == 'complete' else None,
    'checkpoint': {k: pin[k] for k in ('id', 'saved', 'version', 'jetson', 'comma')} if pin else None,
    'rollback_available': bool(pin),
    'restore_ready': bool(pin and link.get('connected') and link.get('checkpoint_id') == pin['id']
                          and 0 <= time.monotonic() - link.get('updated', 0) < 2),
    'restore_reservation': booking,
    'restart_required': False,
    'perception_updates_supported': True,
    'perception': {'version': 'YOLO26s FP16'},
    'automatic': {'enabled': automatic(root), 'activation_policy': 'n16_park_or_offroad',
                  'message': '인터넷 연결 시 새 버전을 준비합니다. P단 정차와 주행보조 해제를 확인한 뒤 젯슨 재부팅 없이 자동 적용합니다.'},
    'activation_policy': 'n16_manual_reboot',
    'reboot_notice': '젯슨이 재부팅됩니다',
    'completion_supported': False,
    'n16_component': True,
    'parallax_sync': HOST_STATE,
  }


def diagnostic_snapshot(root=ROOT, link_root=Path('/run/n16-cutin'), clock=time.monotonic):
  """Read-only, bounded diagnostic snapshot; never authorizes an update."""
  gate = parking_state(link_root, clock)
  current = installed(root)
  checked = read(root / 'update-check.json', {})
  release = checked.get('release') or {}
  job = read(root / 'update-job.json', {})

  def version(value):
    return value if isinstance(value, str) and re.fullmatch(r'[0-9.]{8,40}', value) else None

  phase = job.get('state')
  if phase not in ('queued', 'running', 'rebooting', 'failed', 'complete', 'deferred'):
    phase = None
  if phase in ('queued', 'running', 'rebooting'):
    updated = job.get('updated')
    if job.get('boot_id') != boot_id() or type(updated) not in (int, float) or not 0 <= clock() - updated < 180:
      phase = 'stale'
  return {
    'policy': 'n16_manual_reboot',
    'gate': 'confirmed' if gate is True else 'not_confirmed' if gate is False else 'link_unavailable',
    'installed_version': version(current.get('component_version')),
    'available_version': version(release.get('version')),
    'check': 'failed' if checked.get('error') else 'complete' if release else 'not_checked',
    'phase': phase,
  }


def job_state(root, state, action, **extra):
  version = installed(root).get('component_version') or VIEWER
  value = {'state': state, 'action': action, 'time': wall_stamp(), 'updated': time.monotonic(), 'boot_id': boot_id(), 'version': version, **extra}
  atomic(root / 'update-job.json', dumps(value))


def verify_release(path, body):
  if not path.is_dir() or path.is_symlink() or path.resolve() != path:
    raise ValueError('Invalid release directory')
  validate(dict(body, schema=1, model=N16, version=body.get('component_version', '2026.12.16.00')), complete=False)
  for name, expected in body['files'].items():
    file = path / name
    if file.is_symlink() or not file.is_file() or file.resolve() != file or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
      raise ValueError('Installed source verification failed')


def switch(root, destination):
  target = root / 'current.new'
  if target.exists() or target.is_symlink():
    raise ValueError('A release switch is pending')
  target.symlink_to(destination)
  os.replace(target, root / 'current')


def restart_release(directory, *, position=None, recovering=False):
  from .viewer import springbok_loaded

  subprocess.run(['sudo', '-n', '/usr/bin/python3', '-B', str(directory / 'tools/n16_cutin/bootstrap.py'), 'restore'], check=True, timeout=20)
  if position is not None:
    if recovering:
      if auto_position(confirm=True) != position or not recording_idle():
        raise ValueError('복구 중 정차 상태가 바뀌었습니다.')
    else:
      automatic_guard(ROOT, position)
  units = ['n16-cutin-network', 'n16-cutin-receiver', 'n16-cutin-observer', 'n16-cutin-viewer']
  if (directory / 'tools/n16_cutin/proxy.py').is_file():
    units.append('n16-cutin-web')
  subprocess.run(['sudo', '-n', 'systemctl', 'restart', *units], check=True, timeout=35)
  began = time.monotonic()
  while time.monotonic() - began < 12:
    # The last pre-restart check above authorizes the switch. Once the
    # services have restarted, only verify health. A subsequent shift to D
    # must not request another service restart or a rollback mid-drive.
    state = parking_state()
    if state is False and position is None:
      raise ValueError('Vehicle left the confirmed parked state')
    if state is None:
      time.sleep(0.05)
      continue
    state = read(Path('/run/n16-cutin/status.json'), {})
    # Only an explicit recovery of a legacy release may leave Springbok idle.
    idle = recovering and state.get('state') == 'wrong_model' and springbok_loaded()
    ready = state.get('state') != 'wrong_model' and state.get('engine_ready') is True
    if (idle or ready) and state.get('updated', 0) >= began:
      try:
        response = json.loads(urllib.request.urlopen('http://127.0.0.1:8787/api/n16-cutin/status', timeout=2).read(65536))
        if idle and response.get('state') == 'wrong_model' and response.get('engine_running') is False:
          return
        if ready and response.get('state') != 'wrong_model' and response.get('engine_running') is True:
          return
      except (OSError, ValueError):
        pass
    time.sleep(0.1)
  raise RuntimeError('New detector did not become ready')


def cache_release(root, value, download=fetch, guard=lambda: None):
  """Prepare data only. This function cannot select or restart a release."""
  value = validate(value)
  release = value['source_commit'][:12]
  directory = root / 'releases' / release
  if directory.exists():
    verify_release(directory, value)
    return directory
  if shutil.disk_usage(root).free < 128 * 1024 * 1024:
    raise ValueError('Not enough free space to prepare update')
  stage = root / 'releases' / ('.download-' + uuid.uuid4().hex)
  stage.mkdir(mode=0o700)
  owned = []
  try:
    if directory.exists():
      verify_release(directory, value)
    else:
      total = 0
      for name, expected in value['files'].items():
        guard()
        data = download(RAW + value['source_commit'] + '/' + name, 256 * 1024)
        total += len(data)
        if total > 2 * 1024 * 1024 or hashlib.sha256(data).hexdigest() != expected:
          raise ValueError('Downloaded source verification failed')
        if name.endswith('.py'):
          compile(data, name, 'exec')
        path = stage / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
          owned.append(path)
          f.write(data)
          f.flush()
          os.fsync(f.fileno())
        path.chmod(0o600)
      manifest = {
        'format': 1, 'release': release, 'source_commit': value['source_commit'], 'component_version': value['version'],
        'engine_sha256': ENGINE, 'files': value['files'],
      }
      atomic(stage / 'manifest.json', dumps(manifest))
      owned.append(stage / 'manifest.json')
      verify_release(stage, value)
      try:
        stage.rename(directory)
        owned.clear()
      except OSError:
        # Another updater may have cached the identical release in parallel.
        if not directory.is_dir():
          raise
        verify_release(directory, value)
    return directory
  finally:
    # Only files created inside this exclusive task staging directory are removed.
    if stage.exists() and stage.resolve() == stage and stage.parent == root / 'releases':
      for path in reversed(owned):
        if path.is_file() and not path.is_symlink():
          path.unlink()
      for path in (stage / 'tools/n16_cutin', stage / 'tools', stage):
        if path.is_dir() and not path.is_symlink():
          try:
            path.rmdir()
          except OSError:
            pass



def prefetch(root=ROOT, download=fetch):
  if root.resolve(strict=True) != ROOT or root != ROOT:
    raise ValueError('Unrecognized installation root')
  value = check(root, download)
  if value['source_commit'] != installed(root).get('source_commit'):
    cache_release(root, value, download)
  return value


def request_reboot():
  # Keep the HTTP response and reboot notice visible before disconnecting.
  os.sync()
  subprocess.run([
    'sudo', '-n', 'systemd-run', '--collect', '--unit=n16-cutin-update-reboot',
    '--on-active=5s', '--timer-property=AccuracySec=1s', '/usr/bin/systemctl', 'reboot',
  ], check=True, timeout=8)


def finish_reboot(root=ROOT):
  job = read(root / 'update-job.json', {})
  if job.get('state') != 'rebooting' or job.get('boot_id') == boot_id():
    return False
  if installed(root).get('source_commit') != job.get('source'):
    job_state(root, 'failed', 'update', error='재부팅 후 설치 버전이 일치하지 않습니다.')
    return False
  state = read(Path('/run/n16-cutin/status.json'), {})
  ready = state.get('state') != 'wrong_model' and state.get('engine_ready') is True
  if not ready or not 0 <= time.monotonic() - state.get('updated', 0) < 2:
    return False
  job_state(root, 'complete', 'update', source=job['source'])
  return True


def newer(candidate, current):
  # A cached channel response after a service reload must never roll back
  # a newer dated release. Explicit restore and manual updates are separate.
  def version(value):
    return tuple(map(int, value.split('.'))) if isinstance(value, str) and re.fullmatch(r'\d{4}\.\d{2}\.\d{2}\.\d{1,5}', value) else ()
  return version(candidate) > version(current)


def auto_ready(root=ROOT):
  current = status(root)
  return (automatic(root) and current['available'] and not current['updating']
          and newer(current.get('native_latest'), current.get('installed'))
          and not current.get('restore_reservation') and auto_position(wait_preview=True) is not None and recording_idle())


def automatic_guard(root, expected=None):
  if not automatic(root) or status(root).get('restore_reservation'):
    raise ValueError('자동 업데이트가 꺼졌거나 복구가 예약되었습니다.')
  position = auto_position(confirm=True)
  if position is None or (expected is not None and position != expected) or not recording_idle():
    raise ValueError('P단 정차, 주행보조 해제, 콤마 연결과 기록 저장 완료를 확인해 주세요.')
  return position


def stable_auto(root, position):
  # P can be brief before ignition-off cuts power. Require a full second
  # of live, stationary, disengaged packets and retain the offroad wait.
  for _ in range(10 if position[0] == 'park' else 30):
    automatic_guard(root, position)
    time.sleep(.1)


def apply(root=ROOT, download=fetch, restart=True, *, background=False):
  if status(root).get('restore_reservation') in ('scheduled', 'requesting', 'cancelling'):
    raise ValueError('복구 예약을 취소하거나 재부팅 후 업데이트해 주세요.')
  if background:
    position = automatic_guard(root)
  previous = installed(root)
  if background:
    # An internet connection may be gone by the time the driver selects P.
    # Use only the exact previously fetched release, verifying it again below.
    value = prepared_release(root)
    if value is None:
      raise ValueError('검증을 마친 자동 업데이트 파일을 찾을 수 없습니다.')
  else:
    value = check(root, download)
  if background and value['source_commit'] != previous.get('source_commit') and not newer(value['version'], previous.get('component_version')):
    raise ValueError('자동 업데이트는 새 버전에만 적용됩니다.')
  if value['source_commit'] == previous.get('source_commit'):
    job_state(root, 'complete', 'update', source=value['source_commit'])
    return
  root = root.resolve(strict=True)
  if root != ROOT:
    raise ValueError('Unrecognized installation root')
  switched = False
  try:
    job_state(root, 'running', 'update', source=value['source_commit'])
    if background:
      directory = root / 'releases' / value['source_commit'][:12]
      verify_release(directory, value)
      stable_auto(root, position)
      automatic_guard(root, position)
      # Preview may have started during the stability check. Postpone
      # only before switching, leaving the verified cache for a retry.
      if position[0] == 'offroad' and auto_position(wait_preview=True) != position:
        job_state(root, 'deferred', 'update', source=value['source_commit'], automatic=True)
        return
    else:
      directory = cache_release(root, value, download)
    switch(root, directory)
    switched = True
    if restart and background:
      # Persist only the selected directory entry before a possible
      # ignition-off power cut. Do not sync unrelated vehicle storage.
      fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
      try:
        os.fsync(fd)
      finally:
        os.close(fd)
      automatic_guard(root, position)
      restart_release(directory, position=position)
    atomic(root / 'update-history.json', dumps({'previous': previous['source_commit'], 'current': value['source_commit']}))
    reboot = restart and not background
    job_state(root, 'rebooting' if reboot else 'complete', 'update', source=value['source_commit'], automatic=background)
    if reboot:
      request_reboot()
  except Exception as exc:
    recovered = False
    if switched:
      # Manual activation has not restarted services yet. For a failed
      # automatic update reload the old services only while still parked.
      old = root / 'releases' / previous['source_commit'][:12]
      verify_release(old, previous)
      switch(root, old)
      atomic(root / 'update-config.json', dumps({'enabled': False}))
      atomic(root / 'update-history.json', dumps({'previous': value['source_commit'], 'current': previous['source_commit']}))
      recovered = True
      if background and restart:
        try:
          safe_position = auto_position(confirm=True)
          if safe_position is None:
            raise ValueError('정차 상태를 확인할 수 없습니다.')
          restart_release(old, position=safe_position, recovering=True)
        except Exception:
          recovered = False
    job_state(root, 'failed', 'update', error=str(exc)[:250], recovered=recovered)
    raise


def rollback(root=ROOT):
  stable_parked()
  if root.resolve(strict=True) != ROOT:
    raise ValueError('Unrecognized installation root')
  history = read(root / 'update-history.json', {})
  sha = history.get('previous', '')
  if not HEX.fullmatch(sha):
    raise ValueError('복구할 이전 버전이 없습니다')
  directory = root / 'releases' / sha[:12]
  body = read(directory / 'manifest.json', {})
  verify_release(directory, body)
  current = installed(root)
  atomic(root / 'update-config.json', dumps({'enabled': False}))
  job_state(root, 'running', 'rollback', source=sha)
  switched = False
  try:
    switch(root, directory)
    switched = True
    restart_release(directory, recovering=True)
  except Exception as exc:
    recovered = False
    if switched:
      previous = root / 'releases' / current['source_commit'][:12]
      verify_release(previous, current)
      switch(root, previous)
      try:
        parked()
        restart_release(previous, recovering=True)
        recovered = True
      except Exception:
        pass
    job_state(root, 'failed', 'rollback', error=str(exc)[:250], recovered=recovered)
    raise
  atomic(root / 'update-history.json', dumps({'previous': current['source_commit'], 'current': sha}))
  job_state(root, 'complete', 'rollback', source=sha)


# The protected Jetlink updater owns the signed runtime and its boot gate.
# The viewer only stages the exact comma selection and requests one normal boot.
HOST = Path('/opt/carrot-jetlink')
HOST_READY = Path('/run/carrot-jetlink-boot-ready.json')
HOST_CONTROL = Path('/dev/shm/carrot-jetlink-bootstrap.json')
HOST_BUSY = threading.Event()
HOST_STATE = 'idle'


@lru_cache(maxsize=1)
def signed_updater():
  import importlib.util

  # Use the installed root-owned verifier and its public key, never a copy
  # from a downloaded detector release or a network-selected module path.
  path = HOST / 'updater/update_host.py'
  if path.resolve(strict=True) != path or path.stat().st_uid != 0 or path.stat().st_mode & 0o022:
    raise ValueError('Untrusted Jetlink updater')
  spec = importlib.util.spec_from_file_location('jetlink_host_updater', path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module


def host_selection(host=HOST, ready=HOST_READY, control=HOST_CONTROL, clock=time.monotonic):
  """Compare two live pins. The provisioning file contains no Wi-Fi credentials."""
  boot = boot_id()
  active = read(ready, {})
  current = active.get('source_commit')
  if active.get('boot_id') != boot or not isinstance(current, str) or not HEX.fullmatch(current):
    return None
  data = read(control, {})
  manifest = data.get('jetson_release')
  stamp = data.get('received')
  if (not isinstance(manifest, dict) or 'delivery' in manifest or not manifest.get('signature')
      or type(stamp) not in (int, float) or not 0 <= clock() - stamp < 8):
    return None
  target = manifest.get('source_commit')
  if not isinstance(target, str) or not HEX.fullmatch(target):
    return None
  if current == target:
    return current, manifest, None
  from .wire import PARALLAX
  model = manifest.get('model') or {}
  # A future signed Parallax graph may have a new model hash. It still
  # needs an explicit, matching frozen Parallax pin from the comma relay.
  same_family = model.get('sha256') == PARALLAX or str(model.get('url', '')).startswith(
    'https://upload.shind0.synology.me/models/carrot-parallax-')
  if (not same_family or type(data.get('onroad')) is not bool
      or (host / 'current/SOURCE_COMMIT').read_text().strip() != current
      or (host / 'boot-update-required').read_text().strip() == boot
      or read(Path('/run/carrot-storage.json'), {}).get('state') != 'protected'
      or (host / 'updates/transaction.json').exists()):
    return None
  return current, manifest, 'park' if data['onroad'] else 'offroad'


def host_parked(target, mode, root=LINKS, clock=time.monotonic):
  """The MAC-verified reply must attest five seconds of parking for this exact pin."""
  link = read(root / 'link.json', {})
  stamp, peer = link.get('updated'), link.get('peer_ns')
  now = clock()
  session = link.get('session')
  if (link.get('connected') is not True or mode not in ('offroad', 'park')
      or link.get('parked') is not (mode == 'offroad') or not isinstance(session, str) or len(session) != 32
      or type(stamp) not in (int, float) or not 0 <= now - stamp < .20 or type(peer) is not int or peer <= 0
      or link.get('parallax_park_v1') != {'mode': mode, 'target': target}):
    return None
  if mode == 'offroad' and auto_position(root, clock, wait_preview=True) != (mode, session):
    return None
  if mode == 'park':
    app = link.get('application') or {}
    car = app.get('vehicle') or {}
    if (app.get('long_active') or app.get('applied') or (car.get('fresh') and
        (car.get('gear') != 'park' or car.get('speed_kph') != 0))):
      return None
  return session, peer


def host_ready_to_switch(manifest):
  """A pending release is never enough by itself to authorize a restart."""
  pending = HOST / 'updates/pending.json'
  if not pending.exists() and not pending.is_symlink():
    return False
  if pending.is_symlink() or not pending.is_file() or read(pending) != manifest:
    raise ValueError('Another host release is pending')
  folder = HOST / 'releases' / manifest['source_commit']
  model = manifest['model']
  if (folder.is_symlink() or (folder / 'SOURCE_COMMIT').read_text().strip() != manifest['source_commit']
      or (folder / '.bundle-sha256').read_text().strip() != manifest['bundle']['sha256']
      or (HOST / 'cache/models' / (model['sha256'][:16] + '.onnx')).stat().st_size != model['size']):
    raise ValueError('Incomplete staged host release')
  return True


def stage_host(manifest):
  # Pass only a canonical URL built from a verified commit to the stock
  # signed updater. That updater locks the staging area and verifies both
  # downloads, runtime compatibility and the model contract before publishing.
  target = manifest['source_commit']
  prefix = f'https://upload.shind0.synology.me/models/jetlink-host-{target}/'
  if not HEX.fullmatch(target) or manifest['bundle']['url'] != prefix + 'precompiled-runtime.tar.gz':
    raise ValueError('Unsupported Parallax source')
  subprocess.run(['sudo', '-n', str(HOST / 'venv/bin/python'), '-B', str(HOST / 'updater/update_host.py'),
                  'stage', '--manifest', prefix + 'manifest.json'], check=True, timeout=1200)


def reboot_host():
  # No detached delayed reboot: a stale parked sample cannot be spent later.
  subprocess.run(['sudo', '-n', '/usr/bin/systemctl', '--no-block', 'reboot'], check=True, timeout=8)


class ParallaxSync:
  def __init__(self, root=ROOT, clock=time.monotonic, sleep=time.sleep):
    self.root, self.clock, self.sleep = root, clock, sleep
    self.attempt = root / 'parallax-restart.json'
    self.next_check = 0.
    self.verified = None

  def allowed(self, selection):
    current = status(self.root)
    if (not automatic(self.root) or current['updating'] or current.get('restore_reservation')
        or not recording_idle() or host_selection() != selection):
      return None
    return host_parked(selection[1]['source_commit'], selection[2])

  def stable(self, selection):
    first = self.allowed(selection)
    if not first:
      return False
    self.sleep(.15)
    final = self.allowed(selection)
    return bool(final and first[0] == final[0] and final[1] > first[1])

  def verify_downloads(self, manifest):
    # Check persisted data again after a power loss or a deferred switch.
    # Cache only verified file identities to avoid hashing on each USB retry.
    paths = (HOST / 'updates' / (manifest['source_commit'] + '.tar.gz'),
             HOST / 'cache/models' / (manifest['model']['sha256'][:16] + '.onnx'))
    stats = [p.stat() for p in paths]
    identity = [(p, st.st_dev, st.st_ino, st.st_ctime_ns, st.st_size) for p, st in zip(paths, stats, strict=True)]
    if self.verified != (manifest['source_commit'], identity):
      for path, item in zip(paths, (manifest['bundle'], manifest['model']), strict=True):
        if path.is_symlink() or path.stat().st_size != item['size'] or signed_updater().digest(path) != item['sha256']:
          raise ValueError('Invalid cached Parallax download')
      self.verified = (manifest['source_commit'], identity)

  def record(self, value):
    atomic(self.attempt, dumps(value))
    with self.attempt.open('rb') as stream:
      os.fsync(stream.fileno())
    fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
    try:
      os.fsync(fd)
    finally:
      os.close(fd)

  def poll(self):
    global HOST_STATE
    if self.clock() < self.next_check:
      return
    try:
      self.check()
    except Exception as error:
      HOST_STATE = 'retry'
      self.next_check = self.clock() + 90
      print('Parallax update deferred:', type(error).__name__, flush=True)

  def check(self):
    global HOST_STATE
    selection = host_selection()
    if not selection:
      HOST_STATE = 'idle'
      return
    current, manifest, _ = selection
    target = manifest['source_commit']
    if current == target:
      if self.attempt.is_file() and read(self.attempt, {}).get('target') == current:
        self.record({'applied': current})
      HOST_STATE = 'matched'
      return
    attempt = read(self.attempt) if self.attempt.exists() else {}
    if not isinstance(attempt, dict) or attempt.get('target') == target:
      recent = (isinstance(attempt, dict) and attempt.get('boot') == boot_id()
                and 0 <= self.clock() - attempt.get('at', -60) < 40)
      HOST_STATE = 'rebooting' if recent else 'blocked'
      return
    HOST_STATE = 'waiting'
    if not self.allowed(selection):
      return
    with LAUNCH_LOCK:
      if HOST_BUSY.is_set() or not self.allowed(selection):
        return
      HOST_BUSY.set()
    try:
      if signed_updater().selected_commit(manifest) != target:
        raise ValueError('Rejected Parallax selection')
      if not host_ready_to_switch(manifest):
        if not self.stable(selection):
          return
        HOST_STATE = 'preparing'
        stage_host(manifest)
      HOST_STATE = 'waiting'
      if not host_ready_to_switch(manifest) or not self.allowed(selection):
        return
      self.verify_downloads(manifest)
      if not self.stable(selection):
        return  # Reacquire consent after any download, link loss or shift.
      with LAUNCH_LOCK:
        before = self.allowed(selection)
        if not before or not host_ready_to_switch(manifest):
          return
        self.record({'boot': boot_id(), 'target': target, 'previous': current, 'at': self.clock()})
        after = self.allowed(selection)
        if not after or after[0] != before[0]:
          self.record(attempt)
          return
        HOST_STATE = 'rebooting'
        reboot_host()
    finally:
      HOST_BUSY.clear()


def launch(action):
  from .project_manager import selected
  if selected() != 'yolo26s':
    if action == 'auto':
      return False
    raise ValueError('선택 프로젝트의 새버전확인을 사용해 주세요.')
  if action not in ('apply', 'auto'):
    raise ValueError('Invalid update action')
  with LAUNCH_LOCK:
    if HOST_BUSY.is_set() or HOST_STATE == 'rebooting':
      if action == 'auto':
        return False
      raise ValueError('Parallax 버전 동기화가 진행 중입니다.')
    if action == 'auto' and not auto_ready():
      return False
    current = status()
    if current.get('updating'):
      raise ValueError('이미 업데이트 중입니다.')
    if current.get('restore_reservation') in ('scheduled', 'requesting', 'cancelling'):
      raise ValueError('저장 상태 복구가 예약되어 있습니다.')
    job_state(ROOT, 'queued', 'update', automatic=action == 'auto')
  try:
    subprocess.run([
    'sudo', '-n', 'systemd-run', '--collect', '--unit=n16-cutin-update-job',
    '--property=User=jetlink', '--property=WorkingDirectory=' + str(ROOT / 'current'),
    '--property=Nice=19', '--property=CPUQuota=20%', '--property=MemoryMax=256M',
    '/opt/carrot-jetlink/venv/bin/python', '-B', '-m', 'tools.n16_cutin.update', action,
    ], check=True, timeout=5)
    return True
  except Exception as exc:
    job_state(ROOT, 'failed', 'update' if action == 'apply' else action, error=str(exc)[:250])
    raise


def main():
  p = argparse.ArgumentParser()
  p.add_argument('action', choices=('check', 'apply', 'auto'))
  args = p.parse_args()
  if args.action == 'check':
    check()
  else:
    try:
      apply(background=args.action == 'auto')
    except Exception as exc:
      if read(ROOT / 'update-job.json', {}).get('state') != 'failed':
        job_state(ROOT, 'failed', args.action, error=str(exc)[:250])
      raise


from .maintenance_policy import configure_update
configure_update(globals())

if __name__ == '__main__':
  main()
