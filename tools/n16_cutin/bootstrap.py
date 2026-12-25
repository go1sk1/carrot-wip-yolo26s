"""Restore only the new detector, receiver and preserved viewer after protected-OS boot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

DATA = Path('/run/carrot-data/n16-cutin')
NAME = 'n16-cutin-bootstrap.service'
# Both signed hosts use the same N16 graph. Keep the previous boot image
# eligible during a staged update, only after the live USB gate confirms it.
N16_HOSTS = ('ec383fda99420d6d78427ccdc9b942a6010fb1bc', '0cb67d46cc4ac448326cc9b272ebfebdc6fde797')
UNITS = ('n16-cutin-network.service', 'n16-cutin-receiver.service', 'n16-cutin-observer.service', 'n16-cutin-viewer.service', 'n16-cutin-web.service', 'n16-cutin-recording.service')
# The original public USB SSD copied install.json instead of linking it to current.
PUBLIC_INSTALL_SHA256 = '17ebba5c7a9380073ded88b4a2d995e61224b5682e38f141ec4090305a8239d1'


def run(*args):
  return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def verify_source(source, manifest):
  for name, expected in manifest['files'].items():
    if not re.fullmatch(r'tools/n16_cutin/[A-Za-z0-9_.-]+', name) or '..' in name:
      raise ValueError('Invalid detector file name')
    path = source / name
    if path.is_symlink() or not path.is_file() or path.resolve() != path or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
      raise ValueError('Detector source verification failed')


def migrate_public_install(source, install, original):
  # The 19.01 updater has already verified the download and switched current.
  # This is its first call into the new code, before it restarts any service.
  old = DATA / 'releases' / '77d42897c401' / 'manifest.json'
  selected = source / 'manifest.json'
  if (install.is_symlink() or install.stat().st_nlink != 1 or hashlib.sha256(original).hexdigest() != PUBLIC_INSTALL_SHA256
      or old.resolve(strict=True) != old or old.read_bytes() != original or selected.resolve(strict=True) != selected
      or source / 'tools/n16_cutin/bootstrap.py' != Path(__file__).resolve(strict=True)):
    raise ValueError('Unrecognized detector release')
  manifest = json.loads(selected.read_bytes())
  commit = manifest['source_commit']
  files = manifest['files']
  if (manifest['format'] != 1 or not re.fullmatch('[0-9a-f]{40}', commit) or commit[:12] != source.name
      or manifest['release'] != source.name or manifest['engine_sha256'] != json.loads(original)['engine_sha256']
      or not re.fullmatch(r'[0-9.]{8,40}', manifest['component_version'])
      or not isinstance(files, dict) or not 20 <= len(files) <= 50
      or any('tools/n16_cutin/' + name + '.py' not in files for name in
             ('bootstrap', 'transport', 'observe', 'wire', 'viewer', 'network', 'update', 'proxy', 'comma', 'consumer'))):
    raise ValueError('Invalid public SSD update')
  verify_source(source, manifest)
  # A single atomic switch also follows a rollback by the original updater.
  pending = DATA / ('.install-' + os.urandom(12).hex())
  pending.symlink_to('current/manifest.json')
  try:
    if ((DATA / 'current').resolve(strict=True) != source or install.is_symlink() or install.read_bytes() != original
        or json.loads(pending.read_bytes()) != manifest):
      raise ValueError('Detector release changed during installation')
    os.replace(pending, install)
  finally:
    pending.unlink(missing_ok=True)
  fd = os.open(DATA, os.O_RDONLY | os.O_DIRECTORY)
  try:
    os.fsync(fd)
  finally:
    os.close(fd)


def check_install():
  if os.geteuid() != 0 or DATA.resolve(strict=True) != DATA:
    raise PermissionError('Root or data directory mismatch')
  install = DATA / 'install.json'
  original = install.read_bytes()
  manifest = json.loads(original)
  source = (DATA / 'current').resolve(strict=True)
  if source.parent != DATA / 'releases':
    raise ValueError('Unrecognized detector release')
  if source.name != manifest['release']:
    migrate_public_install(source, install, original)
  else:
    verify_source(source, manifest)
  return source


def radar_journal_unit(body, archive):
  # The preserved collector owns the rotating, locked SSD spool and USB
  # snapshot. Extend only its journal allowlist, never edit its installation.
  collector = archive / 'tools/sidevision/diagnostics.py'
  expected = '81b785cdba8028beb972d0d11b9f7f6af1257df46a5cba18e5a0846495365fbd'
  try:
    if collector.resolve(strict=True) != collector or hashlib.sha256(collector.read_bytes()).hexdigest() != expected:
      return body
  except OSError:
    return body
  original = '-m tools.sidevision.diagnostics --root /run/carrot-data/sidevision-learning/diagnostics'
  extension = '''-c "from tools.sidevision import diagnostics as d; d.UNITS += ('n16-cutin-recording.service',); d.run()"'''
  return body.replace(original, extension)


def refresh_radar_logging(source, archive, links=Path('/run/n16-cutin')):
  # Older updaters only restart the observer/viewer. Pick up both logging
  # changes on an offroad service update, with no interruption of an active trip.
  try:
    link = json.loads((links / 'link.json').read_bytes())
    rec = json.loads((links / 'recording.json').read_bytes())
    if (link.get('connected') is not True or link.get('parked') is not True
        or not 0 <= time.monotonic() - link['updated'] < .3
        or rec.get('boot_id') != Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        or rec.get('state') not in ('waiting', 'complete') or (DATA / 'driving/.active.jsonl').exists()):
      return
    unit = 'n16-cutin-recording.service'
    pid = int(run('systemctl', 'show', unit, '-p', 'MainPID', '--value'))
    if pid <= 0 or Path(f'/proc/{pid}/cwd').resolve(strict=True) == source:
      return
    if not (archive / 'tools/sidevision/diagnostics.py').is_file():
      return
    run('systemctl', 'try-restart', '--no-block', 'sidevision-review-diagnostics.service', unit)
  except (OSError, TypeError, ValueError, KeyError, AttributeError, subprocess.SubprocessError):
    return


def unit(name, startup=False):
  python = '/opt/carrot-jetlink/venv/bin/python'
  if name == 'recording':
    return f"""[Unit]
Description=Save N16 detection and vehicle records on verified P gear
After=n16-cutin-receiver.service
RequiresMountsFor={DATA}
[Service]
User=jetlink
WorkingDirectory={DATA}/current
ExecStart={python} -B -m tools.n16_cutin.drive_recording
Environment=PYTHONDONTWRITEBYTECODE=1
UMask=0077
Nice=19
CPUWeight=1
CPUQuota=10%
MemoryMax=96M
IOWeight=10
IOSchedulingClass=idle
OOMScoreAdjust=800
NoNewPrivileges=yes
PrivateNetwork=yes
ProtectSystem=strict
ProtectHome=yes
ReadWritePaths=/run/n16-cutin {DATA}/driving
Restart=on-failure
RestartSec=5
TimeoutStopSec=60
"""
  if name == 'network':
    return f"""[Unit]
Description=Restore verified comma USB companion network
After=carrot-protected-storage.service
RequiresMountsFor={DATA}
[Service]
User=jetlink
WorkingDirectory={DATA}/current
ExecStart=/usr/bin/python3 -B -m tools.n16_cutin.network
Environment=PYTHONDONTWRITEBYTECODE=1
RuntimeDirectory=n16-cutin-network
RuntimeDirectoryMode=0755
UMask=0022
CapabilityBoundingSet=CAP_NET_ADMIN
AmbientCapabilities=CAP_NET_ADMIN
NoNewPrivileges=yes
ProtectSystem=strict
ProtectHome=yes
ProtectKernelTunables=yes
ReadWritePaths=/run/n16-cutin-network
MemoryMax=48M
CPUQuota=10%
Nice=19
OOMScoreAdjust=700
Restart=on-failure
RestartSec=2
TimeoutStopSec=5
"""
  common = f"""[Unit]
Description=N16 YOLO26s {name}
After=carrot-protected-storage.service carrot-jetlink.service
RequiresMountsFor={DATA}
[Service]
User=jetlink
WorkingDirectory={DATA}/current
Environment=PYTHONDONTWRITEBYTECODE=1
Environment=OPENBLAS_NUM_THREADS=1
Environment=OMP_NUM_THREADS=1
Environment=CUDA_CACHE_DISABLE=1
UMask=0077
RuntimeDirectory=n16-cutin
RuntimeDirectoryMode=0700
RuntimeDirectoryPreserve=yes
LimitCORE=0
Nice=15
CPUWeight=10
OOMScoreAdjust=700
Restart=on-failure
RestartSec=3
TimeoutStopSec=10
"""
  if name == 'web':
    return (
      common
      + f"""ExecStart={python} -B -m tools.n16_cutin.proxy
MemoryMax=96M
CPUQuota=15%
NoNewPrivileges=yes
ProtectSystem=strict
ReadWritePaths=/run/n16-cutin
"""
    )
  if name == 'receiver':
    return (
      common
      + f"""ExecStart={python} -B -m tools.n16_cutin.transport
MemoryMax=128M
CPUQuota=40%
NoNewPrivileges=yes
ProtectSystem=strict
ReadWritePaths=/run/n16-cutin
"""
    )
  if name == 'observer':
    if startup:
      common = common.replace(
        'After=carrot-protected-storage.service carrot-jetlink.service',
        'After=carrot-protected-storage.service carrot-jetlink-performance.service',
      )
    common += 'Environment=N16_CUTIN_STARTUP=' + ('--startup-before-host' if startup else '') + '\n'
    command = (
      f'{python} -B -m tools.n16_cutin.observe --engine {DATA}/models/cutin-384x256.plan'
      + ' --camera wide --input /run/n16-cutin/input.packet $N16_CUTIN_STARTUP'
    )
    return (
      common
      + f"""ExecStart={command}
MemoryMax=1400M
CPUQuota=75%
NoNewPrivileges=yes
PrivateNetwork=yes
ProtectSystem=strict
ProtectHome=yes
ReadOnlyPaths=/dev/shm
InaccessiblePaths=-/run/carrot-data/sidevision-learning
ReadWritePaths=/run/n16-cutin
"""
    )
  if name == 'viewer':
    # Keep the preserved signed updater/network/settings management available.
    # These actions already have their own same-origin and parking checks.
    return (
      common
      + f"""ExecStart={python} -B -m tools.n16_cutin.viewer
MemoryHigh=384M
MemoryMax=640M
CPUQuota=75%
"""
    )
  raise ValueError(name)


def prewarm_allowed(host=Path('/opt/carrot-jetlink'), ready=Path('/run/carrot-jetlink-boot-ready.json')):
  # With a Springbok plan installed, the previous boot's N16 selection is
  # insufficient. Let the USB gate choose the host before allocating GPU RAM.
  # The ordinary observer path can still warm N16 on a fresh parked link.
  plans = (host / 'cache/engines' / (prefix + '.trt10.3.0.Orin-sm87.plan')
           for prefix in ('833d8f965c5db6dc', '74830595ed4276e9'))
  if not any(p.is_file() for p in plans) or not (host / 'boot-update-required').is_file():
    return True
  return verified_n16_boot(host, ready)


def verified_n16_boot(host, ready):
  return verified_boot(host, ready, N16_HOSTS)


def verified_boot(host, ready, allowed):
  try:
    gate = json.loads(ready.read_bytes())
    return (gate['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
            and gate['source_commit'] == (host / 'current/SOURCE_COMMIT').read_text().strip()
            and gate['source_commit'] in allowed)
  except (OSError, ValueError, KeyError, TypeError):
    return False


def restore():
  source = check_install()
  sys.path.insert(0, str(source))
  from tools.n16_cutin.project_manager import boot_units
  recordings = DATA / 'driving'
  if recordings.is_symlink():
    raise ValueError('Unexpected driving record link')
  recordings.mkdir(mode=0o700, exist_ok=True)
  import pwd
  account = pwd.getpwnam('jetlink')
  os.chown(recordings, account.pw_uid, account.pw_gid)
  # The boot reservation is consumed as the unprivileged viewer owner. Opening
  # the app or restarting services in the scheduling boot cannot activate it.
  if (DATA / 'restore-on-boot.json').is_file():
    try:
      subprocess.run(['/usr/bin/python3', '-B', '-m', 'tools.n16_cutin.checkpoint', 'jetson'],
                     cwd=source, user='jetlink', group='jetlink', extra_groups=[], check=True, timeout=12)
    except (OSError, subprocess.SubprocessError) as exc:
      print('Viewer boot restore deferred: ' + str(exc)[:140], file=sys.stderr)
    source = check_install()
  units = Path('/run/systemd/system')
  if units.resolve() != units:
    raise ValueError('Unexpected runtime unit directory')
  for name in UNITS:
    path = units / name
    body = unit(name.removeprefix('n16-cutin-').removesuffix('.service')).encode()
    if path.is_symlink():
      raise ValueError('Unexpected existing service link')
    path.write_bytes(body)
  run('systemctl', 'daemon-reload')
  project_units = boot_units()
  # Prime the optional GPU context before native inference starts at boot.
  # A missing/broken observer must not prevent or repeatedly interrupt N16.
  if project_units is None and run('systemctl', 'show', 'carrot-jetlink.service', '-p', 'MainPID', '--value') == '0' and prewarm_allowed():
    observer = units / 'n16-cutin-observer.service'
    observer.write_text(unit('observer', startup=True))
    run('systemctl', 'daemon-reload')
    began = time.monotonic()
    run('systemctl', 'start', '--no-block', 'n16-cutin-observer.service')
    ready = False
    while time.monotonic() - began < 5:
      try:
        state = json.loads(Path('/run/n16-cutin/status.json').read_bytes())
        ready = state.get('engine_ready') is True and state.get('updated', 0) >= began
      except (OSError, ValueError, TypeError):
        pass
      if ready:
        break
      time.sleep(0.05)
    if not ready:
      subprocess.run(['systemctl', 'stop', 'n16-cutin-observer.service'], check=False, timeout=12)
    observer.write_text(unit('observer'))
    run('systemctl', 'daemon-reload')
  run('systemctl', 'start', '--no-block', *(project_units or UNITS))
  # Viewer-only utilities do not restore any old inference or collection unit.
  archive = Path('/run/carrot-data/sidevision-learning')
  expected = {
    'systemd/sidevision-review-usb.service': 'bb0c93b2bdf7e4a9b5c77751eb8e44d131f5a39adf836d25259de7e3590429c9',
    'systemd/sidevision-review-diagnostics.service': '95f6aa2697c4a07539830c94b944ff9a171433a60a6010eaf99d762e568fd642',
    'app-updater/recording_worker.py': '68f13cf12767ed86020f0b7499a19134ec52fca196ef0847e6bcc7eb34127409',
    'app-updater/app_updater.py': '7c7d77e2b39746dbf1ca54049b334505f7cadd1d8c9e810a3a0b44e900cd9c46',
  }
  try:
    for name, digest in expected.items():
      path = archive / name
      if path.resolve(strict=True) != path or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Preserved viewer utility changed')
    helpers = []
    extended = False
    for worker in ('usb', 'diagnostics'):
      name = 'sidevision-review-' + worker + '.service'
      path = units / name
      if path.is_symlink():
        raise ValueError('Unexpected utility service link')
      body = (archive / 'systemd' / name).read_text()
      body = '\n'.join(line for line in body.splitlines() if not line.startswith('ExecStartPost=')) + '\n'
      body = body.replace('Nice=10', 'Nice=19').replace('MemoryHigh=768M', 'MemoryHigh=128M').replace('MemoryMax=1200M', 'MemoryMax=256M')
      body = body.replace('[Service]\n', '[Service]\nCPUWeight=1\nCPUQuota=15%\nOOMScoreAdjust=800\n')
      if worker == 'diagnostics':
        updated = radar_journal_unit(body, archive)
        extended = body != updated
        body = updated
      path.write_text(body)
      helpers.append(name)
    run('systemctl', 'daemon-reload')
    run('systemctl', 'start', '--no-block', *helpers)
    if extended:
      refresh_radar_logging(source, archive)
  except (OSError, ValueError, subprocess.SubprocessError) as exc:
    print('Viewer utility unavailable: ' + str(exc)[:180], file=sys.stderr)
  return source


def register():
  source = check_install()
  device = run('findmnt', '-n', '-o', 'SOURCE', '--target', '/')
  if not re.fullmatch(r'/dev/(nvme\d+n\d+|mmcblk\d+)p1', device) or run('findmnt', '-n', '-o', 'FSTYPE', '--target', '/') != 'ext4':
    raise ValueError('Unrecognized protected system partition')
  body = f"""[Unit]
Description=Restore N16 YOLO26s camera and viewer connections
After=carrot-protected-storage.service carrot-jetlink-performance.service
Before=carrot-jetlink.service
RequiresMountsFor={DATA}
ConditionPathExists={DATA}/install.json
[Service]
Type=oneshot
ExecStart=/usr/bin/python3 -B {DATA}/current/tools/n16_cutin/bootstrap.py restore
RemainAfterExit=yes
TimeoutStartSec=30
[Install]
WantedBy=multi-user.target
""".encode()
  directory = Path('/usr/lib/systemd/system')
  path, link = directory / NAME, directory / 'multi-user.target.wants' / NAME
  previous = body.replace(b' carrot-jetlink-performance.service', b'')
  original = previous.replace(b'Before=carrot-jetlink.service\n', b'')
  if path.is_symlink() or path.exists() and path.read_bytes() not in (body, previous, original):
    raise FileExistsError('Different bootstrap already registered')
  if link.is_symlink() and os.readlink(link) != '../' + NAME or link.exists() and not link.is_symlink():
    raise FileExistsError('Different bootstrap startup link')
  # Reuse the already installed, verified read-only protection restoration code.
  sys.path.insert(0, '/run/carrot-data/sidevision-learning')
  from tools.sidevision.boot import temporary_writable  # noqa: TID251  Existing protected-OS installer.

  with temporary_writable('/', device):
    if not path.exists() or path.read_bytes() != body:
      temporary = path.with_suffix('.update')
      if temporary.exists() or temporary.is_symlink():
        raise FileExistsError('Bootstrap update already exists')
      with temporary.open('xb') as f:
        f.write(body)
        f.flush()
        os.fsync(f.fileno())
      temporary.chmod(0o644)
      temporary.replace(path)
    if not link.is_symlink():
      link.symlink_to('../' + NAME)
  run('systemctl', 'daemon-reload')
  return source


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('action', choices=('register', 'restore'))
  args = parser.parse_args()
  register() if args.action == 'register' else restore()
