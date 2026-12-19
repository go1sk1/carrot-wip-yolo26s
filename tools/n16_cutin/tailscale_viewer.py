"""Opt-in Tailscale for the N16 viewer. Runs as jetlink, never installs a system service."""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import secrets
import stat
import subprocess
import tarfile
import tempfile
import time

from aiohttp import ClientError, ClientSession, ClientTimeout, UnixConnector, web

from . import update

DATA = update.ROOT / 'tailscale'
SOCKET = Path('/run/n16-cutin/tailscaled.sock')
PACKAGE = 'tailscale_1.106.6_arm64'
URL = 'https://pkgs.tailscale.com/stable/' + PACKAGE + '.tgz'
SIZE = 38461748
SHA256 = '76acc25127c51ea02241030e996e986144d8b9e1097140bba84bd37853ed0c28'
BIN = {'tailscale': 'd260234fea46a964294aa893207d5b1ad8c38e04f5a025a70487ffc3ad53967b',
       'tailscaled': 'f0e9465e0ecf2fdc7a2761de795f2038f71c713042f070fc2051dde86f562174'}
LOGIN = re.compile(r'https://login\.tailscale\.com/a/[A-Za-z0-9_-]{6,128}')
VPN_NETWORK = ipaddress.IPv4Network('100.64.0.0/10')
LAN = tuple(map(ipaddress.IPv4Network, ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')))
LEGACY = (Path('/run/carrot-data/tailscale/bin/tailscale'), Path('/usr/bin/tailscale'),
          Path('/usr/local/bin/tailscale'), Path('/run/tailscale/tailscaled.sock'))


def digest(path):
  h = hashlib.sha256()
  with path.open('rb') as f:
    for block in iter(lambda: f.read(256 * 1024), b''):
      h.update(block)
  return h.hexdigest()


def private_dir(path):
  path.mkdir(mode=0o700, exist_ok=True)
  info = path.lstat()
  if (path.resolve(strict=True) != path or not stat.S_ISDIR(info.st_mode)
      or info.st_uid != os.geteuid() or info.st_mode & 0o077):
    raise PermissionError('Unsafe state path')


def check_bins(path):
  for name, checksum in BIN.items():
    exe = path / name
    info = exe.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.geteuid()
        or info.st_mode & 0o077 or exe.resolve() != exe or digest(exe) != checksum):
      raise PermissionError('Unverified Tailscale binary')


def unpack(archive, staging):
  if archive.stat().st_size != SIZE or digest(archive) != SHA256:
    raise ValueError('Package checksum mismatch')
  private_dir(staging)
  with tarfile.open(archive, 'r:gz') as tar:
    for name in BIN:
      entry = tar.getmember(PACKAGE + '/' + name)
      if not entry.isfile() or entry.size > 64 * 1024**2:
        raise ValueError('Unexpected archive member')
      dest = staging / name
      with tar.extractfile(entry) as src, dest.open('xb') as out:
        for block in iter(lambda: src.read(256 * 1024), b''):
          out.write(block)
        out.flush()
        os.fsync(out.fileno())
      dest.chmod(0o700)
  check_bins(staging)


def storage():
  mount = DATA.parent.parent
  if not mount.is_mount() or platform.machine() not in ('aarch64', 'arm64') or os.geteuid() == 0:
    raise PermissionError('Expected the unprivileged Jetson SSD viewer')
  private_dir(DATA)
  if DATA.stat().st_dev != mount.stat().st_dev:
    raise PermissionError('Wrong disk')


def serial():
  # Read only the backing NVMe controller of CARROT_DATA, never other attached disks.
  dev = DATA.parent.stat().st_dev
  part = Path(f'/sys/dev/block/{os.major(dev)}:{os.minor(dev)}').resolve(strict=True)
  if not re.fullmatch(r'nvme\d+n\d+p\d+', part.name):
    raise ValueError('Use hotspot')
  value = (part.parent.parent / 'serial').read_text('ascii').strip().upper()
  if not re.fullmatch(r'[A-Z0-9._ -]{6,64}', value) or len(set(value)) < 3:
    raise ValueError('Use hotspot')
  return value


def internet_gateway(local, peer):
  # A hotspot host is the directly connected Wi-Fi default gateway. Other LAN
  # clients (including other tethered phones) must prove disk possession.
  def routes(*args):
    return json.loads(subprocess.check_output(['/usr/sbin/ip', '-j', '-4', 'route', *args], timeout=2))
  direct = routes('get', peer, 'from', local)[0]
  if direct.get('gateway') or not direct.get('dev'):
    raise ValueError('Direct connections only')
  return any(item.get('gateway') == peer and item.get('dev') == direct['dev'] for item in routes('show', 'default'))


def updating():
  # Network enrollment is independent of the vehicle and of the USB link.
  job = update.read(update.ROOT / 'update-job.json', {})
  return (job.get('state') in ('queued', 'running') and job.get('boot_id') == update.boot_id()
          and 0 <= time.monotonic() - job.get('updated', 0) < 180)


async def install():
  storage()
  usage = os.statvfs(DATA)
  if usage.f_bavail * usage.f_frsize < 192 * 1024**2:
    raise OSError('SSD space')
  with tempfile.TemporaryDirectory(prefix='.install-', dir=DATA) as tmp:
    archive = Path(tmp) / 'download'
    staging = Path(tmp) / 'bin'
    async with ClientSession(timeout=ClientTimeout(total=120, connect=10, sock_read=20), auto_decompress=False) as client:
      # The package service can redirect to its CDN. Only fetch via HTTPS.
      target = URL
      for _ in range(4):
        async with client.get(target, allow_redirects=False) as resp:
          if resp.status in (301, 302, 303, 307, 308):
            target = resp.headers.get('Location', '')
            if not re.fullmatch(r'https://(?:pkgs\.tailscale\.com|dl\.tailscale\.com|pkgs\.tailscale\.com\.s3\.amazonaws\.com)/[A-Za-z0-9_./-]+', target):
              raise ValueError('Redirect')
            continue
          if resp.status != 200 or resp.content_length not in (SIZE, None):
            raise ValueError('Invalid response')
          with archive.open('xb') as f:
            async for block in resp.content.iter_chunked(256 * 1024):
              if f.tell() + len(block) > SIZE:
                raise ValueError('Oversize')
              f.write(block)
          break
    await asyncio.to_thread(unpack, archive, staging)
    if updating() or (DATA / 'bin').exists() or any(path.exists() for path in LEGACY):
      raise ValueError('Existing installation')
    staging.rename(DATA / 'bin')


def local_request(request, wifi):
  try:
    local, peer = request.transport.get_extra_info('sockname')[0], request.remote
    if (local in wifi and all(any(ipaddress.IPv4Address(ip) in net for net in LAN) for ip in (local, peer))
        and local != peer and request.host == local + ':8787'
        and request.headers.get('Origin') == 'http://' + request.host
        and request.headers.get('Sec-Fetch-Site') != 'cross-site' and request.content_type == 'application/json'
        and not request.query_string and not request.headers.get('Content-Encoding')
        and 0 < (request.content_length or 0) <= 512):
      return local, peer
  except (AttributeError, IndexError, ValueError, TypeError):
    pass
  raise web.HTTPForbidden()


class Owner:
  def __init__(self):
    self.pending = {}
    self.attempts = []

  def issue(self, pair):
    now = time.monotonic()
    self.pending = {key: item for key, item in self.pending.items() if item[1] > now}
    if len(self.pending) >= 24:
      raise web.HTTPTooManyRequests()
    nonce = secrets.token_hex(24)
    direct = internet_gateway(*pair)
    self.pending[pair] = (nonce, now + 120, direct)
    return {'nonce': nonce, 'serial': not direct}

  def verify(self, pair, body):
    now = time.monotonic()
    nonce, deadline, direct = self.pending.pop(pair, ('', -1, False))
    if deadline < now or not nonce or body.get('nonce') != nonce:
      return False
    if direct:
      return internet_gateway(*pair) and body.get('proof') == ''
    self.attempts = [t for t in self.attempts if now - t < 300]
    if len(self.attempts) >= 5:
      raise web.HTTPTooManyRequests()
    self.attempts.append(now)
    expected = hmac.digest(serial().encode(), ('carrot-jetson:' + nonce).encode(), 'sha256').hex()
    proof = body.get('proof')
    return isinstance(proof, str) and re.fullmatch(r'[a-f0-9]{64}', proof) and hmac.compare_digest(expected, proof)


def public_status(value):
  backend = value.get('BackendState')
  if backend == 'Running':
    for addr in value.get('TailscaleIPs') or []:
      ip = ipaddress.ip_address(addr)
      if ip in VPN_NETWORK:
        return 'ready', str(ip)
  return {'NeedsLogin': 'login', 'NeedsMachineAuth': 'approve'}.get(backend, 'starting'), None


async def stop(process):
  if process and process.returncode is None:
    with contextlib.suppress(ProcessLookupError):
      process.terminate()
    try:
      await asyncio.wait_for(process.wait(), 3)
    except asyncio.TimeoutError:
      with contextlib.suppress(ProcessLookupError):
        process.kill()
      await process.wait()


async def launch(exe, *args):
  return await asyncio.create_subprocess_exec(str(DATA / 'bin' / exe), *args, cwd=DATA,
    env={'PATH': '/usr/bin:/bin:/usr/sbin:/sbin', 'HOME': str(DATA), 'GOMAXPROCS': '2', 'LANG': 'C'},
    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class VPN:
  def __init__(self, network):
    self.network = network
    self.owner = Owner()
    self.lock = asyncio.Lock()
    self.daemon = self.cli = None
    self.phase = 'external' if any(p.exists() for p in LEGACY) else 'absent'
    self.ip = None
    self.last = 0.0
    self.retry_at = 0.0

  def describe(self):
    if self.ip and not 0 <= time.monotonic() - self.last < 15:
      return 'starting', None
    return self.phase, self.ip

  def addresses(self, original):
    value = original()
    phase, ip = self.describe()
    if phase != 'external':
      value['vpn'] = [ip] if ip else []
      value['errors'] = dict(value.get('errors', {}))
      if ip:
        value['errors'].pop('vpn', None)
      else:
        value['errors']['vpn'] = 'Tailscale이 설치되지 않았습니다.' if phase == 'absent' else 'Tailscale 연결 대기 중'
    return value

  async def status(self):
    async with ClientSession(connector=UnixConnector(path=str(SOCKET)), timeout=ClientTimeout(total=2)) as client:
      async with client.get('http://local-tailscaled.sock/localapi/v0/status?peers=false') as resp:
        if resp.status != 200:
          raise OSError('Daemon not ready')
        value = await resp.json(content_type=None)
    self.phase, self.ip = public_status(value)
    self.last = time.monotonic()
    return value.get('AuthURL') or ''

  async def start(self):
    if self.daemon and self.daemon.returncode is None:
      return
    if any(path.exists() for path in LEGACY):
      self.phase, self.ip = 'external', None
      return
    storage()
    private_dir(DATA / 'state')
    self.phase, self.ip = 'starting', None
    await asyncio.to_thread(check_bins, DATA / 'bin')
    self.daemon = await launch('tailscaled', '--tun=userspace-networking', '--socket=' + str(SOCKET),
                               '--statedir=' + str(DATA / 'state'), '--no-logs-no-support')

  async def monitor(self):
    # No network or package action on an unconfigured SSD. The installed viewer
    # service starts after the data mount on every boot, including read-only OS boots.
    while True:
      if not self.lock.locked() and self.phase != 'external' and (DATA / 'bin').is_dir():
        async with self.lock:
          try:
            if not self.daemon or self.daemon.returncode is not None:
              self.ip = None
              if time.monotonic() >= self.retry_at:
                self.retry_at = time.monotonic() + 30
                await self.start()
            elif self.phase != 'external':
              await self.status()
          except (ClientError, OSError, ValueError, TypeError, asyncio.TimeoutError):
            self.phase, self.ip = 'error', None
      await asyncio.sleep(3)

  async def setup(self):
    if self.phase == 'external' or any(path.exists() for path in LEGACY):
      return {'state': 'external'}
    if not (DATA / 'bin').exists():
      self.phase = 'installing'
      try:
        await install()
      except BaseException:
        self.phase = 'absent'
        raise
    await self.start()
    if self.phase == 'external':
      return {'state': 'external'}
    requested = False
    for _ in range(55):
      if self.daemon.returncode is not None:
        raise OSError('Daemon stopped')
      try:
        url = await self.status()
      except (ClientError, OSError, asyncio.TimeoutError):
        await asyncio.sleep(.3)
        continue
      if self.phase in ('ready', 'approve'):
        return {'state': self.phase}
      if self.phase == 'login':
        if not requested:
          # Never force reauthentication, log out, change DNS, install routes,
          # replace a profile or enable Tailscale SSH.
          if not self.cli or self.cli.returncode is not None:
            self.cli = await launch('tailscale', '--socket=' + str(SOCKET), 'up', '--accept-dns=false',
                                    '--accept-routes=false', '--ssh=false', '--timeout=180s')
          requested = True
        elif LOGIN.fullmatch(url):
          return {'state': 'login', 'url': url}
      await asyncio.sleep(.3)
    raise TimeoutError('Sign-in not ready')

  async def lifecycle(self, app):
    task = asyncio.create_task(self.monitor())
    try:
      yield
    finally:
      task.cancel()
      await asyncio.gather(task, return_exceptions=True)
      await stop(self.cli)
      await stop(self.daemon)

  async def handle(self, request):
    pair = local_request(request, self.network.snapshot()['wifi'])
    headers = {'Cache-Control': 'no-store', 'Referrer-Policy': 'no-referrer'}
    def reply(data, code=200):
      return web.json_response(data, status=code, headers=headers)
    try:
      body = await asyncio.wait_for(request.json(), 2)
    except (asyncio.TimeoutError, ValueError, TypeError):
      raise web.HTTPBadRequest() from None
    if self.lock.locked():
      return reply({'state': 'busy'}, 409)
    async with self.lock:
      if updating():
        return reply({'state': 'busy'}, 409)
      try:
        if body == {'action': 'challenge'}:
          return reply(await asyncio.to_thread(self.owner.issue, pair))
        if not isinstance(body, dict) or set(body) != {'action', 'nonce', 'proof'} or body['action'] != 'install':
          raise web.HTTPBadRequest()
        if not await asyncio.to_thread(self.owner.verify, pair, body):
          return reply({'state': 'denied'}, 403)
      except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return reply({'state': 'hotspot'}, 403)
      try:
        result = await self.setup()
        if self.ip:
          await self.network.refresh()
        return reply(result)
      except (ClientError, OSError, ValueError, tarfile.TarError, asyncio.TimeoutError):
        return reply({'state': 'retry'}, 503)


def attach(app):
  network = app['viewer_network']
  service = VPN(network)
  original = network.reader
  network.reader = lambda: service.addresses(original)
  app.router.add_post('/api/n16-cutin/tailscale', service.handle)
  app.cleanup_ctx.append(service.lifecycle)
  return service
