"""One-time public SSD provisioning, before the first N16 process starts.

Installed on read-only APP. Only DATA changes. The regular parked updater and
its preferences are deliberately independent of this provisioning step.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import fcntl
import json
import os
import re
import stat
import sys
import time
import urllib.request

ROOT = Path('/run/carrot-data/n16-cutin')
RAW = 'https://raw.githubusercontent.com/go1sk1/carrot-wip-yolo26s/'
CHANNEL = RAW + 'jetson-updates/updates/n16-cutin/channel.json'
MODEL = '01effc679eb46d6036ce0302673a87fe2dcfcc95a679daeeb929679e53c3647a'
ENGINE = '6d92d8853731f78395f1ff8f0f2fe0406f6072ef88cae725f057ba6653d67033'
ORIGINAL = '17ebba5c7a9380073ded88b4a2d995e61224b5682e38f141ec4090305a8239d1'
MIN_VERSION = '2026.12.22.09'
DONE = 'first-update.json'


def check(condition, message):
    if not condition:
        raise ValueError(message)


def get(url, limit):
    check(url.startswith(RAW), 'Unexpected origin')
    req = urllib.request.Request(url, headers={'User-Agent': 'YOLO-SSD-FirstBoot',
                                             'Cache-Control': 'no-cache', 'Accept-Encoding': 'identity'})
    with urllib.request.urlopen(req, timeout=12) as response:
        check(response.status == 200 and response.url == url, 'Unexpected download response')
        data = response.read(limit + 1)
    check(0 < len(data) <= limit, 'Invalid download size')
    return data


def version(text):
    check(re.fullmatch(r'20\d\d\.\d\d\.\d\d\.\d{1,5}', text), 'Invalid version')
    return tuple(map(int, text.split('.')))


def channel(fetch):
    # Do not accept a locally cached channel as proof of a successful first boot.
    info = json.loads(fetch(CHANNEL + '?first_boot=' + os.urandom(8).hex(), 65536))
    check(info['schema'] == 1 and info['model'] == MODEL and info['engine_sha256'] == ENGINE,
          'This SSD needs a compatible N16 release')
    check(version(info['version']) >= version(MIN_VERSION), 'Stale public channel')
    check(re.fullmatch('[0-9a-f]{40}', info['source_commit']), 'Invalid revision')
    files = info['files']
    check(isinstance(files, dict) and 20 <= len(files) <= 256, 'Incomplete file set')
    for name, value in files.items():
        check(re.fullmatch(r'tools/n16_cutin/[a-zA-Z0-9_-]+\.(py|css|js|md|sh)', name)
              and re.fullmatch('[0-9a-f]{64}', value), 'Invalid source member')
    for module in ('__init__', 'bootstrap', 'update', 'observe', 'viewer', 'transport', 'wire', 'network',
                   'proxy', 'usb_session', 'detector', 'comma', 'consumer'):
        check(f'tools/n16_cutin/{module}.py' in files, 'Missing required module')
    return info


def sync_dir(path):
    fd = os.open(path, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def plain(path):
    st = path.lstat()
    check(stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and path.resolve() == path, 'Unexpected file link')
    return path.read_bytes()


def atomic(path, data=None, link=None):
    tmp = path.with_name('.first-tmp-' + path.name)
    # A power cut may have interrupted our previous write or symlink switch.
    if tmp.is_symlink() or tmp.is_file():
        tmp.unlink()
    if link is not None:
        tmp.symlink_to(link)
    else:
        with tmp.open('xb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def encode(value):
    return (json.dumps(value, separators=(',', ':')) + '\n').encode()


def verify(directory, manifest):
    check(directory.resolve(strict=True) == directory, 'Untrusted source directory')
    check(json.loads(plain(directory / 'manifest.json')) == manifest, 'Metadata mismatch')
    expected = {'manifest.json', 'tools', 'tools/n16_cutin'} | set(manifest['files'])
    check({str(x.relative_to(directory)) for x in directory.rglob('*')} == expected,
          'Unexpected files in release')
    for name, checksum in manifest['files'].items():
        data = plain(directory / name)
        check(sha256(data).hexdigest() == checksum, 'File hash mismatch')
        if name.endswith('.py'):
            compile(data, name, 'exec')


def prepare(root, info, fetch):
    commit = info['source_commit']
    releases = root / 'releases'
    dest = releases / commit[:12]
    meta = dict(format=1, release=dest.name, source_commit=commit, component_version=info['version'],
                engine_sha256=ENGINE, files=info['files'])
    if dest.exists() or dest.is_symlink():
        verify(dest, meta)
        return dest, meta

    # Partial downloads are never selected. A retry reuses only files matching the pinned manifest.
    stage = releases / ('.first-' + commit)
    for folder in (stage, stage / 'tools', stage / 'tools/n16_cutin'):
        folder.mkdir(mode=0o700, exist_ok=True)
        check(folder.resolve(strict=True) == folder, 'Untrusted staging path')

    def download(pair):
        name, expected = pair
        path = stage / name
        if path.exists() and sha256(plain(path)).hexdigest() == expected:
            return
        data = fetch(RAW + commit + '/' + name, 1 << 20)
        check(sha256(data).hexdigest() == expected, 'Downloaded source hash mismatch')
        atomic(path, data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(download, meta['files'].items()))
    atomic(stage / 'manifest.json', encode(meta))
    verify(stage, meta)
    sync_dir(stage / 'tools')
    sync_dir(stage)
    stage.rename(dest)
    sync_dir(releases)
    return dest, meta


def provision(root=ROOT, fetch=get):
    check(root.resolve(strict=True) == root and (root / 'releases').resolve(strict=True) == root / 'releases',
          'Unexpected installation path')
    if (root / DONE).exists():
        return False
    for name in ('checkpoint.json', 'restore-on-boot.json', 'link.key'):
        check(not (root / name).exists(), 'Provisioning is only for a new public install')
    install = root / 'install.json'
    current = root / 'current'
    active = current.resolve(strict=True)
    check(current.is_symlink() and active.parent == root / 'releases', 'Invalid current release')
    previous = plain(active / 'manifest.json')
    if install.is_symlink():
        check(os.readlink(install) == 'current/manifest.json', 'Unrecognized install link')
    else:
        check(plain(install) == previous and sha256(previous).hexdigest() == ORIGINAL, 'Not the public base')
    installed = json.loads(previous)
    info = channel(fetch)
    check(version(info['version']) > version(installed['component_version']) or
          (info['source_commit'] == installed['source_commit'] and info['version'] == installed['component_version']),
          'Refusing a rollback')
    check(sha256(plain(root / 'models/cutin-384x256.plan')).hexdigest() == ENGINE, 'Engine mismatch')
    print('First boot verifying', info['version'], info['source_commit'], flush=True)
    dest, meta = prepare(root, info, fetch)
    # If the channel moved during the download, retry the new revision before starting the viewer.
    check(channel(fetch) == info, 'Channel changed during provisioning')
    check(not (root / DONE).exists() and current.resolve() == active, 'Concurrent selection')
    if not install.is_symlink():
        atomic(install, link='current/manifest.json')
    if active != dest:
        atomic(current, link='releases/' + dest.name)
    check(current.resolve(strict=True) == dest and json.loads(install.read_bytes()) == meta, 'Switch failed')
    verify(dest, meta)
    now = time.time()
    atomic(root / 'update-check.json', encode(dict(checked_at=now, release=info, error=None)))
    atomic(root / DONE, encode(dict(version=info['version'], source_commit=info['source_commit'],
                                    verified_files=len(info['files']), completed_at=now)))
    print('First boot complete', info['version'], flush=True)
    return True


def main():
    check(os.geteuid() == 1000 and ROOT.parent.is_mount(), 'DATA is unavailable or wrong account')
    os.umask(0o077)
    fd = os.open(ROOT, os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        provision()
    finally:
        os.close(fd)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        print('First update pending, will retry:', type(error).__name__, str(error)[:160], file=sys.stderr)
        sys.exit(1)
