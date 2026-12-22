"""Add first-boot provisioning to a disposable file. Run in a private Linux mount/network namespace."""
import argparse
import contextlib
import os
from pathlib import Path
import re
import subprocess
import tempfile

import first_update as first
from common import (BASE, BASE_COMMIT, BASE_SHA, ENGINE, MODEL, SIZE, VIEWER,
                    digest, read, require, save, validate)

HOST = '0cb67d46cc4ac448326cc9b272ebfebdc6fde797'
META = 'etc/sidevision-image.json'


def run(*args):
    return subprocess.check_output([str(x) for x in args], text=True).strip()


@contextlib.contextmanager
def attached(image, readonly):
    require(image.name == 'working.img' and image.resolve(strict=True) == image and image.is_file()
            and image.stat().st_size == SIZE and image.stat().st_nlink == 1, 'Not the work file')
    opts = ['-r'] if readonly else []
    dev = run('losetup', '-fP', '--show', *opts, image)
    try:
        require(re.fullmatch('/dev/loop[0-9]+', dev) and
                Path(run('losetup', '-n', '-O', 'BACK-FILE', dev)).resolve() == image, 'Unexpected loop target')
        require(run('blockdev', '--getro', dev) == str(int(readonly)), 'Unexpected block mode')
        for n in (1, 16, 17):
            require(Path(dev + 'p' + str(n)).is_block_device(), 'Missing image partition')
        yield dev
    finally:
        run('losetup', '-d', dev)


@contextlib.contextmanager
def mounts(dev, readonly):
    with contextlib.ExitStack() as stack:
        root = Path(tempfile.mkdtemp(prefix='yolo-ssd-'))
        stack.callback(root.rmdir)
        for part, name in [(1, 'app'), (17, 'data'), (16, 'setup')]:
            if not readonly and part == 16:
                continue
            path = root / name
            path.mkdir()
            stack.callback(path.rmdir)
            mode = 'ro' if readonly else 'rw'
            if readonly and part != 16:
                mode += ',noload'
            unit = dev + 'p' + str(part)
            run('mount', '-t', 'vfat' if part == 16 else 'ext4',
                '-o', mode + ',nodev,nosuid,noexec', unit, path)
            stack.callback(run, 'umount', path)
            require(path.is_mount() and run('findmnt', '-n', '-o', 'SOURCE', '--target', path) == unit
                    and bool(os.statvfs(path).f_flag & os.ST_RDONLY) == readonly, 'Unexpected mount')
        yield root


def public(root):
    app, data = root / 'app', root / 'data'
    n = data / 'n16-cutin'
    meta = read(app / META)
    require(meta['edition'] == 'public-usb' and meta['usb_boot_gate'] and meta['jetlink'] == HOST
            and meta['engine_sha256'] == ENGINE and meta['model']['sha256'] == MODEL
            and meta['viewer'] == VIEWER and meta['settings_owner'] == 'comma'
            and not any(meta[k] for k in ('personal_credentials_included', 'personal_checkpoint_included',
                                         'detector_automatic_updates', 'physical_boot_tested')), 'Invalid edition')
    require({x.name for x in n.iterdir()} == {'current', 'models', 'install.json', 'releases', 'update-config.json'}
            and read(n / 'update-config.json') == {'enabled': False}, 'Unexpected private data or updater settings')
    for folder in ['etc/NetworkManager/system-connections', 'home/jetlink', 'root']:
        require(not any((app / folder).iterdir()), 'Non-empty personal directory')
    for folder in ['private', 'sessions', 'diagnostics', 'candidates']:
        require(not any((data / 'sidevision-learning' / folder).iterdir()), 'Private viewer data')
    require(not list((app / 'etc/ssh').glob('ssh_host_*')) and not (app / 'etc/machine-id').read_bytes()
            and not (data / 'identity').exists() and not (data / 'sidevision-learning/install-state.json').exists()
            and not (app / 'var/lib/carrot-jetlink/provisioned.json').exists(), 'Provisioned system')
    require((n / 'current').readlink() == Path('releases') / meta['source_commit'][:12], 'Wrong activation')
    return meta


FILES = {
    'first_update.py': 'usr/lib/carrot-jetlink-storage/first_update.py',
    'n16-first-update.timer': 'etc/systemd/system/n16-first-update.timer',
    'n16-first-update.service': 'etc/systemd/system/n16-first-update.service',
    '20-first-update.conf': 'etc/systemd/system/n16-cutin-bootstrap.service.d/20-first-update.conf',
}
LINK = 'etc/systemd/system/timers.target.wants/n16-first-update.timer'


def preload(data, channel, bundle):
    """Replace only the verified factory N16 release in the disposable public disk."""
    n = data / 'n16-cutin'
    old = n / 'releases' / BASE_COMMIT[:12]
    require((n / 'current').resolve(strict=True) == old and
            digest(n / 'install.json') == first.ORIGINAL and
            digest(old / 'manifest.json') == first.ORIGINAL, 'Wrong base release')
    original = read(n / 'install.json')
    first.verify(old, original)
    require((n / 'releases').resolve(strict=True) == n / 'releases' and
            {old} == set((n / 'releases').iterdir()), 'Unexpected release tree')

    def local(url, limit):
        prefix = first.RAW + channel['source_commit'] + '/'
        require(url.startswith(prefix) and url[len(prefix):] in channel['files'], 'Unpinned source')
        member = first.plain(bundle / url[len(prefix):])
        require(len(member) <= limit, 'Oversized source')
        return member

    src, manifest = first.prepare(n, channel, local)
    require(src != old and manifest['component_version'] == first.MIN_VERSION, 'Bad embedded version')
    first.atomic(n / 'current', link='releases/' + src.name)
    first.atomic(n / 'install.json', link='current/manifest.json')
    for path in (n / 'current', n / 'install.json', src, *src.rglob('*')):
        os.chown(path, 1000, 1000, follow_symlinks=False)
        if not path.is_symlink():
            path.chmod(0o700 if path.is_dir() else 0o600)
    first.verify(src, manifest)
    require(read(n / 'install.json') == manifest, 'Failed to activate factory release')
    # Unlink only the known public files, after verifying their replacements.
    for name in [*original['files'], 'manifest.json']:
        (old / name).unlink()
    for folder in (old / 'tools/n16_cutin', old / 'tools', old):
        folder.rmdir()
    first.sync_dir(n / 'releases')
    run('sync', '-f', data)


def install(root, channel, bundle):
    app = root / 'app'
    meta = read(app / META)
    require(meta['version'] == BASE and meta['source_commit'] == BASE_COMMIT and meta['edition'] == 'public-usb',
            'Not the verified public image')
    for name, target in FILES.items():
        out = app / target
        require(out.parent.resolve(strict=True) == out.parent, 'Unexpected parent')
        with out.open('xb') as stream:
            stream.write(Path(__file__).with_name(name).read_bytes())
        out.chmod(0o644)
    link = app / LINK
    require(link.parent.resolve(strict=True) == link.parent, 'Unexpected unit link')
    link.symlink_to('../n16-first-update.timer')
    preload(root / 'data', channel, bundle)
    meta.update(version=channel['version'], source_commit=channel['source_commit'],
                detector_source_files=len(channel['files']), first_update_required=True)
    save(app / META, meta)
    run('sync', '-f', app)


def verify(root, channel):
    app, data = root / 'app', root / 'data'
    meta = public(root)
    for name, target in FILES.items():
        out = app / target
        require(out.resolve() == out and out.stat().st_uid == 0 and out.stat().st_mode & 0o777 == 0o644
                and digest(out) == digest(Path(__file__).with_name(name)), 'Bad updater payload')
    require((app / LINK).resolve(strict=True) == app / FILES['n16-first-update.timer'], 'Timer not enabled')
    require(meta['version'] == channel['version'] == first.MIN_VERSION and
            meta['source_commit'] == channel['source_commit'] and meta['first_update_required'] is True and
            meta['detector_source_files'] == len(channel['files']), 'Unexpected factory release')
    require({p.name.lower() for p in (root / 'setup').iterdir()} == {'readme.txt', 'image.json', 'setup.example.json'},
            'Private setup data')
    n = data / 'n16-cutin'
    src = (n / 'current').resolve(strict=True)
    pinned = dict(format=1, release=channel['source_commit'][:12], source_commit=channel['source_commit'],
                  component_version=channel['version'], engine_sha256=ENGINE, files=channel['files'])
    require({src} == set((n / 'releases').iterdir()) and (n / 'install.json').readlink() == Path('current/manifest.json')
            and read(n / 'install.json') == pinned and not (n / first.DONE).exists(), 'Incorrect initial installation')
    first.verify(src, pinned)
    for path in (src, *src.rglob('*')):
        st = path.stat()
        require(st.st_uid == st.st_gid == 1000 and st.st_mode & 0o777 == (0o700 if path.is_dir() else 0o600),
                'Incorrect release ownership or permissions')
    print('Preloaded', channel['version'], len(pinned['files']), 'files, first boot pending', flush=True)
    for path, expected in meta['base_files_unchanged'].items():
        require(digest(app / path) == expected, path)
    require(digest(n / 'models/cutin-384x256.plan') == ENGINE and
            digest(data / 'runtime/cache/models/01effc679eb46d60.onnx') == MODEL and
            digest(data / 'runtime/updates' / (HOST + '.tar.gz')) ==
            'ed22268f318a9db35de78049b0bc88ebfb09df00c9c661c558bb32e23cf98ccd', 'Model or runtime mismatch')
    require(not any(data.rglob('*.key')) and not any(data.rglob('checkpoint.json'))
            and not any(data.rglob('authorized_keys')), 'Private files')
    print('Verified clean public image and all source, model, engine and boot hashes', flush=True)


def build(work, qemu, verify_only=False):
    require(os.geteuid() == 0 and work.resolve(strict=True) == work and work != Path('/'), 'Invalid build root')
    require(os.readlink('/proc/self/ns/mnt') != os.readlink('/proc/1/ns/mnt') and
            os.readlink('/proc/self/ns/net') != os.readlink('/proc/1/ns/net'), 'Use unshare -mpnf')
    run('mount', '--make-rprivate', '/')
    image = work / 'working.img'
    c = validate(read(work / 'live/channel.json'))
    if not verify_only:
        print('Checking the disposable image before mounting', flush=True)
        receipt = read(work / 'base-ok.json')
        require(receipt['sha256'] == BASE_SHA and receipt['blocks'] == digest(work / 'blocks.bin')
                and receipt['mtime'] // 1000000000 == int(image.stat().st_mtime), 'Unverified base')
        with attached(image, False) as dev, mounts(dev, False) as root:
            public(root)
            install(root, c, work / 'live/release')
    require('No problems found' in run('sgdisk', '-v', image), 'GPT validation failed')
    with attached(image, True) as dev:
        for n in (1, 17):
            print(run('e2fsck', '-fn', dev + 'p' + str(n)), flush=True)
        print(run('fsck.fat', '-n', dev + 'p16'), flush=True)
        with mounts(dev, True) as root:
            verify(root, c)
            for name in ('nv-l4t-usb-device-mode.service', 'l4t-rootfs-validation-config.service'):
                link = root / 'app/etc/systemd/system' / name
                require((root / 'app' / os.readlink(link).lstrip('/')).is_file(), name)
            run('mount', '-o', 'remount,bind,ro,nodev,nosuid,exec', root / 'app')
            run('systemd-analyze', '--root=' + str(root / 'app'), 'verify', 'n16-first-update.service',
                'n16-first-update.timer', 'n16-cutin-bootstrap.service')
            # The child owns its extra mounts. No network, credentials, host directory or GPU in the guest.
            subprocess.run(['unshare', '-m', '--propagation', 'private', 'bash', str(Path(__file__).with_name('arm.sh')),
                            str(qemu), c['version'], c['source_commit'], str(work / 'live')], cwd=root, check=True, timeout=240)
    save(work / 'verified.json', dict(version=c['version'], source_commit=c['source_commit'],
         files=len(c['files']), preloaded=True, first_boot_pending=True, arm64_viewer=True, model_engine=True, public_data=True,
         filesystem_checks=[1, 16, 17], gpt=True, physical_boot=False, vehicle_test=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('work', type=Path)
    parser.add_argument('--qemu', type=Path, default=Path('/usr/bin/qemu-aarch64-static'))
    parser.add_argument('--verify-only', action='store_true')
    opts = parser.parse_args()
    build(opts.work, opts.qemu, opts.verify_only)
