"""Independent Sidevision services on the Carrot read-only base image.

Only our bootstrap unit and its own wants link are persisted in /usr/lib.
An explicitly enabled, source-pinned scheduling hook is restored under /run.
Signed inference sources, its venv, firmware and model files are unchanged.
"""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import subprocess

ROOT=Path('/run/carrot-data/sidevision-learning')
NAME='sidevision-review-bootstrap.service'
SERVICES=('sidevision-review-diagnostics.service','sidevision-review-inference.service','sidevision-review-observer.service','sidevision-review-usb.service',
          'sidevision-review-rlogs.service','sidevision-review-drive.service')


def command(*args):
    return subprocess.check_output(list(map(str,args)),text=True,stderr=subprocess.STDOUT).strip()


def durable(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.new')
    with temporary.open('xb') as stream:
        stream.write(data);stream.flush();os.fsync(stream.fileno())
    temporary.replace(path)
    fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def bootstrap_text(root=ROOT,cooperative=False):
    order='After=carrot-protected-storage.service\nBefore=carrot-jetlink.service' if cooperative else 'After=carrot-protected-storage.service network-online.target'
    return f'''[Unit]
Description=Restore independent Sidevision review services
{order}
RequiresMountsFor={root}
ConditionPathExists={root}/install-state.json

[Service]
Type=oneshot
WorkingDirectory={root}
ExecStart=/usr/bin/python3 -B -m tools.sidevision.boot restore
RemainAfterExit=yes
TimeoutStartSec=60
Nice=19

[Install]
WantedBy=multi-user.target
'''


@contextmanager
def temporary_writable(mount,device,run=command):
    """Restore the initial mount and block-device protection even on failure."""
    options=run('findmnt','-n','-o','OPTIONS','--target',mount).split(',')
    was_readonly='ro' in options
    block_readonly=run('blockdev','--getro',device)=='1'
    changed_block=False;changed_mount=False
    try:
        if block_readonly:
            run('blockdev','--setrw',device);changed_block=True
        if was_readonly:
            run('mount','-o','remount,rw',mount);changed_mount=True
        yield
    finally:
        try:
            if changed_mount:
                try:run('sync','-f',mount)
                finally:run('mount','-o','remount,ro',mount)
        finally:
            if changed_block:run('blockdev','--setro',device)
        actual=run('findmnt','-n','-o','OPTIONS','--target',mount).split(',')
        if ('ro' in actual)!=was_readonly or (run('blockdev','--getro',device)=='1')!=block_readonly:
            raise RuntimeError('System read-only protection was not restored')


def persist_bootstrap(root=ROOT):
    if Path(root)!=ROOT:raise ValueError('Unexpected installation directory')
    if os.geteuid()!=0:raise PermissionError('Root service registration required')
    device=command('findmnt','-n','-o','SOURCE','--target','/')
    if not re.fullmatch(r'/dev/(nvme\d+n\d+|mmcblk\d+)p1',device):
        raise ValueError('Unrecognized Jetson system partition; no writes made')
    if command('findmnt','-n','-o','FSTYPE','--target','/')!='ext4':
        raise ValueError('Unsupported system filesystem')
    directory=Path('/usr/lib/systemd/system')
    unit=directory/NAME;link=directory/'multi-user.target.wants'/NAME
    config=Path(root)/'cooperative-config.json'
    cooperative=config.is_file() and json.loads(config.read_text()).get('enabled') is True
    body=bootstrap_text(cooperative=cooperative).encode()
    old_body=unit.read_bytes() if unit.is_file() else None
    known={bootstrap_text(cooperative=False).encode(),bootstrap_text(cooperative=True).encode()}
    if unit.is_symlink() or old_body is not None and old_body not in known:
        raise FileExistsError('A different bootstrap service already exists')
    if link.exists() or link.is_symlink():
        if not link.is_symlink() or os.readlink(link)!='../'+NAME:
            raise FileExistsError('A different bootstrap startup entry exists')
    plan={'system_device':device,'new_unit':str(unit),'new_start_link':str(link),
          'inference_files_changed':False,'original_unit_present':unit.exists(),
          'original_start_link_present':link.is_symlink()}
    audit=ROOT/'installation'
    audit.mkdir(exist_ok=True)
    if not (audit/'boot-registration-plan.json').exists():
        durable(audit/'boot-registration-plan.json',json.dumps(plan,indent=2).encode())
    if old_body!=body or not link.is_symlink():
        if old_body is not None and old_body!=body:
            import time
            durable(audit/('bootstrap-before-'+str(time.time_ns())+'.service'),old_body)
        with temporary_writable('/',device):
            if old_body!=body:durable(unit,body)
            if not link.is_symlink():
                link.parent.mkdir(parents=True,exist_ok=True);link.symlink_to('../'+NAME)
                fd=os.open(link.parent,os.O_RDONLY|os.O_DIRECTORY)
                try:os.fsync(fd)
                finally:os.close(fd)
    if unit.read_bytes()!=body or os.readlink(link)!='../'+NAME:
        raise RuntimeError('Bootstrap registration did not verify')
    durable(audit/'boot-registration-result.json',json.dumps({**plan,'verified':True,
        'root_options':command('findmnt','-n','-o','OPTIONS','--target','/'),
        'root_block_readonly':command('blockdev','--getro',device)=='1'},indent=2).encode())
    command('systemctl','daemon-reload')


def restore(root=ROOT, *, startup=False):
    state=json.loads((root/'install-state.json').read_text())
    if state.get('state')!='complete' or state.get('control_enabled') is not False:
        raise ValueError('Review installation is not ready')
    # Restore interrupted model swaps before either GPU service reads its pins.
    if (root/'app-updater/perception-transaction.json').exists():
        command(root/'venv/bin/python', '-B', root/'app-updater/app_updater.py',
                'recover-models', '--root', root)
    # The start button can call restore() during an existing boot. Only the
    # bootstrap entry point can select a queued release, before either reader.
    if startup and (root/'app-updater/selection.json').is_file():
        command(root/'venv/bin/python', '-B', root/'app-updater/app_updater.py',
                'activate-boot', '--root', root)
    try:
        from .cooperative import configure_runtime
        if (root/'cooperative-config.json').is_file():configure_runtime(root)
    except (OSError,ValueError) as error:
        print('Cooperative scheduling unavailable: '+str(error),flush=True)
    units=[]
    for name in SERVICES:
        path=root/'systemd'/name
        if path.is_file() and not path.is_symlink():
            command('systemctl','link','--runtime',path);units.append(name)
    command('systemctl','daemon-reload')
    enabled=root/'collection-enabled.json'
    diagnostics='sidevision-review-diagnostics.service'
    if diagnostics in units:command('systemctl','start',diagnostics)
    if enabled.is_file() and json.loads(enabled.read_text()).get('enabled') is True:
        command('systemctl','start','--no-block',*units)
    return units


def set_enabled(enabled,root=ROOT):
    durable(root/'collection-enabled.json',json.dumps({'enabled':bool(enabled)}).encode())
    if enabled:restore(root)
    else:
        units=[name for name in SERVICES if (root/'systemd'/name).is_file() and name!='sidevision-review-diagnostics.service']
        command('systemctl','stop',*units)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('register','restore','start','stop'))
    action=p.parse_args().action
    if os.geteuid()!=0:raise SystemExit('Run via sudo')
    if action=='register':persist_bootstrap()
    elif action=='restore':restore(startup=True)
    else:set_enabled(action=='start')
