"""Run existing recording helpers from the updater's verified selected release.

The one-time --install keeps existing service users and restrictions. This
supervisor never imports vehicle control code, changes model services or arms.
"""
import argparse
import hashlib
import json
import os
import runpy
import signal
import subprocess
import time
from pathlib import Path

UNITS={'rlogs':'sidevision-review-rlogs.service','usb':'sidevision-review-usb.service'}
MODULES={'rlogs':'rlog_capture','usb':'usb_export'}


def manager(root):
    path=root/'app-updater/app_updater.py'
    if path.is_symlink():raise ValueError('Linked update manager refused')
    return runpy.run_path(str(path))


def install(root):
    if os.geteuid()!=0:raise PermissionError('Run recording helper installation as root')
    m=manager(root);m['offroad']()
    version=m['selected'](root);source,body=m['verified_folder'](root,version)
    name='tools/sidevision/recording_worker.py';data=(source/name).read_bytes()
    if hashlib.sha256(data).hexdigest()!=body['files'][name]['sha256']:raise ValueError('Unsigned recording supervisor')
    target=root/'app-updater/recording_worker.py'
    before={};after={}
    for worker,unit in UNITS.items():
        path=root/'systemd'/unit;old=path.read_text()
        lines=[x for x in old.splitlines() if x.startswith('ExecStart=')]
        if len(lines)!=1:raise ValueError('Unrecognized recording unit')
        expected=f'ExecStart={root}/venv/bin/python -B -m tools.sidevision.{MODULES[worker]} --spool {root}/candidates'+(' --auto-mount' if worker=='usb' else '')
        new=f'ExecStart={root}/venv/bin/python -B {target} --root {root} --worker {worker}'
        if lines[0] not in (expected,new):raise ValueError('Recording service changed independently')
        before[unit]=old;after[unit]=old.replace(lines[0],new)
    backup=root/'app-updater/recording-workers.before.json'
    if not backup.exists():m['durable'](backup,before)
    m['durable'](target,data)
    for unit,text in after.items():m['durable'](root/'systemd'/unit,text.encode())
    subprocess.run(['systemctl','daemon-reload'],check=True)
    subprocess.run(['systemctl','restart',*UNITS.values()],check=True)
    return {'installed':True,'selected_version':version,'units':list(UNITS.values())}


def run(root,worker):
    m=manager(root);process=None;version=None;stopping=False
    def stop(signum,frame):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
    def terminate():
        if process is not None and process.poll() is None:
            process.terminate()
            try:process.wait(timeout=10)
            except subprocess.TimeoutExpired:process.kill();process.wait(timeout=5)
    try:
        while not stopping:
            try:
                selected=m['selected'](root)
                if selected!=version or process is None or process.poll() is not None:
                    source,_=m['verified_folder'](root,selected)
                    terminate()
                    argv=[str(root/'venv/bin/python'),'-B','-m','tools.sidevision.'+MODULES[worker],'--spool',str(root/'candidates')]
                    if worker=='usb':argv.append('--auto-mount')
                    process=subprocess.Popen(argv,cwd=source)
                    version=selected
                # rlogs keeps its unprivileged service account. Its spool is writable;
                # the root-owned diagnostics directory intentionally is not.
                m['durable'](root/f'candidates/.recording-worker-{worker}.json',
                             {'state':'active','version':version,'pid':process.pid,'worker':worker,'utc_s':time.time()})
            except (OSError,ValueError,RuntimeError,KeyError,TypeError) as error:
                print(json.dumps({'worker':worker,'error':str(error)[:180]}),flush=True)
            time.sleep(2)
    finally:terminate()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True);parser.add_argument('--worker',choices=UNITS)
    parser.add_argument('--install',action='store_true');args=parser.parse_args()
    if args.install:print(json.dumps(install(args.root)))
    elif args.worker:run(args.root,args.worker)
    else:parser.error('Choose --install or --worker')
