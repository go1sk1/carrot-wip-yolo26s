"""Run explicitly on Jetson after copying the prepared package. No OS flashing."""
import hashlib
import json
import os
from pathlib import Path
import platform
import pwd
import shutil
import subprocess
import sys
from pathlib import PurePosixPath

ROOT=Path('/run/carrot-data/sidevision-learning')


def run(*args):subprocess.run(list(map(str,args)),check=True)


def service_units(root=ROOT,drive=False):
    py=root/'venv/bin/python'
    commands={
        'diagnostics':('root',f'{py} -B -m tools.sidevision.diagnostics --root {root}/diagnostics'),
        'observer':('jetlink',f'{py} -B -m tools.sidevision.device_setup observe --root {root}'),
        'usb':('root',f'{py} -B -m tools.sidevision.usb_export --spool {root}/candidates --auto-mount'),
        'rlogs':('jetlink',f'{py} -B -m tools.sidevision.rlog_capture --spool {root}/candidates')}
    if drive:commands['drive']=('jetlink',f'{py} -B -m tools.sidevision.cloud_queue upload --watch --config {root}/private/cloud-settings.json --directory {root}/candidates')
    units={}
    for name,(user,command) in commands.items():
        order=('Before=sidevision-review-observer.service sidevision-review-usb.service sidevision-review-rlogs.service sidevision-review-drive.service\n'
               if name=='diagnostics' else 'After=sidevision-review-diagnostics.service\n')
        high,maximum=('64M','192M') if name=='diagnostics' else ('768M','1200M')
        units['sidevision-review-'+name+'.service']=(f'[Unit]\nDescription=Sidevision review-only {name}\nAfter=network-online.target\n{order}RequiresMountsFor={root}\n\n'
            f'[Service]\nUser={user}\nWorkingDirectory={root}\nEnvironment=PYTHONDONTWRITEBYTECODE=1\nEnvironment=SIDEVISION_DIAGNOSTICS=1\n'
            f'ExecStart={command}\nRestart=always\nRestartSec=15\nNice=10\nMemoryHigh={high}\nMemoryMax={maximum}\nKillSignal=SIGINT\nTimeoutStopSec=60\n\n[Install]\nWantedBy=multi-user.target\n')
    return units


def install(source):
    if os.geteuid()!=0:raise RuntimeError('sudo python3 install.py 로 실행하세요.')
    if platform.machine()!='aarch64' or not Path('/etc/nv_tegra_release').exists():raise RuntimeError('Jetson에서만 설치할 수 있습니다.')
    if '# R36 (release), REVISION: 4.7' not in Path('/etc/nv_tegra_release').read_text():raise RuntimeError('검증 대상은 L4T 36.4.7입니다.')
    if not Path('/run/carrot-data').is_mount():raise RuntimeError('Carrot 데이터 디스크 마운트를 먼저 확인하세요.')
    account=pwd.getpwnam('jetlink')
    manifest=json.loads((source/'payload-manifest.json').read_text())
    if manifest.get('mode')!='review-only' or manifest.get('control_enabled') is not False:
        raise ValueError('Not a review-only payload')
    for name,digest in manifest['files'].items():
        path=PurePosixPath(name)
        if path.is_absolute() or '..' in path.parts or '\\' in name:raise ValueError('Invalid payload path')
        p=source/name
        if p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('Payload checksum mismatch: '+name)
    resume=False
    if ROOT.exists():
        try:
            previous=json.loads((ROOT/'payload-manifest.json').read_text())
            state=json.loads((ROOT/'install-state.json').read_text())
        except (OSError,ValueError):raise FileExistsError('알 수 없는 기존 설치를 보호합니다. 설치 로그를 확인하세요.')
        if ROOT.is_symlink() or previous!=manifest or state.get('state')=='complete':
            raise FileExistsError('완료된 설치 또는 다른 버전을 보호합니다. 새 버전 이전 절차가 필요합니다.')
        resume=True
    for name in ('observer','usb','drive','rlogs','diagnostics'):
        unit=Path('/etc/systemd/system')/f'sidevision-review-{name}.service'
        if unit.exists() and (not resume or f'WorkingDirectory={ROOT}\n' not in unit.read_text()):
            raise FileExistsError('기존 서비스 보호: '+str(unit))
    if shutil.disk_usage(ROOT.parent).free < 6*1024**3:raise RuntimeError('설치를 위해 데이터 SSD 여유 공간 6GiB 이상이 필요합니다.')
    if not Path('/usr/src/tensorrt/bin/trtexec').is_file():raise RuntimeError('JetPack TensorRT trtexec가 없습니다.')
    missing=[]
    for package in ('python3-venv','udisks2','ntfs-3g','dosfstools','psmisc'):
        check=subprocess.run(['dpkg-query','-W','-f=${Status}',package],capture_output=True,text=True)
        if check.returncode or 'install ok installed' not in check.stdout:missing.append(package)
    if missing:
        options=subprocess.check_output(['findmnt','-n','-o','OPTIONS','--target','/'],text=True).strip().split(',')
        if 'ro' in options:
            raise RuntimeError('읽기 전용 이미지에 필수 패키지가 없습니다: '+', '.join(missing)+'. 시스템 패키지를 변경하지 않고 중단합니다.')
        run('apt-get','update');run('apt-get','install','-y',*missing)
    ROOT.mkdir(mode=0o755,exist_ok=resume)
    for name in manifest['files']:
        dst=ROOT/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source/name,dst)
    shutil.copyfile(source/'payload-manifest.json',ROOT/'payload-manifest.json')
    (ROOT/'install-state.json').write_text(json.dumps({'state':'preparing','mode':'review-only'}))
    for name in ('candidates','sessions','private'): (ROOT/name).mkdir(mode=0o700,exist_ok=True)
    run('python3','-m','venv','--system-site-packages',ROOT/'venv')
    py=ROOT/'venv/bin/python'
    # CUDA/TensorRT remain the JetPack packages. No modification of Carrot's venv.
    run(py,'-m','pip','install','--no-cache-dir','-r',ROOT/'tools/sidevision/requirements-live.txt','numpy==1.26.4','opencv-python-headless==4.11.0.86')
    run(py,'-c','import tensorrt; assert tensorrt.__version__.startswith("10.3."); from tools.sidevision.trt_backend import TrtEngine')
    trtexec=Path('/usr/src/tensorrt/bin/trtexec')
    for source_name,engine in [('yolo26s.onnx','yolo26s-fp16.plan')]:
        temporary=ROOT/'models'/(engine+'.building')
        with (ROOT/'models'/(engine+'.build.log')).open('w') as log:
            subprocess.run([str(trtexec),'--onnx='+str(ROOT/'models'/source_name),'--saveEngine='+str(temporary),'--fp16','--skipInference'],check=True,stdout=log,stderr=subprocess.STDOUT)
        temporary.replace(ROOT/'models'/engine)
    (ROOT/'bin/rclone').chmod(0o755)
    # The user's PC-authorized token is optional. The USB workflow needs no token.
    token=source/'private/rclone.conf'
    if token.is_file():
        shutil.copyfile(token,ROOT/'private/rclone.conf');(ROOT/'private/rclone.conf').chmod(0o600)
    settings=source/'private/cloud-settings.json'
    if settings.is_file():
        config=json.loads(settings.read_text(encoding='utf-8'))
        config.update(rclone=str(ROOT/'bin/rclone'),rclone_config=str(ROOT/'private/rclone.conf'))
        (ROOT/'private/cloud-settings.json').write_text(json.dumps(config))
        (ROOT/'private/cloud-settings.json').chmod(0o600)
    for p in [ROOT,*ROOT.rglob('*')]:os.chown(p,account.pw_uid,account.pw_gid,follow_symlinks=False)
    units=service_units(ROOT,token.is_file() and settings.is_file())
    (ROOT/'systemd').mkdir(exist_ok=True)
    for name,body in units.items():
        unit=ROOT/'systemd'/name
        if unit.exists() and not resume:raise FileExistsError('기존 서비스 보호: '+str(unit))
        unit.write_text(body)
    from tools.sidevision.boot import persist_bootstrap,restore
    persist_bootstrap()
    (ROOT/'install-state.json').write_text(json.dumps({'state':'complete','mode':'review-only','control_enabled':False}))
    restore()
    # Installation prepares units only. User starts collection via separate step.
    print('설치 준비 완료. 03_수집시작.cmd 를 실행할 때만 수집 서비스를 시작합니다.')


if __name__=='__main__':install(Path(__file__).resolve().parent)
