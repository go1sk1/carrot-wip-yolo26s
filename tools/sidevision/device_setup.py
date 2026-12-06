"""Interactive hotspot setup and receive-only observer launcher."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


def wifi():
    subprocess.run(['nmcli','radio','wifi','on'],check=True)
    subprocess.run(['nmcli','device','wifi','list','--rescan','yes'],check=True)
    ssid=input('휴대폰 핫스팟 이름 (SSID): ').strip()
    if not ssid or len(ssid.encode('utf-8'))>32:raise ValueError('Invalid SSID')
    # nmcli prompts without exposing the password in arguments, logs or source.
    subprocess.run(['nmcli','--ask','device','wifi','connect',ssid,'name','sidevision-hotspot'],check=True)
    subprocess.run(['nmcli','connection','modify','sidevision-hotspot','connection.autoconnect','yes',
                    'connection.autoconnect-priority','20','ipv4.route-metric','600','ipv6.route-metric','600'],check=True)
    persistence=Path('/usr/lib/carrot-jetlink-storage/protected_storage.py')
    if persistence.is_file():
        subprocess.run(['/usr/bin/python3',str(persistence),'save'],check=True)
    subprocess.run(['nmcli','networking','connectivity','check'],check=True)
    print('핫스팟이 켜져 있으면 자동 재연결합니다. 콤마 USB 연결은 별도로 유지됩니다.')


def observe(root):
    root=Path(root)
    models=root/'models'
    # Avoid opening a second WebRTC observer when the earlier manual unit runs.
    old=subprocess.run(['systemctl','is-active','--quiet','sidevision-observer.service'])
    if old.returncode==0:raise RuntimeError('기존 수동 observer가 실행 중입니다. 먼저 종료하세요.')
    output=root/'sessions'/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8])
    module='tools.sidevision.wifi_view' if (root/'wifi-view.json').is_file() else 'tools.sidevision.live'
    cmd=[sys.executable,'-B','-m',module,'--engine',str(models/'yolo26s-fp16.plan'),
         '--installation-root',str(root),
         '--metadata',str(models/'model-meta.json'),'--profile',str(models/'profile.json'),
         '--road-engine',str(models/'yolop-fp16.plan'),'--review-spool',str(root/'candidates'),
         '--output',str(output),'--duration','3600','--max-fps','0','--max-mb','128']
    shadow=root/'shadow-decision'/'config.json'
    if shadow.is_file():cmd+=['--shadow-config',str(shadow)]
    try:
        from .cooperative import load_config
        cooperative=load_config(root,verify_models=True)
    except (OSError,ValueError) as error:
        print('Cooperative observation paused: '+str(error),flush=True)
        cooperative=None
    if cooperative:
        cmd[cmd.index('--duration')+1]='86400'
        cmd+=['--cooperative-schedule','/run/carrot-jetlink','--cooperative-id',cooperative['identity']]
    resident=root/'resident-inference.json'
    if resident.is_file():
        config=json.loads(resident.read_text())
        if config != {'schema':1,'enabled':True}:
            raise ValueError('Invalid resident inference configuration')
        if not cooperative:
            raise ValueError('Resident inference requires verified cooperative models')
        cmd+=['--resident-socket','/run/sidevision-inference/inference.sock']
    # Bound only this observer child's BLAS workers; leave the primary service alone.
    child_env=dict(os.environ)
    if shadow.is_file():
        child_env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    result=subprocess.run(cmd,env=child_env)
    raise SystemExit(result.returncode)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=('wifi','observe'));p.add_argument('--root',type=Path)
    args=p.parse_args()
    if args.action=='wifi':wifi()
    else:observe(args.root)
