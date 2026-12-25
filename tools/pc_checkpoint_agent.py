"""PC companion for the viewer's 현재상태 저장 button.

Invokes the user's existing save_pair.py with NO arguments, then preserves the
active YOLOP program/engine and verifies the PC copy before extending both pins.
Never saves without an explicit queued viewer request and confirmed offroad.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

SSH_CONFIG = Path('C:/Users/goodman/Documents/Codex/sidevision/evidence/comma-k5-replay-20261209/full-review-work/config')
SAVE_PAIR = Path('E:/CodexArtifacts/k5-paired-viewer-20261218-01a287cd/save_pair.py')
ROOT = '/run/carrot-data/yolop-project'
LEGACY = '/run/carrot-data/n16-cutin'


def connection(device):
    base = ['ssh','-T','-F',str(SSH_CONFIG)]
    return base + (['jetson-relay'] if device == 'jetson' else
                   ['-o','HostName=192.168.60.1','-o','HostKeyAlias=10.11.147.112','comma-via-jetson'])


def remote(device, code, *args, timeout=30):
    result = subprocess.run(connection(device) + [shlex.join(['python3','-B','-',*args])],
                            input=code.encode(),capture_output=True,timeout=timeout,check=True)
    return json.loads(result.stdout)


POLL = '''from pathlib import Path
import json,time,os
r=Path('/run/carrot-data/yolop-project');r.mkdir(exist_ok=True)
def save(p,v):
 t=p.with_suffix('.agent-tmp');t.write_text(json.dumps(v));os.replace(t,p)
save(r/'pc-companion.json',{'updated':time.monotonic(),'version':1})
p=r/'save-job.json'
j=json.loads(p.read_bytes()) if p.exists() else {};claimed=False
if j.get('state')=='queued':
 l=json.loads(Path('/run/n16-cutin/link.json').read_bytes())
 if not (l.get('connected') is True and l.get('parked') is True and 0<=time.monotonic()-l.get('updated',-10)<.5):
  j.update(state='failed',error='콤마 연결과 시동 꺼짐 확인 필요');save(p,j)
 else:
  j['state']='saving';save(p,j);claimed=True
print(json.dumps(dict(j,claimed=claimed)))
'''

EXTENSION = '''from pathlib import Path
import json,hashlib,shutil,sys
root=Path('/run/carrot-data/yolop-project');legacy=Path('/run/carrot-data/n16-cutin')
pin=json.loads((legacy/'checkpoint.json').read_bytes());job=json.loads((root/'save-job.json').read_bytes())
assert job['id']==sys.argv[1] and job['state']=='saving'
selection=json.loads((root/'selection.json').read_bytes()) if (root/'selection.json').exists() else {'project':'yolo26s'}
assert selection['project']==job['project']
if selection['project']=='yolop':
 source=(root/'current').resolve(strict=True);release=json.loads((root/'install.json').read_bytes())
 slot=legacy/'checkpoints'/pin['id']/'project';slot.mkdir(exist_ok=False)
 shutil.copytree(source,slot/'source',symlinks=False)
 (slot/'models').mkdir()
 def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
 for name,h in release['files'].items():assert sha(source/name)==sha(slot/'source'/name)==h
 hashes={}
 for name in ('yolop.onnx','yolop.engine','yolop.json'):
  p=root/'models'/name;shutil.copyfile(p,slot/'models'/name);hashes[name]=sha(p)
  assert sha(slot/'models'/name)==hashes[name]
 assert (root/'current').resolve()==source and json.loads((root/'selection.json').read_bytes())==selection
 state={'release':release,'models':hashes,'project':'yolop','id':pin['id']}
 (slot/'state.json').write_text(json.dumps(state,sort_keys=True))
 pin.update(project='yolop',project_hash=sha(slot/'state.json'))
else:pin['project']='yolo26s'
print(json.dumps(pin))
'''

PIN_WRITE = '''from pathlib import Path
import json,sys,os
root=Path(sys.argv[1]);expected=json.loads(sys.argv[2]);desired=json.loads(sys.argv[3])
p=root/'checkpoint.json';current=json.loads(p.read_bytes())
assert current==expected
if str(root).startswith('/data/'):
 for key,want in [('IsOffroad','1'),('IsOnroad','0'),('IsEngaged','0')]:assert Path('/data/params/d',key).read_text()==want
else:
 import time
 l=json.loads(Path('/run/n16-cutin/link.json').read_bytes());assert l['connected'] and l['parked'] and 0<=time.monotonic()-l['updated']<.5
t=p.with_suffix('.save-tmp');t.write_text(json.dumps(desired,sort_keys=True));os.replace(t,p)
print(json.dumps(json.loads(p.read_bytes())))
'''


def pin(device):
    path = LEGACY if device == 'jetson' else '/data/n16-cutin'
    return remote(device, 'from pathlib import Path\nimport json,sys\nprint(Path(sys.argv[1],"checkpoint.json").read_text())', path)


def finish(job, **fields):
    code = '''from pathlib import Path
import json,sys,os
p=Path('/run/carrot-data/yolop-project/save-job.json');j=json.loads(p.read_bytes());assert j['id']==sys.argv[1]
j.update(json.loads(sys.argv[2]));t=p.with_suffix('.finish-tmp');t.write_text(json.dumps(j,ensure_ascii=False));os.replace(t,p)
print(json.dumps(j))
'''
    return remote('jetson',code,job['id'],json.dumps(fields,ensure_ascii=False))


def save(job, evidence):
    if not re.fullmatch('[a-f0-9]{32}',job.get('id','')):
        raise ValueError('invalid save request ID')
    directory=Path(evidence)/job['id']
    directory.mkdir(parents=True,exist_ok=False)
    old=pin('jetson')
    if old!=pin('comma'):
        raise ValueError('기존 두 기기 저장 지점 불일치')
    (directory/'previous.json').write_text(json.dumps(old,indent=2))
    new=None
    try:
        # Required existing procedure: no arguments are passed to save_pair.py.
        with (directory/'save-pair.log').open('wb') as output:
            subprocess.run([sys.executable,'-B',str(SAVE_PAIR)],stdout=output,stderr=subprocess.STDOUT,
                           check=True,timeout=2400)
        new=pin('jetson')
        if new!=pin('comma') or new==old:
            raise ValueError('새 두 기기 저장 지점 확인 실패')
        extended=remote('jetson',EXTENSION,job['id'],timeout=120)
        if extended.get('project')=='yolop':
            if not re.fullmatch('[0-9]{8}-[0-9]{6}-[a-f0-9]{8}',new['id']):
                raise ValueError('invalid checkpoint ID')
            folder=LEGACY+'/checkpoints/'+new['id']
            archive=directory/'yolop-project.tar'
            with archive.open('wb') as output:
                subprocess.run(connection('jetson')+[shlex.join(['tar','-C',folder,'-cf','-','project'])],
                               stdout=output,check=True,timeout=120)
            with tarfile.open(archive) as t:
                state_data=t.extractfile('project/state.json').read()
                if hashlib.sha256(state_data).hexdigest()!=extended['project_hash']:
                    raise ValueError('PC YOLOP 상태 복사본 무결성 불일치')
                state=json.loads(state_data)
                expected={**{'project/source/'+k:v for k,v in state['release']['files'].items()},
                          **{'project/models/'+k:v for k,v in state['models'].items()}}
                for name,sha in expected.items():
                    if hashlib.sha256(t.extractfile(name).read()).hexdigest()!=sha:
                        raise ValueError('PC YOLOP 파일 복사본 무결성 불일치')
        for device,root in [('comma','/data/n16-cutin'),('jetson',LEGACY)]:
            remote(device,PIN_WRITE,root,json.dumps(new),json.dumps(extended))
        if pin('jetson')!=extended or pin('comma')!=extended:
            raise ValueError('최종 두 기기 저장 지점 불일치')
        (directory/'checkpoint.json').write_text(json.dumps(extended,indent=2))
        finish(job,state='complete',checkpoint=extended['id'],error=None)
    except Exception as exc:
        if new is not None:
            for device,root in [('comma','/data/n16-cutin'),('jetson',LEGACY)]:
                current=pin(device)
                if current.get('id')==new['id']:
                    remote(device,PIN_WRITE,root,json.dumps(current),json.dumps(old))
        finish(job,state='failed',error=str(exc)[:200])
        raise


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--evidence',default='E:/CodexArtifacts/yolop-project-checkpoints')
    args=p.parse_args()
    while True:
        try:
            job=remote('jetson',POLL)
            if job.get('claimed') is True:
                save(job,args.evidence)
        except Exception as e:
            print(type(e).__name__+': '+str(e)[:180],flush=True)
        time.sleep(2)


if __name__=='__main__':
    main()
