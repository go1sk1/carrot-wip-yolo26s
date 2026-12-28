"""Build synthetic validation inputs in a separate developer directory.

Uses the exact v1.3 MetaDrive training camera, seeds and targets. This script
does not load a user session, driving log, vehicle model, or network weights.
Run with the engine and pc/turn_sim on PYTHONPATH. Each intersection gets a
fresh render process so it cannot inherit the previous camera's history.
"""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import numpy as np

import balance_views as views


def render(index,directory):
    import training_views as generator
    import sim_models
    if (tuple(generator.CORNERS)!=views.CORNERS or tuple(generator.SPEEDS)!=views.SPEEDS
            or sim_models.ENGINE!=views.ENGINE):
        raise ValueError('MetaDrive v1.3의 생성 조건을 확인하세요.')
    data=generator.render(views.CORNERS[index],views.PER_SIDE,5101+index,
                          lambda f:None,lambda:None)
    views._validate(data,2*views.PER_SIDE)
    with (directory/f'v{index:02d}.npz').open('xb') as f:
        np.savez(f,**data)


def pack(directory,dest):
    import hashlib
    pos=0
    for name,count,_,_ in views.PACKS:
        batch=[]
        for j in range(pos,pos+count):
            frame=directory/f'v{j:02d}.npz'
            with np.load(frame,allow_pickle=False) as f:
                rows={k:f[k] for k in f.files}
            views._validate(rows,views.PER_SIDE*2)
            batch.append(rows)
        arrays={k:np.concatenate([r[k] for r in batch]) for k in views.FIELDS}
        target=dest/name
        with target.open('xb') as fp:
            np.savez_compressed(fp,**arrays)
        item=(name,count,target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest())
        reloaded=views._read(dest,item)
        for k in arrays:
            np.testing.assert_array_equal(reloaded[k],arrays[k])
        print(item,flush=True)
        pos+=count
    if pos!=len(views.CORNERS):
        raise ValueError('생성된 교차로 수가 다릅니다.')


def generate(dest):
    dest.mkdir(parents=True,exist_ok=False)
    with tempfile.TemporaryDirectory(dir=dest,prefix='render-') as temp:
        for i in range(len(views.CORNERS)):
            subprocess.run([sys.executable,'-B',os.path.abspath(__file__),'--render',str(i),temp],check=True)
        pack(Path(temp),dest)


if __name__=='__main__':
    if len(sys.argv)==4 and sys.argv[1]=='--render':
        render(int(sys.argv[2]),Path(sys.argv[3]))
    elif len(sys.argv)==2:
        generate(Path(sys.argv[1]).resolve())
    else:
        raise SystemExit('python make_balance_views.py <new folder>')
