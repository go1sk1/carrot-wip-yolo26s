"""Turn Lab continuous training. Only read from the PC learner, write to a separate sibling."""
from __future__ import annotations
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np

import simulation_link as link
import turn_models as tm
import turn_path as tp


def directory(home):
    home=link.plain(Path(home).absolute())
    if not home.name:
        raise ValueError('설치 폴더를 확인하세요.')
    return link.plain(home.with_name(home.name+'-Loop'))


def encode(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def atomic(path,raw):
    path=link.plain(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    fd,temp=tempfile.mkstemp(dir=path.parent,suffix='.part',prefix='tl-')
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(7):
            try:
                os.replace(temp,path)
                return
            except PermissionError:
                if attempt==6:
                    raise
                time.sleep(.03*(attempt+1))
    finally:
        Path(temp).unlink(missing_ok=True)


def write(path,obj):
    atomic(path,encode(obj))


def pack(**fields):
    buf=io.BytesIO()
    np.savez_compressed(buf,**fields)
    return buf.getvalue()


def bytes_of(net):
    buf=io.BytesIO()
    tm.save(tm.FUSION,buf,net)
    return buf.getvalue()


def read_model(raw):
    net=tm.load(tm.FUSION,io.BytesIO(raw))
    if 'motion' not in net or 'path' not in net:
        raise ValueError('검증된 PC v5가 필요합니다.')
    return net


def current(home):
    root=link.plain(home/'자동수집'/'경로재학습')
    choices=[]
    for p in root.glob('*/*/current-v5.json'):
        if link.RESULT.fullmatch(p.parent.parent.name) and link.SHA.fullmatch(p.parent.name):
            choices.append((p.parent.parent.name,p.stat().st_mtime_ns,p))
    if not choices:
        raise ValueError('PC에서 수동 주행과 1,200코스 v5 학습을 먼저 마치세요.')
    run,_,p=max(choices)
    receipt=link.doc(p)
    key=receipt.get('sha256','')
    if (receipt.get('format')!=5 or not link.SHA.fullmatch(key) or receipt.get('result')!=run
            or receipt.get('parent_sha256')!=p.parent.name or receipt.get('balance',{}).get('courses')!=1200):
        raise ValueError('가장 최근 회차의 1,200코스 v5 학습을 먼저 마치세요.')
    model=link.plain(p.parent/f'fusion_path_{key}.npz')
    link.checked(model,receipt)
    return p,receipt,model


def manual(root,session):
    folder=link.plain(root/'학습결과'/session)
    summary=link.doc(folder/'summary.json',128<<20)
    demo=tp.manual_examples(folder,summary,supervised=True)
    valid=np.isfinite(demo['paired']).all((1,2))
    return dict(anchor=demo['x'].astype(np.float32),history=demo['turn_context'].astype(np.float32),
                origin=demo['origin'],scene=demo['scene'],paired=np.where(valid[:,None,None],demo['paired'],0.),
                valid=valid)


def examples(home,receipt):
    """Reserve only training inputs. No held-out bank, passages, credentials or device data."""
    root=link.plain(home/'자동수집')
    folder=link.plain(root/'코스학습자료'/'balance-1'/'train')
    index=link.doc(folder/'목록.json')
    recs=index['records']
    if (index.get('bank')!='train' or len(recs)!=1200 or digest(encode(recs))!=index['sha256']
            or index['sha256']!=receipt['balance']['library']):
        raise ValueError('기존 가상 학습 코스 해시를 확인하세요.')
    parts=[]
    # A warm-up bank from the training split only. Keep centres throughout each turn.
    for i in (108*block+j for block in range(10) for j in range(12)):
        rec=recs[120+i]
        if rec['name']!=f'L{i+1:04d}':
            raise ValueError('코스 목록 오류')
        p=link.plain(folder/(rec['name']+'.npz'))
        if p.stat().st_size>8<<20 or link.sha(p)!=rec['sha256']:
            raise ValueError('코스 원본의 무결성을 확인하세요.')
        with np.load(p,allow_pickle=False) as f:
            x=f['x']
            s=f['states']
            ctx=f['turn_context']
            n=rec['n']
            if x.shape!=(n,408) or s.shape!=(n+100,10) or ctx.shape!=(n,5):
                raise ValueError('코스 자료 형식 오류')
            j=np.arange(i%5,n,5)
            idx=j+40
            delta=s[idx[:,None]+np.arange(10,61,10),:2]-s[idx,None,:2]
            c=np.cos(s[idx,2:3])
            b=np.sin(s[idx,2:3])
            dx,dy=delta.transpose(2,0,1)
            y=np.stack((dx*c+dy*b,dx*b-dy*c),2)
            parts.append((x[j],ctx[j],y,s[idx,8]))
    out={k:np.concatenate(row).astype(np.float32) for k,row in zip(('x','ctx','y','guide'),zip(*parts))}
    # Frozen prior predictions act as anchors. No human labels are fitted or scored here.
    out.update(manual(root,receipt['result']))
    if not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError('기준 입력에 누락값이 있습니다.')
    return out


def pinned(home):
    """One immutable seed per lab. A different job may republish current-v5 during a run."""
    root=directory(home)
    pin=link.plain(root/'seed.json')
    if not pin.exists():
        p,receipt,model=current(home)
        raw=model.read_bytes()
        if digest(raw)!=receipt['sha256']:
            raise ValueError('기준 v5가 변경되었습니다.')
        read_model(raw)
        bank=pack(**examples(home,receipt))
        if link.doc(p)!=receipt:
            raise ValueError('준비 중 원본이 변경되었습니다. 다시 시작하세요.')
        atomic(root/'seed.npz',raw)
        atomic(root/'anchors.npz',bank)
        write(pin,dict(model=digest(raw),data=digest(bank),session=receipt['result'],
                       parent=receipt['parent_sha256'],turns=receipt['turns'],drives=receipt['drives'],
                       created=time.time(),source='v5-balance-1'))
    info=link.doc(pin)
    raw=link.plain(root/'seed.npz').read_bytes()
    bank=link.plain(root/'anchors.npz').read_bytes()
    if digest(raw)!=info['model'] or digest(bank)!=info['data']:
        raise ValueError('독립 학습의 기준 사본이 바뀌었습니다. 이전 결과를 보존합니다.')
    with np.load(io.BytesIO(bank),allow_pickle=False) as file:
        anchors=dict(file)
    if 'origin' not in anchors:
        # First pilot runs stored the visual anchors alone. Add only time-aligned replay
        # inputs, once, without changing the pinned model, training bank or history.
        path=link.plain(root/'replay-anchors.npz')
        stamp=link.plain(root/'replay-anchors.json')
        if not stamp.exists():
            copied=manual(home/'자동수집',info['session'])
            if not all(np.array_equal(anchors[k],copied[k]) for k in ('anchor','history')):
                raise ValueError('기준 수동 주행과 같은 입력을 확인할 수 없습니다.')
            raw_replay=pack(**{k:copied[k] for k in ('origin','scene','paired','valid')})
            atomic(path,raw_replay)
            write(stamp,dict(seed=info['model'],sha256=digest(raw_replay)))
        blob=path.read_bytes()
        if link.doc(stamp)!=dict(seed=info['model'],sha256=digest(blob)):
            raise ValueError('기준 수동 주행의 비교 자료를 확인하세요.')
        with np.load(io.BytesIO(blob),allow_pickle=False) as file:
            anchors.update({k:file[k] for k in ('origin','scene','paired','valid')})
    return info,read_model(raw),anchors
