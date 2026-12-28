"""Mixed PC readout for manually labelled turns and independently rendered courses."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

import numpy as np

import course_candidate as model
import course_run as run
import turn_models as tm
from simulation_link import ONNX, SHA, doc, plain, sha

LIBRARY='코스학습자료'
MODEL='코스후보'
REV='mixed-1'
TRAIN='훈련용.npz'
INDEX='목록.json'
# Chosen using development tracks and manual leave-drive-out comparisons only.
CONFIG=dict(share=.68,penalty=.045,units=256,strength=.8,heading=2,speed=2)


def encoded(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()


def _load(file,keys,limit):
    with zipfile.ZipFile(plain(file)) as stream:
        if (len(stream.infolist())!=len(keys) or sum(f.file_size for f in stream.infolist())>limit
                or set(stream.namelist())!={key+'.npy' for key in keys}):
            raise ValueError('코스 후보 자료 구성 오류')
    with np.load(file,allow_pickle=False) as f:
        return tuple(f[k] for k in keys)


def library(root):
    return plain(root/LIBRARY/run.ENGINE)


def compiled(root):
    """Validate the training descriptors. No validation, test or stress rows are legal."""
    loc=library(root)
    meta=doc(loc/INDEX)
    file=plain(loc/TRAIN)
    required=run.courses('train')
    if (meta.get('engine')!=run.ENGINE or meta.get('format')!=REV
            or meta.get('comma')!=ONNX or meta.get('sha256')!=sha(file)
            or meta.get('design')!=hashlib.sha256(encoded([c.info() for c in required])).hexdigest()
            or len(meta.get('records',[]))!=len(required)):
        raise ValueError('코스 훈련 자료와 기준 정보가 다릅니다.')
    x,y,ids=_load(file,('features','targets','ids'),128<<20)
    expected=[]
    for i,(c,r) in enumerate(zip(required,meta['records'])):
        n=run.scan_time(c)-40
        if (r['name']!=c.name or type(r['valid'])!=bool or r['frames']!=n
                or not SHA.fullmatch(r['sha256'])):
            raise ValueError('훈련 코스 순서 또는 프레임 수 오류')
        if r['valid']:
            expected.extend([i]*n)
    n=len(expected)
    if (not n or x.shape!=(n,61) or y.shape!=(n,12) or ids.dtype.kind!='i' or
            not np.array_equal(expected,ids) or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.max(abs(x))>3.00001 or np.max(abs(y))>1.251):
        raise ValueError('훈련 코스 행렬 오류')
    return (x.astype(float),y.astype(float),ids),meta


def assemble(root,raw,session,check=lambda:None):
    """Build a reusable, local matrix. Contains no manual data or v5 predictions."""
    loc=library(root)
    records=[]
    parts=[]
    design=run.courses('train')
    for i,c in enumerate(design):
        check()
        file=run.cache_file(raw/'train',c)
        data=run.verify_case(file,c,session.motion)
        valid=run.reference_metrics(c,data)['valid']
        n=len(data['tick'])
        records.append(dict(name=c.name,valid=valid,frames=n,sha256=sha(file)))
        if valid:
            data['id']=np.full(n,i,np.int32)
            parts.append(model.prepare(data))
    if not parts:
        raise ValueError('정상 기준 주행이 없습니다.')
    x,y,ids=[np.concatenate(values) for values in zip(*parts)]
    loc.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix='.design-',dir=loc.parent) as t:
        dest=library(Path(t))
        dest.mkdir(parents=True)
        file=dest/TRAIN
        np.savez_compressed(file,features=x.astype(np.float32),targets=y.astype(np.float32),ids=ids)
        meta=dict(format=REV,engine=run.ENGINE,comma=ONNX,records=records,sha256=sha(file),
                  design=hashlib.sha256(encoded([c.info() for c in design])).hexdigest())
        (dest/INDEX).write_bytes(encoded(meta))
        compiled(Path(t))
        if loc.exists():
            if compiled(root)[1]['sha256']!=meta['sha256']:
                raise ValueError('기존 훈련 코스 자료가 다릅니다. 원본을 보존합니다.')
        else:
            os.rename(dest,loc)
    return compiled(root)


def _additional(session):
    import balance_store
    info=balance_store.manifest(session.root,'train')
    tag=session.weights['v5']['balance']
    if (info['design']!=tag['train'] or info['sha256']!=tag.get('library')
            or len(info['records'])!=tag['courses'] or sum(r['n'] for r in info['records'])!=tag['frames']):
        raise ValueError('v5 균형 학습의 원래 코스 목록이 필요합니다.')
    return dict(format='mixed-balance-1',sha256=info['sha256'],
                records=[dict(name=r['name'],valid=True,frames=r['n']) for r in info['records']])


def for_session(session,check):
    if not session.weights.get('v5',{}).get('balance'):
        return compiled(session.root)
    import balance_store
    import balance_targets
    meta=_additional(session)
    rows,info=balance_store.dataset(session.root,'train',check)
    if meta['sha256']!=info['sha256']:
        raise ValueError('코스 학습 입력이 변경됐습니다.')
    x=np.empty((len(rows['id']),61))
    y=np.empty((len(rows['id']),12))
    source=dict(rows,comma=rows['paired'])
    for j in range(0,len(x),4096):
        check()
        use=slice(j,j+4096)
        x[use],y[use],_=model.prepare(model.batch(source,use,labels=True))
    return (x,y,rows['id'],balance_targets.labels(rows)),meta


def _fit(train,rows,indices,config,check):
    sample=model.prepare(model.batch(rows,indices,labels=True))
    if len(train)==4:
        import balance_targets
        selected={k:rows[k][indices] for k in ('id','x','paired','wheel_deg','side','equiv','y')}
        sample=(*sample,balance_targets.labels(selected))
    return model.train(train,sample,config,check)


def paired_rows(data,main):
    n=len(data['x'])
    if not 1<=main<=n:
        raise ValueError('수동 학습 범위 오류')
    pairs=data.get('paired',data.get('comma'))
    if pairs is None or pairs.shape!=(n,6,2):
        raise ValueError('시각 정렬을 마친 콤마 경로가 필요합니다.')
    return dict(data,comma=pairs),np.isfinite(pairs).all(axis=(1,2))


def folds(train,data,main,joint,check,config=CONFIG):
    """Fit on the other drives' core rows. Entry and return are score-only."""
    rows,paired=paired_rows(data,main)
    groups=tm.groups(rows['route'][:main])
    out=np.full((len(paired),6,2),np.nan)
    proposals=out.copy()
    if not groups or joint.shape!=out.shape:
        raise ValueError('서로 다른 주행의 예측이 필요합니다.')
    test_ids=np.zeros(len(paired),int)
    nets=[]
    for i,mask in enumerate(groups,1):
        check()
        fit=(np.arange(len(paired))<main)&paired
        fit[:main]&=~mask
        test=np.isin(rows['route'],rows['route'][:main][mask])&paired
        if (np.any(fit&test) or not np.any(fit) or test_ids[test].any()
                or set(rows['route'][fit])&set(rows['route'][test])):
            raise ValueError('수동 주행 분리 또는 유효한 콤마 표본 수를 확인하세요.')
        test_ids[test]=i
        net=_fit(train,rows,fit,config,check)
        nets.append((net,sorted(set(rows['route'][test].tolist()))))
        if test.any():
            proposals[test],out[test]=model.forecast(net,config,model.batch(rows,test),joint[test])
    if not np.array_equal(test_ids>0,paired):
        raise ValueError('주행 분리 검증 누락')
    return out,proposals,nets


def train_full(train,data,main,config=CONFIG,check=lambda:None):
    rows,paired=paired_rows(data,main)
    use=paired&(np.arange(len(paired))<main)
    if len(np.unique(rows['route'][use]))<2:
        raise ValueError('수동 주행 2회 이상과 같은 시각의 콤마 경로가 필요합니다.')
    return _fit(train,rows,use,config,check),int(use.sum())


def identity(session,meta,count,config):
    if not session.motion:
        raise ValueError('코스 후보에는 v5 경로 모델이 필요합니다.')
    return dict(format=meta.get('format',REV),engine=run.ENGINE,result=session.folder.name,
                parent=session.parent,motion=session.motion,comma=ONNX,
                summary=sha(session.folder/'summary.json'),library=meta['sha256'],
                config=config,manual=count,simulation=sum(q['frames'] for q in meta['records'] if q['valid']))


def save(session,net,meta,count,config=CONFIG):
    model.verify(net,config)
    tag=identity(session,meta,count,config)
    folder=plain(session.output/MODEL/session.motion)
    folder.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(prefix='.candidate-',dir=folder) as t:
        file=Path(t)/'model.npz'
        np.savez_compressed(file,meta=np.frombuffer(encoded(tag),np.uint8),**net)
        digest=sha(file)
        _read(file,digest,tag)
        final=plain(folder/(digest+'.npz'))
        if final.exists():
            _read(final,digest,tag)
        else:
            os.rename(file,final)
        ptr=Path(t)/INDEX
        ptr.write_bytes(encoded(dict(tag,sha256=digest)))
        os.replace(ptr,plain(folder/INDEX))
    return digest


def _read(file,code,tag):
    if not SHA.fullmatch(code) or sha(file)!=code:
        raise ValueError('보정 후보 해시 불일치')
    meta,h,c=_load(file,('meta','hidden','coef'),1<<20)
    if meta.dtype!=np.uint8 or meta.tobytes()!=encoded(tag):
        raise ValueError('보정 후보 학습 출처 불일치')
    return model.verify(dict(hidden=h,coef=c),tag['config'])


def load(session,config=CONFIG):
    folder=plain(session.output/MODEL/session.motion)
    index=doc(folder/INDEX)
    code=index.get('sha256','')
    if not isinstance(code,str) or not SHA.fullmatch(code):
        raise ValueError('보정 후보 식별자 형식 오류')
    if session.weights.get('v5',{}).get('balance'):
        meta=_additional(session)
    else:
        _,meta=compiled(session.root)
    count=index['manual']
    tag=identity(session,meta,count,config)
    if (type(count)!=int or not 1<=count<=session.info['samples']
            or index!=dict(tag,sha256=code)):
        raise ValueError('보정 후보 회차 또는 설정 불일치')
    return _read(folder/(code+'.npz'),code,tag),index
