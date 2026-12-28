"""Immutable, reusable 20 Hz camera/vehicle cache. Does not depend on any v5."""
from __future__ import annotations

from collections import deque
import hashlib
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

import balance_roads
import course_learning as library
import course_run as run
from simulation_link import ONNX, doc, plain, sha
import trajectory as tr
import turn_memory
import turn_scene

VERSION='balance-1'
FIELDS=('x','scene','turn_context','comma','states')
INDEX='목록.json'


def location(root,bank):
    if bank not in balance_roads.BANKS:
        raise ValueError('가상 자료 구분 오류')
    return plain(root/library.LIBRARY/VERSION/bank)


def design(bank):
    return hashlib.sha256(library.encoded([c.info() for c in balance_roads.roads(bank)])).hexdigest()


class Recorder:
    """Same causal packing as sim_models.Learned, omitting all learned forecasts."""
    def __init__(self,sim,threads=1):
        self.comma=run.CpuModel(plain(sim/'models'/run.sm.ONNX),threads)
        self.reset()

    def reset(self):
        self.comma.reset()
        self.motion=deque(maxlen=310)
        self.previous=None

    def step(self,tick,normal,wide,v,yaw,steer,lamp):
        path,geometry=self.comma.run(normal,wide,lamp)
        previous,self.previous=self.previous,geometry
        t=tick/run.FPS
        self.motion.append([t,v,-yaw,-steer,-lamp])
        if tick<40:
            return
        samples=np.asarray(self.motion)
        h=samples[[-11,-6,-1],1:5]
        rgb=np.asarray(Image.fromarray(wide).resize((320,200),Image.Resampling.BILINEAR))
        a=np.clip(4.*np.diff(h[:,0]),-12.,12.)
        g=(*previous,1./run.FPS) if previous and previous[2]>0 else turn_scene.MISSING
        return dict(x=tr.features(rgb,h),turn_context=turn_memory.context(samples,t),
                    scene=np.array([a[1],a[0],0.,*g]),comma=path)


def metadata(c):
    return library.encoded(dict(format=VERSION,engine=run.ENGINE,fps=run.FPS,
                                comma=ONNX,case=c.info()))


def _fingerprint(c,rows):
    h=hashlib.sha256(metadata(c))
    for k in FIELDS:
        h.update(rows[k].tobytes())
    return h.digest()


def _validate(c,d):
    n=run.scan_time(c)-40
    tick=np.arange(40,n+40)
    s=d['states']
    for k,shape in zip(FIELDS,[(n,408),(n,8),(n,5),(n,6,2),(n+100,10)]):
        if (d[k].shape!=shape or d[k].dtype!=(np.float32 if k=='x' else np.float64)
                or not np.isfinite(d[k]).all()):
            raise ValueError(f'{c.name}의 {k} 자료 형식 오류')
    if (s[:,9].any() or np.max(abs(s[:,7]))>c.width/2 or s[-1,6]<c.length+5.
            or abs(s[-1,2]-math.radians(c.angle)*c.sign)>=math.radians(15)):
        raise ValueError(f'{c.name} 기준 차량이 허용 경로를 벗어났습니다.')
    for j,lag in enumerate((10,5,0)):
        observed=s[tick-lag,3:6]*[1.,-1.,-run.RATIO]
        if not np.array_equal(observed.astype(np.float32),d['x'][:,4*j:4*j+3]):
            raise ValueError(f'{c.name} 과거 차량 시점 오류')
    turn_scene.validate(d['scene'],n)
    return tick


def read(file,c):
    values=library._load(file,(*FIELDS,'signature'),8<<20)
    d=dict(zip(FIELDS,values))
    sig=values[-1]
    if sig.shape!=(32,) or sig.dtype!=np.uint8 or sig.tobytes()!=_fingerprint(c,d):
        raise ValueError(f'{c.name} 설계 또는 카메라 자료 불일치')
    _validate(c,d)
    return d


def save(folder,c,results):
    """Publish via a same-directory rename. No overwrite of a completed shard."""
    folder=plain(folder)
    folder.mkdir(parents=True,exist_ok=True)
    file=run.cache_file(folder,c)
    d={k:np.asarray(results[k],np.float32 if k=='x' else np.float64) for k in FIELDS}
    _validate(c,d)
    sig=np.frombuffer(_fingerprint(c,d),np.uint8)
    with tempfile.TemporaryDirectory(prefix='.camera-',dir=folder) as tmp:
        part=Path(tmp)/file.name
        np.savez_compressed(part,signature=sig,**d)
        read(part,c)
        if file.exists():
            if sha(file)!=sha(part):
                raise ValueError(f'{c.name}의 기존 카메라 자료와 다릅니다.')
        else:
            os.rename(part,file)
    return file


def generate(root,bank,courses,sim,check=lambda:None,progress=lambda c,f:None,threads=1):
    """Restart at the first missing road. Each recorder owns its ONNX state."""
    folder=location(root,bank)
    reader=None
    known=set(balance_roads.roads(bank))
    for c in courses:
        check()
        if c not in known:
            raise ValueError('선택한 코스 묶음에 포함되지 않은 도로입니다.')
        file=run.cache_file(folder,c)
        if file.exists():
            read(file,c)
        else:
            if reader is None:
                reader=Recorder(sim,threads)
            parts=run.record(c,reader,check,lambda frac:progress(c,frac))
            check()
            save(folder,c,parts)
        progress(c,1.)


def synthetic(c,index,d):
    import balance_targets as target
    t=np.arange(40,run.scan_time(c))
    state=d['states']
    y,hand=run.labels(state,t)
    v,rate=state[t,3:4],-state[t,4:5]
    phase=rate*tr.TIMES*.5
    # Closed form of trajectory.baseline's 10 ms midpoint quadrature.
    scale=tr.TIMES*np.sinc(phase/np.pi)/np.sinc(.005*rate/np.pi)
    si,co=np.sin(phase),np.cos(phase)
    origin=scale[:,:,None]*np.stack([v*co-tr.LEVER*rate*si,v*si+tr.LEVER*rate*co],axis=2)
    return dict(x=d['x'],scene=d['scene'],turn_context=d['turn_context'],
                paired=d['comma'],origin=origin,y=y,wheel_deg=hand,
                id=np.full(len(t),index,np.int32),side=np.full(len(t),-c.sign,np.int8),
                equiv=target.equivalent(d['comma']))


def manual(session,check=lambda:None):
    import simulation_review as review
    data,records,main,missing=review.samples(session,check)
    if not all(q[0]['direction'] in ('좌회전','우회전') for q in records):
        raise ValueError('수동 회전 방향 없음')
    return dict(data,side=np.asarray([1 if q[0]['direction']=='우회전' else -1 for q in records],np.int8),
                equiv=np.asarray([q[1]['comma_deg'][1] for q in records]),
                phase=np.asarray([q[2] for q in records]),
                stamp_ns=np.asarray([q[1]['stamp_ns'] for q in records],np.int64),
                model_ns=np.asarray([q[1]['model_ns'] for q in records],np.int64),
                published_ns=np.asarray([q[1]['published_ns'] for q in records],np.int64),
                hybrid=np.asarray([q[1]['hybrid'] for q in records],bool),
                frame=np.asarray([q[1]['frame'] for q in records],np.int64)),main,missing


def manifest(root,bank):
    folder=location(root,bank)
    tags=doc(folder/INDEX)
    spec=balance_roads.roads(bank)
    if (tags.get('version')!=VERSION or tags.get('engine')!=run.ENGINE
            or tags.get('bank')!=bank or tags.get('design')!=design(bank)
            or tags.get('comma')!=ONNX or tags.get('fps')!=run.FPS
            or not isinstance(tags.get('records'),list) or len(tags['records'])!=len(spec)):
        raise ValueError('훈련 / 검증 코스의 설계 또는 영상 모델 불일치')
    for c,item in zip(spec,tags['records']):
        if (item.get('name')!=c.name or item.get('n')!=run.scan_time(c)-40
                or not isinstance(item.get('sha256'),str)
                or not library.SHA.fullmatch(item['sha256'])):
            raise ValueError('코스별 시점 수 또는 해시 목록 오류')
    digest=hashlib.sha256(library.encoded(tags['records'])).hexdigest()
    if tags.get('sha256')!=digest:
        raise ValueError('코스 목록의 지문이 변경되었습니다.')
    return tags


def seal(root,bank,check=lambda:None):
    """Build a complete ordered manifest. Never renumber around missing cases."""
    folder=location(root,bank)
    index=plain(folder/INDEX)
    if index.exists():
        return manifest(root,bank)
    records=[]
    for c in balance_roads.roads(bank):
        check()
        file=run.cache_file(folder,c)
        d=read(file,c)
        records.append(dict(name=c.name,n=len(d['x']),sha256=sha(file)))
    tag=dict(version=VERSION,engine=run.ENGINE,bank=bank,design=design(bank),
             comma=ONNX,fps=run.FPS,records=records,
             sha256=hashlib.sha256(library.encoded(records)).hexdigest())
    with tempfile.TemporaryDirectory(prefix='.index-',dir=folder) as work:
        temp=Path(work)/INDEX
        temp.write_bytes(library.encoded(tag))
        check()
        if not index.exists():
            os.rename(temp,index)
    if manifest(root,bank)!=tag:
        raise ValueError('코스 목록이 동시에 변경됐습니다.')
    return tag


def dataset(root,bank,check=lambda:None,progress=lambda f:None):
    """Verify every shard in order. Preallocate once, without a second full copy."""
    folder=location(root,bank)
    info=manifest(root,bank)
    total=sum(r['n'] for r in info['records'])
    out={}
    j=0
    for i,(c,r) in enumerate(zip(balance_roads.roads(bank),info['records'])):
        check()
        path=run.cache_file(folder,c)
        if sha(path)!=r['sha256']:
            raise ValueError(f'{c.name} 카메라 기록이 변경됐습니다.')
        rows=synthetic(c,i,read(path,c))
        if i==0:
            out={k:np.empty((total,*v.shape[1:]),v.dtype) for k,v in rows.items()}
        for k,v in rows.items():
            out[k][j:j+len(v)]=v
        j+=r['n']
        if i%10==0:
            progress(j/total)
    if j!=total or manifest(root,bank)!=info:
        raise ValueError('학습 도중 가상 주행 목록이 달라졌습니다.')
    progress(1.)
    return out,info


def prepare(root,bank,sim,check,progress,workers=None):
    """Packaged PC entry. ONNX releases the GIL, one session per worker."""
    from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
    import threading
    spec=balance_roads.roads(bank)
    if (location(root,bank)/INDEX).exists():
        check()
        record=manifest(root,bank)
        progress(len(spec),len(spec))
        return record
    pending=[c for c in spec if not run.cache_file(location(root,bank),c).exists()]
    n=len(spec)-len(pending)
    progress(n,len(spec))
    if pending:
        workers=min(len(pending),workers or min(6,max(1,(os.cpu_count() or 2)//2)))
        stop=threading.Event()
        mutex=threading.Lock()
        def alive():
            if stop.is_set():
                raise InterruptedError
        def received(c,f):
            nonlocal n
            if f==1.:
                with mutex:
                    n+=1
        with ThreadPoolExecutor(max_workers=workers) as pool:
            jobs={pool.submit(generate,root,bank,pending[i::workers],sim,alive,received)
                  for i in range(workers)}
            last=n
            try:
                while jobs:
                    check()
                    done,jobs=wait(jobs,timeout=.5,return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
                    if last!=n:
                        last=n
                        progress(last,len(spec))
            finally:
                stop.set()
    check()
    return seal(root,bank,check)
