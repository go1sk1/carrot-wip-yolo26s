"""Verified, manual-only turns and a disjoint simulator training stream."""
from __future__ import annotations

from collections import Counter
import io
import json

import numpy as np

import loop_data as data
import loop_road as road
import simulation_link as link
import turn_path


DIRECTORY='경로검증'
EXAMPLES='수동시범.npz'
COMMON={'x':(408,),'origin':(6,2),'y':(6,2),'turn_context':(5,),'scene':(8,),'id':()}
EXTRA={'paired':(6,2),'wheel_deg':(6,),'stamp_ns':(),'model_ns':(),'published_ns':(),
       'frame':(),'route':(),'side':()}


def _check(rows,manual):
    shapes=COMMON|EXTRA if manual else COMMON
    n=len(rows['id'])
    if not n or set(rows)!=set(shapes) or rows['id'].dtype.kind!='i':
        raise ValueError('경로 학습 자료 구성이 다릅니다.')
    for key,tail in shapes.items():
        a=rows[key]
        if a.shape!=(n,*tail):
            raise ValueError('경로 학습 표본 차원 오류')
        if key=='route':
            if a.dtype.kind!='U' or np.any(a==''):
                raise ValueError('주행 식별자가 누락됐습니다.')
        elif a.dtype.kind not in 'fi' or not np.isfinite(a).all():
            raise ValueError('경로 학습에 누락된 수치가 있습니다.')
    return rows


def aligned(rows):
    _check(rows,True)
    exposure,model,pub,frame=(rows[k] for k in ('stamp_ns','model_ns','published_ns','frame'))
    if (any(a.dtype.kind!='i' or min(a)<=0 for a in (exposure,model,pub,frame))
            or (abs(model-exposure)>8_000_000).any() or (pub<np.maximum(model,exposure)).any()
            or (pub-model>=50_000_000).any()
            or np.max(abs(rows['paired']))>=200.
            or len(set(zip(rows['route'],frame)))!=len(frame)
            or len(set(zip(rows['route'],exposure)))!=len(frame)):
        raise ValueError('수동 주행의 카메라·콤마 경로 시각 또는 중복을 확인하세요.')
    if (len(set(rows['route']))<3 or set(rows['side'])!={-1,1}
            or len(set(zip(rows['id'],rows['route'],rows['side'])))!=len(set(rows['id']))):
        raise ValueError('세 주행 이상의 양방향 수동 회전과 고유한 회전 번호가 필요합니다.')


def _read(file,expected,limit=32<<20):
    if not 0<link.plain(file).stat().st_size<=limit:
        raise ValueError('경로 검증 파일 크기 오류')
    raw=file.read_bytes()
    if data.digest(raw)!=expected:
        raise ValueError(f'{file.name} 무결성 확인 실패')
    return raw


def _manual(home,root,info,extension,source):
    folder=link.plain(home/'자동수집'/'학습결과'/info['session'])
    summary=json.loads(_read(folder/'summary.json',source,128<<20).decode('utf-8-sig'))
    if summary.get('manual') is not True or summary.get('assist')!=0:
        raise ValueError('수동 회전으로 검증한 기준 기록이 필요합니다.')
    demo=turn_path.manual_examples(folder,summary,supervised=True,timing=True)
    turn={'좌회전':-1,'우회전':1}
    sides={r['id']:turn[r['direction']] for r in summary['records'] if r['frames']}
    demo['side']=np.array([sides[i] for i in demo['id']],np.int8)
    aligned(demo)
    routes=set(demo['route'])
    n=len(demo['id'])
    if len(routes)!=info['drives'] or len(set(demo['id']))!=info['turns']:
        raise ValueError('기준 수동 회전 수가 다릅니다.')
    if not extension:
        return demo,routes,n
    raw=_read(root/DIRECTORY/EXAMPLES,extension['manual_sha'],128<<20)
    with np.load(io.BytesIO(raw),allow_pickle=False) as f:
        full={k:f[k] for k in demo}
    aligned(full)
    if (any(not np.array_equal(v,full[k][:n]) for k,v in demo.items())
            or len(full['id'])!=extension['records'] or len(full['id'])-n!=extension['new_samples']
            or len(set(full['route']))!=extension['routes'] or set(full['route'][n:])&routes
            or len(set(full['id']))!=extension['total_turns']
            or len(set(full['id'][n:]))!=extension['new_turns']):
        raise ValueError('추가 수동 회전 자료가 승인 기록과 다릅니다.')
    return full,routes,n


def load(home,info,bank,state):
    """Authenticate every input, including the drive exclusions of each old v5."""
    root=data.directory(home)
    key=info['model']
    if (state['seed']!=key or not link.RESULT.fullmatch(info['session'])
            or not link.SHA.fullmatch(info['parent']) or not link.SHA.fullmatch(key)):
        raise ValueError('독립 학습의 기준 서명을 확인하세요.')
    folder=link.plain(home/'자동수집'/'경로재학습'/info['session']/info['parent'])
    v=link.doc(folder/'current-v5.json')
    b=v['balance']
    if (v['format']!=5 or v['sha256']!=key or v['parent_sha256']!=info['parent']
            or v['result']!=info['session'] or b['courses']!=1200 or b['layout']!=link.FOLD_LAYOUT):
        raise ValueError('기준 가중치의 주행 분리 검증을 확인하세요.')
    folds=link.plain(folder/'분리검증'/key/link.FOLD_LAYOUT)
    idx=json.loads(_read(folds/'목록.json',b['validation'],4<<20).decode('utf-8-sig'))
    if idx['model']!=key or idx['base']!=info['parent'] or idx['session']!=info['session']:
        raise ValueError('분리 검증의 기준 모델이 다릅니다.')
    ext=state.get('manual_extension')
    rows,drives,n=_manual(home,root,info,ext,idx['source'])
    for field,name in (('x','anchor'),('turn_context','history'),('scene','scene'),
                       ('origin','origin'),('paired','paired')):
        if not np.array_equal(rows[field][:n].astype(bank[name].dtype),bank[name]):
            raise ValueError('기준 모델에 사용한 수동 주행과 다릅니다.')
    seen=np.zeros(len(rows['id']),bool)
    cases=[]
    for i in range(1,len(idx['folds'])+1):
        part=idx['folds'][str(i)]
        excluded=set(part['excluded'])
        mask=np.isin(rows['route'],list(excluded))
        if (not excluded or not excluded<=drives or set(part['train'])!=drives-excluded
                or (seen&mask).any() or mask.sum()!=part['n'] or n-mask.sum()!=part['training']):
            raise ValueError('검증 주행이 기준 학습에 섞였습니다.')
        raw=_read(folds/f'group-{i}.npz',part['sha256'])
        cases.append((mask,data.read_model(raw)))
        seen|=mask
    if not seen[:n].all() or seen[n:].any():
        raise ValueError('분리 검증의 주행 범위 오류')
    # Added drives never appeared in the original v5. Use its immutable seed,
    # not a later candidate with memory of the added turns, for these tests.
    if n<len(seen):
        seed=data.read_model(_read(root/'seed.npz',key))
        for route in sorted(set(rows['route'][n:])):
            cases.append((rows['route']==route,seed))
    evidence=dict(seed=key,source=idx['source'],validation=b['validation'],
                  extension=ext['manual_sha'] if ext else None)
    return rows,cases,evidence


def windows(start,count,check):
    """Closed loop reference vehicles only. Never sample selection or audit."""
    if type(count)!=int or count<2 or count%2 or type(start)!=int or start<0:
        raise ValueError('좌우 동수의 가상 회전이 필요합니다.')
    items=[]
    accepted=Counter()
    dt=road.W.DT
    for j in range(start,start+count*6):
        check()
        c=road.design('transfer',j)
        if accepted[c.sign]>=count//2:
            continue
        scene=road.prepare(c)
        if scene is None:
            continue
        route,camera,first,end,car,obs=scene
        seq=[]
        ticks=set(np.linspace(first+14,end-33,12,dtype=int))
        for step in range(first,end):
            t=step*dt-5.
            obs.sample(step,car,c.indicator(t))
            if (step in ticks and car.v>=2.65 and abs(car.yaw)>.045
                    and abs(car.steer*road.W.RATIO)>15 and car.steer*car.yaw>0):
                f=obs.see(camera.view(car.position,car.hd,True))
                y,_=road.target(route,car,t)
                seq.append({k:v[0] for k,v in f.items()}|dict(y=y,id=j))
            car.step(route.guide(car.position,car.hd,car.v),c.speed(t+dt))
        if len(seq)<3:
            continue
        accepted[c.sign]+=1
        items.extend(seq)
        if sum(accepted.values())==count:
            return _check({k:np.stack([r[k] for r in items]) for k in items[0]},False)
    raise ValueError('좌우 회전 가상 표본이 부족합니다.')


def merge(old,new,limit):
    """Keep the last complete turns, preserving the left/right balance."""
    _check(new,False)
    if old is not None:
        _check(old,False)
        if max(old['id'])>=min(new['id']):
            raise ValueError('이미 학습한 가상 회전 번호입니다.')
        new={k:np.concatenate([old[k],new[k]]) for k in new}
    ids,counts=np.unique(new['id'],return_counts=True)
    if (limit<2 or limit%2 or min(ids)<0 or (np.diff(new['id'])<0).any()
            or counts.min()<3 or counts.max()>12 or (ids%2).sum()*2!=len(ids)):
        raise ValueError('가상 회전 기록을 확인하세요.')
    tail=np.concatenate([ids[ids%2==s][-limit//2:] for s in (0,1)])
    keep=np.isin(new['id'],tail)
    return {k:v[keep] for k,v in new.items()}
