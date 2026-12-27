"""Local-only model search. No device API, arbitrary code, command or model promotion."""
import hashlib
import re
import numpy as np

import cnn_gru as gru
import turn_models as tm
import pipeline
import analysis_api

MODELS=tm.NAMES
DEFAULT={k:{} for k in MODELS}
STRATA=('all','left','right','below20','from20','under85','85to100','over100')


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def inputs(folder,info,check):
    """Reconstruct only paired, previously accepted windows from the verified cache."""
    cache=folder.parent.parent/'학습자료'
    if cache.is_symlink() or cache.is_junction():
        raise ValueError('학습자료 폴더 링크 확인 필요')
    rows=[]
    for record in info['records']:
        if not record['frames']:
            continue
        check()
        key,sha=record['source']
        if not re.fullmatch('[a-f0-9]{64}',key):
            raise ValueError('학습자료 식별 오류')
        path=cache/(key+'.npz')
        if path.is_symlink() or digest(path)!=sha:
            raise ValueError('학습자료가 변경되었습니다')
        mode,group=pipeline.load_examples(path,key)
        if (mode!=record['mode'] or (info['automatic'] or info['manual']) and mode!=pipeline.OFF
                or any(a['key']!=record['key'] for a in group)):
            raise ValueError('회전 선별 기록 불일치')
        selected=list(gru.windows(group))
        if len(selected)!=record['frames']:
            raise ValueError('연속 표본 수 불일치')
        for sample in selected:
            rows.append((sample,record))
    if len(rows)!=info['samples']:
        raise ValueError('학습 표본 수 불일치')
    data={k:np.stack([a[k] for a,_ in rows]) for k in ('x','states','images','origin','y')}
    if info.get('steering_truth'):
        if any(r['mode']!=pipeline.OFF or 'wheel_deg' not in a for a,r in rows):
            raise ValueError('수동 조향 정답 누락')
        data['wheel_deg']=np.stack([a['wheel_deg'] for a,_ in rows])
    for k in ('id','speed','angle'):
        data[k]=np.array([r[k] for _,r in rows])
    data['route']=np.unique([a['route'] for a,_ in rows],return_inverse=True)[1]
    if len(np.unique(data['route']))!=info['routes'] or len(np.unique(data['id']))!=info['turns']:
        raise ValueError('주행 수 불일치')
    return data


def partition(data):
    # Reserve complete drives before any API input. Never expose their scores for tuning.
    routes=np.unique(data['route'])
    count=(len(routes)+4)//5 if len(routes)>=3 else 0
    reserve=np.isin(data['route'],routes[-count:]) if count else np.zeros(len(data['route']),bool)
    return ~reserve,reserve


def folds(data,dev):
    rows=np.flatnonzero(dev)
    for test in pipeline.groups(data['route'][dev]):
        yield rows[~test],rows[test]


def summarize(data,rows,pred=None,wheel=None):
    out=dict(drives=len(np.unique(data['route'][rows])),turns=len(np.unique(data['id'][rows])),
             samples=len(rows))
    angle=data['angle'][rows]
    speed=data['speed'][rows]
    abs_a=np.abs(angle)
    parts=[np.ones(len(rows),bool),angle>0,angle<0,speed<20,speed>=20,abs_a<85,
           (abs_a>=85)&(abs_a<=100),abs_a>100]
    for name,mask in zip(STRATA,parts):
        ids=data['id'][rows]
        score=None
        if pred is not None and mask.any():
            values=pipeline.equal_turn_error(data['y'][rows],pred,ids,mask)
            score=[values[i] for i in (1,3,5)]
        out[name]={'turns':len(np.unique(ids[mask])),'errors_m':score}
        if wheel is not None and mask.any():
            errors=pipeline.equal_turn_error(data['wheel_deg'][rows,:,None],wheel[:,:,None],ids,mask)
            out[name]['wheel_mae_deg']=[errors[i] for i in (1,3,5)]
    return out


def evaluate(data,dev,settings,check,progress,label,reserve=None):
    rows=np.flatnonzero(dev if reserve is None else reserve)
    splits=list(folds(data,dev)) if reserve is None else [(np.flatnonzero(dev),rows)]
    predictions={name:np.full_like(data['y'],np.nan) for name in MODELS}
    wheels=({name:np.full_like(data['wheel_deg'],np.nan) for name in MODELS}
            if 'wheel_deg' in data else {})
    for i,(train,test) in enumerate(splits,1):
        if set(data['route'][test]) & set(data['route'][train]):
            raise ValueError('같은 주행 중복')
        nets=tm.fit(data,train,settings,check,
                    lambda msg:progress(f'{label} · {i}/{len(splits)} · {msg}'))
        inputs=tm.inputs(data,test)
        for name in MODELS:
            path,angle=tm.predict(name,nets[name],inputs)
            predictions[name][test]=path
            if wheels:
                wheels[name][test]=angle
    result={}
    for name in MODELS:
        path=predictions[name][rows] if splits else None
        angle=wheels[name][rows] if wheels and splits else None
        if any(v is not None and not np.isfinite(v).all() for v in (path,angle)):
            raise ValueError('주행별 예측 누락')
        result[name]=summarize(data,rows,path,angle)
    return result


def select(stats):
    if not stats['MLP']['all']['errors_m']:
        return None
    return min(MODELS,key=lambda name:stats[name]['all']['errors_m'][-1])


def improves(base,test):
    # Require actual handwheel predictions to remain at least as accurate too.
    x,y=base['all']['errors_m'],test['all']['errors_m']
    if not x or not y or y[-1]>=x[-1] or any(b>a for a,b in zip(x,y)):
        return False
    for k in ('all','left','right'):
        if not base[k]['turns']:
            continue
        if test[k]['errors_m'][-1]>base[k]['errors_m'][-1]:
            return False
        a,b=base[k].get('wheel_mae_deg'),test[k].get('wheel_mae_deg')
        if a and (not b or b[-1]>a[-1] or (k=='all' and any(n>o for o,n in zip(a,b)))):
            return False
    return True


def run(data,base,plan,output,check,progress):
    dev,reserve=partition(data)
    settings=analysis_api.options(plan)
    tuned=evaluate(data,dev,settings,check,progress,'변경 후')
    reference=select(base)
    candidate=select(tuned)
    held,all_held={},{}
    decision='검증 대기'
    if reserve.any():
        # Lock both choices before inspecting *any* independent-drive score.
        for key,params in (('base',DEFAULT),('tuned',settings)):
            all_held[key]=evaluate(data,dev,params,check,progress,'별도 주행 검증',reserve)
        held=dict(base=all_held['base'][reference],tuned=all_held['tuned'][candidate])
        ok=improves(base[reference],tuned[candidate]) and improves(held['base'],held['tuned'])
        decision='개선 관측' if ok else '기존 모델 유지'
    nets=tm.fit(data,np.arange(len(data['id'])),settings,check,
                lambda msg:progress('후보 전체 자료 학습 · '+msg))
    weights=tm.verify(output,nets,data,candidate=True)
    return dict(status=decision,baseline=base,tuned=tuned,reference=reference,candidate=candidate,
                holdout=held,holdout_models=all_held,weights=weights,settings=settings,plan=plan,
                scope='offline_only',deployment=False)
