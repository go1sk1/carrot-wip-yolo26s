"""Local-only model search. No device API, arbitrary code, command or model promotion."""
import hashlib
import re
import numpy as np

import cnn_gru as gru
import turn_models as tm
import pipeline
import analysis_api
import road_metrics as road

MODELS=tm.NAMES
DEFAULT={k:{} for k in MODELS}
STRATA=('all','left','right','below20','from20','under85','85to100','over100','through30','over30')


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
    if all('turn_context' in a for a,_ in rows):
        data['turn_context']=np.stack([a['turn_context'] for a,_ in rows])
    elif info.get('models',{}).get(tm.FUSION,{}).get('prototypes'):
        raise ValueError('결합 모델의 회전 이력이 없습니다.')
    if all('scene' in a for a,_ in rows):
        data['scene']=np.stack([a['scene'] for a,_ in rows])
    elif info.get('models',{}).get(tm.FUSION,{}).get('format',0)>=3:
        raise ValueError('결합 모델의 가감속과 전방 도로 자료가 없습니다.')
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


def summarize(data,rows,pred=None,wheel=None,spatial=None,span=None):
    out=dict(drives=len(np.unique(data['route'][rows])),turns=len(np.unique(data['id'][rows])),
             samples=len(rows))
    angle=data['angle'][rows]
    speed=data['speed'][rows]
    abs_a=np.abs(angle)
    ids=data['id'][rows]
    parts=[np.ones(len(rows),bool),angle>0,angle<0,speed<20,speed>=20,abs_a<85,
           (abs_a>=85)&(abs_a<=100),abs_a>100,speed<=30,speed>30]
    def at_seconds(values):
        return [values[i] for i in (1,3,5)] if values else None
    for name,mask in zip(STRATA,parts,strict=True):
        cell={'turns':len(np.unique(ids[mask])),'errors_m':None}
        if pred is not None and mask.any():
            cell['errors_m']=at_seconds(pipeline.equal_turn_error(data['y'][rows],pred,ids,mask))
            for key,values in {**spatial,'span_m':span}.items():
                cell[key]=at_seconds(road.mean_by_turn(values,ids,mask))
            if wheel is not None:
                diff=np.abs(data['wheel_deg'][rows]-wheel)
                cell['wheel_mae_deg']=at_seconds(road.mean_by_turn(diff,ids,mask))
                counts=road.directions(data['wheel_deg'][rows],wheel,mask)
                for key in ('same','opposite','opposite_any'):
                    cell[key]=at_seconds(counts[key])
        out[name]=cell
    return out


def forecast(data,dev,settings,check,progress,label,reserve=None):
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
        result[name]=path,angle
    return rows,result


def comparison(data,batches):
    """Freeze one support for every baseline and tuned path in the same split."""
    rows=next(iter(batches.values()))[0]
    if any(not np.array_equal(rows,idx) for idx,_ in batches.values()):
        raise ValueError('모델별 검증 대상 불일치')
    paths={(key,name):p for key,(_,models) in batches.items()
           for name,(p,_) in models.items() if p is not None}
    geom=road.measure(data['y'][rows],paths)
    results={}
    for key,(_,models) in batches.items():
        results[key]={n:summarize(data,rows,path,angle,geom['paths'].get((key,n)),geom['span_m'])
                      for n,(path,angle) in models.items()}
    return results


def ranks(stats):
    return road.primary_rank({name:stats[name]['all'] for name in MODELS})


def select(stats):
    scores=ranks(stats)
    if not scores:
        return None
    return min(MODELS,key=lambda n:(scores[n],stats[n]['all']['lateral_m'][-1],
                                    stats[n]['all']['equal_distance_m'][-1]))


def improves(base,test):
    """No regression in any measured criterion. Never offset angle with length."""
    primary=('lateral_m','equal_distance_m','wheel_mae_deg')
    spatial='lateral_m' in base['all']
    if not base['all'].get('errors_m') or not test['all'].get('errors_m'):
        return False
    improved=False
    for k in ('all','left','right'):
        if base[k]['turns']!=test[k]['turns']:
            return False
        if not base[k]['turns']:
            continue
        # Reducing wheel magnitude alone must not earn an improvement.
        for metric in ('opposite','opposite_any','same'):
            x,y=base[k].get(metric),test[k].get(metric)
            if x is None and y is None:
                continue
            if not x or not y or len(x)!=3 or len(y)!=3:
                return False
            for j in ((0,1,2) if k=='all' else (2,)):
                if (not np.isfinite([x[j],y[j]]).all() or
                        (y[j]<x[j] if metric=='same' else y[j]>x[j])):
                    return False
        for key in (*primary,'errors_m'):
            x,y=base[k].get(key),test[k].get(key)
            if x is None and y is None and (not spatial or key=='wheel_mae_deg'):
                continue
            if not x or not y or len(x)!=3 or len(y)!=3:
                return False
            for j in ((0,1,2) if k=='all' else (2,)):
                if x[j] is None or y[j] is None or not np.isfinite([x[j],y[j]]).all() or y[j]>x[j]:
                    return False
                if k=='all' and j==2 and y[j]<x[j] and (key in primary or not spatial):
                    improved=True
    return improved


def run(data,base_forecast,plan,output,check,progress):
    dev,reserve=partition(data)
    settings=analysis_api.options(plan)
    both=comparison(data,dict(base=base_forecast,tuned=forecast(data,dev,settings,check,progress,'변경 후')))
    base,tuned=both['base'],both['tuned']
    reference=select(base)
    candidate=select(tuned)
    held,all_held={},{}
    decision='검증 대기'
    if reserve.any() and reference and candidate:
        # Lock both choices before inspecting *any* independent-drive score.
        validation={key:forecast(data,dev,params,check,progress,'별도 주행 검증',reserve)
                    for key,params in (('base',DEFAULT),('tuned',settings))}
        all_held=comparison(data,validation)
        held=dict(base=all_held['base'][reference],tuned=all_held['tuned'][candidate])
        ok=improves(base[reference],tuned[candidate]) and improves(held['base'],held['tuned'])
        decision='개선 관측' if ok else '기존 모델 유지'
    nets=tm.fit(data,np.arange(len(data['id'])),settings,check,
                lambda msg:progress('후보 전체 자료 학습 · '+msg))
    weights=tm.verify(output,nets,data,candidate=True)
    return dict(status=decision,baseline=base,tuned=tuned,reference=reference,candidate=candidate,
                rank_sums={group:ranks(scores) for group,scores in both.items()},
                holdout=held,holdout_models=all_held,weights=weights,settings=settings,plan=plan,
                scope='offline_only',deployment=False)
