"""Local-only model search. No device API, arbitrary code, command or model promotion."""
import hashlib
import re
import numpy as np

import cnn_gru as gru
import trajectory as mlp
import pipeline
import analysis_api

MODELS=('MLP','CNN+GRU')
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


def summarize(data,rows,pred=None):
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
    return out


def fit(data,model,train,params,check):
    check()
    common=[data[k][train] for k in ('origin','y','id')]
    if model=='MLP':
        return mlp.train(data['x'][train],*common,check=check,**params)
    return gru.train(data['images'][train],data['states'][train],*common,check=check,**params)


def predict(data,model,net,rows):
    if model=='MLP':
        out=mlp.run_net(net,data['x'][rows],data['origin'][rows])
    else:
        out=gru.run_net(net,data['images'][rows],data['states'][rows],data['origin'][rows])
    if not np.isfinite(out).all():
        raise ValueError('비정상 후보 예측')
    return out


def evaluate(data,dev,settings,check,progress,label):
    rows=np.flatnonzero(dev)
    splits=list(folds(data,dev))
    answer={}
    for name in MODELS:
        pred=np.full_like(data['y'],np.nan)
        for i,(train,test) in enumerate(splits,1):
            progress(f'{label} · {name} 검증 {i}/{len(splits)}')
            if set(data['route'][test]) & set(data['route'][train]):
                raise ValueError('같은 주행 중복')
            net=fit(data,name,train,settings[name],check)
            pred[test]=predict(data,name,net,test)
        if splits and not np.isfinite(pred[rows]).all():
            raise ValueError('주행별 예측 누락')
        answer[name]=summarize(data,rows,pred[rows] if splits else None)
    return answer


def select(stats):
    if not stats['MLP']['all']['errors_m']:
        return None
    return min(MODELS,key=lambda name:stats[name]['all']['errors_m'][-1])


def improves(base,test):
    # Strict improvement at 3 s with no degradation at shorter horizons or per direction.
    x,y=base['all']['errors_m'],test['all']['errors_m']
    if not x or not y or y[-1]>=x[-1] or any(b>a for a,b in zip(x,y)):
        return False
    return all(not base[k]['turns'] or test[k]['errors_m'][-1]<=base[k]['errors_m'][-1]
               for k in ('left','right'))


def run(data,base,plan,output,check,progress):
    dev,reserve=partition(data)
    settings=analysis_api.options(plan)
    tuned=evaluate(data,dev,settings,check,progress,'변경 후')
    reference=select(base)
    candidate=select(tuned)
    held={}
    decision='검증 대기'
    if reserve.any():
        # Fix both winners before inspecting the independent drive(s).
        train,test=np.flatnonzero(dev),np.flatnonzero(reserve)
        for key,name,params in (('base',reference,{}),('tuned',candidate,settings[candidate])):
            progress('분리해 둔 주행으로 확인 중 · '+name)
            net=fit(data,name,train,params,check)
            held[key]=summarize(data,test,predict(data,name,net,test))
        ok=improves(base[reference],tuned[candidate]) and improves(held['base'],held['tuned'])
        decision='개선 관측' if ok else '기존 모델 유지'
    weights={}
    all_rows=np.arange(len(data['id']))
    for name,module,file in [('MLP',mlp,'mlp_candidate.npz'),('CNN+GRU',gru,'cnn_gru_candidate.npz')]:
        progress(name+' 후보 전체 자료 재학습 중')
        net=fit(data,name,all_rows,settings[name],check)
        dest=output/file
        module.save(dest,net)
        again=module.load(dest)
        if not np.allclose(predict(data,name,net,all_rows),predict(data,name,again,all_rows)):
            raise ValueError('후보 다시 읽기 실패')
        weights[name]=dict(file=file,sha256=digest(dest),bytes=dest.stat().st_size)
    return dict(status=decision,baseline=base,tuned=tuned,reference=reference,candidate=candidate,
                holdout=held,weights=weights,settings=settings,plan=plan,
                scope='offline_only',deployment=False)
