"""Drive-separated, offline lane-entry probability experiments. No vehicle interfaces."""
from hashlib import sha256
import time
import numpy as np

import analysis_api
import auto_import as auto
import cnn_gru as gru
import cutin_detector as detector
from cutin_tracks import HORIZONS

MLP='MLP'
GRU='CNN+GRU'
MODELS=(MLP,GRU)
BASE={MLP:dict(width=32,epochs=45,gain=.4,rate=.007),GRU:dict(epochs=24,gain=1.,rate=.005)}
STEMS={MLP:'cutin_mlp',GRU:'cutin_cnn_gru'}


def split(routes,positive):
    """Stratify by drive, never by track, segment or frame. Freeze before training."""
    pos=set(positive)
    order=lambda v:sha256(v.encode()).hexdigest()
    a=sorted(pos,key=order)
    b=sorted(set(routes)-pos,key=order)
    # Keep at least one drive with a candidate entry for training.
    reserve=set()
    valid=set()
    for group in (a,b):
        n=len(group)
        if n>=2:
            k=max(1,n//5)
            reserve.update(group[-k:])
            if n>=3:
                valid.update(group[-2*k:-k])
    if not reserve and len(routes)>1 and b:
        reserve.add(b[-1])
    return valid,reserve


def masks(data):
    return [data['split']==i for i in range(3)]


def mlp_x(images,states):
    a=images.reshape(-1,4,3,8,6,8).mean((3,5))
    return np.column_stack((states.reshape(len(states),-1),a.reshape(len(a),-1))).astype(np.float32)


def preprocess(name,signals,pics,net):
    raw=mlp_x(pics,signals) if name==MLP else signals
    x=np.clip((raw-net['mean'])/net['std'],-4,4).astype(np.float32)
    if name==MLP:
        x[:,4*gru.STATE:]*=net['vision']
    return x


def fit(name,data,mask,cfg,check):
    pics=data['images'][mask]
    signals=data['states'][mask]
    y=data['y'][mask].astype(np.float32)
    rng=np.random.default_rng(715)
    if name==MLP:
        raw=mlp_x(pics,signals)
        w=cfg['width']
        net={'W':rng.normal(0,.08,(raw.shape[1],w)).astype(np.float32),'b':np.zeros(w,np.float32)}
        axes=0
    else:
        raw=signals
        w=gru.HIDDEN
        net=gru._init(rng)
        axes=(0,1)
    net.update(out=rng.normal(0,.04,(w,3)).astype(np.float32),bias=np.zeros(3,np.float32),
               mean=raw.mean(axes),std=raw.std(axes).clip(.001),vision=np.array(cfg['gain'],np.float32))
    x=preprocess(name,signals,pics,net)
    _,ids,count=np.unique(data['event'][mask],return_inverse=True,return_counts=True)
    weight=(1/count[ids]).astype(np.float32)
    weight/=weight.mean()
    state,second,step={},{},0
    for epoch in range(cfg['epochs']):
        order=rng.permutation(len(y))
        for start in range(0,len(order),128):
            check()
            j=order[start:start+128]
            if name==MLP:
                h=np.tanh(x[j]@net['W']+net['b'])
                logits=h@net['out']+net['bias']
            else:
                logits,cache=gru._forward(gru._pixels(pics[j]),x[j],net)
            dy=(detector.sigmoid(logits)-y[j])*weight[j,None]/len(j)
            if name==MLP:
                dh=(dy@net['out'].T)*(1-h*h)
                grads=dict(out=h.T@dy,bias=dy.sum(0),W=x[j].T@dh,b=dh.sum(0))
            else:
                grads=gru._backward(net,cache,dy)
            step+=1
            detector.adam(net,grads,state,second,step,cfg['rate']*(1-.8*epoch/cfg['epochs']))
    return net


def predict(name,net,signals,pics):
    if signals.shape!=(len(pics),4,24) or pics.shape[1:]!=(4,24,48) or not np.isfinite(signals).all():
        raise ValueError('차량 시간창 또는 특징 오류')
    x=preprocess(name,signals,pics,net)
    if name==MLP:
        raw=np.tanh(x@net['W']+net['b'])@net['out']+net['bias']
    else:
        raw=np.concatenate([gru._forward(gru._pixels(pics[j:j+128]),x[j:j+128],net)[0]
                            for j in range(0,len(x),128)])
    if not np.isfinite(raw).all():
        raise ValueError('진입 예측값 범위 오류')
    return np.maximum.accumulate(detector.sigmoid(raw),axis=1)


def score(y,p):
    if not len(y):
        return None
    out=[]
    for j,h in enumerate(HORIZONS):
        target=y[:,j].astype(bool)
        hit=p[:,j]>=.5
        row=detector.scores([sum(target&hit),sum(~target&hit),sum(target&~hit)])
        if not target.any():
            # False alarms can be measured on a negative-only drive. A
            # positive-class F1 or winner would be misleading here.
            row.update(f1=None,precision=None,recall=None)
        row.update(seconds=h,tn=int(sum(~target&~hit)),brier=round(float(np.mean((target-p[:,j])**2)),6))
        out.append(row)
    return out


def metrics(data,subset,p):
    if not subset.any():
        return None
    pos=data['side'][subset]
    truth=data['y'][subset]
    checked=data['manual'][subset].astype(bool)
    return dict(all=score(truth,p),left=score(truth[pos<0],p[pos<0]),right=score(truth[pos>0],p[pos>0]),
                reviewed=score(truth[checked],p[checked]),samples=int(subset.sum()),
                drives=len(np.unique(data['route'][subset])),events=len(np.unique(data['event'][subset])))


def testable(data):
    train,_,_=masks(data)
    return bool(train.any() and np.unique(data['y'][train,-1]).size==2)


def experiment(data,settings,work,check,log):
    train,valid,reserve=masks(data)
    if not testable(data):
        return {}
    results={}
    predictions={}
    for name in MODELS:
        check()
        log(f'{name}   ·   0.5초 / 1초 / 2초 진입 예측 학습')
        net=fit(name,data,train,settings[name],check)
        path=work/(STEMS[name]+'.npz')
        detector.store(path,net)
        with np.load(path,allow_pickle=False) as f:
            restored={k:f[k] for k in f.files}
        states,images=data['states'],data['images']
        pred=predict(name,restored,states,images)
        if not np.allclose(predict(name,net,states[:1],images[:1]),pred[:1],atol=2.e-5):
            raise ValueError('학습값을 다시 읽은 결과가 다릅니다.')
        predictions[STEMS[name]]=pred
        speeds=[]
        for _ in range(24):
            t=time.perf_counter()
            predict(name,restored,states[:1],images[:1])
            speeds.append(1000*(time.perf_counter()-t))
        results[name]=dict(file=path.name,sha256=auto.file_hash(path),bytes=path.stat().st_size,
                           parameters=sum(v.size for k,v in net.items() if k not in ('mean','std','vision')),
                           pc_ms=round(float(np.median(speeds)),4),dev=metrics(data,valid,pred[valid]),
                           holdout=metrics(data,reserve,pred[reserve]))
    np.savez_compressed(work/'probabilities.npz',**predictions)
    return results


def sufficient(m):
    if not m:
        return False
    a=m['all'][-1]
    return a['tp']+a['fn']>0 and a['tn']+a['fp']>0


def choice(results):
    if not results or not sufficient(results[MLP]['dev']):
        return None
    return min(MODELS,key=lambda name:sum(a['brier'] for a in results[name]['dev']['all']))


def decision(base,tuned):
    before,after=choice(base),choice(tuned)
    if not before or not after or not sufficient(base[before]['holdout']):
        return '주행별 검증 대기'
    for subset in ('dev','holdout'):
        x,y=base[before][subset]['all'],tuned[after][subset]['all']
        if (sum(v['brier'] for v in y)>=sum(v['brier'] for v in x) or
            any(b['fp']>a['fp'] or b['fn']>a['fn'] for a,b in zip(x,y))):
            return '기존 설정 유지'
    return '후보 오차 감소 · PC 검토 필요'


PROMPT="""Review an offline K5 lane-entry classification experiment using only these aggregate
statistics. Respond in the required JSON. Korean text fields, each under 230 characters. Do
not give code, commands, URLs or driving/deployment advice. Select one configuration per
model as a hypothesis. Reduce Brier score and both false positives and missed entries across
0.5, 1, 2 s horizons. Approximate camera labels include unconfirmed examples. Never treat
these as truth, or missing validation as a success. If no positive validation target
exists, explicitly state that recall remains unknown. Only development validation metrics are
provided. With sparse data choose conservative settings. MLP baseline width 32, 45 epochs,
image gain .4; mlp_steps sets epochs and mlp_vision_thousandths sets gain as value / 20.
CNN+GRU baseline epochs 24, rate .005, gain 1.0, set gru_rate_thousandths /1000 and
gru_vision_percent /100. Do not suggest using the held-out test for tuning.
"""


def trial_settings(plan):
    opts=analysis_api.options(plan)
    m,g=opts[MLP],opts[GRU]
    return {MLP:dict(width=m['size'],epochs=m['steps'],gain=m['vision']*50,rate=.007),
            GRU:dict(epochs=g['epochs'],rate=g['rate'],gain=g['vision'])}


def statistics(data,models):
    train,_,_=masks(data)
    return dict(training_samples=int(train.sum()),training_drives=len(np.unique(data['route'][train])),
                training_positive=data['y'][train].sum(0).astype(int).tolist(),
                human_checked=int(data['manual'][train].sum()),
                development={k:models[k]['dev'] for k in MODELS})
