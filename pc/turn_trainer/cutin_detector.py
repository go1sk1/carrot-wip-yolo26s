"""Small stand-alone multi-scale vehicle detector trained from local YOLO boxes.
A shared classifier/regressor scans a pyramid of gradient cells, without YOLO proposals.
"""
from functools import lru_cache
import time
from zipfile import ZipFile
import numpy as np

import cutin_source as src
from cutin_tracks import overlap

SCALES=(3,5,9,15)
CHANNELS=3
FEATURES=6*6*CHANNELS+2
THRESHOLD=.90


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))


def adam(net,grads,m,v,step,rate):
    for key,g in grads.items():
        m[key]=.9*m.get(key,0.)+.1*g
        v[key]=.999*v.get(key,0.)+.001*g*g
        net[key]-=rate*(m[key]/(1-.9**step)/(np.sqrt(v[key]/(1-.999**step))+1.e-7)+.005*net[key])


@lru_cache(maxsize=1)
def anchors():
    ans=[]
    for s in SCALES:
        h,w=240//s,384//s
        y,x=np.mgrid[0:h-5,0:w-5].reshape(2,-1)
        valid=((y+3)*s>=69)&((y+3)*s<=185)
        x,y=x[valid],y[valid]
        idx=(y*w+x)[:,None]+np.mgrid[0:6,0:6].reshape(2,-1).T@[w,1]
        ans.append((s,h,w,np.column_stack((x,y,x+6,y+6)).astype(np.float32)*s,idx))
    return ans


BANK=np.concatenate([entry[3] for entry in anchors()])


def descriptors(rgb,ids=None):
    gray=(rgb[:,:,0].astype(np.float32)+2.*rgb[:,:,1]+rgb[:,:,2]).astype(np.float32)*.25
    f=np.empty((240,384,3),np.float32)
    f[:,:,0]=gray
    f[:,:,1]=np.abs(np.diff(gray,axis=1,prepend=gray[:,:1]))
    f[:,:,2]=np.abs(np.diff(gray,axis=0,prepend=gray[:1]))
    ans=[]
    shift=0
    for s,h,w,boxes,idx in anchors():
        if ids is not None:
            loc=ids[(ids>=shift)&(ids<shift+len(idx))]-shift
            shift+=len(idx)
            if not len(loc):
                continue
            idx,boxes=idx[loc],boxes[loc]
        cells=f[:h*s,:w*s].reshape(h,s,w,s,CHANNELS).mean((1,3)).reshape(-1,CHANNELS)
        feat=cells[idx]
        feat[:,:,0]-=feat[:,:,0].mean(1,keepdims=True)
        feat/=(np.sqrt((feat**2).mean((1,2),keepdims=True))+6)
        ans.append(np.column_stack((feat.reshape(len(feat),-1),(boxes[:,1]-95)/30.,np.full(len(feat),s/8,np.float32))))
    return np.concatenate(ans).astype(np.float32)


def training_rows(rgb,boxes,rng):
    a=BANK
    if not boxes:
        ids=np.sort(rng.choice(len(a),10,replace=False))
        return descriptors(rgb,ids),np.zeros((len(ids),5),np.float32)
    b=np.array(boxes,np.float32)[:,:4]
    wh=(np.minimum(a[:,None,2:],b[:,2:])-np.maximum(a[:,None,:2],b[:,:2])).clip(0)
    area=wh[:,:,0]*wh[:,:,1]
    s=a[:,2]-a[:,0]
    size=b[:,2:]-b[:,:2]
    iou=area/(s[:,None]**2+size.prod(1)-area)
    best=iou.max(1)
    pos=np.where(best>=.43)[0]
    if len(pos)>32:
        pos=rng.choice(pos,32,replace=False)
    pool=np.where(best<.2)[0]
    neg=rng.choice(pool,min(len(pool),max(12,len(pos)*3)),replace=False)
    ids=np.sort(np.r_[pos,neg])
    near=b[iou[ids].argmax(1)]
    width=s[ids,None]
    xy=((near[:,2:]+near[:,:2])-(a[ids,2:]+a[ids,:2]))*.5/width
    target=np.column_stack((best[ids]>=.43,xy,np.log((near[:,2:]-near[:,:2])/width)))
    return descriptors(rgb,ids),target.astype(np.float32)


def hard_examples(net,frames,check):
    """Mine separated false alarms only on the training drives."""
    mined=[]
    for rgb,boxes in frames:
        check()
        x=descriptors(rgb)
        prob=sigmoid((np.tanh(x@net['W']+net['b'])@net['V']+net['a'])[:,0])
        chosen=[]
        for i in prob.argsort()[::-1][:120]:
            if prob[i]<.18 or len(chosen)>=16:
                break
            b=BANK[i].tolist()
            if all(overlap(b,t)<.18 for t in boxes) and all(overlap(b,t)<.35 for t in chosen):
                chosen.append(b)
                mined.append(x[i].copy())
    return np.stack(mined) if mined else np.empty((0,FEATURES),np.float32)


def fit(data,check,mining=()):
    rng=np.random.default_rng(421)
    x,y=data
    if len(x)==0 or not (0<y[:,0].sum()<len(y)):
        return None
    net=dict(W=rng.normal(0,.10,(FEATURES,32)).astype(np.float32),b=np.zeros(32,np.float32),
             V=rng.normal(0,.04,(32,5)).astype(np.float32),a=np.zeros(5,np.float32))
    m,v,step={},{},0
    for epoch in range(24):
        if epoch in (9,16) and mining:
            extra=hard_examples(net,mining,check)
            x=np.concatenate((x,extra))
            y=np.concatenate((y,np.zeros((len(extra),5),np.float32)))
        order=rng.permutation(len(x))
        for j in range(0,len(x),512):
            check()
            idx=order[j:j+512]
            h=np.tanh(x[idx]@net['W']+net['b'])
            pred=h@net['V']+net['a']
            dy=np.empty_like(pred)
            dy[:,0]=sigmoid(pred[:,0])-y[idx,0]
            dy[:,1:]=np.clip(pred[:,1:]-y[idx,1:],-.5,.5)*y[idx,:1]*3
            dy/=len(idx)
            dh=(dy@net['V'].T)*(1-h*h)
            grads={'V':h.T@dy,'a':dy.sum(0),'W':x[idx].T@dh,'b':dh.sum(0)}
            step+=1
            adam(net,grads,m,v,step,.005*(1-.75*epoch/24))
    return net


def detect(net,rgb):
    x=descriptors(rgb)
    scores=np.tanh(x@net['W']+net['b'])@net['V']+net['a']
    prob=sigmoid(scores[:,0])
    result=[]
    for i in prob.argsort()[::-1][:90]:
        if prob[i]<THRESHOLD:
            break
        anchor=BANK[i]
        size=anchor[2]-anchor[0]
        center=(anchor[2:]+anchor[:2])*.5+scores[i,1:3].clip(-.45,.45)*size
        radius=np.exp(scores[i,3:].clip(-.85,.8))*size*.5
        b=[*np.maximum(0,center-radius).tolist(),*np.minimum([384,240],center+radius).tolist(),float(prob[i])]
        if all(overlap(b,q)<.35 for q in result):
            result.append(b)
    return result


def compare(truth,pred):
    used=set()
    for q in pred:
        iou,i=max(((overlap(b,q),i) for i,b in enumerate(truth) if i not in used),default=(0,-1))
        if iou>=.5:
            used.add(i)
    return np.asarray([len(used),len(pred)-len(used),len(truth)-len(used)])


def scores(counts):
    tp,fp,fn=map(int,counts)
    def ratio(n,d):
        return round(n/d,5) if d else None
    return dict(tp=tp,fp=fp,fn=fn,recall=ratio(tp,tp+fn),precision=ratio(tp,tp+fp),
                f1=ratio(2*tp,2*tp+fp+fn))


def store(path,net):
    if any(not np.isfinite(x).all() for x in net.values()):
        raise ValueError('비정상 학습값')
    np.savez_compressed(path,**net)
    with np.load(path,allow_pickle=False) as f:
        if set(f.files)!=set(net) or not all(np.array_equal(f[k],v) for k,v in net.items()):
            raise ValueError('저장한 학습값 불일치')


def sample_frames(clips,reserve,check,per_clip=9):
    for path,meta in clips:
        rows=meta['rows']
        if not rows:
            continue
        with ZipFile(path) as z:
            for i in np.linspace(0,len(rows)-1,min(len(rows),per_clip),dtype=int):
                check()
                r=rows[i]
                yield meta['route'] in reserve,src.frame(z,r['i']),r['boxes']


def train(clips,reserve,work,model,check,log):
    rng=np.random.default_rng(421)
    rows=[]
    test=[]
    mining=[]
    for n,(hold,rgb,boxes) in enumerate(sample_frames(clips,reserve,check)):
        if hold:
            if len(test)<180:
                test.append((rgb,boxes))
        elif len(rows)<1800:
            rows.append(training_rows(rgb,boxes,rng))
            if len(mining)<144:
                mining.append((rgb,boxes))
            else:
                j=rng.integers(len(rows))
                if j<len(mining):
                    mining[j]=(rgb,boxes)
        if n%32==0:
            log(73,f'경량 검출기 학습자료 구성   ·   {n+1}장')
    log(77,'차량 검출기 학습   ·   위치와 크기 추정')
    net=fit(tuple(np.concatenate(v) for v in zip(*rows)),check,mining) if rows else None
    info=dict(train=len(rows),test=0,teacher_sha256=src.WEIGHTS,teacher_bytes=model.stat().st_size,
              teacher_median_ms=None,student_median_ms=None,agreement=None,boxes=0,sha256=None)
    if net is None:
        return info
    path=work/'vehicle_detector.npz'
    store(path,net)
    info.update(file=path.name,bytes=path.stat().st_size,sha256=src.auto.file_hash(path),
                parameters=sum(int(w.size) for w in net.values()))
    if not test:
        return info
    teacher=src.Teacher(model)
    timing=[[],[]]
    count=np.zeros(3,dtype=int)
    # Both detectors see identical decoded JPEGs. Warming and decoding are excluded.
    teacher.detect(test[0][0])
    detect(net,test[0][0])
    for i,(rgb,_) in enumerate(test):
        check()
        if i%15==0:
            log(79,f'같은 영상에서 검출 비교   {i+1} / {len(test)}')
        start=time.perf_counter()
        truth=teacher.detect(rgb)
        mid=time.perf_counter()
        pred=detect(net,rgb)
        end=time.perf_counter()
        timing[0].append((mid-start)*1000)
        timing[1].append((end-mid)*1000)
        count+=compare(truth,pred)
        info['boxes']+=len(truth)
    info.update(test=len(test),agreement=scores(count),teacher_median_ms=float(np.median(timing[0])),
                student_median_ms=float(np.median(timing[1])))
    return info
