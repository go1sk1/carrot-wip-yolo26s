"""Direct six-point path readout for TurnLab's frozen manual-drive encoders.

The model has no simulator dependencies. Inputs are the normal wide-camera features,
measured motion history and turn context. The optimizer alone can see future paths.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np
import trajectory as tr
import cnn_gru

PCA = 96
WIDTH = 128
HIDDEN = 64
EPOCHS = 115


def manual_examples(folder,summary,*,supervised=False,timing=False):
    """Use precisely the validated clips referenced by the completed automatic run."""
    groups = []
    root = folder.parent.parent/'학습자료'
    for r in summary['records']:
        if not r['frames']:
            continue
        if r['mode']!='조향 보조 꺼짐' or not r.get('source'):
            raise ValueError('운전자 직접 조향 자료와 학습 캐시가 필요합니다.')
        stem,digest = r['source']
        if not re.fullmatch('[0-9a-f]{64}',stem):
            raise ValueError('학습 캐시 이름 오류')
        file = root/(stem+'.npz')
        if file.resolve().parent!=root.resolve():
            raise ValueError('외부 캐시는 사용할 수 없습니다.')
        with file.open('rb') as stream:
            if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
                raise ValueError('수동 조향 캐시가 완료 기록과 다릅니다.')
            stream.seek(0)
            with np.load(stream,allow_pickle=False) as z:
                sig,mode,rows = json.loads(z['meta'].tobytes())
                if (sig!=stem or mode!=r['mode'] or not rows
                        or any(m['key']!=r['key'] or m['route']!=rows[0]['route'] for m in rows)):
                    raise ValueError('수동 회전 식별자가 다릅니다.')
                indices = [j for j in range(cnn_gru.STEPS-1,len(rows))
                           if cnn_gru.continuous([q['sec'] for q in rows[j+1-cnn_gru.STEPS:j+1]])]
                if len(indices)!=r['frames']:
                    raise ValueError('공통 학습 표본 시점 불일치')
                part = {k:z[k][indices] for k in ('x','y','origin','turn_context','scene')}
                if supervised:
                    import turn_motion
                    def field(name):
                        return np.array([rows[j].get(name,0) for j in indices],np.int64)
                    part['wheel_deg'] = z['wheel_deg'][indices]
                    pub = field('published_ns')
                    if timing:
                        part.update(stamp_ns=field('stamp_ns'),model_ns=field('model_ns'),
                                    published_ns=pub,frame=field('frame'))
                    part['paired'] = turn_motion.paired(z['comma'][indices],field('stamp_ns'),
                        field('model_ns'),pub,pub,field('main_id')>0)
                part.update(route=np.repeat(rows[0]['route'],len(indices)),id=np.repeat(r['id'],len(indices)))
                groups.append(part)
    if not groups or len(groups)!=summary['turns'] or sum(len(g['x']) for g in groups)!=summary['samples']:
        raise ValueError('수동 조향 학습 자료 개수 불일치')
    return {k:np.concatenate([g[k] for g in groups]) for k in groups[0]}


def _embedding(base,x,ctx,hidden=None):
    # Reuse both trained hidden layers, without feeding back commanded steering,
    # predicted steering, map coordinates, a route index or a simulation clock.
    # The C3X has just evaluated these experts for this same batch.
    # Reuse only those local activations. Training can compute them here.
    if hidden is None:
        hidden = []
        for side in ('visual','vehicle'):
            m = base[side]
            hidden.append(np.tanh(tr.standardize(x,m)@m['w1']+m['b1']))
    v = x[:,8:9]
    signals = np.column_stack((v/3.,x[:,11]*1.7,ctx[:,0]*1.8,ctx[:,3:5]*1.4,
                               x[:,9]/.55,x[:,10]/270.,x[:,[1,5]]/.8,x[:,[2,6]]/400.))
    return np.hstack([signals,*[.15*v for v in hidden]]).astype(np.float32)


def _inputs(net,base,x,ctx,hidden=None):
    image = (x[:,tr.N_STATE:]-net['mean']) @ net['basis']
    return np.hstack((np.clip(image,-4.,4.),_embedding(base,x,ctx,hidden))).astype(np.float32)


def _distance(x):
    return np.maximum(1.,x[:,8:9])*tr.TIMES


def direct(net,base,features,*,hidden=None):
    x = features['x']
    z = _inputs(net,base,x,features['turn_context'],hidden)
    for layer in ('1','2'):
        z = np.tanh(z@net['w'+layer]+net['b'+layer])
    y = (z@net['w3']+net['b3'])*net['std']+net['offset']
    return y.reshape(len(x),6,2)*_distance(x)[:,:,None]


def _pool(x):
    cells = x[:,tr.N_STATE:].astype(float).reshape(-1,3,8,16)
    power = np.log(.001+np.square(cells).mean(3))
    return np.column_stack((power.reshape(len(x),-1),power.mean(2)))


def probability(net,x):
    z = (_pool(x)-net['loc'])@net['whiten']
    logits = np.square(z).mean(1)*net['mix'][0]+net['mix'][1]
    return 1./(1.+np.exp(-np.clip(logits,-30.,30.)))


def forward(net,base,features,original):
    # Two expert readouts within the same network. Neither sees a steering command.
    weight = probability(net,features['x'])[:,None,None]
    return weight*direct(net,base,features)+(1.-weight)*original


def validate(params,base):
    n = PCA+11+sum(base[k]['b1'].size for k in ('visual','vehicle'))
    shapes = dict(mean=(384,),basis=(384,PCA),w1=(n,WIDTH),b1=(WIDTH,),w2=(WIDTH,HIDDEN),
                  b2=(HIDDEN,),w3=(HIDDEN,12),b3=(12,),std=(12,),offset=(12,),
                  loc=(27,),whiten=(27,27),mix=(2,))
    if (set(params)!=set(shapes) or any(params[k].shape!=shape or params[k].dtype!=np.float32
            or not np.isfinite(params[k]).all() for k,shape in shapes.items())
            or np.any(params['std']<=0)
            or np.any(params['mix'][:-1]>0)):
        raise ValueError('경로 재학습 가중치 형식 오류')
    return params


def _fit(base,real,views,check,progress,epochs):
    """Fit all twelve positions jointly. No postprocessing by the controller."""
    if 'path' in base or 'drive' not in base.get('memory',{}):
        raise ValueError('TurnLab 수동 조향 결합 모델 원본이 필요합니다.')
    rng = np.random.default_rng(1017)
    n = len(real['x'])
    x,ctx,y = [np.concatenate((real[k],views[k])).astype(np.float32)
               for k in ('x','turn_context','y')]
    if (x.shape!=(len(x),408) or ctx.shape!=(len(x),5) or y.shape!=(len(x),6,2)
            or n<1 or len(x)-n<PCA or any(not np.isfinite(a).all() for a in (x,ctx,y))):
        raise ValueError('경로 재학습 입력을 확인하세요.')
    check()
    # The projection is fitted only to training frames, never to validation drives.
    raw = x[:,tr.N_STATE:]
    mu = raw.mean(0)
    diff = raw-mu
    values,vectors = np.linalg.eigh((diff.T@diff)/len(diff))
    basis = vectors[:,-PCA:]/np.sqrt(.12+np.maximum(values[-PCA:],0.))
    net = dict(mean=mu,basis=basis)
    features = _inputs(net,base,x,ctx)
    target = (y/_distance(x)[:,:,None]).reshape(-1,12).astype(np.float32)
    net.update(offset=target.mean(0),std=np.maximum(target.std(0),.05))
    target = (target-net['offset'])/net['std']
    shape = [features.shape[1],WIDTH,HIDDEN,12]
    params = {}
    for j,(a,b) in enumerate(zip(shape,shape[1:]),1):
        params['w'+str(j)] = rng.normal(0.,(1./a)**.5,(a,b)).astype(np.float32)
        params['b'+str(j)] = np.zeros(b,np.float32)
    m,v = {},{}
    step = 0
    # Re-sample manual turns equally, limiting the influence of long turns.
    _,inv,counts = np.unique(real['id'],return_inverse=True,return_counts=True)
    prob = 1./(len(counts)*counts[inv])
    weights = np.repeat([1.,2.,1.3,1.,1.,1.],2).astype(np.float32)
    for epoch in range(epochs):
        check()
        progress(epoch/epochs)
        order = rng.permutation(len(x)-n)+n
        lr = .002*(.08+.92*np.cos(epoch*np.pi/(2*epochs))**2)
        for start in range(0,len(order),128):
            step += 1
            rows = np.r_[order[start:start+128],rng.choice(n,32,p=prob)]
            z = features[rows].copy()
            z += rng.normal(0.,.009,z.shape).astype(np.float32)
            a = np.tanh(z@params['w1']+params['b1'])
            b = np.tanh(a@params['w2']+params['b2'])
            err = b@params['w3']+params['b3']-target[rows]
            delta = np.clip(err,-1.,1.)*weights/len(rows)
            for i,prev in [(3,b),(2,a),(1,z)]:
                key = 'w'+str(i)
                grad = prev.T@delta
                bias = delta.sum(0)
                if i>1:
                    delta = (delta@params[key].T)*(1-prev*prev)
                for k,g in [(key,grad),('b'+str(i),bias)]:
                    m[k]=.9*m.get(k,0.)+.1*g
                    v[k]=.999*v.get(k,0.)+.001*g*g
                    params[k] -= lr*(m[k]/(1-.9**step)/(np.sqrt(v[k]/(1-.999**step))+1e-7)+.0001*params[k])
    net.update(params)
    return net


def _subset(batch,idx):
    return {k:v[idx] for k,v in batch.items()}


def _calibrate(base,branch,real,views):
    """Learn the fusion probabilities from measured errors on disjoint frames.

    A training-only comparison between the frozen parent and the auxiliary fit
    supplies the loss. No domain flag or filename is ever provided to the model.
    """
    import turn_models as tm
    from turn_scene import MISSING
    views = dict(views,scene=np.tile([0.,0.,0.,*MISSING],(len(views['x']),1)),
                 origin=np.stack([tr.baseline(row[:12].reshape(3,4)) for row in views['x']]))
    groups = []
    for batch in (real,views):
        old = tm.predict(tm.FUSION,base,batch)[0]
        new = direct(branch,base,batch)
        # Penalize all six horizons, doubling the one-second position used for following.
        err = np.linalg.norm(np.array([old,new])-batch['y'],axis=-1)
        loss = np.average(err,axis=-1,weights=[1,2,1,1,1,1])
        advantage = (loss[0]-loss[1])/(.05+loss.sum(0))
        groups.append((_pool(batch['x']),advantage))
    z = np.concatenate([a for a,_ in groups])
    weight = np.concatenate([np.full(len(b),.5/len(b)) for _,b in groups])
    advantage = np.concatenate([b for _,b in groups])
    # Learn a bounded region of confidence around the evidence of improvement.
    # A linear classifier can incorrectly increase confidence without bound for
    # an unfamiliar camera or lighting condition.
    best = weight*np.maximum(advantage,0.)**2
    if best.sum()<1.e-8:
        raise ValueError('별도 평가에서 새 경로를 지지할 표본이 부족합니다.')
    best /= best.sum()
    loc = best@z
    covariance = (z-loc).T@(best[:,None]*(z-loc))
    values,vectors = np.linalg.eigh(covariance)
    whiten = vectors/np.sqrt(np.maximum(values,0.)+.01)
    distance = np.square((z-loc)@whiten).mean(1)
    z = np.column_stack((distance,np.ones(len(z))))
    beta = np.zeros(z.shape[1])
    m = v = 0.
    for step in range(1,1601):
        gate = 1./(1.+np.exp(-np.clip(z@beta,-30.,30.)))
        g = -(weight*advantage*gate*(1.-gate))@z + 1.e-6*beta
        m,v = .9*m+.1*g,.999*v+.001*g*g
        beta -= .06*(m/(1.-.9**step))/(np.sqrt(v/(1.-.999**step))+1.e-8)
        beta[:-1] = np.minimum(0.,beta[:-1])
    return {k:v.astype(np.float32) for k,v in dict(loc=loc,whiten=whiten,mix=beta).items()}


def train(base,real,views,check=lambda:None,progress=lambda f:None,epochs=EPOCHS):
    routes,counts = np.unique(real['route'],return_counts=True)
    if len(routes)<2:
        raise ValueError('경로 재학습에는 서로 다른 수동 주행 두 건 이상이 필요합니다.')
    held = real['route']==routes[counts.argmax()]
    val = np.arange(len(views['x']))%9==0
    reference = base
    if 'wheel_deg' in real:
        # Fit the comparison expert on exactly the same split as the branch.
        # Otherwise the memory readout could retrieve its own validation labels.
        import turn_models as tm
        import turn_motion
        reference = tm.fit_fusion(real,~held,turn_motion.PROPOSAL,check)[tm.FUSION]
    branch = _fit(reference,_subset(real,~held),_subset(views,~val),check,
                  lambda f:progress(.30*f),max(8,epochs//3))
    check()
    mix = _calibrate(reference,branch,_subset(real,held),_subset(views,val))
    net = _fit(base,real,views,check,lambda f:progress(.35+.65*f),epochs)
    return validate(dict(net,**mix),base)
