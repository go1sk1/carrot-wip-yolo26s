"""Trainable wide-camera CNN and causal GRU. PC CPU and optional OpenCL image layers, offline comparisons only."""
from __future__ import annotations

import numpy as np
import trajectory as mlp
import turn_compute as pc

STEPS=4
HEIGHT,WIDTH=24,48
STATE=mlp.N_STATE
WIDTH_IN=STATE+3*6*4
HIDDEN=20
FORMAT=1
SHAPES={'w1':(16,4),'b1':(4,), 'w2':(16,4),'b2':(4,),
        'wx':(WIDTH_IN,HIDDEN*3),'wh':(HIDDEN,HIDDEN*3),'b':(HIDDEN*3,),
        'out':(HIDDEN,12),'bias':(12,)}
PARAMETERS=sum(int(np.prod(s)) for s in SHAPES.values())


def image(rgb):
    if rgb.shape!=(200,320,3):
        raise ValueError('광각 입력 크기를 확인하세요.')
    y=rgb[44:140,16:304].astype(np.float32) @ np.array([.299,.587,.114],np.float32)
    return np.rint(y.reshape(HEIGHT,4,WIDTH,6).mean((1,3))).astype(np.uint8)


def continuous(seconds):
    dt=np.diff(seconds)
    return len(seconds)==STEPS and np.all((dt>=.18)&(dt<=.30))


def windows(group):
    """Pair the two models on exactly the same target frames, without padding."""
    for j in range(STEPS-1,len(group)):
        w=group[j+1-STEPS:j+1]
        if not continuous([a['sec'] for a in w]):
            continue
        if any((a['route'],a['key'])!=(w[-1]['route'],w[-1]['key']) for a in w):
            continue
        yield dict(w[-1],images=np.stack([a['gray'] for a in w]),
                   states=np.stack([a['x'][:STATE] for a in w]))


def _patches(v,k):
    # Non-overlapping k x k convolution, flattened patch matrix shared over space and time.
    n,h,w,c=v.shape
    return v.reshape(n,h//k,k,w//k,k,c).transpose(0,1,3,2,4,5).reshape(-1,k*k*c)


def _init(rng):
    weights={}
    for name,shape in SHAPES.items():
        if len(shape)==1:
            weights[name]=np.zeros(shape,np.float32)
        else:
            scale=.04 if name=='out' else (1/shape[0])**.5
            weights[name]=(rng.standard_normal(shape)*scale).astype(np.float32)
    return weights


def _conv(pixels,net):
    n=len(pixels)
    a=_patches(pixels.reshape(n*STEPS,HEIGHT,WIDTH,1),4)
    f=np.tanh(a@net['w1']+net['b1'])
    b=_patches(f.reshape(n*STEPS,6,12,4),2)
    g=np.tanh(b@net['w2']+net['b2'])
    return g,(a,f,b)


def _forward(pixels,signals,net):
    g,conv=_conv(pixels,net)
    return _recurrent(g,signals,net,conv)


def _recurrent(g,signals,net,conv):
    # Each four-frame window starts with zero recurrent state.
    n=len(signals)
    x=np.concatenate([signals,g.reshape(n,STEPS,-1)*net.get('vision',1.)],axis=2)
    gates=(x.reshape(-1,WIDTH_IN)@net['wx']+net['b']).reshape(n,STEPS,-1)
    h=np.zeros((n,HIDDEN),dtype=g.dtype)
    steps=[]
    k=2*HIDDEN
    for i in range(STEPS):
        u=gates[:,i,:k]+h@net['wh'][:,:k]
        rz=1/(1+np.exp(-np.clip(u,-40,40)))
        r,z=rz[:,:HIDDEN],rz[:,HIDDEN:]
        candidate=np.tanh(gates[:,i,k:]+(r*h)@net['wh'][:,k:])
        steps.append((h,r,z,candidate))
        h=h+z*(candidate-h)
    return h@net['out']+net['bias'],(conv,g,x,steps,h)


def _backward(net,cache,dy,accelerator=None):
    """Backpropagate through the full GRU sequence, then both convolution layers."""
    conv,g,x,steps,h=cache
    grads={'out':h.T@dy,'bias':dy.sum(0),'wh':np.zeros_like(net['wh'])}
    dh=dy@net['out'].T
    da=np.empty((len(dy),STEPS,HIDDEN*3),dtype=dy.dtype)
    k=2*HIDDEN
    for i in reversed(range(STEPS)):
        prev,r,z,cand=steps[i]
        dc=dh*z*(1-cand*cand)
        dz=dh*(cand-prev)*z*(1-z)
        drh=dc@net['wh'][:,k:].T
        dr=drh*prev*r*(1-r)
        both=np.concatenate([dr,dz],axis=1)
        grads['wh'][:,:k]+=prev.T@both
        grads['wh'][:,k:]+=(r*prev).T@dc
        dh=dh*(1-z)+drh*r+both@net['wh'][:,:k].T
        da[:,i,:k]=both
        da[:,i,k:]=dc
    da=da.reshape(-1,3*HIDDEN)
    grads['wx']=x.reshape(-1,WIDTH_IN).T@da
    grads['b']=da.sum(0)
    dg=(da@net['wx'][STATE:].T).reshape(g.shape)*(1-g*g)*net.get('vision',1.)
    if accelerator:
        gpu,data=accelerator
        grads.update(pc.compute(gpu.backward,data,dg))
    else:
        grads.update(_conv_grad(net,conv,dg))
    return grads


def _conv_grad(net,conv,dg):
    a,f,b=conv
    grads={}
    grads['w2']=b.T@dg
    grads['b2']=dg.sum(0)
    df=(dg@net['w2'].T).reshape(-1,3,6,2,2,4).transpose(0,1,3,2,4,5).reshape(f.shape)
    df*=1-f*f
    grads['w1']=a.T@df
    grads['b1']=df.sum(0)
    return grads


def _pixels(images):
    v=images.astype(np.float32)
    v-=v.mean(axis=(2,3),keepdims=True)
    v/=v.std(axis=(2,3),keepdims=True)+15.
    return v


def train(images,states,origin,target,ids,check=lambda:None,epochs=40,*,rate=.008,vision=1.):
    """Restart this fold from the original seed if the GPU stops working."""
    job=pc.current()
    try:
        return _fit(images,states,origin,target,ids,check,epochs,rate,vision,job)
    except pc.DeviceFailure as exc:
        job.disable(str(exc))
        check()
        return _fit(images,states,origin,target,ids,check,epochs,rate,vision,job)


def _stats(images,check):
    # Compute exactly the CPU normalization once, in bounded chunks.
    stats=np.empty((len(images),STEPS,2),np.float32)
    for i in range(0,len(images),128):
        check()
        v=images[i:i+128].astype(np.float32)
        mean=v.mean(axis=(2,3))
        v-=mean[:,:,None,None]
        stats[i:i+128,:,0]=mean
        stats[i:i+128,:,1]=v.std(axis=(2,3))+15.
    return stats


def _fit(images,states,origin,target,ids,check,epochs,rate,vision,job):
    """Fit only on training routes. Each turn has equal total loss weight."""
    rng=np.random.default_rng(512)
    net=_init(rng)
    net['vision']=np.array(vision,np.float32)
    signals=states.astype(np.float32)
    flipped=signals.copy()
    flipped[:,:,mlp.SIGNED]*=-1
    signals=np.concatenate([signals,flipped])
    net['mu']=signals.mean((0,1))
    net['sd']=np.maximum(signals.std((0,1)),1.e-4)
    signals=np.clip((signals-net['mu'])/net['sd'],-4.,4.)
    y=(target-origin).astype(np.float32)
    y=np.concatenate([y,y*np.array([1.,-1.],np.float32)]).reshape(-1,12)
    net['y0']=y.mean(0)
    net['ys']=y.std(0).clip(.04)
    y=(y-net['y0'])/net['ys']
    unique,inv,count=np.unique(np.tile(ids,2),return_inverse=True,return_counts=True)
    weight=(len(y)/len(unique)/count[inv]).astype(np.float32)
    m={k:np.zeros_like(net[k]) for k in SHAPES}
    v={k:np.zeros_like(net[k]) for k in SHAPES}
    stats=_stats(images,check)
    def pixels(idx):
        rows=idx%len(images)
        norm=stats[rows]
        p=images[rows].astype(np.float32)
        p-=norm[:,:,0,None,None]
        p/=norm[:,:,1,None,None]
        flip=idx>=len(images)
        p[flip]=p[flip,:,:,::-1]
        return p
    def reference(idx,dg):
        g,conv=_conv(pixels(idx),net)
        return g,_conv_grad(net,conv,dg)
    accelerator=job.prepare(images,stats,net,reference) if job else None
    step=0
    for epoch in range(epochs):
        order=rng.permutation(len(y))
        for start in range(0,len(order),128):
            check()
            idx=order[start:start+128]
            if accelerator:
                gpu,data=accelerator
                g=pc.compute(gpu.forward,data,idx,net)
                pred,cache=_recurrent(g,signals[idx],net,None)
            else:
                pred,cache=_forward(pixels(idx),signals[idx],net)
            delta=np.clip(pred-y[idx],-1.6,1.6)*weight[idx,None]/len(idx)
            grads=_backward(net,cache,delta,accelerator)
            step+=1
            lr=rate*(1-.85*epoch/epochs)
            for key,d in grads.items():
                m[key]=.9*m[key]+.1*d
                v[key]=.999*v[key]+.001*d*d
                net[key]-=lr*(m[key]/(1-.9**step)/(np.sqrt(v[key]/(1-.999**step))+1.e-7)+.01*net[key])
    if not all(np.isfinite(z).all() for z in net.values()):
        if accelerator:
            raise pc.DeviceFailure('nonfinite_weights')
        raise ValueError('CNN+GRU 학습값 범위 오류')
    if job:
        job.events['cnn_gpu' if accelerator else 'cnn_cpu']+=1
    return net


def run_net(net,images,states,origin,*,with_hidden=False):
    results=[]
    hidden=[]
    for start in range(0,len(images),128):
        batch=slice(start,start+128)
        inputs=np.clip((states[batch]-net['mu'])/net['sd'],-4.,4.)
        z,cache=_forward(_pixels(images[batch]),inputs,net)
        if with_hidden:
            hidden.append(cache[-1])
        results.append(origin[batch]+(net['y0']+net['ys']*z).reshape(-1,6,2))
    paths=np.concatenate(results)
    return (paths,np.concatenate(hidden)) if with_hidden else paths


def predict(net,frames,histories,seconds):
    """Oldest first, no future frames. Histories each have the same shape as mlp.features."""
    if len(frames)!=STEPS or len(histories)!=STEPS or not continuous(seconds):
        raise ValueError("시간순으로 이어지는 광각 영상 4장과 차량 기록이 필요합니다.")
    images=np.stack([image(frame) for frame in frames])
    states=np.stack([mlp.vehicle_features(row) for row in histories])
    return run_net(net,images[None],states[None],mlp.baseline(histories[-1])[None])[0]


def save(path,net):
    np.savez_compressed(path,version=np.array(FORMAT),seconds=mlp.TIMES,steps=np.array(STEPS),**net)


def load(path):
    with np.load(path,allow_pickle=False) as f:
        shapes=dict(SHAPES,mu=(STATE,),sd=(STATE,),y0=(12,),ys=(12,))
        if 'wheel_head' in f:
            shapes['wheel_head']=(HIDDEN+1,len(mlp.TIMES))
        if (int(f['version'])!=FORMAT or int(f['steps'])!=STEPS or
                not np.array_equal(f['seconds'],mlp.TIMES)):
            raise ValueError('CNN+GRU 버전 확인 필요')
        net={k:f[k] for k in shapes}
        if 'vision' in f:
            gain=f['vision']
            if gain.shape!=() or not .01<=float(gain)<=2.:
                raise ValueError('CNN 영상 가중치 확인 필요')
            net['vision']=gain
        if any(net[k].shape!=shape or not np.isfinite(net[k]).all() for k,shape in shapes.items()):
            raise ValueError('CNN+GRU 가중치 확인 필요')
        if (net['sd']<=0).any() or (net['ys']<=0).any():
            raise ValueError('CNN+GRU 정규화 오류')
        return net
