"""Optional developer-only trainer for the synthetic PC camera ablation.

Packages for this experiment are separate from the Windows application. No
recordings, device feeds, turn-learner weights or API credentials are accessed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import random

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import guide_vision as vision

DEPTH=len(vision.STATIONS)


def inputs(root,group):
    files=sorted((root/group).glob('*.npz'))
    expected={f'{letter}{i:03d}-{j}' for letter,n,q in [('A',120,4)] if group=='train'
              for i in range(1,n+1) for j in range(q)}
    if group=='tune':
        expected={f'B{i:03d}-0' for i in range(1,25)}
    if not expected or {x.stem for x in files}!=expected:
        raise ValueError('훈련 또는 개발 코스가 완성되지 않았습니다.')
    keys=['pixels','state','target','line']
    first=96
    shapes=[(2,80,80),(6,),(4,DEPTH),(DEPTH,)]
    result=[np.empty((len(files)*first,*sh),np.float32 if j else np.uint8) for j,sh in enumerate(shapes)]
    for i,path in enumerate(files):
        with np.load(path,allow_pickle=False) as arrays:
            info=json.loads(str(arrays['meta'].item()))
            if (info['case']['name']!=path.name[:4] or info['render']!=vision.WORLD
                    or info['count']!=first or int(info['case']['seed'])%100000!=
                   (12310 if group=='train' else 22510)+int(path.name[1:4])-1):
                raise ValueError(path.name)
            for key,dest in zip(keys,result):
                dest[i*first:(i+1)*first]=arrays[key]
    for a in result[1:]:
        if not np.isfinite(a).all():
            raise ValueError('학습 신호 누락')
    return [torch.from_numpy(a) for a in result]


def conv(i,o,k=3,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,k,stride,k//2,bias=False),nn.BatchNorm2d(o),nn.SiLU())


class Layout(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        h=width
        self.vision=nn.Sequential(conv(2,h,5,2),conv(h,h),conv(h,h+8,3,2),
                                  conv(h+8,h+8),conv(h+8,2*h,3,2),conv(2*h,2*h),
                                  conv(2*h,3*h,3,2),conv(3*h,3*h),nn.Flatten())
        self.motion=nn.Sequential(nn.Linear(6,32),nn.SiLU(),nn.Linear(32,32))
        self.fc=nn.Sequential(nn.Linear(3*h*5*5+32,192),nn.LayerNorm(192),nn.SiLU(),
                              nn.Dropout(.08),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,6*DEPTH))

    def forward(self,pixels,motion):
        x=self.vision(pixels)
        m=self.motion(motion)
        return self.fc(torch.cat((x,m),dim=-1)).reshape(-1,6,DEPTH)


def loss(out,y,line):
    # Offset and longitudinal progress at matched arc lengths, plus tangent
    # direction, marking availability and a separate error-scale readout.
    pw=F.smooth_l1_loss(out[:,:2],y[:,:2],reduction='none',beta=.12)
    tangent=F.smooth_l1_loss(out[:,2:4],y[:,2:],beta=.065)
    marked=F.binary_cross_entropy_with_logits(out[:,4],line)
    scale=F.softplus(out[:,5])+.012
    deviation=abs((out[:,0]-y[:,0]).detach())
    risk=(deviation/scale+torch.log(scale)).mean()
    diff=torch.diff(out[:,:2]-y[:,:2],dim=2)
    smooth=F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.04)
    return pw[:,0].mean()+.45*pw[:,1].mean()+.58*tangent+.075*marked+.035*risk+.2*smooth


def prepare(values,idx,device,augment=False):
    x,m,y,line=[v[idx].to(device,non_blocking=True) for v in values]
    x=(x.float()-78.)/76.
    if not augment:
        return x,m,y,line
    def rand(*shape):
        return torch.rand((len(m),*shape),device=device)
    # Horizontal reflection also mirrors every signed state and target.
    flip=rand(1)<.5
    x=torch.where(flip[:,:,None,None],x.flip(3),x)
    m[:,1:]*=torch.where(flip,-1.,1.)
    y[:,::2]*=torch.where(flip[:,0,None,None],-1.,1.)
    m[:,2:]+=torch.randn_like(m[:,2:])*.018
    m[:,1:2]*=(rand(1)>.06)
    m[:,2:]*=(rand(1)>.12)
    valid=x>-1.
    x=(x+1.)*(.85+.30*rand(1,1,1))-1.
    x+=torch.randn_like(x)*.037
    x=torch.where(valid,x,torch.full_like(x,-78./76.))
    return x,m,y,line


@torch.no_grad()
def measure(model,data,device):
    model.eval()
    estimates=[]
    for i in range(0,len(data[0]),192):
        x,m,y,line=prepare(data,slice(i,i+192),device)
        estimates.append(model(x,m).cpu().numpy())
    z=np.concatenate(estimates)
    truth=data[2].numpy()
    cross=abs(z[:,0]-truth[:,0])*vision.SIGMA
    display=cross.mean(0)
    p95=np.percentile(cross,95,axis=0)
    nll=abs(z[:,0]-truth[:,0])
    weights=np.array([.4,.5,.7,.9,1.,1.,1.,1.,1.,1.,1.,.7,.4,.25])
    value=float(np.average(nll.mean(0)+.18*np.percentile(nll,95,axis=0),weights=weights))
    return dict(objective=value,cross=display.tolist(),p95=p95.tolist(),
                painted=float(((z[:,4]>0)==(data[3].numpy()>.5)).mean()))


def save(model,experiment,values,record):
    import onnxruntime as ort
    model.eval()
    path=experiment/'guide.onnx'
    a,b,_,_=prepare(values,slice(0,1),'cpu')
    torch.onnx.export(model,(a,b),str(path),input_names=['birds_eye','motion'],
                      output_names=['geometry'],opset_version=17,dynamo=False)
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    session=ort.InferenceSession(path.read_bytes(),options,providers=['CPUExecutionProvider'])
    diff=[]
    for i in range(0,len(values[0]),29):
        x,m,_,_=prepare(values,slice(i,i+1),'cpu')
        actual=session.run(None,dict(birds_eye=x.numpy(),motion=m.numpy()))[0]
        expected=model(x,m).detach().numpy()
        diff.append(float(np.max(abs(actual-expected))))
        np.testing.assert_allclose(actual,expected,atol=6.e-5,rtol=1.e-4)
    record.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),bytes=path.stat().st_size,
                  test_count=len(diff),onnx_torch_error=max(diff))
    (experiment/'training.json').write_text(json.dumps(record,indent=2,allow_nan=False),encoding='utf8')
    return record


def train(root,experiment,epochs=32,width=16,seed=30971):
    t0=time.time()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    if device=='cuda':
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    print('device',device,'config',epochs,width,seed,flush=True)
    train=inputs(root,'train')
    test=inputs(root,'tune')
    experiment.mkdir(exist_ok=True,parents=True)
    size=192
    n=len(train[0])
    model=Layout(width).to(device)
    if device=='cuda':
        train=[v.to(device) for v in train]
    optim=torch.optim.AdamW(model.parameters(),weight_decay=.007)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optim,max_lr=.003,epochs=epochs,
                                                  steps_per_epoch=n//size,pct_start=.12,div_factor=10.)
    best=np.inf
    log=dict(seed=seed,device=device,train=n,tune=len(test[0]),width=width,epochs=epochs,
             version=vision.WORLD,training=[],torch=torch.__version__)
    for epoch in range(epochs):
        model.train()
        order=torch.randperm(n,device=device)
        total=torch.tensor(0.,device=device)
        for i in range(n//size):
            idx=order[i*size:(i+1)*size]
            x,m,y,line=prepare(train,idx,device,True)
            optim.zero_grad(set_to_none=True)
            pred=model(x,m)
            cost=loss(pred,y,line)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.8)
            optim.step()
            scheduler.step()
            total+=cost.detach()
        results=measure(model,test,device)
        results.update(epoch=epoch+1,elapsed=round(time.time()-t0,2),loss=float(total.cpu())/(n//size))
        log['training'].append(results)
        print(epoch+1,results['elapsed'],round(results['objective'],4),
              np.round(results['cross'][2:12:3],3),np.round(results['p95'][2:12:3],3),
              round(results['painted'],3),flush=True)
        if results['objective']<best:
            best=results['objective']
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            log['best']=results
    model.cpu().load_state_dict(best_state)
    record=save(model,experiment,test,log)
    print('DONE',record['sha256'],record['best']['epoch'],record['bytes'],record['onnx_torch_error'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--epochs',type=int,default=32)
    p.add_argument('--width',type=int,default=16)
    p.add_argument('--seed',type=int,default=30971)
    args=p.parse_args()
    train(args.root,args.output,args.epochs,args.width,args.seed)
