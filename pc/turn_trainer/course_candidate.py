"""Small causal path predictor and an offline proposal check. No actuator interface."""
from __future__ import annotations

import numpy as np
import turn_scene

INPUTS=('x','turn_context','scene','comma')
T=np.arange(.25,3.,.5)[None,:]


def batch(rows,idx=slice(None),*,labels=False):
    return {k:rows[k][idx] for k in (*INPUTS,*(('y','id') if labels else ()))}


def segments(points,side):
    d=np.diff(points,axis=1,prepend=np.zeros_like(points[:,:1]))
    return np.arctan2(d[:,:,1]*side,d[:,:,0]),np.linalg.norm(d,axis=2)*2.


def integrate(h,v,side):
    d=np.clip(v*.5,0.,16.)
    return np.stack([d*np.cos(h),d*np.sin(h)*side],axis=2).cumsum(axis=1)


def angle(d):
    return np.arctan2(np.sin(d),np.cos(d))


def physical(rows):
    x=np.asarray(rows['x'],float)
    n=len(x)
    ctx=np.asarray(rows['turn_context'],float)
    road=turn_scene.validate(np.asarray(rows['scene'],float),n)
    path=np.asarray(rows['comma'],float)
    if (x.shape!=(n,408) or ctx.shape!=(n,5) or path.shape!=(n,6,2)
            or not all(np.isfinite(q).all() for q in (x,ctx,path))):
        raise ValueError('가상 보정 입력 누락')
    v=np.clip(x[:,8:9],1.,30.)
    sign=np.where(x[:,9:10]+.0007*x[:,10:11]+.042*x[:,11:12]>=0.,1.,-1.)
    yaw,hand,lamp=[x[:,i:i+1]*sign for i in (9,10,11)]
    before,mid=(x[:,i:i+1]*sign for i in (1,5))
    old,prev=(x[:,i:i+1]*sign for i in (2,6))
    phase=-sign*ctx[:,:1]
    peak=-sign*ctx[:,2:3]
    raised=np.where(sign>0,ctx[:,4:5],ctx[:,3:4])
    acc=np.clip(.35*road[:,:1]+.25*road[:,1:2]+.8*(v-x[:,0:1]),-4.,4.)
    quality=road[:,5:6]
    near,far=[-road[:,i:i+1]*sign*v for i in (3,4)]
    slope=.65*(yaw-before)+.35*(hand-old)*v/2400.
    fast=.65*(yaw-mid)+.35*(hand-prev)*v/2400.
    trend=np.clip(.45*slope+1.1*fast,-.24,.24)
    ch,cv=segments(path,sign)
    # Analytical hypotheses have no access to the map, future vehicle speed or turn ID.
    speed=np.clip(v+acc*np.minimum(T,1.35),.3,32.)
    slip=np.arctan(1.71*yaw/v)
    static=slip+yaw*T
    drift=slip+yaw*T*(1.+.5*(speed-v)/v)
    approach=np.clip(drift+trend*(T+1.71/v)*np.minimum(1.,T+.08),-.5,2.6)
    coast=np.maximum(.9-phase,0.)
    recover=approach-.1*np.logaddexp(0.,(approach-(coast+.55))/.1)
    current=phase+yaw*T
    unwinding=np.maximum(0.,peak-hand)
    features=np.column_stack([
        np.ones(n),v/10.,1./v,yaw/.42,hand/220.,(v*hand/2250.-yaw)/.15,lamp,raised,
        phase,ctx[:,1:2]/4.,unwinding/120.,slope/.18,fast/.13,
        np.maximum(trend,0.)/.16,np.minimum(trend,0.)/.16,acc/2.,(road[:,:1]-road[:,1:2])/2.,
        quality,near*quality/.27,far*quality/.27,
        yaw*phase,phase*trend/.15,trend*lamp/.15,yaw*lamp/.42,
        np.maximum(.26-phase,0.)*lamp/.25,np.maximum(phase-.8,0.)*yaw/.3,
        np.tanh((hand-old)/65.),np.tanh((hand-prev)/34.),
        np.clip(angle(ch-drift),-.8,.8)/.6,np.clip(cv-v,-6.,6.)/4.,
        np.clip(angle(approach-drift),-.8,.8)/.6,np.clip(recover-approach,-1.,1.),
        np.clip(current-1.,0.,1.),np.minimum(.8,np.maximum(.0,near-yaw))*quality,
        (v>10)*yaw,np.maximum(0.,-acc)/2.])
    return sign,np.clip(features,-3.,3.),ch,cv,drift,approach,speed


def prior(q):
    sign,x,ch,cv,drift,approach,speed=q
    # Camera trajectory gains increase with horizon. Distances stay in metres.
    h=drift+.35*angle(approach-drift)+(.14+.15*T)*np.clip(angle(ch-drift),-.65,.65)
    v=speed+np.clip(cv-speed,-3.,3.)*(.08+.06*T)
    return h,v


def prepare(rows):
    q=physical(rows)
    h,v=prior(q)
    actual,speed=segments(rows['y'],q[0])
    y=np.column_stack([np.clip(angle(actual-h),-.95,.95),np.clip(speed-v,-5.,5.)/4.])
    return q[1],y,rows['id']


def mass(ids):
    _,g,count=np.unique(ids,return_inverse=True,return_counts=True)
    return 1./(len(count)*count[g])


def _design(x,hidden):
    return np.column_stack([x,np.tanh(x@hidden)])


def _balanced_fit(sim,manual,share,penalty,units,check):
    """The optional PC research comparator uses the same balanced targets."""
    import balance_targets
    for f,y,ids,labels in (sim,manual):
        if (f.shape!=(len(ids),61) or y.shape!=(len(ids),12)
                or not np.isfinite(f).all() or not np.isfinite(y).all()):
            raise ValueError('균형 학습용 코스 행렬 오류')
    rng=np.random.default_rng(19062)
    hidden=rng.standard_normal((61,units))/np.sqrt(61)*1.7
    dim=61+units
    ridge=np.eye(dim)*penalty
    ridge[0,0]*=.1
    scale=np.tile(.09+.07*T,(1,2))
    domains=[]
    for fraction,(x,y,ids,labels) in zip((1.-share,share),(sim,manual)):
        measure=balance_targets.Weights(ids,labels)
        domains.append((x,y,measure,fraction))
    coef=None
    for step in range(3):
        gram=rhs=0.
        for x,y,measure,fraction in domains:
            # Rebuild the fixed design in pieces to bound working memory.
            factor=np.ones(len(x))
            if step:
                for j in range(0,len(x),8192):
                    check()
                    r=slice(j,j+8192)
                    residual=(_design(x[r],hidden)@coef-y[r])/scale
                    factor[r]=1./np.sqrt(1.+np.mean(residual**2,axis=1))
            w=fraction*measure.robust(factor)
            for j in range(0,len(x),8192):
                check()
                r=slice(j,j+8192)
                z=_design(x[r],hidden)
                xtw=z.T*w[r]
                gram=gram+xtw@z
                rhs=rhs+xtw@y[r]
        coef=np.linalg.solve(gram+ridge,rhs)
    return dict(hidden=hidden.astype(np.float32),coef=coef.astype(np.float32))


def fit(simulated,manual,*,share=.6,penalty=.04,units=96,check=lambda:None):
    """Balanced per-course and per-manual-turn regression on future vectors.

    Training rows never include previous learned outputs or synthetic map IDs as
    features. Three robust reweightings limit the impact of individual outliers.
    """
    if not 0<=share<=1 or not 1e-6<=penalty<=10 or not 0<=units<=384:
        raise ValueError('학습 설정 범위 오류')
    if len(simulated)==len(manual)==4:
        return _balanced_fit(simulated,manual,share,penalty,units,check)
    a,b=simulated,manual
    for feat,label,ids in (a,b):
        n=len(ids)
        if (n<1 or feat.shape!=(n,61) or label.shape!=(n,12) or ids.shape!=(n,)
                or not np.isfinite(feat).all() or not np.isfinite(label).all()):
            raise ValueError('경로 학습 행렬을 확인하세요.')
    x,y=np.vstack([a[0],b[0]]),np.vstack([a[1],b[1]])
    weights=np.r_[(1.-share)*mass(a[2]),share*mass(b[2])]
    rng=np.random.default_rng(19062)
    hidden=rng.standard_normal((x.shape[1],units))/np.sqrt(x.shape[1]) * 1.7
    z=_design(x,hidden)
    w=weights
    for _ in range(3):
        ridge=np.eye(z.shape[1])*penalty
        ridge[0,0]*=.1
        wzt=z.T*w
        coef=np.linalg.solve(wzt@z+ridge,wzt@y)
        residual=(z@coef-y)/np.tile(.09+.07*T,(1,2))
        w=weights/np.sqrt(1.+np.mean(residual**2,axis=1))
    return {'hidden':hidden.astype(np.float32),'coef':coef.astype(np.float32)}


def raw(net,rows):
    q=physical(rows)
    h,v=prior(q)
    delta=_design(q[1],net['hidden'])@net['coef']
    return integrate(h+np.clip(delta[:,:6],-.9,.9),v+np.clip(4.*delta[:,6:],-4.,4.),q[0])


def blended(pred,original,*,strength,heading,speed):
    """Bounded segment changes. Taper beyond the selected half-second index."""
    if not (0<=strength<=1 and 0<=heading<=6 and 0<=speed<=6):
        raise ValueError('출력 비중 범위 오류')
    if (pred.shape!=original.shape or pred.shape[1:]!=(6,2)
            or not np.isfinite(pred).all() or not np.isfinite(original).all()):
        raise ValueError('두 경로의 여섯 좌표를 확인하세요.')
    h,v=segments(original,1.)
    a,b=segments(pred,1.)
    support=np.arange(1,7)
    wh=strength*np.minimum(1.,heading/support)**3
    wv=strength*np.minimum(1.,speed/support)**3
    return integrate(h+wh*np.clip(angle(a-h),-.33,.33),
                     v+wv*np.clip(b-v,-2.2,2.2),1.)


def verify(net,params):
    if set(net)!={'hidden','coef'} or set(params)!={'share','penalty','units','strength','heading','speed'}:
        raise ValueError('코스 후보 설정이 다릅니다.')
    u=params.get('units')
    if (type(u)!=int or not 0<=u<=384 or not 0.<params['share']<1. or not 1e-6<=params['penalty']<=10.
            or not 0<=params['strength']<=1 or any(not 0<=params[k]<=6 for k in ('heading','speed'))):
        raise ValueError('허용되지 않는 코스 후보 설정')
    for k,shape in (('hidden',(61,u)),('coef',(61+u,12))):
        v=net[k]
        if (v.shape!=shape or v.dtype!=np.float32 or not np.isfinite(v).all()
                or np.any(abs(v)>10.)):
            raise ValueError('경로 가중치를 확인하세요.')
    return net


def train(a,b,config,check=lambda:None):
    return verify(fit(a,b,check=check,**{k:config[k] for k in ('share','penalty','units')}),config)


def forecast(net,config,rows,base):
    path=raw(net,rows)
    return path,blended(path,base,**{k:config[k] for k in ('strength','heading','speed')})
