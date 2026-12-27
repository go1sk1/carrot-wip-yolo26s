"""Offline paired study. It deliberately consumes the synchronized modelV2 forecast.

The independent fusion model remains blind to the reference. The paired estimator
learns a signed driver-minus-reference residual, including unwinding through zero.
Only compare_gap() considers a hypothetical addition to the base, never steering
the car or issuing a request. Neither function receives measured future values.
"""
from __future__ import annotations

import numpy as np

from trajectory import TIMES
import turn_memory as memory
import turn_models as models
import turn_review as review
import turn_scene

FILE = 'hybrid_residual.npz'
INPUTS = ('x','turn_context','scene','comma_deg','comma','recent_peak')
COLUMNS = {'key':55, 'residual':6, 'mass':1}
SCHEMA = 1
# Sensitivity study only. These are not actuator limits or tuning for a controller.
SHARE = .5
MAX_ADDITION = 20.


def _smooth(a, lo, hi):
    d = np.clip((a-lo)/(hi-lo),0.,1.)
    return d*d*(3.-2.*d)


def recent_peak(state, stamp):
    """Last 3 seconds of absolute lock, retained across a low-yaw centre crossing."""
    times = state[:,0]
    begin,end = times.searchsorted([stamp-3.,stamp],side='right')
    recent = state[begin:end]
    if not len(recent) or stamp-recent[-1,0]>.055:
        return 0.
    gaps = np.flatnonzero(np.diff(recent[:,0])>.055)
    if len(gaps):
        recent = recent[gaps[-1]+1:]
    return float(abs(recent[:,3]).max())


def _view(features):
    """No label times, turn IDs, annotated direction, paths driven or future CAN."""
    x,ctx,scene,base,path,recent = (np.asarray(features[k],float) for k in INPUTS)
    n = len(x)
    if any(v.shape != (n,*shape) or not np.isfinite(v).all()
           for v,shape in ((x,(408,)),(ctx,(5,)),(scene,(8,)),(base,(6,)),(path,(6,2)),(recent,()))):
        raise ValueError('동시 비교 입력 누락')
    turn_scene.validate(scene,n)
    if (np.any(abs(base)>=760.) or np.any(abs(x[:,[2,6,10]])>=760.)
            or np.any(abs(ctx[:,2])>=760.) or np.any((x[:,8]<1.)|(x[:,8]>60.))
            or np.any(abs(path)>300.) or np.any((recent<0.)|(recent>=760.))):
        raise ValueError('동시 비교 입력 범위 오류')
    return x,ctx,scene,base,path,recent[:,None]


def _describe(view):
    x,ctx,scene,base,_,_ = view
    yaw,lock,light = -x[:,9:12].T
    speed = x[:,8]
    acc,prior,_,near,far,q,_,_ = scene.T
    angle,seconds,peak,left,right = ctx.T
    # Canonical orientation from current signals and the already published forecast.
    evidence = (.55*yaw + .55*speed*lock/2600. + .035*light + np.clip(angle,-.05,.05)
                + np.clip(base.mean(1)/500.,-.045,.045))
    sign = np.where(evidence<0.,-1.,1.)
    v = np.clip(speed,2.5,13.)**(2./3.)
    cells = x[:,24:152].reshape(-1,8,16).copy()
    cells[sign<0.] = cells[sign<0.,:,::-1]
    image = cells.reshape(len(x),4,2,8,2).mean((2,4)).reshape(len(x),32)
    motion = np.c_[sign*angle/.40,sign*yaw/.18,sign*lock/85.,sign*(lock+x[:,2])/42.,
                   sign*(yaw+x[:,1])/.15,speed/3.,sign*peak/165.,sign*(peak-lock)/80.,
                   seconds/5.,(speed-x[:,0])/.65]
    signal = np.c_[sign*light/1.25,.9*np.where(sign>0,left,right)]
    road = np.c_[np.clip(acc,-2.,2.)/1.4,np.clip(prior,-2.,2.)/1.4,
                 near*sign*np.sqrt(q)/.027,far*sign*np.sqrt(q)/.027,.5*q]
    side = sign[:,None]
    key = np.column_stack((motion,signal,.6*road,.2*image,1.4*base*side/65.))
    return key,side,v[:,None]


def validated(bank):
    count = len(bank['key']) if 'key' in bank and bank['key'].ndim==2 else 0
    if (set(bank)!=set(COLUMNS) or not 0<count<=memory.LIMIT
            or any(v.dtype!=np.float32 or v.shape!=(count,COLUMNS[k])
                   or not np.isfinite(v).all() for k,v in bank.items())
            or np.any(bank['mass']<=0.) or not np.isclose(bank['mass'].sum(),1.)
            or np.any(abs(bank['residual'])>8500.) or np.any(abs(bank['key'])>10000.)):
        raise ValueError('수동 운전 차이 학습값 오류')
    return bank


def save(path,bank):
    with path.open('wb') as f:
        np.savez_compressed(f,schema=np.array([SCHEMA],np.int32),**validated(bank))


def load(path):
    with np.load(path,allow_pickle=False) as f:
        if (sorted(f.files)!=sorted([*COLUMNS,'schema']) or f['schema'].dtype!=np.int32
                or not np.array_equal(f['schema'],[SCHEMA])):
            raise ValueError('지원하지 않는 차이 학습 형식')
        return validated({k:f[k] for k in COLUMNS})


def train(features, truth, ids):
    view = _view(features)
    key,side,v = _describe(view)
    y = np.asarray(truth,float)
    if (not len(y) or y.shape!=view[3].shape or len(ids)!=len(y)
            or not np.isfinite(y).all() or np.any(abs(y)>=760.)):
        raise ValueError('수동 운전 정답 오류')
    table = dict(key=key,residual=(y-view[3])*side*v)
    table,mass = memory._compress(table,models._weights(np.asarray(ids)),coords=key)
    table['mass'] = mass[:,None]
    return validated({k:v.astype(np.float32) for k,v in table.items()})


def _entry(x,phase,motion,speed,lock,delta,ref,side,accel):
    """Move from the independent estimate towards the paired forecast at entry."""
    peak = ref.max(1,keepdims=True)
    confidence = _smooth(peak,10.,40.)
    sustained = _smooth(peak,18.,60.)*_smooth(ref[:,-2:].mean(1,keepdims=True),5.,25.)
    broad = _smooth(speed,8.,11.)*(1.-_smooth(peak,25.,55.))
    pressure = np.maximum(abs(x[:,9:10]),abs(lock)*speed/2600.)
    engaged = np.maximum(_smooth(lock,3.,17.)*_smooth(pressure,.015,.05),
                         _smooth(lock,5.,25.)*_smooth(delta,6.,18.))
    # Short forecasts trust recent steering more. Do not infer an entry from
    # a weak model arc when a slow, tight turn is already well established.
    gain = (1.-engaged)*(.12+.88*_smooth(TIMES,.25,1.5))
    gain = np.maximum(gain,broad)
    gain = np.maximum(gain,.65*sustained*_smooth(TIMES,.5,2.5))
    gain = np.maximum(gain,.5*_smooth(peak,80.,120.)*_smooth(ref[:,:2].mean(1,keepdims=True),20.,80.))
    gain *= (1.-_smooth(phase,.035,.34))*(1.-_smooth(motion,.10,.25))
    gain *= 1.-(1.-_smooth(speed,1.5,2.7))*_smooth(lock,20.,65.)
    # If the front of the projected arc is still straight, temper distant
    # extrapolations. A lamp alone never establishes steering intent.
    waiting = ((1.-_smooth(abs(lock),5.,18.))*(1.-_smooth(abs(motion),.015,.055))
               *_smooth(TIMES,1.,2.75))
    slow = 1.-_smooth(speed,2.5,6.)
    lamp = np.clip(-side*x[:,11:12],0.,1.)
    support = np.maximum(_smooth(abs(accel),.35,.80),_smooth(lock,3.,10.))
    ramp = _smooth(ref[:,:3].max(1,keepdims=True),5.,40.)
    trust = np.maximum(confidence,lamp*slow*support)
    trust -= confidence*(1.-ramp)*(1.-slow)
    confidence = confidence+waiting*(trust-confidence)
    return gain,confidence*(1.-.7*broad)


def _combine(view,side,independent,paired):
    x,ctx,scene,base,path,recent = view
    speed = x[:,8:9]
    phase = side*ctx[:,:1]
    motion = -side*x[:,9:10]
    lock = -side*x[:,10:11]
    change = lock+side*x[:,2:3]
    peak = np.maximum(lock,side*ctx[:,2:3])
    freed = peak-lock
    scale = np.maximum(peak,30.)
    ref = side*base
    accel = scene[:,:1]
    # Arc length in the forecast only. The recovery estimate does not see
    # the real speeds, distance travelled or the actual time of peak lock.
    ds = np.linalg.norm(np.diff(path,axis=1,prepend=np.zeros_like(path[:,:1])),axis=2)
    forecast_speed = ds/.5
    entered = np.maximum(_smooth(phase,.35,.85),_smooth(freed,5.,30.))
    progress = phase+np.maximum(motion,0.)*TIMES
    release = (entered*_smooth(progress,.7,1.35)*_smooth(peak-ref,5.,35.)
               *(1.-_smooth(ref/scale,.12,.55))*_smooth(peak,10.,50.))
    release *= 1.-_smooth(accel,.15,.95)*(1.-_smooth(phase,.7,1.))
    # Fade a quarter-second slope lead as the projection becomes flat.
    # Falling speed plus loss of lock is independent evidence of unwinding.
    recovery = (_smooth(forecast_speed,4.5,8.5)*_smooth(speed,3.5,5.5)
                *_smooth(TIMES,1.,2.5)*(.5+.5*_smooth(abs(ref),0.,10.)))
    braking = (_smooth(freed/scale,.25,.7)*_smooth(freed,15.,65.)
               *_smooth(TIMES,1.5,2.5)*_smooth(-accel,-.1,.4))
    recovery = np.maximum(recovery,braking)
    trend = side*(ref+.5*np.diff(ref,axis=1,prepend=lock))
    returning = paired+recovery*(trend-paired)
    estimate = independent+release*(returning-independent)
    entry,confidence = _entry(x,phase,motion,speed,lock,change,ref,side,accel)
    estimate += entry*(base+confidence*(paired-base)-estimate)
    # More early winding than the reference leaves less rotation to finish.
    # Estimate this excess over the first 1.5 s, weighting by projected travel.
    # Allow normal deviations within 15% of observed lock. The remaining
    # excess may carry the driver forecast through centre, never the base.
    weight = ds[:,:3]
    excess = ((side*estimate[:,:3]-ref[:,:3])*weight).sum(1,keepdims=True)
    excess /= np.maximum(weight.sum(1,keepdims=True),1.)
    carry = np.clip(excess-.15*scale,0.,.25*scale)
    estimate -= side*carry*release*recovery
    # Recentring can reset the same-direction yaw accumulator. A recently
    # released peak with little rotation is evidence against a fresh turn.
    coast = (_smooth(recent,40.,80.)*_smooth(recent-abs(lock),10.,40.)
             *(1.-_smooth(abs(motion),.055,.10)))
    return estimate+coast*(base-estimate)


def predict(bank,features,independent):
    view = _view(features)
    key,side,v = _describe(view)
    independent = np.asarray(independent,float)
    if independent.shape!=view[3].shape or not np.isfinite(independent).all():
        raise ValueError('독립 결합 예측 누락')
    ref = validated(bank)
    table = ref['key'].astype(float)
    result = np.empty_like(independent)
    for start in range(0,len(key),memory.BATCH):
        batch = slice(start,start+memory.BATCH)
        dist = memory._sqdist(key[batch],table)
        result[batch] = memory._average(dist,ref['mass'].T,1.,ref['residual'])
    paired = view[3]+result*side/v
    estimate = _combine(view,side,independent,paired)
    if not np.isfinite(estimate).all():
        raise ValueError('운전자 예측이 유한하지 않습니다.')
    return estimate


def compare_gap(hybrid, manual, fold, x, scene, context, base, independent, paired):
    """Retain both legacy checks. Compare only on supported, co-directed horizons.

    Returns a diagnostic classification with at most two signed differences,
    never an actuator setting. No ground truth or future label in this API.
    """
    for prediction in (independent,paired):
        d = review.compare(hybrid,manual,fold,x,scene,base,prediction)
        if d['status']!=review.CANDIDATE:
            return d
    if context is None or len(context)!=5 or not np.isfinite(context).all():
        return dict(status=review.UNKNOWN,reason='회전 이력 미확인')
    sign = np.sign(-x[10])
    older,previous,current = -sign*x[[2,6,10]]
    recent,earlier = current-previous,previous-older
    reference = sign*np.asarray(base[:2])
    if (recent<0 or abs(context[2])-current>=review.GAP_DEG
            or reference[1]-reference[0]<=-review.STEP_DEG):
        return dict(status=review.KEEP,reason='핸들 또는 기본 예측 복귀 중')
    if earlier>=review.STEP_DEG and recent<.75*earlier:
        return dict(status=review.KEEP,reason='최근 감는 속도가 크게 줄었음')
    gap = np.minimum(sign*independent[:2],sign*paired[:2])-reference
    addition = sign*np.minimum(SHARE*gap,MAX_ADDITION)
    return dict(status=review.CANDIDATE,reason='두 추정 모두 같은 방향의 부족을 연속 예측',
                gap=gap.tolist(),addition=addition.tolist())
