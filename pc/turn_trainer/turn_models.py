"""PC replay models. Group partitions, calibration and steering labels stay local."""
from __future__ import annotations
import hashlib
import numpy as np

import trajectory as mlp
import cnn_gru as gru
import turn_memory as memory

VISION, GRU, STATE, FUSION = 'MLP','CNN+GRU','차량 MLP','결합'
NAMES = (VISION, GRU, STATE, FUSION)
KEYS = {VISION:'ai', GRU:'cnn_gru', STATE:'motion', FUSION:'fusion'}
FILES = {VISION:'turn_model.npz', GRU:'cnn_gru.npz', STATE:'vehicle_mlp.npz', FUSION:'fusion.npz'}
CANDIDATES = {VISION:'mlp_candidate.npz', GRU:'cnn_gru_candidate.npz',
              STATE:'vehicle_candidate.npz', FUSION:'fusion_candidate.npz'}
PRIOR = np.array([.85,.10])  # visual expert contribution at low/high rotation
FORMAT = 3
DIRECT_PATH = 4
MOTION_PATH = 5


def groups(routes):
    unique = np.unique(routes)
    if len(unique) < 2:
        return []
    return [np.isin(routes,part) for part in np.array_split(unique,min(5,len(unique)))]


def pack(samples):
    """Only manual, complete sets may fit a driver steering readout."""
    data = {k:np.stack([s[k] for s in samples]) for k in ('x','states','images','origin','y')}
    data.update(id=np.array([s['key'] for s in samples]),route=np.array([s['route'] for s in samples]))
    for key in ('turn_context','scene'):
        if all(key in s for s in samples):
            data[key] = np.stack([s[key] for s in samples])
    if all(s.get('manual') and 'wheel_deg' in s for s in samples):
        data['wheel_deg'] = np.stack([s['wheel_deg'] for s in samples])
    return data


def inputs(data, rows):
    # No labelled turn times, future states, or comma trajectory/steering forecasts.
    result = {key:data[key][rows] for key in ('x','origin')}
    for key in ('states','images'):
        if key in data:
            result[key] = data[key][rows]
    for key in ('turn_context','scene'):
        if key in data:
            result[key] = data[key][rows]
    return result


def phase(x):
    """Continuous transition based on the current and preceding CAN yaw rate only."""
    yaw = np.maximum(abs(x[:,9]), .5*(abs(x[:,9])+abs(x[:,5])))
    p = np.clip((yaw-.05)/.10, 0., 1.)
    return p*p*(3.-2.*p)


def contribution(net,x):
    p = phase(x)
    return (1.-p)*net['gate'][0]+p*net['gate'][1]


def _representation(name,net,features,mirror=False):
    if name == GRU:
        images,states = features['images'],features['states']
        if mirror:
            images = images[:,:,:,::-1]
            states = states.copy()
            states[:,:,mlp.SIGNED] *= -1
        return gru.run_net(net,images,states,features['origin'],with_hidden=True)
    x = features['x']
    return mlp.run_net(net,mlp.mirror(x) if mirror else x,features['origin'],with_hidden=True)


def _weights(ids):
    unique, reverse, counts = np.unique(ids,return_inverse=True,return_counts=True)
    return 1./(len(unique)*counts[reverse])


def _readout(name,net,data,rows,check):
    """Fit a separate ridge readout on measured future changes in handwheel angle.

    All six targets are CAN angles in degrees, left positive. The anchor is the
    most recent past measurement, never an interpolated value from the future.
    """
    if 'wheel_deg' not in data:
        return
    f = inputs(data,rows)
    delta = data['wheel_deg'][rows] + f['x'][:,10:11]
    w = .5*_weights(data['id'][rows])
    a = b = 0.
    for flip in (False,True):
        check()
        _, h = _representation(name,net,f,flip)
        z = np.column_stack([h,np.ones(len(h))])
        a = a + (z.T*w)@z
        b = b + (z.T*w)@(-delta if flip else delta)
    beta = np.linalg.solve(a+.01*np.eye(len(a)),b)
    if not np.isfinite(beta).all():
        raise ValueError('핸들각 학습값 확인 필요')
    net['wheel_head'] = beta


def predict(name,net,features,*,legacy=False):
    """Return path in metres (x forward, y right) and direct left-positive CAN forecast."""
    if name == FUSION:
        a, wa = predict(VISION,net['visual'],features)
        b, wb = predict(STATE,net['vehicle'],features)
        weight = contribution(net,features['x'])[:,None]
        path = b + weight[:,:,None]*(a-b)
        angle = None if wa is None else wb + weight*(wa-wb)
        if 'memory' in net and not legacy:
            path,angle = memory.predict(net['memory'],features,path,angle)
        if 'motion' in net and not legacy:
            import turn_motion
            path = turn_motion.predict(net['motion'],features,path)
        if 'path' in net and not legacy:
            import turn_path
            path = turn_path.forward(net['path'],net,features,path)
    else:
        path, h = _representation(name,net,features)
        head = net.get('wheel_head')
        angle = None if head is None else -features['x'][:,10:11] + h@head[:-1] + head[-1]
    if not np.isfinite(path).all() or (angle is not None and not np.isfinite(angle).all()):
        raise ValueError('경로 또는 핸들각 예측 누락')
    return path,angle


def _pair(data,rows,config,check):
    args = [data[k][rows] for k in ('x','origin','y','id')]
    nets = {}
    for name in (VISION,STATE):
        check()
        net = mlp.train(*args,check=check,state_only=name==STATE,**config)
        _readout(name,net,data,rows,check)
        nets[name] = net
    return nets


def _gate(data,rows,config,check):
    """Calibrate on out-of-drive predictions *inside* the current training set.

    Fit a bounded mixture with equal turn weights and a prior for sparse data.
    Position and angle losses are separately normalized; metres never add to
    degrees. With a single training drive the declared prior is used as-is.
    """
    inner = groups(data['route'][rows])
    if not inner:
        return PRIOR.copy(),0
    loss = {'y':(np.zeros_like(data['y'][rows],dtype=float),
                 np.zeros_like(data['y'][rows],dtype=float))}
    if 'wheel_deg' in data:
        shape = data['wheel_deg'][rows].shape
        loss['wheel_deg'] = (np.zeros(shape),np.zeros(shape))
    for mask in inner:
        experts = _pair(data,rows[~mask],config,check)
        f = inputs(data,rows[mask])
        for i,name in enumerate((VISION,STATE)):
            pred,wheel = predict(name,experts[name],f)
            loss['y'][i][mask] = pred
            if 'wheel_deg' in loss:
                loss['wheel_deg'][i][mask] = wheel
    w = _weights(data['id'][rows])
    p = phase(data['x'][rows])
    mix = np.column_stack((1.-p,p))
    # A small ridge towards a visual entry and a motion-dominant turn.
    gram = .02*np.eye(2)
    target = .02*PRIOR
    for key,(camera,vehicle) in loss.items():
        err = (data[key][rows]-vehicle).reshape(len(w),-1)
        diff = (camera-vehicle).reshape(err.shape)
        scale = max(1.e-8,float(w@np.sum(err**2,axis=1)))
        gram += (mix.T*(w*np.sum(diff**2,axis=1)/scale))@mix
        target += mix.T@(w*np.sum(diff*err,axis=1)/scale)
    # Exact constrained minimum of the two-variable positive quadratic.
    low,high = np.array([.55,0.]), np.array([.95,.35])
    options = [np.clip(np.linalg.solve(gram,target),low,high)]
    for i in (0,1):
        j = 1-i
        for bound in (low[i],high[i]):
            opt = np.zeros(2)
            opt[i] = bound
            opt[j] = np.clip((target[j]-gram[j,i]*bound)/gram[j,j],low[j],high[j])
            options.append(opt)
    return min(options,key=lambda g:float(g@gram@g-2*target@g)),len(inner)


def fit_fusion(data,rows,config,check,progress=lambda text:None):
    """Refit just the two experts and the fusion model on the named drives."""
    rows = np.asarray(rows)
    if rows.dtype == bool:
        rows = np.flatnonzero(rows)
    progress('광각 MLP · 차량 MLP')
    nets = _pair(data,rows,config,check)
    progress('결합 모델 · 진입과 회전 중 비중 학습')
    gate,folds = _gate(data,rows,config,check)
    nets[FUSION] = dict(visual=nets[VISION],vehicle=nets[STATE],gate=gate,folds=folds)
    if 'turn_context' in data and 'wheel_deg' in data:
        check()
        progress('결합 모델 · 전방 곡률과 가감속에 따른 핸들 감기·풀기 학습')
        nets[FUSION]['memory'] = memory.train(
            inputs(data,rows),data['y'][rows],data['wheel_deg'][rows],_weights(data['id'][rows]))
    return nets


def fit(data,rows,settings,check,progress=lambda text:None):
    rows = np.asarray(rows)
    if rows.dtype == bool:
        rows = np.flatnonzero(rows)
    nets = fit_fusion(data,rows,settings[VISION],check,progress)
    progress('CNN+GRU')
    args = [data[k][rows] for k in ('images','states','origin','y','id')]
    nets[GRU] = gru.train(*args,check=check,**settings[GRU])
    _readout(GRU,nets[GRU],data,rows,check)
    return nets


def save(name,path,net):
    if name!=FUSION:
        (gru if name==GRU else mlp).save(path,net)
        return
    payload = {side+'_'+key:value for side in ('vehicle','visual') for key,value in net[side].items()}
    if 'memory' in net:
        payload.update({'memory_'+k:v for k,v in net['memory'].items()})
    version = FORMAT if 'drive' in net.get('memory',{}) else 2 if 'memory' in net else 1
    if 'path' in net:
        import turn_path
        if version!=FORMAT:
            raise ValueError('수동 조향 결합 모델이 필요합니다.')
        payload.update({'path_'+k:v for k,v in turn_path.validate(net['path'],net).items()})
        version = DIRECT_PATH
    if 'motion' in net:
        import turn_motion
        if version!=DIRECT_PATH:
            raise ValueError('실주행 경로에는 결합 모델과 경로 가중치가 필요합니다.')
        payload.update({'motion_'+k:v for k,v in turn_motion.validate(net['motion']).items()})
        version = MOTION_PATH
    np.savez_compressed(path,version=version,
                        seconds=mlp.TIMES,gate=net['gate'],folds=net['folds'],**payload)


def load(name,path):
    if name!=FUSION:
        return (gru if name==GRU else mlp).load(path)
    return load_fusion(path)


def load_fusion(path):
    with np.load(path,allow_pickle=False) as pack:
        gate,folds = pack['gate'],int(pack['folds'])
        version = int(pack['version'])
        if (version not in (1,2,FORMAT,DIRECT_PATH,MOTION_PATH) or not np.array_equal(pack['seconds'],mlp.TIMES)
                or gate.shape!=(2,) or not .55<=gate[0]<=.95 or not 0.<=gate[1]<=.35
                or folds not in (0,2,3,4,5)):
            raise ValueError('결합 모델 비중 또는 형식 오류')
        net = dict(gate=gate,folds=folds)
        for side in ('visual','vehicle'):
            pfx = side+'_'
            m = {k[len(pfx):]:pack[k] for k in pack.files if k.startswith(pfx)}
            width = m['b1'].size
            shapes = dict(w1=(408,width),b1=(width,),w2=(width,12),b2=(12,),
                          mu=(408,),sd=(408,),y0=(12,),ys=(12,),scale=(408,))
            if 'wheel_head' in m:
                shapes['wheel_head']=(width+1,6)
            if (set(m)!=set(shapes) or not 1<=width<=1024 or
                    any(m[k].shape!=shape or not np.isfinite(m[k]).all() for k,shape in shapes.items())
                    or np.any(m['sd']<=0) or np.any(m['ys']<=0)
                    or (side=='vehicle' and np.any(m['scale'][mlp.N_STATE:]!=0))):
                raise ValueError('결합 모델 내부 계수 오류')
            net[side]=m
        if ('wheel_head' in net['visual'])!=('wheel_head' in net['vehicle']):
            raise ValueError('핸들각 계수 누락')
        keys = [k for k in pack.files if k.startswith('memory_')]
        if version >= 2:
            if 'wheel_head' not in net['visual']:
                raise ValueError('수동 조향 학습값 누락')
            net['memory'] = memory.validated({k[7:]:pack[k] for k in keys},driver=version>=FORMAT)
        elif keys:
            raise ValueError('결합 모델 버전 불일치')
        path = {k[5:]:pack[k] for k in pack.files if k.startswith('path_')}
        if version>=DIRECT_PATH:
            import turn_path
            net['path'] = turn_path.validate(path,net)
        elif path:
            raise ValueError('경로 가중치와 모델 버전 불일치')
        motion = {k[7:]:pack[k] for k in pack.files if k.startswith('motion_')}
        if version==MOTION_PATH:
            import turn_motion
            net['motion'] = turn_motion.validate(motion)
        elif motion:
            raise ValueError('실주행 가중치와 모델 버전 불일치')
        return net


def verify(folder,nets,data,candidate=False):
    features = inputs(data,slice(None))
    report = {}
    for name in NAMES:
        path = folder/(CANDIDATES if candidate else FILES)[name]
        save(name,path,nets[name])
        loaded = load(name,path)
        for x,y in zip(predict(name,nets[name],features),predict(name,loaded,features)):
            if (x is None)!=(y is None) or (x is not None and not np.allclose(x,y)):
                raise ValueError(name+' 경로·핸들각 저장 검증 실패')
        report[name] = dict(file=path.name,bytes=path.stat().st_size,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            wheel='wheel_deg' in data)
        if name==FUSION:
            report[name].update(gate=loaded['gate'].tolist(),inner_folds=loaded['folds'])
            if 'memory' in loaded:
                report[name].update(format=MOTION_PATH if 'motion' in loaded else DIRECT_PATH if 'path' in loaded else FORMAT if 'drive' in loaded['memory'] else 2,lookback_s=memory.LOOKBACK,
                                    prototypes=len(loaded['memory']['key']))
    return report
