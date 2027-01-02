"""Offline path estimator. Uses NumPy only, including the trained network."""
from __future__ import annotations
import numpy as np

TIMES = np.arange(1, 7)*.5
LEVER = 1.71
FORMAT = 1


def motion_path(v, yaw, steps):
    # Evaluate body-centre motion in the initial frame, right positive.
    dh = yaw * .01
    h = dh.cumsum() - .5 * dh
    c, s = np.cos(h), np.sin(h)
    return np.column_stack(((v*c-LEVER*yaw*s).cumsum(),
                            (v*s+LEVER*yaw*c).cumsum()))[steps-1] * .01


def reference(states, t):
    """Vehicle log estimate of observed motion. Training/evaluation only."""
    grid = t + (np.arange(300) + .5)*.01
    i = np.searchsorted(states[:, 0], t, side='right')-1
    j = np.searchsorted(states[:, 0], t+3)
    if i < 0 or j >= len(states):
        return
    a = states[i:j+1]
    if np.diff(a[:, 0]).max() > .055:
        return
    return motion_path(*(np.interp(grid, a[:, 0], a[:, k]) for k in (1, 2)), np.arange(50,301,50))


def history(states, t):
    # All inputs are available at or before image exposure end.
    stamps = t - np.array([.5, .25, .0])
    idx = np.searchsorted(states[:, 0], stamps, side="right") - 1
    if idx.min() < 0 or np.max(stamps-states[idx, 0]) > .055:
        return
    h = states[idx, 1:5]
    if h[-1, 0] < 1. or not np.isfinite(h).all():
        return
    return h


def baseline(h):
    # Constant speed/yaw is an independent reference; neither comma nor YOLOP is an input.
    v, w = h[-1, :2]
    return motion_path(np.full(300, v), np.full(300, w), np.arange(50,301,50))


def features(rgb, h):
    """320x200 wide RGB, 3 rows of [speed m/s, right yaw rad/s, right wheel deg, indicator]."""
    if rgb.shape != (200, 320, 3) or h.shape != (3, 4) or not np.isfinite(h).all():
        raise ValueError("입력 영상 크기 또는 차량 상태 오류")
    # 8 x 16 road cells. Shared visual descriptors cost no second image model.
    p = rgb[44:140].astype(np.float32) @ np.array([.299, .587, .114],np.float32)
    return road_features(p,h)


def road_features(p,h):
    """The same descriptor on the 96-row BT.601 luma strip from an NV12 camera."""
    if p.shape!=(96,320) or h.shape!=(3,4) or not np.isfinite(h).all() or not np.isfinite(p).all():
        raise ValueError("광각 도로 영상 또는 차량 이력 오류")
    p = (p - p.mean()) / (p.std() + 12.)
    def pool(x):
        return x.reshape(8,12,16,20).mean((1, 3)).reshape(-1)
    # A repeated border has zero difference. Avoid allocating and copying
    # two larger, padded images for each wide exposure.
    dy,dx = np.empty_like(p),np.empty_like(p)
    np.subtract(p[1:],p[:-1],out=dy[:-1])
    np.subtract(p[:,1:],p[:,:-1],out=dx[:,:-1])
    dy[-1] = 0.
    dx[:,-1] = 0.
    image = np.concatenate([pool(p), pool(abs(dx+dy)), pool(abs(dx-dy))])
    return np.r_[vehicle_features(h), image].astype(np.float32)


def vehicle_features(h):
    if h.shape!=(3,4) or not np.isfinite(h).all():
        raise ValueError("차량 이력 확인 필요")
    v,w,a,b = h[-1]
    return np.r_[h.ravel(), (h[-1]-h[0])[:3], v*w, v*a, abs(w), w*abs(w), v*v*w, v*v,
                 np.sin(np.radians(a)), b*v, b*w].astype(np.float32)


N_STATE = 24
SIGNED = [1,2,3,5,6,7,9,10,11,13,14,15,16,18,19,21,22]


def standardize(x, net):
    return np.clip((x-net['mu'])/net['sd'], -4., 4.) * net['scale']


def run_net(net, x, origin, *, with_hidden=False):
    z = standardize(x, net)
    hidden = np.tanh(z @ net["w1"] + net["b1"])
    y = hidden @ net["w2"] + net["b2"]
    paths = origin + (net["y0"] + y * net["ys"]).reshape(-1,6,2)
    return (paths,hidden) if with_hidden else paths


def mirror(x):
    # Mirror the descriptor grid, exchanging diagonal gradients. Keep speed and
    # quantities even under a left-right reflection unchanged.
    reflected = x.copy()
    reflected[:, SIGNED] *= -1
    cells = x[:, N_STATE:].reshape(-1,3,8,16)
    reflected[:, N_STATE:] = cells[:, [0,2,1], :, ::-1].reshape(len(x), -1)
    return reflected


def train(x, origin, target, ids, check=lambda: None, state_only=False,
          *,size=32,steps=100,vision=.012):
    """One-hidden-layer supervised regression, deterministic Adam. Equal turn weights."""
    x = np.asarray(x, dtype=np.float32)
    assert x.shape[1] == N_STATE + 384
    # Augment only after creating the held-out fold. The original and its
    # reflection share the turn's weight. Held-out frames are never mirrored.
    x = np.vstack([x,mirror(x)])
    ids = np.tile(ids, 2)
    origin = np.vstack([origin,origin*[1.,-1.]])
    target = np.vstack([target,target*[1.,-1.]])
    rng = np.random.default_rng(512)
    residual = (target-origin).reshape(len(x), -1).astype(np.float32)
    mu, sd = x.mean(0), x.std(0)
    y0, ys = residual.mean(0), residual.std(0).clip(.04)
    net = dict(mu=mu, sd=np.maximum(sd, 1.e-4), y0=y0, ys=ys,
               scale=np.r_[np.ones(N_STATE), np.full(384,0. if state_only else vision)].astype(np.float32))
    z = standardize(x,net)
    y = (residual-y0)/ys
    net.update(w1=rng.normal(0,.115,(z.shape[1],size)).astype(np.float32),
               b1=np.zeros(size,np.float32), w2=rng.normal(0,.05,(size,12)).astype(np.float32),
               b2=np.zeros(12,np.float32))
    m, v = {}, {}
    _, inv, counts = np.unique(ids, return_inverse=True, return_counts=True)
    weight = (1./counts[inv]/len(counts)).astype(np.float32).reshape(-1,1)
    # In the vehicle-only control, 384 vision inputs are exactly zero.
    # Skip their products but keep the same initialization, shape and decay.
    if state_only:
        batch = np.ascontiguousarray(z[:, :N_STATE])
        dw = np.zeros_like(net['w1'])
    for step in range(1, steps+1):
        if step % 10 == 0:
            check()
        # Downweight frame-specific cues in very small archives.
        if not state_only:
            batch = z.copy()
            batch[:, N_STATE:] *= (rng.integers(0, 2, (len(z),1)) * 2).astype(np.float32)
        h = np.tanh(batch @ net['w1'][:batch.shape[1]] + net['b1'])
        err = h @ net['w2'] + net['b2'] - y
        d = np.clip(err,-1.6,1.6)*weight
        dh = (d @ net["w2"].T)*(1-h*h)
        if state_only:
            dw[:N_STATE] = batch.T@dh
        else:
            dw = batch.T@dh
        for name,g in (("w1",dw),("b1",dh.sum(0)),("w2",h.T@d),("b2",d.sum(0))):
            m[name] = .9*m.get(name,0.) + .1*g
            v[name] = .999*v.get(name,0.) + .001*g*g
            lr = .008*(1-.8*step/steps)
            net[name] -= lr * (m[name]/(1-.9**step)/(np.sqrt(v[name]/(1-.999**step))+1e-7)
                               + .02*net[name])
    if not all(np.isfinite(a).all() for a in net.values()):
        raise ValueError("학습값 범위 오류")
    return net


def save(path, net):
    np.savez_compressed(path, version=np.array(FORMAT), seconds=TIMES, **net)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        if int(f["version"]) != FORMAT or not np.array_equal(f["seconds"], TIMES):
            raise ValueError("지원하지 않는 경로 모델")
        net = {k:f[k] for k in ('w1','b1','w2','b2','mu','sd','y0','ys','scale')}
        if 'wheel_head' in f:
            net['wheel_head']=f['wheel_head']
            if net['wheel_head'].shape!=(len(net['b1'])+1,len(TIMES)) or not np.isfinite(net['wheel_head']).all():
                raise ValueError('핸들각 예측 계수 확인 필요')
        return net


def predict(net, rgb, vehicle_history):
    """Pure offline predictor returning 6 [forward, right] points in metres."""
    return run_net(net, features(rgb, vehicle_history)[None], baseline(vehicle_history)[None])[0]
