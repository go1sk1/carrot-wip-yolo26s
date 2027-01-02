"""Optional private TurnLab v5. Inference only, no messaging or vehicle authority."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
from typing import NamedTuple
import zipfile

import numpy as np

from .learned import trajectory as tr, turn_memory, turn_models, turn_motion, turn_path


def _private(path, limit):
    with os.fdopen(os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)), 'rb') as stream:
        st = os.fstat(stream.fileno())
        if not stat.S_ISREG(st.st_mode) or not 1 <= st.st_size <= limit or st.st_nlink != 1:
            raise ValueError('turnlab file')
        if hasattr(os,'getuid') and (st.st_uid != os.getuid() or st.st_mode & 0o077):
            raise ValueError('turnlab ownership')
        payload = stream.read(limit+1)
        if len(payload)!=st.st_size:
            raise ValueError('turnlab file changed')
        return payload


def settings(root):
    root = Path(root)
    if root.resolve()!=root.absolute():
        raise ValueError('turnlab path')
    st = root.stat()
    if hasattr(os,'getuid') and (st.st_uid!=os.getuid() or st.st_mode & 0o077):
        raise ValueError('turnlab directory')
    cfg = json.loads(_private(root/'observer.json',4096))
    if (not isinstance(cfg,dict) or set(cfg)!={'schema','role','sha256','left_kph','right_kph'}
            or type(cfg['schema'])!=int or cfg['schema']!=1 or not isinstance(cfg['sha256'],str) or
            cfg['role']!='observe' or not re.fullmatch('[a-f0-9]{64}',cfg['sha256'])
            or type(cfg['left_kph'])!=int or not 8<=cfg['left_kph']<=60
            or type(cfg['right_kph'])!=int or not 8<=cfg['right_kph']<=40):
        raise ValueError('turnlab settings')
    return cfg


def load(root):
    root = Path(root)
    cfg = settings(root)
    return cfg, load_model(root,cfg['sha256'])


def load_model(root,digest):
    if not isinstance(digest,str) or not re.fullmatch('[a-f0-9]{64}',digest):
        raise ValueError('turnlab digest')
    payload = _private(root/(digest+'.npz'),8<<20)
    if hashlib.sha256(payload).hexdigest()!=digest:
        raise ValueError('turnlab hash')
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        items = archive.infolist()
        if (not 40<=len(items)<=100 or sum(i.file_size for i in items)>16<<20
                or len({i.filename for i in items})!=len(items)
                or any(not re.fullmatch(r'[A-Za-z0-9_]+\.npy',i.filename) for i in items)):
            raise ValueError('turnlab archive')
    net = turn_models.load_fusion(io.BytesIO(payload))
    if 'motion' not in net or not net['motion']['support'][0]:
        raise ValueError('synchronized v5 required')
    # The memory lookup uses float64. Avoid converting the full reference bank
    # on each exposure. Hash and validate the serialized tensors first.
    net['memory'] = {k:np.asarray(v,dtype=float) for k,v in net['memory'].items()}
    return net


class MotionBasis(NamedTuple):
    side: np.ndarray
    heading_terms: np.ndarray
    speed_terms: np.ndarray
    angle: np.ndarray
    velocity: np.ndarray
    quality: np.ndarray
    fast: np.ndarray
    intent: np.ndarray


class Prepared(NamedTuple):
    independent: np.ndarray
    motion: np.ndarray
    weight: np.ndarray
    direct: np.ndarray
    wheel: np.ndarray | None
    basis: MotionBasis


_WARM = np.clip(turn_motion.MID-.15,0.,1.)


def _common_motion(model, features, origin):
    # The two learned regressions share all terms up to the paired-path
    # section of the exported turn_motion._basis. Keep the original feature
    # order, dtype and summation order, including the four/three extra terms.
    side,za,zv,angle,velocity = turn_motion._basis(features,origin)
    motion = turn_motion.integrate(angle+(za*model['heading']).sum(2),
                                   velocity+(zv*model['speed']).sum(2),side)
    x = np.asarray(features['x'],float)
    quality = np.minimum(1.,features['scene'][:,5:6]*2.5)
    fast = np.clip((np.maximum(x[:,8:9],1.)-6.)/6.,0.,1.)
    ctx = features['turn_context']
    recent = np.where(side>0,ctx[:,4:5],ctx[:,3:4])
    intent = np.maximum(recent,.55*np.clip((abs(x[:,10:11]*side)-30.)/80.,0.,1.))
    basis = MotionBasis(side,za*model['joint_heading'][:,:9],zv*model['joint_speed'][:,:8],
                        angle,velocity,quality,fast,intent)
    return motion,basis


def _paired_motion(model, pair, basis):
    side,ha,sv,angle,velocity,quality,fast,intent = basis
    ch,cs = turn_motion.segments(pair,side)
    dh = np.clip(ch-angle,-.45,.45)
    ds = np.clip(cs-velocity,-2.5,2.5)
    extra_h = np.stack((dh,dh*quality,dh*fast,dh*intent),axis=2)
    extra_v = np.stack((ds,ds*quality,ds*fast),axis=2)
    # Do not update the cached wide prediction in place. In particular the
    # later native forecast never becomes an input to the independent path.
    angle = angle+dh*(.43+.22*fast)*(.1+.9*_WARM)
    velocity = velocity+ds*(.15+.85*_WARM)*.15
    angle += np.concatenate((ha,extra_h*model['joint_heading'][:,9:]),axis=2).sum(2)
    velocity += np.concatenate((sv,extra_v*model['joint_speed'][:,8:]),axis=2).sum(2)
    return turn_motion.integrate(angle,velocity,side)


def prepare(net, features, *, with_wheel=False):
    """Only the wide image and observations up to its exposure are used here."""
    x = features['x']
    base = features['origin']
    if (x.ndim!=2 or x.shape[1]!=408 or base.shape!=(len(x),6,2)
            or not np.isfinite(x).all() or not np.isfinite(base).all()):
        raise ValueError('turnlab inputs')
    results = []
    hidden = []
    for key in ('visual','vehicle'):
        expert = net[key]
        positions,latent = tr.run_net(expert,x,base,with_hidden=True)
        hidden.append(latent)
        angle = None
        if with_wheel:
            h = expert['wheel_head']
            angle = -x[:,10:11]+latent@h[:-1]+h[-1]
        results.append((positions,angle))
    (pa,wa),(pb,wb) = results
    w = turn_models.contribution(net,x)[:,None]
    origin,wheel = turn_memory.predict(net['memory'],features,
            pb+w[:,:,None]*(pa-pb),wb+w*(wa-wb) if with_wheel else None)
    weight = turn_path.probability(net['path'],x)[:,None,None]
    direct = turn_path.direct(net['path'],net,features,hidden=hidden)
    motion,basis = _common_motion(net['motion'],features,origin)
    independent = weight*direct+(1.-weight)*motion
    return Prepared(independent,motion,weight,direct,wheel,basis)


def finish(net, features, pair, prepared):
    """Pair only with the native prediction for this exact camera exposure."""
    if pair.shape!=features['origin'].shape or not np.isfinite(pair).all():
        raise ValueError('turnlab inputs')
    independent,original,weight,direct,wheel,basis = prepared
    motion = _paired_motion(net['motion'],pair,basis) if net['motion']['support'][0] else original
    paired = weight*direct+(1.-weight)*motion
    for path in (independent,paired):
        if not np.isfinite(path).all() or np.max(abs(path))>150:
            raise ValueError('turnlab output')
    return independent,paired,wheel


def predict(net, features, pair, *, with_wheel=True):
    """The synchronous and split paths use identical arithmetic."""
    return finish(net,features,pair,prepare(net,features,with_wheel=with_wheel))


def forecast(position):
    t,x,y = [np.asarray(list(v),float) for v in (position.t,position.x,position.y)]
    if (any(a.shape!=(33,) for a in (t,x,y)) or not np.isfinite([t,x,y]).all()
            or np.any(np.diff(t)<=0) or not 0<=t[0]<=.01 or t[-1]<3.):
        raise ValueError('model trajectory')
    return np.column_stack([np.interp(tr.TIMES,t,p-p[0]) for p in (x,y)])
