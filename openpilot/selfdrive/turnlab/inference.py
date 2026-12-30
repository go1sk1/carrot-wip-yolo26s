"""Optional private TurnLab v5. Inference only, no messaging or vehicle authority."""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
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
    return net


def prepare(net, features, *, with_wheel=False):
    """Only the wide image and observations up to its exposure are used here."""
    x = features['x']
    base = features['origin']
    if (x.ndim!=2 or x.shape[1]!=408 or base.shape!=(len(x),6,2)
            or not np.isfinite(x).all() or not np.isfinite(base).all()):
        raise ValueError('turnlab inputs')
    results = []
    for key in ('visual','vehicle'):
        expert = net[key]
        positions,latent = tr.run_net(expert,x,base,with_hidden=True)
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
    direct = turn_path.direct(net['path'],net,features)
    motion = turn_motion.predict(net['motion'],features,origin)
    independent = weight*direct+(1.-weight)*motion
    return independent,origin,weight,direct,wheel


def finish(net, features, pair, prepared):
    """Pair only with the native prediction for this exact camera exposure."""
    if pair.shape!=features['origin'].shape or not np.isfinite(pair).all():
        raise ValueError('turnlab inputs')
    independent,origin,weight,direct,wheel = prepared
    motion = turn_motion.predict(net['motion'],dict(features,paired=pair),origin)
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
