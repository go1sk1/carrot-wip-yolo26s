"""Fill only the gaps between approved 5 Hz samples using verified local frames."""
from __future__ import annotations

import hashlib
import re

import numpy as np

import archive
import pipeline
import simulation_link as link
import steering
import trajectory
import turn_scene


def _open(root,index,route,number,video):
    key = f'{route}--{number}'
    if key not in index:
        return None
    path = link.plain(root/'realdata'/key)
    manifest = link.doc(path/'verified.json')
    if manifest['sha256']!=index[key]['sha256']:
        raise ValueError('광각 영상의 두 수집 기록이 다릅니다.')
    seg = archive.Segment(route,number,path)
    for file in (seg.log,seg.video) if video else (seg.log,):
        if (file.name not in manifest['sha256'] or link.plain(file).stat().st_size!=manifest['meta'][file.name][0]
                or link.sha(file)!=manifest['sha256'][file.name]):
            raise ValueError('회전 영상과 원본 해시가 다릅니다.')
    return seg


def _fill(route,turns,root,index,rows,check):
    # Frame numbers only locate the file. Every intermediate sample is
    # paired by capture ID and time. Never interpolate a missing image.
    wanted = {}
    for ix in turns:
        order = ix[np.argsort(rows['stamp_ns'][ix])]
        for a,b in zip(order,order[1:]):
            x,y = int(rows['frame'][a]),int(rows['frame'][b])
            if 1 < y-x <= 5 and 0 < rows['stamp_ns'][b]-rows['stamp_ns'][a] <= 260_000_000:
                for frame in range(x+1,y):
                    wanted[frame] = (a,b)
    groups = {i//1200 for i in wanted}
    extra = set()
    for f in wanted:
        q,r = divmod(f,1200)
        if r < 325:
            extra.add(q-1)
        if r > 1120:
            extra.add(q+1)
    cache = {}
    for number in sorted(groups):
        check()
        for prev in tuple(cache):
            if prev<number-1:
                del cache[prev]
        parts = {}
        for n in (number-1,number,number+1):
            if n<0 or n not in groups|extra:
                continue
            if n not in cache:
                source = _open(root,index,route,n,n in groups)
                if source is None:
                    continue
                part = archive.detail(source,check,steering=steering.Signals())
                cache[n] = source,part
            seg,part = cache[n]
            parts[seg] = part
        if number not in cache:
            continue
        seg,part = cache[number]
        frames = part[3]
        state,cc,out = pipeline._signals(parts)
        scene = turn_scene.History(parts.values())
        selected = {}
        for idx,fid,stamp,_,_ in frames:
            if fid not in wanted:
                continue
            a,b = wanted[fid]
            if not rows['stamp_ns'][a]<stamp<rows['stamp_ns'][b]:
                raise ValueError('추가 광각 프레임의 시각이 맞지 않습니다.')
            t = stamp*1.e-9
            past = trajectory.history(state,t)
            if past is None or pipeline.status(cc,out,t-.5,t+3.)!=pipeline.OFF:
                continue
            label = trajectory.reference(state,t)
            wheel = steering.measured(state,t)
            if label is None or wheel is None:
                continue
            record = pipeline._row(part,state,scene,fid,stamp,past,label,wheel)
            meta = record[-1]
            if (not np.isfinite(record[4]).all() or abs(meta['model_ns']-stamp)>8_000_000
                    or meta['published_ns']<max(stamp,meta['model_ns'])
                    or meta['published_ns']-meta['model_ns']>=50_000_000):
                continue
            selected[idx] = record
        for idx,rgb in archive.decode(seg,frames,selected,check):
            fid,_,past,label,paired,meta = selected[idx]
            a,_ = wanted.pop(fid)
            yield dict(route=route,id=rows['id'][a],side=rows['side'][a],frame=fid,
                       x=trajectory.features(rgb,past),origin=trajectory.baseline(past),y=label,paired=paired,
                       **{key:meta[key] for key in ('turn_context','scene','wheel_deg','stamp_ns','model_ns','published_ns')})
        if selected and link.sha(seg.video)!=index[seg.path.name]['sha256'][seg.video.name]:
            raise ValueError('읽는 동안 회전 영상이 바뀌었습니다.')


def expand(home,rows,check):
    """Append intermediate frames after the immutable anchors. Never expand splits across drives."""
    root = link.plain(home/'자동수집')
    if not (root/'수집목록.json').is_file():
        return rows
    index = link.doc(root/'수집목록.json',64<<20)
    added = []
    for route in np.unique(rows['route']):
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}',str(route)):
            raise ValueError('주행 식별자가 맞지 않습니다.')
        same = rows['route']==route
        turns = [np.flatnonzero(same&(rows['id']==i)) for i in np.unique(rows['id'][same])]
        added.extend(_fill(str(route),turns,root,index,rows,check))
    if not added:
        return rows
    extra = {key:np.array([r[key] for r in added],dtype=value.dtype) for key,value in rows.items()}
    return {key:np.concatenate([value,extra[key]]) for key,value in rows.items()}


def digest(rows):
    h = hashlib.sha256()
    for key in ('frame','stamp_ns','published_ns','x','turn_context','scene','paired'):
        h.update(np.ascontiguousarray(rows[key]).tobytes())
    return h.hexdigest()
