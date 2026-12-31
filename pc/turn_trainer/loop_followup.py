"""Score an already fitted PC research candidate on newly available manual drives.

No training, network, model promotion or conversion of steering commands.
A later automatic PC session supplies only observations, never its weights.
"""
from __future__ import annotations

import json
import zipfile

import numpy as np

import loop_data as data
import loop_transfer as tr
import loop_transfer_data as corpus
import loop_transfer_eval as evaluation
import simulation_link as link


def fresh(demo,learned):
    # Drive IDs, rather than fold or turn numbers, identify independent runs.
    mask=~np.isin(demo['route'],np.unique(learned['route']))
    return tr.take(demo,mask) if mask.any() else None


def read(home,info,training):
    root=link.plain(home/'자동수집')
    marker=link.plain(root/'학습상태.json')
    if not marker.is_file():
        return None
    name=link.doc(marker).get('result','')
    if not isinstance(name,str) or not link.RESULT.fullmatch(name):
        raise ValueError('추가 수동 주행의 회차를 확인하세요.')
    if name<=info['session']:
        return None
    session=link.source(root/'학습결과'/name)
    rec=session.weights.get('v5',{})
    tag=rec.get('balance',{})
    if (tag.get('layout')!=link.FOLD_LAYOUT or tag.get('courses')!=1200):
        return dict(status='pending',session=name)
    # Bind the recorded samples to the exact training receipt, without
    # running inference on a model trained on the later observations.
    path=session.motion_folder/'분리검증'/session.motion/link.FOLD_LAYOUT/'목록.json'
    receipt=json.loads(corpus._read(path,tag['validation'],4<<20).decode('utf-8-sig'))
    if (receipt['model']!=session.motion or receipt['session']!=name or receipt['base']!=session.parent
            or link.sha(session.folder/'summary.json')!=receipt['source']):
        raise ValueError('추가 수동 주행의 입력 기록이 다릅니다.')
    meta=dict(session=name,turns=rec['turns'],drives=rec['drives'])
    demo,drives,n=corpus._manual(home,data.directory(home),meta,None,receipt['source'])
    if n!=rec['manual'] or n!=session.info['samples'] or len(drives)!=session.info['routes']:
        raise ValueError('추가 수동 회전의 주행 또는 시점 수 오류')
    rows=fresh(demo,training)
    if (link.doc(marker).get('result')!=name or link.doc(session.motion_folder/'current-v5.json')!=rec
            or link.sha(path)!=tag['validation'] or link.sha(session.folder/'summary.json')!=receipt['source']):
        raise ValueError('확인하는 동안 자동 학습 회차가 변경됐습니다.')
    if rows is None:
        return None
    return dict(session=name,source=receipt['source'],validation=tag['validation'],
                excluded=n-len(rows['id']),rows=rows)


def score(rows,variants):
    predictions={key:{name:evaluation.predict(variants[name],rows,key=='joint')
                      for name in tr.MODES} for key in ('solo','joint')}
    # A drive containing only one direction is still informative. Do not
    # impute the other side, including when aggregating errors by turn.
    scores={k:evaluation.score(rows,v,both_sides=False) for k,v in predictions.items()}
    return dict(status='measured',turns=len(set(rows['id'])),samples=len(rows['id']),
                drives=len(set(rows['route'])),left_turns=len(set(rows['id'][rows['side']==-1])),
                scores=scores,agreement=evaluation.compare_paths(rows,predictions))


def assess(home,info,training,variants,check=None):
    """Missing, corrupt or incomplete external data cannot block PC training."""
    try:
        record=read(home,info,training)
        if not record:
            return dict(status='waiting')
        if record.get('status')=='pending':
            return record
        rows=record.pop('rows')
        result=dict(record,**score(rows,variants))
        if check is not None:
            import k5_study
            result['steering']=k5_study.external(home,rows,variants,check)
        return result
    except (ValueError,OSError,KeyError,TypeError,IndexError,AttributeError,ArithmeticError,
            AssertionError,EOFError,zipfile.BadZipFile,np.linalg.LinAlgError):
        return dict(status='unavailable')
