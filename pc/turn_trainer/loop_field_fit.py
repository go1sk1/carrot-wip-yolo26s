"""Matched, PC-only fit of a second path head on the baseline replay.

The experiment never generates a road, changes the teacher, chooses its
own training samples, or takes part in simulation winner selection.
"""
from __future__ import annotations

import zipfile
import numpy as np

import k5_field
import loop_data as data
import loop_fit as fit

MODE = 'paired-pc-only'
OPTIONAL = (ValueError,TypeError,KeyError,IndexError,ArithmeticError,AttributeError,
            zipfile.BadZipFile,EOFError,np.linalg.LinAlgError)


def occasion(state):
    """Use one selection block per verified transfer, at most eight updates."""
    result = state.get('transfer') or {}
    profile = result.get('field') or {}
    if (state.get('transfer_issue') or result.get('mode')!='pc-research-only'
            or result.get('enabled') is not False or profile.get('status')!='calibrated'
            or 'mass' not in profile or not result.get('step') or not profile.get('source')):
        return None
    token = data.digest(data.encode([state['seed'],result['step'],result['cycle'],profile['source']]))
    if (state.get('field_review') or {}).get('trial')==token:
        return None
    return token


def pending(db,state,token):
    receipt = (state.get('train') or {}).get('field_training') or {}
    if not token or receipt.get('trial')!=token:
        return None
    if (receipt.get('mode')!=MODE or receipt.get('enabled') is not False
            or receipt.get('fitted_at')!=state['cycle'] or not 1<=receipt['updates']<=8):
        raise ValueError('별도 실험의 저장 시점이 다릅니다.')
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='field_fit'").fetchone():
        raise ValueError('별도 실험 가중치가 없습니다.')
    row = db.execute('SELECT primary_hash,weights FROM field_fit WHERE id=1').fetchone()
    if not row or row[0]!=state['learner'] or data.digest(row[1])!=receipt['sha256']:
        raise ValueError('별도 실험의 기준 모델이나 가중치가 다릅니다.')
    return data.read_model(row[1]),receipt


def experiment(db,state,base,bank,previous,batch,check):
    """Return an opaque payload only. Training errors cannot substitute a model."""
    if not (token:=occasion(state)):
        return None,None
    try:
        pair = pending(db,state,token)
        origin,last = pair if pair else (base,{})
        updates = last.get('updates',0)+1
        if updates>8:
            raise ValueError('별도 학습의 비교 시점이 지났습니다.')
        old,new,counts = k5_field.training_batches(state,previous,batch)
        if not counts:
            return None,None
        step = state['cycle']+1
        net,draws = fit.fit(origin,bank,old,new,step,check)
        raw = data.bytes_of(net)
        data.read_model(raw)
        proof = dict(counts,mode=MODE,enabled=False,trial=token,updates=updates,fitted_at=step,
                     sha256=data.digest(raw),draws=draws)
        return raw,proof
    except OPTIONAL as exc:
        return None,dict(mode=MODE,enabled=False,problem=str(exc)[:150] or type(exc).__name__)


def persist(db,state,raw):
    """One row, committed atomically with the primary step and original replay."""
    receipt = state['train']['field_training']
    if (receipt.get('mode')!=MODE or receipt.get('enabled') is not False
            or receipt.get('sha256')!=data.digest(raw) or receipt['fitted_at']!=state['cycle']
            or receipt.get('trial')!=occasion(state)):
        raise ValueError('별도 학습의 저장 내역이 다릅니다.')
    db.execute('CREATE TABLE IF NOT EXISTS field_fit (id INTEGER PRIMARY KEY CHECK(id=1), '
               'primary_hash TEXT NOT NULL, weights BLOB NOT NULL)')
    db.execute('INSERT OR REPLACE INTO field_fit VALUES (1,?,?)',(state['learner'],raw))


def review(db,state,model,dev,signal,compare,veto):
    """Review only after the independent main selection has been decided."""
    if not (token:=occasion(state)):
        return None
    result = dict(trial=token,mode=MODE,enabled=False,cycle=state['cycle'],step=state['transfer']['step'],
                  baseline=state['learner'])
    try:
        pair = pending(db,state,token)
        if not pair:
            return None
        other,receipt = pair
        # steering_comparison attaches traces to the reference. Give it no
        # references to the selection record or to its nested steering rows.
        reference = dict(first=dev['first'],next=dev['next'],excluded=dev['excluded'],old=dict(n=dev['old']['n']))
        for key in ('base','test'):
            reference[key] = [dict(name=r['name'],side=r['side']) for r in dev[key]]
        paired,_ = compare('select',reference,model,other,signal)
        if any(dev['steering']['new'].get(k)!=v for k,v in paired['old'].items()):
            raise ValueError('같은 기준 모델의 주행 결과를 재현하지 못했습니다.')
        problems = veto(paired)
        if paired['losses']:
            problems.append('lost_course')
        return dict(result,sha256=receipt['sha256'],updates=receipt['updates'],steering=paired,
                    problems=problems)
    except OPTIONAL as exc:
        return dict(result,problems=['unavailable'],error=str(exc)[:150] or type(exc).__name__)
