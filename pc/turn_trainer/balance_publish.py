"""Atomic PC v5 activation. Model blobs and earlier reports remain immutable."""
from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from pathlib import Path
import os
import shutil
import tempfile

import numpy as np

import balance_scores as scores
import balance_store as store
import balance_views
import course_learning as lib
import simulation_link as link
import simulation_review as review
import turn_models as tm

REV='v5-balance-1'
HTML='v5균형학습.html'
CSV='회전별비교.csv'
SUMMARY='평가.json'
POINTER='current-v5.json'


def model_file(session,digest):
    if not isinstance(digest,str) or not link.SHA.fullmatch(digest):
        raise ValueError('v5 경로 모델 식별자 오류')
    return link.plain(session.motion_folder/f'fusion_path_{digest}.npz')


def checkpoint(session,digest):
    model_file(session,digest)
    return link.plain(session.motion_folder/'이전-v5'/(digest+'.json'))


def save_model(path,model,sample):
    tm.save(tm.FUSION,path,model)
    net=tm.load(tm.FUSION,path)
    actual=scores.predict(net,sample)
    for key in ('solo','joint'):
        f=tm.inputs(sample,slice(None))
        if key=='joint':
            f['paired']=sample['paired']
        p,w=tm.predict(tm.FUSION,model,f)
        np.testing.assert_allclose(actual[key],p,rtol=1.e-6,atol=1.e-7)
        np.testing.assert_allclose(actual['wheel'],w,rtol=1.e-6,atol=1.e-7)
    if path.stat().st_size>8<<20:
        raise ValueError('v5 파일 크기 확인 필요')
    return link.sha(path)


def ready(session):
    info=session.weights.get('v5',{})
    tag=info.get('balance',{})
    folder=session.output
    if (tag.get('format')!=REV or tag.get('data')!=store.VERSION
            or tag.get('train')!=store.design('train') or tag.get('hold')!=store.design('hold')):
        raise ValueError('이 회차의 v5 균형 학습을 먼저 실행하세요.')
    h=tag.get('files',{})
    if (set(h)!={HTML,CSV,SUMMARY} or any(link.sha(folder/k)!=v for k,v in h.items())
            or link.sha(review.validation_dir(session)/'목록.json')!=tag['validation']):
        raise ValueError('v5 비교 결과 또는 주행 분리 검증 해시가 다릅니다.')
    checked=review.validation_dir(session)
    receipt=link.doc(checked/'목록.json')
    folds=receipt.get('folds')
    if (receipt.get('model')!=session.motion or receipt.get('session')!=session.folder.name
            or receipt.get('base')!=session.parent or receipt.get('source')!=link.sha(session.folder/'summary.json')
            or not isinstance(folds,dict) or not 3<=len(folds)<=5
            or set(folds)!={str(i) for i in range(1,len(folds)+1)}):
        raise ValueError('주행 분리 기록과 현재 PC v5가 다릅니다.')
    for i,rec in folds.items():
        model=link.plain(checked/f'group-{i}.npz')
        if not model.is_file() or model.stat().st_size>8<<20 or link.sha(model)!=rec.get('sha256'):
            raise ValueError('분리 검증 가중치가 변경됐습니다.')
    report=link.doc(folder/SUMMARY,32<<20)
    if (report.get('previous')!=tag.get('previous') or report.get('merged')!=session.motion
            or report.get('source')!=link.sha(session.folder/'summary.json')):
        raise ValueError('비교 보고서가 현재 v5나 주행 회차와 다릅니다.')
    if 'layout' in tag:
        basis=report.get('fold_basis',{})
        archived=report.get('archived_folds')
        if (not isinstance(basis,dict) or tag.get('basis')!=basis.get('method')
                or (archived is True and (basis.get('method')!='archived' or
                    not link.SHA.fullmatch(str(basis.get('sha256')))))
                or (archived is False and basis!=balance_views.provenance())
                or type(archived)!=bool):
            raise ValueError('주행 분리 검증의 입력 기준을 확인하세요.')
    return link.plain(folder/HTML)


def _put(data,path):
    path=link.plain(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if link.sha(path)!=link.sha(data):
            raise ValueError(f'기존 {path.name} 파일을 보존합니다. 내용이 다릅니다.')
        return
    os.rename(data,path)


def _same(session,expected):
    current=link.source(session.folder)
    if (session.weights!=current.weights or current.parent!=session.parent
            or link.sha(session.motion_folder/POINTER)!=expected
            or session.info!=current.info):
        raise ValueError('학습 중 회차나 v5가 변경되어 새 모델을 활성화하지 않았습니다.')


def _switch(session,receipt,check,expected,verify):
    """Compare just before replace and roll back only a pointer we still own."""
    root=session.motion_folder
    live=link.plain(root/POINTER)
    with tempfile.TemporaryDirectory(prefix='.current-',dir=root) as t:
        new=Path(t)/'new.json'
        old=Path(t)/'last.json'
        new.write_bytes(receipt)
        tag=link.doc(new)
        link.checked(model_file(session,tag['sha256']),tag)
        digest=link.sha(new)
        shutil.copyfile(live,old)
        if link.sha(old)!=expected:
            raise ValueError('현재 모델의 완료 기록이 바뀌었습니다.')
        check()
        _same(session,expected)
        os.replace(new,live)
        try:
            current=link.source(session.folder)
            if current.motion!=tag['sha256'] or link.sha(live)!=digest:
                raise ValueError('새 v5 경로를 확인하지 못했습니다.')
            verify(current)
        except BaseException:
            if link.sha(live)==digest:
                os.replace(old,live)
            raise
    return current


def needs_recheck(session):
    """Only old, substitute-road folds need a new comparison."""
    tag=session.weights.get('v5',{}).get('balance',{})
    if tag.get('format')!=REV or 'layout' in tag or not tag.get('validation'):
        return False
    # A quick check for the UI. ready() verifies the full manifest before work.
    report=link.doc(session.output/SUMMARY,32<<20)
    return report.get('archived_folds') is False and 'fold_basis' not in report


def original(session):
    tag=session.weights['v5']['balance']
    backup=checkpoint(session,tag['previous'])
    old=link.doc(backup)
    if (link.sha(backup)!=tag['backup'] or old.get('sha256')!=tag['previous']
            or old.get('format')!=5 or old.get('parent_sha256')!=session.parent
            or old.get('result')!=session.folder.name or 'balance' in old
            or old.get('manual')!=session.info['samples'] or old.get('turns')!=session.info['turns']):
        raise ValueError('이전 v5 복구 기록을 확인하세요.')
    link.checked(model_file(session,old['sha256']),old)
    return replace(session,weights=dict(session.weights,v5=old))


def _check_repeat(active,prior,report,digest):
    ready(active)
    old=link.doc(active.output/SUMMARY,32<<20)
    if (not needs_recheck(active) or original(active)!=prior or digest!=active.motion
            or report.get('fold_basis')!=balance_views.provenance() or report.get('archived_folds') is not False
            or any(old.get(k)!=report.get(k) for k in ('source','session','parent','previous','merged',
                'config','library','holdout','manual','paired','weight','fold_counts','original_frames'))):
        raise ValueError('기존 v5 또는 평가 자료가 달라 검증 결과를 교체하지 않았습니다.')
    # No second calibration of the active network. The full-data output must
    # have reproduced the exact file that was selected when the job began.
    return active.weights['v5']['balance']['backup']


def publish(session,stage,report,expected,check,*,current=None):
    import balance_report
    previous=session.weights['v5']
    if 'balance' in previous:
        raise ValueError('같은 라이브러리를 중복 적용할 수 없습니다.')
    selected=session if current is None else current
    _same(selected,expected)
    digest=report['merged']
    prior_hash=expected if current is None else _check_repeat(current,session,report,digest)
    if digest==session.motion or link.sha(stage/'model.npz')!=digest:
        raise ValueError('학습 결과 가중치를 확인하세요.')
    (stage/SUMMARY).write_bytes(lib.encoded(report))
    balance_report.render(stage,report)
    tag=dict(format=REV,previous=session.motion,data=store.VERSION,backup=prior_hash,
             train=store.design('train'),hold=store.design('hold'),library=report['library']['sha256'],
             courses=report['library']['courses'],frames=report['library']['frames'],
             validation=link.sha(stage/'folds'/'목록.json'),
             files={k:link.sha(stage/k) for k in (HTML,CSV,SUMMARY)})
    if 'fold_basis' in report:
        tag['layout']=link.FOLD_LAYOUT
        tag['basis']=report['fold_basis']['method']
    created=selected.weights['v5']['created'] if current is not None else datetime.now().isoformat()
    record=dict(previous,sha256=digest,created=created,bytes=(stage/'model.npz').stat().st_size,
                views=previous['views']+tag['frames'],balance=tag)
    future=replace(session,weights=dict(session.weights,v5=record))
    check()
    # Install the content-addressed assets first. The current pointer changes last.
    backup=stage/'backup.json'
    shutil.copyfile(link.plain(session.motion_folder/POINTER),backup)
    if link.sha(backup)!=expected:
        raise ValueError('원본 v5 기록이 변경됐습니다.')
    if current is not None:
        # Keep the previous pointer and its old reports. The existing backup
        # remains the exact unmerged v5 for the normal restore command.
        _put(backup,link.plain(session.motion_folder/'이전-v5'/('report-'+expected+'.json')))
        if link.sha(checkpoint(session,session.motion))!=prior_hash:
            raise ValueError('이전 v5 기록이 변경됐습니다.')
    else:
        _put(backup,checkpoint(session,session.motion))
    _put(stage/'model.npz',model_file(session,digest))
    for file in sorted((stage/'folds').iterdir()):
        _put(file,review.validation_dir(future)/file.name)
    for name in (CSV,HTML,SUMMARY):
        _put(stage/name,future.output/name)
    ready(future)
    current=_switch(selected,lib.encoded(record),check,expected,ready)
    return current,current.output/HTML


def restore(session,check=lambda:None):
    tag=session.weights.get('v5',{}).get('balance',{})
    if tag.get('format')!=REV:
        raise ValueError('복구 가능한 v5 균형 학습 기록이 없습니다.')
    backup=checkpoint(session,tag['previous'])
    original(session)
    before=link.sha(session.motion_folder/POINTER)
    current=_switch(session,backup.read_bytes(),check,before,
                    lambda c:tm.load(tm.FUSION,model_file(c,c.motion)))
    return current,model_file(current,current.motion)
