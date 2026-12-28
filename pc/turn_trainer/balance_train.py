"""Local PC job. Reuse the verified v5 and extend it exactly once per training run."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import tempfile

import numpy as np

import balance_fit as fit
import balance_publish as publish
import balance_roads as layout
import balance_scores as scores
import balance_store as store
import balance_targets as targets
import balance_views
import course_learning as library
import simulation_link as link
import simulation_review as review
import turn_models as tm
import turn_motion
import turn_path


def available(root):
    return all((store.location(root,b)/store.INDEX).is_file() for b in ('train','hold'))


def resources(session,sim,check,emit):
    """Two disjoint manifests. The development bank is not shipped or needed."""
    for key,start,span,title in (('train',0,85,'학습 도로'),('hold',85,15,'평가 전용 도로')):
        check()
        def progress(n,total):
            emit(1+round(36*(start+span*n/total)/100),f'전방·광각 {title}  {n:,} / {total:,}개')
        store.prepare(session.root,key,sim,check,progress)


def _priors(session,core):
    if session.motion:
        prior=tm.load(tm.FUSION,publish.model_file(session,session.motion))
        fit.base(prior)
        return prior,review.validation_files(session,core)
    raise ValueError('수동 회전 v5 학습을 먼저 완료하세요.')


def _fold(train,views,check):
    """Cold start for future runs without archived, excluded-drive v5 files.

    Both sides receive the same auxiliary path fitted on the fixed synthetic
    intersections of the base simulator. The 120/1200 road comparisons remain
    separate. The scored drive, full path, memory and encoder cannot enter here.
    """
    all_rows=np.ones(len(train['id']),bool)
    q=tm.fit_fusion(train,all_rows,turn_motion.PROPOSAL,check)[tm.FUSION]
    direct=turn_path.train(q,train,views,check)
    return dict(q,path=direct,motion=turn_motion.train(train,check))


def _features(rows):
    label=targets.labels(rows)
    return targets.Weights(rows['id'],label)


def _summary(rows,info):
    return dict(courses=len(info['records']),frames=len(rows['id']),sha256=info['sha256'],
                design=info['design'],counts=_features(rows).info())


def _variants(prior,train,sim,limit,extra,recipe,check,notice):
    """A nested 120-road study, a natural-frequency control and the merged v5."""
    notice(0,'원래 v5와 주행 분리 예측')
    ctrl=fit.Domain(prior,train,fit.before(prior,train,True,check),check)
    pair=fit.before(prior,sim,False,check)
    notice(.4,'같은 가중치에서 120코스 비교 학습')
    first=fit.subset(sim,slice(limit))
    small=fit.Domain(prior,first,tuple(q[:limit] for q in pair),check)
    old=fit.update(prior,small,ctrl,recipe,check=check,extra=extra['small'])
    del small
    notice(.5,'1,200코스의 경로와 핸들각 오차 계산')
    full=fit.Domain(prior,sim,pair,check)
    notice(.6,'1,200코스 원래 분포 학습')
    expanded=fit.update(prior,full,ctrl,recipe,balanced=False,check=check,extra=extra['expanded'])
    notice(.78,'부족·과다 비중을 맞춰 기존 v5 갱신')
    merged=fit.update(prior,full,ctrl,recipe,check=check,extra=extra['merged'])
    return dict(previous=prior,small=old,expanded=expanded,merged=merged)


def _extra(sim,limit,recipe,check):
    """One compression per bank, independent of all manual folds."""
    out={}
    for name in ('small','expanded','merged'):
        check()
        rows=fit.subset(sim,slice(limit)) if name=='small' else sim
        weights=targets.Weights(rows['id'],targets.labels(rows),balanced=name!='expanded')
        out[name]=fit.compress(rows,weights,recipe)
    return out


def _record(scoreset,predicted,check):
    return dict(scores=scores.evaluate(scoreset,predicted,check),
                proposals=scores.proposals(scoreset,predicted,check))


def _matrix(n):
    return {k:dict(solo=np.full((n,6,2),np.nan),joint=np.full((n,6,2),np.nan),
                   wheel=np.full((n,6),np.nan)) for k in scores.NAMES if k!='comma'}


def preflight(session,check):
    """Check the prior and paired drives before starting an expensive render."""
    rows,main,missing=store.manual(session,check)
    core=fit.subset(rows,slice(main))
    good=np.isfinite(core['paired']).all((1,2))
    groups=tm.groups(core['route'])
    if len(np.unique(core['route'][good]))<3 or any(
            len(np.unique(core['route'][good&~test]))<2 for test in groups):
        raise ValueError('시각이 맞는 수동 회전이 서로 다른 주행 3건 이상 필요합니다.')
    prior,files=_priors(session,core)
    if not files:
        balance_views.check_recipe(session.weights['v5'])
    return rows,main,missing,core,good,groups,prior,files


def train(session,stage,check,emit,inputs=None):
    """The held-out road bank is not read here, including during reweighting."""
    rows,main,missing,core,good,groups,prior,files=inputs or preflight(session,check)
    if not files:
        emit(37,'기준 시뮬레이터의 19개 학습 교차로 확인')
        views=balance_views.load(check)
    sim,info=store.dataset(session.root,'train',check,
                         lambda f:emit(37+int(3*f),'학습 자료 대조  %.0f%%'%(f*100)))
    initial=len(store.run.courses('train'))
    if layout.roads()[:initial]!=tuple(store.run.courses('train')):
        raise ValueError('기존 120코스와 새 학습 목록이 다릅니다.')
    limit=sum(r['n'] for r in info['records'][:initial])
    recipe=fit.Recipe()
    emit(41,'주행별 비중과 부족·과다 학습량 확인')
    extra=_extra(sim,limit,recipe,check)
    folds=stage/'folds'
    folds.mkdir()
    receipt=dict(session=session.folder.name,source=link.sha(session.folder/'summary.json'),
                 base=session.parent,folds={})
    labels=_matrix(len(rows['id']))
    split=np.zeros(len(rows['id']),int)
    log=dict(source=receipt['source'],parent=session.parent,session=session.folder.name,
             previous=session.motion,config=asdict(recipe),library=_summary(sim,info),
             original_roads=initial,original_frames=limit,manual=main,missing=missing,
             paired=int(good.sum()),weight=_features(fit.subset(core,good)).info(),
             archived_folds=bool(files),fold_counts=[],format=publish.REV,
             fold_basis=dict(method='archived',sha256=link.sha(review.validation_dir(session)/'목록.json'))
                        if files else balance_views.provenance())
    count=len(groups)+1
    for i,mask in enumerate([*groups,None],1):
        check()
        def notice(f,msg):
            name=f'검증 {i}/{len(groups)}' if mask is not None else '전체 학습'
            emit(42+int(47*(i-1+f)/count),name+' · '+msg)
        if mask is None:
            train_rows=fit.subset(core,good)
            ref=prior
            trial=fit.subset(train_rows,slice(0,48))
            dest=stage/'model.npz'
        else:
            held=np.isin(rows['route'],core['route'][mask])
            if (split[held].any() or not np.array_equal(held[:main],mask)
                    or set(rows['route'][held])&set(core['route'][~mask])):
                raise ValueError('주행 분리 실패')
            split[held]=i
            train_rows=fit.subset(core,good&~mask)
            trial=fit.subset(rows,held)
            notice(0,'검증 주행이 빠진 원본 확인')
            if files:
                ref=tm.load(tm.FUSION,files[i])
            else:
                ref=_fold(fit.subset(core,~mask),views,check)
            dest=folds/f'group-{i}.npz'
        models=_variants(ref,train_rows,sim,limit,extra,recipe,check,notice)
        notice(.92,'v5 저장 형식과 다시 연 예측 확인')
        digest=publish.save_model(dest,models['merged'],trial)
        models['merged']=tm.load(tm.FUSION,dest)
        if mask is None:
            log.update(merged=digest,bytes=dest.stat().st_size,
                       original_bytes=session.weights['v5']['bytes'])
            receipt['model']=digest
        else:
            rec=dict(excluded=sorted(set(core['route'][mask].tolist())),
                     train=sorted(set(core['route'][~mask].tolist())),n=int(mask.sum()),
                     training=int((good&~mask).sum()),sha256=digest)
            receipt['folds'][str(i)]=rec
            log['fold_counts'].append(_features(train_rows).info())
            for label,model in models.items():
                for name,values in scores.predict(model,trial,check).items():
                    labels[label][name][held]=values
    if not split.all():
        raise ValueError('분리 검증에서 누락된 주행이 있습니다.')
    (folds/'목록.json').write_bytes(library.encoded(receipt))
    emit(89,'수동 회전과 진입·복귀의 같은 시점 비교')
    log['recorded']=_record(rows,labels,check)
    return models,log


def evaluate(session,models,report,check,emit):
    if not report.get('merged'):
        raise ValueError('가중치를 먼저 확정하세요.')
    emit(90,'학습에 사용하지 않은 144개 도로 대조')
    held,info=store.dataset(session.root,'hold',check)
    if (set(c.radius for c in layout.roads())&set(c.radius for c in layout.roads('hold'))
            or report['library']['sha256']==info['sha256']):
        raise ValueError('학습과 평가용 도로가 겹칩니다.')
    report['holdout']=_summary(held,info)
    pred={}
    for j,(name,net) in enumerate(models.items()):
        emit(91+j,'평가 전용 도로 · '+scores.NAMES[name])
        pred[name]=scores.predict(net,held,check)
    emit(96,'같은 이동거리, 핸들각, 비교 경로 보정 대조')
    report['virtual']=_record(held,pred,check)


def run(session,sim,check,emit):
    if not session.motion:
        raise ValueError('수동 회전 v5가 필요합니다.')
    current=None
    if session.weights['v5'].get('balance'):
        target=publish.ready(session)
        if not publish.needs_recheck(session):
            return session,target
        current=session
        session=publish.original(current)
        emit(1,'선택한 가중치를 유지하고 최초 v5에서 검증 다시 계산')
    else:
        emit(1,'기존 v5와 동기화된 수동 회전 확인')
    expected=link.sha(session.motion_folder/publish.POINTER)
    inputs=preflight(session,check)
    resources(session,sim,check,emit)
    with tempfile.TemporaryDirectory(prefix='.balance-',dir=session.motion_folder) as tmp:
        stage=Path(tmp)
        models,report=train(session,stage,check,emit,inputs)
        evaluate(session,models,report,check,emit)
        check()
        emit(99,'기존 파일과 재현한 v5 대조' if current else '이전 v5 보관 및 새 PC 기본 모델 확인')
        return publish.publish(session,stage,report,expected,check,current=current)
