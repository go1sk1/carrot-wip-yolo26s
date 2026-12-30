"""PC-only recording comparison, with the same ignition holdouts as fusion."""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

import hybrid_fit as fit
import road_metrics as road
import turn_models as models
import turn_review as review
from trajectory import TIMES

INPUTS = fit.INPUTS
LABELS = {'main':'기본 표본','before':'진입 전 추가','exit':'회전 후 추가'}


def eligible(row):
    # The forecast exists only once modelV2 has been published. Freeze vehicle
    # and image features at exposure and verify both time bases separately.
    t,ref,pub = (row.get(k) for k in ('stamp_ns','model_ns','published_ns'))
    return bool(row.get('hybrid') is True and row.get('manual') is True
                and t and ref and pub and abs(ref-t)<=20_000_000
                and 0<=pub-t<=200_000_000 and 0<=pub-ref<=200_000_000
                and all(k in row and np.isfinite(row[k]).all() for k in INPUTS)
                and 'wheel_deg' in row and np.isfinite(row['wheel_deg']).all())


def _select(samples,extended):
    source = {}
    folds = {}
    for s in samples:
        tag = (s['key'],s['route'])
        if source.setdefault(tag,s['fold'])!=s['fold'] or folds.setdefault(s['route'],s['fold'])!=s['fold']:
            raise ValueError('한 주행이 여러 검증 그룹에 있습니다.')
    rows,seen = [],set()
    for group,is_extra in ((samples,False),(extended,True)):
        for s in group:
            tag = (s['key'],s['route'])
            if tag not in source or not source[tag] or not eligible(s):
                continue
            token = (s['route'],s['stamp_ns'])
            if token in seen:
                continue
            seen.add(token)
            rows.append(dict(s,fold=source[tag],phase=s['phase'] if is_extra else 'main'))
    return rows


def _fold_angles(net,held,selected):
    """Replay the original validation batch, then the extra exposures.

    Different float32 matrix kernels can be chosen for a different number
    of rows. Match the original order and size even when some frames are
    ineligible for the hybrid comparison. Keep the angle check unchanged.
    """
    def infer(batch):
        blind={k:np.stack([s[k] for s in batch]) for k in ('x','scene','turn_context','origin')}
        _,wheel=models.predict(models.FUSION,net,blind)
        if wheel is None or wheel.shape!=(len(batch),6) or not np.isfinite(wheel).all():
            raise ValueError('분리 검증용 핸들각 누락')
        return wheel

    def identity(row):
        return row['route'],row['key'],row['stamp_ns'],row['frame']

    answer=np.empty((len(selected),6))
    main=[i for i,s in enumerate(selected) if s['phase']=='main']
    if main:
        batch=infer(held)
        lookup={identity(s):i for i,s in enumerate(held)}
        if len(lookup)!=len(held):
            raise ValueError('분리 검증용 기본 시점 중복')
        for i in main:
            s=selected[i]
            j=lookup.get(identity(s))
            if j is None or any(not np.array_equal(s[k],held[j][k])
                                for k in ('x','scene','turn_context','origin')):
                raise ValueError('기본 검증 시점과 입력이 다릅니다.')
            answer[i]=batch[j]
    extra=[i for i,s in enumerate(selected) if s['phase']!='main']
    if extra:
        answer[extra]=infer([selected[i] for i in extra])
    return answer


def _estimate(out,rows,replay,check,*,samples=None):
    ids = np.array([r['key'] for r in rows])
    drives = np.array([r['route'] for r in rows])
    fold = np.array([r['fold'] for r in rows])
    features = {k:np.stack([r[k] for r in rows]) for k in INPUTS}
    truth = np.stack([r['wheel_deg'] for r in rows])
    original = samples if samples is not None else [r for r in rows if r['phase']=='main']
    paired = np.full_like(truth,np.nan,dtype=float)
    independent = paired.copy()
    groups = []
    def subset(mask):
        return {k:v[mask] for k,v in features.items()}
    for j in np.unique(fold):
        check()
        test = fold==j
        train = ~test
        if not train.any() or j not in replay or set(drives[test]) & set(drives[train]):
            raise ValueError('기본 모델과 주행 분리가 일치하지 않습니다.')
        bank = fit.train(subset(train),truth[train],ids[train])
        view = subset(test)
        held = [s for s in original if s['fold']==j]
        wheel = _fold_angles(replay[j],held,[rows[i] for i in np.flatnonzero(test)])
        independent[test] = wheel
        paired[test] = fit.predict(bank,view,wheel)
        groups.append(dict(fold=int(j),train=int(train.sum()),test=int(test.sum()),
                           train_drives=len(set(drives[train])),test_drives=len(set(drives[test]))))
    for row,wheel in zip(rows,independent):
        if row['phase']=='main' and not np.allclose(wheel,row['wheel_predictions']['fusion']):
            raise ValueError('기존 결합 모델의 분리 검증값 불일치')
    # Evaluate held-out estimates separately. Never replace them with the
    # all-data fit during export or when opening a historical report.
    check()
    final = fit.train(features,truth,ids)
    path = out/fit.FILE
    fit.save(path,final)
    loaded = fit.load(path)
    if any(not np.array_equal(loaded[k],v) for k,v in final.items()):
        raise ValueError('수동 운전 차이 모델 재검증 실패')
    probe = slice(0,128)
    if not np.allclose(fit.predict(final,subset(probe),independent[probe]),
                       fit.predict(loaded,subset(probe),independent[probe])):
        raise ValueError('수동 운전 차이 모델 재현 실패')
    model = dict(file=fit.FILE,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                 schema=fit.SCHEMA,examples=len(ids),centres=len(loaded['key']),folds=groups)
    return independent,paired,model


def _decision(row,independent,paired):
    return fit.compare_gap(row['hybrid'],row['manual'],row['fold'],row['x'],row['scene'],
                           row['turn_context'],row['comma_deg'],independent,paired)


def _evaluate(rows,independent,paired):
    base = np.stack([r['comma_deg'] for r in rows])
    hypothetical = base.copy()
    decisions = [_decision(*args) for args in zip(rows,independent,paired)]
    changed = np.array([d['status']==review.CANDIDATE for d in decisions])
    for i in np.flatnonzero(changed):
        hypothetical[i,:2] += decisions[i]['addition']
    # Only here, after all decisions are frozen, compare to future manual CAN.
    truth = np.stack([r['wheel_deg'] for r in rows])
    lock = -np.array([r['x'][10] for r in rows],float)
    side = np.sign(lock)[:,None]
    large = review.GAP_DEG
    shortage = ((abs(lock)>=large) & (side*base[:,:2]>=large).all(1)
                & (side*(truth-base)[:,:2]>=large).all(1))
    improvement = abs(base[:,:2]-truth[:,:2])-abs(hypothetical[:,:2]-truth[:,:2])
    status = np.array([d['status'] for d in decisions])
    peak = np.array([abs(r['turn_context'][2]) for r in rows])
    previous = -np.array([r['x'][2] for r in rows])
    release = (abs(lock)>=15.) & (peak-abs(lock)>=10.) & (np.sign(lock)*(lock-previous)<=-5.)
    ids = np.array([r['key'] for r in rows])
    phases = np.array([r['phase'] for r in rows])
    offsets = np.array([r.get('offset',0.) for r in rows])
    main = phases=='main'
    direction = np.array([r.get('side','') for r in rows])
    extended = phases=='before'
    lead = [extended & (offsets==-float(t)) for t in (1,2,3)]
    common = np.isin(ids,list(set.intersection(*(set(ids[m]) for m in lead))))
    values = dict(comma=base,independent=independent,paired=paired,added=hypothetical)

    def score(mask):
        count = int(mask.sum())
        candidates = changed & mask
        result = dict(n=count,turns=len(set(ids[mask])),changed=int(candidates.sum()),
                      confirmed=int((candidates & shortage).sum()),shortage=int((shortage & mask).sum()),
                      improved=int((candidates & (improvement>0).all(1)).sum()),
                      worse=int((candidates & (improvement<0).any(1)).sum()),
                      kept=int(((status==review.KEEP) & mask).sum()),
                      unknown=int(((status==review.UNKNOWN) & mask).sum()))
        result['withheld'] = dict(Counter(decisions[i]['reason']
                                  for i in np.flatnonzero(mask & shortage & ~changed)))
        if count:
            weight = models._weights(ids[mask])
            result['mae'] = {k:(weight @ abs(truth[mask]-v[mask])).round(4).tolist()
                             for k,v in values.items()}
            result['direction'] = {k:road.directions(truth,v,mask) for k,v in values.items()}
        return result

    masks = dict(main=main,left=main & (direction=='좌회전'),right=main & (direction=='우회전'),
                 entry=main & np.array([r['sec']<0 for r in rows]),
                 release=main & release,changed=main & changed,before=extended,
                 exit=phases=='exit',early1=lead[0]&common,early2=lead[1]&common,early3=lead[2]&common)
    summary = {k:score(m) for k,m in masks.items()}
    for i,(row,d) in enumerate(zip(rows,decisions)):
        row.update(decision=d,shortage=bool(shortage[i]),release=bool(release[i]),
                   values={k:v[i] for k,v in values.items()})
    return summary


def _report(out,info,result,rows):
    ids = {r['key']:r['id'] for r in info['records']}
    r2 = lambda n:round(float(n),3)
    data = []
    with (out/'보정비교.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['회전 번호','광각 프레임','검증 그룹','구간','기준 초','실제 시점 초','진입 기준 초',
                         '촬영 ns','발표 지연 ms','속도 km/h','입력 직전 핸들 °','복귀 관측','예측 시간 초',
                         '수동 실측 °','콤마 환산 °','독립 결합 °','운전자 추정 °','가상 추가 °','가상 합계 °',
                         '판정','사유','두 시점 모두 실측 부족','부호'])
        for row in rows:
            d = row['decision']
            v = row['values']
            p = row['phase']
            lag = r2((row['published_ns']-row['stamp_ns'])/1.e6)
            head = [ids[row['key']],row['frame'],row['fold'],LABELS[p],row.get('offset',''),
                    row.get('relative',row['sec']),row['sec'],row['stamp_ns'],lag,row['kph'],
                    r2(-row['x'][10]),row['release']]
            for j,h in enumerate(TIMES):
                writer.writerow(head+[h,r2(row['wheel_deg'][j]),r2(v['comma'][j]),r2(v['independent'][j]),
                    r2(v['paired'][j]),r2(v['added'][j]-v['comma'][j]) if j<2 else '',
                    r2(v['added'][j]) if j<2 else '',d['status'],d['reason'],row['shortage'],'좌 + / 우 −'])
            data.append(dict(id=head[0],frame=head[1],phase=p,sec=row['sec'],fold=row['fold'],speed=row['kph'],
                             now=head[10],lag=lag,release=row['release'],status=d['status'],reason=d['reason'],
                             shortage=row['shortage'],truth=row['wheel_deg'].tolist(),
                             **{k:a.tolist() for k,a in v.items()}))
    template = Path(__file__).with_name('hybrid.html').read_text(encoding='utf-8')
    payload = dict(version=info['version'],when=info['when'],report=result,frames=data)
    encoded = json.dumps(payload,allow_nan=False,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    (out/'보정비교.html').write_text(template.replace('/*DATA*/',encoded),encoding='utf-8')


def run(out,info,samples,extended,replay,check):
    result = dict(ready=False,control=False,scope='offline_only',base='carrot-wip-hybrid',
                  reference='modelV2 equivalent, available after publication',horizons=[.5,1.],
                  gap_deg=review.GAP_DEG,share=fit.SHARE,cap_deg=fit.MAX_ADDITION)
    if not info.get('folds') or not info.get('steering_truth') or not replay:
        return dict(result,reason='수동 운전이 확인된 별도 주행이 두 개 이상 필요합니다.')
    rows = _select(samples,extended)
    if len({r['fold'] for r in rows if r['phase']=='main'})<2:
        return dict(result,reason='기본 브랜치와 동시 기록을 확인할 수 있는 검증 그룹이 부족합니다.')
    independent,paired,model = _estimate(out,rows,replay,check,samples=samples)
    summary = _evaluate(rows,independent,paired)
    lag = [(r['published_ns']-r['stamp_ns'])/1.e6 for r in rows]
    result.update(ready=True,model=model,groups=summary,extra_available=len(extended),
                  extra_omitted=len(extended)-summary['before']['n']-summary['exit']['n'],
                  omitted=len(samples)-summary['main']['n'],lag_ms=[round(min(lag),3),round(max(lag),3)],
                  reasons=dict(Counter(r['decision']['reason'] for r in rows if r['phase']=='main')))
    _report(out,info,result,rows)
    return result
