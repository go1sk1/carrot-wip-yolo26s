"""Repeated on-policy imitation in the isolated Turn Lab. No network, device or scheduler."""
from __future__ import annotations

from dataclasses import asdict
import math
import time

import numpy as np

import k5_control
import loop_field_fit
import loop_data as data
import loop_fit as fit
import loop_pool
import loop_road as road
import loop_stats as stats
import loop_store as store
import loop_transfer_run as transfer

VERSION='1.1'
BATCH=12
SELECT=24
AUDIT=36


def summary(rows):
    result=dict(n=len(rows))
    for key in ('success','body_ok','finish','saturation','departed','frames','interventions'):
        result[key]=sum(int(r[key]) for r in rows)
    for key in ('score','mean','peak','change'):
        result[key]=round(float(np.mean([r[key] for r in rows])),6)
    result['left']=sum(int(r['success']) for r in rows if r['side']==1)
    result['right']=result['success']-result['left']
    result['left_n']=sum(r['side']==1 for r in rows)
    if rows and rows[0].get('controller'):
        if not all(r.get('controller')==k5_control.MODEL and r['delay_ms']==road.DELAY_MS for r in rows):
            raise ValueError('조향 제어 비교 조건이 다릅니다.')
        result.update(controller=k5_control.MODEL,delay_ms=road.DELAY_MS)
        for k in ('ticks','full','slew','cut','extrapolated','matched_ticks','changed_ticks',
                  'probes','reachable','improved','relabeled','gain_mm'):
            if k in rows[0]:
                result[k]=sum(r[k] for r in rows)
        for k in ('torque_change','peak_rate'):
            result[k]=round(float(np.mean([r[k] for r in rows])),6)
        result['p95']=round(float(np.percentile([r['mean'] for r in rows],95)),6)
        slow=[r['mean'] for r in rows if r['speed_kph']<25.2]
        result['slow_n']=len(slow)
        result['slow']=round(float(np.mean(slow)),6) if slow else None
    return result


def qualify(a,b,drift):
    return (a['n']==b['n'] and b['n']>=SELECT and drift['peak']<=.05 and drift['one']<=.001
            and b['success']>=a['success'] and b['body_ok']>=a['body_ok']
            and b['saturation']<=a['saturation']+1 and b['departed']<=a['departed']
            and b['left']>=a['left']-1 and b['right']>=a['right']-1
            and b['score']<a['score']*.975 and b['mean']<a['mean'])


def eligible(kind,start,count,signal,net,other=None,hard=None,rate=0.,delay_ms=0,controlled=False):
    # Every rejected design is counted and never fitted. Preserve seed order across restarts.
    pool=signal.pool
    pool.adjust()
    index=start
    accepted=0
    while accepted<count:
        signal.check()
        group=[]
        for _ in range(min(pool.width,count-accepted)):
            parent=None
            if hard and (index-start)%4 in (0,1):
                wanted=1 if index%2==0 else -1
                matches=[r for r in hard if r['sign']==wanted]
                if matches:
                    parent=matches[(index//4)%len(matches)]
            c=road.design(kind,index,parent)
            index+=1
            group.append((c,index,parent is not None))
        if index-start>count*8:
            raise ValueError('계속해서 기준 차량이 통과하지 못했습니다.')
        c=group[0][0]
        label={'learn':'가상 주행','select':'후보 선발','audit':'독립 평가'}[kind]
        if controlled or kind=='learn':
            label+=' · K5 100Hz'
        if delay_ms or kind=='learn':
            label+=f' · {delay_ms or road.DELAY_MS}ms'
        prefix=f"{signal.run['cycle']+1:,}회차  ·  " if kind=='learn' else ''
        signal.report(label,f'{prefix}{accepted+1} / {count}  ·  {c.side}  {c.kph} km/h',force=False)
        values=pool.group([v[0] for v in group],net,other,rate,delay_ms,controlled)
        for (c,end,mutated),result in zip(group,values):
            if result is not None:
                accepted+=1
                yield c,result,end,mutated


def learn(state,model,signal):
    cycle=state['cycle']+1
    rate=max(.018,.35*math.exp(-cycle/10.))
    entries=[]
    rows=[]
    difficult=[]
    retry=0
    start=state['road']
    for c,(score,part),end,mutated in eligible('learn',start,BATCH,signal,model,hard=state['hard'],rate=rate):
        entries.extend(part)
        rows.append(score)
        retry+=int(mutated)
        if not score['body_ok'] or score['interventions']>len(part)*.2:
            difficult.append((score['score'],asdict(c)))
    hard=[c for _,c in sorted(difficult,reverse=True,key=lambda x:x[0])[:6]]
    batch=road.as_arrays(entries)
    result=summary(rows)
    result.update(retry=retry,discarded=end-start-len(rows),first=start,next=end,parallel=signal.parallel,
                  observed=len(entries),teacher_rate=rate,road_scores=rows)
    return batch,result,hard


def compare(kind,start,n,baseline,candidate,signal,*,delay_ms=0,controlled=False):
    base=[]
    test=[]
    trace={}
    for c,(old,new,ta,tb),end,_ in eligible(kind,start,n,signal,baseline,candidate,delay_ms=delay_ms,controlled=controlled):
        if (controlled or not delay_ms) and (not trace or abs(old['score']-new['score'])>trace['delta']):
            route=road.W.Route(c)
            pts=route.point(np.linspace(-c.kph/3.6-1.,c.length+c.kph*.85,180))
            trace=dict(case=asdict(c),delta=abs(old['score']-new['score']),
                       path=pts.round(4).tolist(),base=ta,candidate=tb)
        base.append(old)
        test.append(new)
    a,b=summary(base),summary(test)
    return dict(old=a,new=b,wins=sum(y['success'] and not x['success'] for x,y in zip(base,test)),
                losses=sum(x['success'] and not y['success'] for x,y in zip(base,test)),
                first=start,next=end,excluded=end-start-n,base=base,test=test),trace


def delayed_comparison(kind,reference,baseline,candidate,signal):
    """Repeat precisely these preflight-accepted roads. Never draw another bank."""
    ms=road.DELAY_MS
    check,_=compare(kind,reference['first'],reference['old']['n'],baseline,candidate,signal,delay_ms=ms)
    if (check['next']!=reference['next'] or check['excluded']!=reference['excluded']
            or any([(q['name'],q['side']) for q in check[key]]!=[(q['name'],q['side']) for q in reference[key]]
                   for key in ('base','test'))
            or any(q['delay_ms']!=ms for key in ('base','test') for q in check[key])):
        raise ValueError('계산 대기 비교에서 코스 순서 또는 시간이 달라졌습니다.')
    for key in ('base','test'):
        # Only the DB retains per-course results. The first run remains the
        # source of names, counts, qualification inputs and displayed traces.
        for row,repeated in zip(reference[key],check[key],strict=True):
            row['delayed']=repeated
    return dict(strip(check),ms=ms)


def declines(check):
    """An additional veto only. Never relax the existing no-delay test."""
    a,b=check['old'],check['new']
    if (a['n']!=b['n'] or b['n']<SELECT or check['ms']!=road.DELAY_MS
            or a['left_n']!=b['left_n']):
        raise ValueError('계산 대기 시의 비교 대상을 확인하세요.')
    return ([k for k in ('success','body_ok','left','right') if b[k]<a[k]]+
            [k for k in ('saturation','departed','score','mean') if b[k]>a[k]])


def steering_comparison(kind,reference,baseline,candidate,signal):
    """A separate controller test on the identical cases with no teacher."""
    result,trace=compare(kind,reference['first'],reference['old']['n'],baseline,candidate,signal,
                         delay_ms=road.DELAY_MS,controlled=True)
    if (result['next']!=reference['next'] or result['excluded']!=reference['excluded']
            or any([(q['name'],q['side']) for q in result[key]]!=[(q['name'],q['side']) for q in reference[key]]
                   for key in ('base','test'))):
        raise ValueError('조향 재검증의 코스가 다릅니다.')
    changed=moved=0
    for key in ('base','test'):
        for row,repeat in zip(reference[key],result[key],strict=True):
            if (repeat['controller']!=k5_control.MODEL or repeat['interventions']
                    or repeat['delay_ms']!=road.DELAY_MS):
                raise ValueError('조향 비교 조건을 확인하세요.')
            row['steering']=repeat
            if key=='test' and repeat['changed_ticks']:
                changed+=1
                moved+=int(repeat['wheel_delta']>=.1)
    return dict(strip(result),ms=road.DELAY_MS,changed_roads=changed,moved_roads=moved),trace


def steering_veto(result):
    """No credit for more torque. Require useful tracking after the limits."""
    a,b=result['old'],result['new']
    if (a['controller']!=k5_control.MODEL or b['controller']!=k5_control.MODEL
            or not 0<=b['changed_ticks']<=b['matched_ticks']<=min(a['ticks'],b['ticks'])
            or a['slow_n']!=b['slow_n'] or not 0<=result['moved_roads']<=result['changed_roads']<=b['n']
            or a['ticks']<=0 or b['ticks']<=0):
        raise ValueError('제한 후 토크 비교가 누락됐습니다.')
    reasons=declines(result)
    if result['moved_roads']<2 or not b['changed_ticks']:
        reasons.append('unreachable')
    if b['finish']<a['finish']:
        reasons.append('finish')
    if a['mean']-b['mean']<max(.005,.005*a['mean']):
        reasons.append('tracking')
    if a['slow_n'] and b['slow']>a['slow']:
        reasons.append('slow')
    if b['p95']>a['p95']:
        reasons.append('tail')
    for key in ('full','slew','cut'):
        if b[key]/b['ticks']>a[key]/a['ticks']+.01:
            reasons.append(key)
    return reasons


def replay(parts):
    if not parts:
        return None
    return {k:np.concatenate([d[k] for d in parts])[-fit.REPLAY:] for k in fit.FIELDS}


def initialize(db,info,base,bank,signal):
    t=time.time()
    signal.report('초기 학습','훈련용 120개 코스와 기존 v5를 연결하고 있습니다.')
    candidate,draws=fit.fit(fit.calibrate(base,bank),bank,None,None,0,signal.check)
    delta=fit.drift(base,candidate,bank)
    state=dict(version=VERSION,seed=info['model'],start=t,cycle=0,road=0,turns=0,frames=0,
               discarded=0,teacher=0,retry=0,draws=draws,hard=[],best_at=0,best_count=0,
               dev_road=0,dev_turns=0,audit_road=0,audit_turns=0,next_audit=t+2700.,
               drift=delta,selection=None,audit=None,train=None,last_eval=0,last_check=-1)
    return store.commit(db,state,candidate,base,'init',dict(drift=delta,warmup=len(bank['x']),draws=draws))


def strip(detail):
    return {k:v for k,v in detail.items() if k not in ('road_scores','base','test')}


def report(root):
    # A browser holding an old report open cannot invalidate a saved checkpoint.
    try:
        stats.render(root)
    except (ValueError,OSError) as exc:
        data.write(root/'보고서상태.json',dict(time=time.time(),problem=str(exc)[:160]))


def execute(home,signal,limit=None):
    root=signal.root
    info,base,bank=data.pinned(home)
    db=store.connection(root)
    signal.pool=loop_pool.Pool(signal)
    try:
        loaded=store.load(db,info['model'])
        if not loaded:
            initialize(db,info,base,bank,signal)
            loaded=store.load(db,info['model'])
        state,model,winner=loaded
        del loaded
        state['drift']=fit.drift(base,model,bank)
        state['winner_drift']=fit.drift(base,winner,bank)
        parts=store.history(db)
        trainer=transfer.Trainer(home,info,bank)
        signal.run=state
        if state['best_count']:
            store.publish(root,db)
        report(root)
        end_at=None if limit is None else state['cycle']+limit
        while True:
            signal.check()
            step=state['cycle']
            if step and state['last_check']!=step and (step==1 or step%8==0):
                dev,_=compare('select',state['dev_road'],SELECT,winner,model,signal)
                yes=qualify(dev['old'],dev['new'],state['drift'])
                dev['timing_check']=bool(yes)
                if yes:
                    dev['delayed']=delayed_comparison('select',dev,winner,model,signal)
                    dev['declines']=declines(dev['delayed'])
                    yes=not dev['declines']
                dev['steering'],_=steering_comparison('select',dev,winner,model,signal)
                dev['steering_veto']=steering_veto(dev['steering'])
                yes=yes and not dev['steering_veto']
                dev.update(accepted=bool(yes),tested_at=step,prior=state['winner'],when=time.time())
                if yes:
                    winner=model
                    state=dict(state,best_at=step,best_count=state['best_count']+1,winner_drift=state['drift'])
                # Finalize the ordinary choice before the optional test. The
                # test has no path to the winner, its next road, or the teacher.
                review=loop_field_fit.review(db,state,model,dev,signal,steering_comparison,steering_veto)
                if review:
                    state=dict(state,field_review=review)
                state=dict(state,dev_road=dev['next'],dev_turns=state['dev_turns']+SELECT,
                           last_check=step,selection=strip(dev))
                state=store.commit(db,state,model,winner,'select',dev,save=yes)
                signal.run=state
                if yes:
                    store.publish(root,db)
                report(root)
            # The first paired audit uses a fresh reserved block, even after
            # an upgrade. Its results never enter training or qualification.
            first_pair=state['best_count'] and not (state.get('audit') or {}).get('steering')
            if step and (time.time()>=state['next_audit'] or first_pair):
                # A fresh, one-use, out-of-sample audit. Never consulted by fit or selection.
                audit,trace=compare('audit',state['audit_road'],AUDIT,base,winner,signal)
                audit['delayed']=delayed_comparison('audit',audit,base,winner,signal)
                audit['steering'],steering_trace=steering_comparison('audit',audit,base,winner,signal)
                audit.update(tested_at=step,best_at=state['best_at'],when=time.time(),
                             model=state['winner'])
                due=state['next_audit']
                while due<=time.time()+120:
                    due+=3600.
                state=dict(state,audit_road=audit['next'],audit_turns=state['audit_turns']+AUDIT,
                           last_eval=step,next_audit=due,audit=strip(audit))
                state=store.commit(db,state,model,winner,'audit',audit)
                signal.run=state
                data.write(root/'주행비교.json',dict(audit=state['audit'],trace=trace,steering_trace=steering_trace))
                report(root)
            if trainer.due(state):
                state=trainer.step(db,state,winner,signal)
                signal.run=state
                issue=state.get('transfer_issue')
                signal.report('경로 학습 보류' if issue else '분리 검증 저장',
                              issue['problem'] if issue else '연구용 후보를 별도로 보관합니다.')
                report(root)
            if end_at is not None and state['cycle']>=end_at:
                return state
            t=time.time()
            batch,metrics,hard=learn(state,model,signal)
            signal.report('가중치 갱신',f'{step+1:,}회차  ·  새 표본 {len(batch["x"]):,}개')
            previous=replay(parts)
            baseline=model
            model,draws=fit.fit(baseline,bank,previous,batch,step+1,signal.check)
            experiment,receipt=loop_field_fit.experiment(db,state,baseline,bank,previous,batch,signal.check)
            if receipt:
                metrics['field_training']=receipt
            drift=fit.drift(base,model,bank)
            metrics.update(seconds=time.time()-t,draws=draws,drift=drift)
            if not np.isfinite(drift['peak']) or drift['peak']>1.0:
                raise ValueError('수동 기록의 경로 변화가 커져 직전 체크포인트에서 멈췄습니다.')
            state=dict(state,cycle=step+1,road=metrics['next'],hard=hard,frames=state['frames']+len(batch['x']),
                       turns=state['turns']+metrics['n'],discarded=state['discarded']+metrics['discarded'],
                       teacher=state['teacher']+metrics['interventions'],retry=state['retry']+metrics['retry'],
                       drift=drift,draws=state['draws']+draws,train=strip(metrics))
            state=store.commit(db,state,model,winner,'train',metrics,batch=batch,experiment=experiment)
            signal.run=state
            parts=(parts+[batch])[-24:]
            signal.report('회차 저장',f'{step+1:,}회차  ·  독립 저장 완료')
            report(root)
    finally:
        db.close()
        signal.pool.close()
