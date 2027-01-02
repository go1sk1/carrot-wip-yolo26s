"""Local only. No vehicle communication, commands, polling, cloud services or auto-update."""
from __future__ import annotations
import base64
import csv
from datetime import datetime
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter
import zipfile

import numpy as np
from PIL import Image
import archive
import cnn_gru as seq
import turn_compute as pc
import trajectory as ai
import steering
import turn_models as tm
import turn_memory as memory
import turn_scene as scene
import turn_review
import hybrid_fit
import hybrid_study
import road_metrics as road

VERSION = '1.18.1'
# Change when the data selection, scoring or fitting changes. Saving another
# camera file alone must never schedule another paid analysis of the same data.
TRAINING_REVISION = '1.10.0'
MAX_MEAN_KPH = 50
# Keep prior reports and training sets. Re-read publication times once.
FEATURE_VERSION = '1.10.0'
ASSIST, OFF, MISSING = '보조 포함', '조향 보조 꺼짐', '신호 불충분'


class NoTurns(ValueError):
    """A valid collection without an eligible turn. Wait for different inputs."""


def groups(routes):
    return tm.groups(routes)


def status(cc, out, a, b):
    def window(arr):
        if not len(arr):
            return None
        part = arr[(arr[:,0] >= a)&(arr[:,0] <= b)]
        if (len(part) < 2 or part[0,0]-a > .08 or b-part[-1,0] > .08
                or np.diff(part[:,0]).max() > .08 or not np.isfinite(part).all()):
            return None
        return part
    w = window(cc)
    x = window(out)
    if w is None:
        return MISSING
    if w[:,1].any() or np.max(abs(w[:,2])) > .0001:
        return ASSIST
    if x is None:
        return MISSING
    return ASSIST if np.max(abs(x[:,1])) > .0001 else OFF


def screen(turn, turns, slow):
    if turn.edge:
        return '시작 또는 끝 기록 누락'
    near = sum(t.route == turn.route and t != turn and abs(t.a-turn.a) < 28 and t.speed < 12
               for t in turns)
    if not slow and (turn.speed < 12 or near >= 2):
        return '저속 또는 저속 연속 회전'
    if not 4 <= turn.speed <= MAX_MEAN_KPH:
        return '평균 속도 범위 밖'
    return ''


def recorded(road, models, fid, stamp):
    item = models.get(fid)
    if item:
        main, tm, values = item
        tt, x, y = values
        if (road.get(main) == tm and abs(tm-stamp) <= 20_000_000
                and np.isfinite(values).all() and np.diff(tt).min() > 0 and
                tt[0] <= 0.01 and tt[-1] >= 3.):
            return np.column_stack([np.interp(ai.TIMES,tt,c-c[0]) for c in (x,y)])
    return np.full((6,2), np.nan)


def thumbnail(rgb):
    f = BytesIO()
    Image.fromarray(rgb).save(f, format='JPEG', quality=80)
    return base64.b64encode(f.getvalue()).decode('ascii')


def _row(part,history,surroundings,fid,stamp,h,dest,wheel):
    t = stamp*1.e-9
    models,road = part[4:6]
    comma = recorded(road,models,fid,stamp)
    main,model_ns,published = -1,0,0
    equivalent = np.full(len(ai.TIMES),np.nan)
    if np.isfinite(comma).all():
        main,model_ns,_ = models[fid]
        if len(part)>6:
            equivalent = part[6].compare(fid,stamp,main,model_ns)
            published = part[6].scene.publication(fid,stamp,main,model_ns)
    return (fid,t,h,dest,comma,dict(stamp_ns=stamp,main_id=main,model_ns=model_ns,
            published_ns=published,wheel_now=float(wheel[0]),turn_context=memory.context(history,t),
            recent_peak=hybrid_fit.recent_peak(history,t),
            scene=surroundings.sample(stamp,h),hybrid=len(part)>6 and part[6].scene.hybrid,
            wheel_deg=wheel[1:],comma_deg=equivalent))


def _decode(seg,frames,selected,turn,check,*,pictures=True):
    job=pc.current()
    def read(hardware):
        return archive.decode(seg,frames,selected,check,hardware=hardware)
    decoded=job.decode(read,selected,archive.Stop) if job else read(False)
    for idx,rgb in decoded:
        fid,t,h,dest,comma,labels = selected[idx]
        yield dict(route=turn.route,key=turn.key,number=seg.number,
                   frame=fid,sec=round(t-turn.a,3),kph=round(float(h[-1,0]*3.6),2),
                   x=ai.features(rgb,h),origin=ai.baseline(h),y=dest,comma=comma,
                   gray=seq.image(rgb),img=thumbnail(rgb) if pictures else '',**labels)


def _signals(parts):
    def rows(slot, n):
        array = np.array([a for p in parts.values() for a in p[slot]],float).reshape(-1,n)
        return array[array[:,0].argsort()]
    return rows(0,5), rows(1,3), rows(2,2)


def extract(turn, parts, check, manual):
    state, control, out = _signals(parts)
    kind = status(control, out, turn.a-.5, turn.b)
    if kind == MISSING or manual and kind != OFF:
        return kind, [], '조향 보조 기록 또는 불확실한 구간' if manual else '조향 신호 불충분'
    history = archive.prefix_motion(state, turn.prior, turn.a-1., check)
    surroundings = scene.History(parts.values())
    result = []
    previous = -1
    for seg, part in parts.items():
        frames = part[3]
        check()
        selected = {}
        for idx,fid,stamp,_,_ in frames:
            t = stamp*1.e-9
            if not turn.a-1. <= t <= turn.b or t-previous < .19:
                continue
            h = ai.history(state,t)
            if h is None:
                continue
            dest = ai.reference(state,t)
            if dest is None:
                continue
            if kind == OFF and status(control,out,t-.5,t+3.) != OFF:
                continue
            wheel = steering.measured(state,t)
            if wheel is None:
                continue
            selected[idx] = _row(part,history,surroundings,fid,stamp,h,dest,wheel)
            previous = t
        if not selected:
            continue
        result.extend(_decode(seg,frames,selected,turn,check))
    if len(result) < 8 or result[-1]['sec'] < (turn.b-turn.a)*.5:
        return kind, [], '연속된 유효 표본 부족'
    return kind, result, ''


def margins(turn,parts,check):
    """Extra manual labels only. Keep the original 4-image windows unchanged."""
    state,control,out = _signals(parts)
    surroundings = scene.History(parts.values())
    pending = {}
    # Use the last exposure at or before each nominal anchor, never a later one.
    order = sorted(((stamp*1.e-9,seg,i) for seg,p in parts.items()
                    for i,_,stamp,_,_ in p[3]),key=lambda r:r[0])
    at = np.array([r[0] for r in order])
    grid = [('before',-j/5.) for j in range(16,2,-1)]+[('exit',j/5.) for j in range(1,11)]
    for phase,offset in grid:
        check()
        origin = round(turn.a,3) if phase=='before' else turn.b
        target = origin+offset
        n = at.searchsorted(target,side='right')-1
        if n<0 or target-at[n]>.06:
            continue
        t,seg,i = order[n]
        if status(control,out,t-.5,t+3.)!=OFF:
            continue
        h = ai.history(state,t)
        if h is None or h[-1,0]>MAX_MEAN_KPH/3.6:
            continue
        dest,wheel = ai.reference(state,t),steering.measured(state,t)
        if dest is None or wheel is None:
            continue
        part = parts[seg]
        fid,stamp = part[3][i][1:3]
        values = _row(part,state,surroundings,fid,stamp,h,dest,wheel)
        labels = values[-1]
        if not labels['published_ns'] or not np.isfinite(labels['comma_deg']).all():
            continue
        labels.update(phase=phase,offset=offset,relative=round(t-origin,4))
        pending.setdefault(seg,{})[i] = values
    return [s for seg,sel in pending.items()
            for s in _decode(seg,parts[seg][3],sel,turn,check,pictures=False)]


def equal_turn_error(y, pred, ids, mask):
    take = np.flatnonzero(mask)
    if not len(take):
        return None
    unique = np.unique(ids[take])
    dist = np.linalg.norm((pred-y)[take], axis=2)
    mean = np.mean([dist[ids[take] == uid].mean(axis=0) for uid in unique],axis=0)
    return [round(float(d),4) for d in mean]


def fit(samples, check, log, provisional=False, *, replay=None):
    data=tm.pack(samples)
    ids,routes=data['id'],data['route']
    sides=np.array([a['side'] for a in samples])
    folds=groups(routes)
    if not folds and not provisional:
        raise ValueError("서로 다른 주행이 2개 이상 필요합니다. 다른 시동에서 녹화한 자료를 추가해 주세요.")
    n=len(ids)
    all_rows=np.ones(n,bool)
    split=np.zeros(n,int)
    paths={k:np.full((n,6,2),np.nan) for k in tm.KEYS.values()}
    paths['comma']=np.stack([s['comma'] for s in samples])
    paths['basic']=data['origin']
    matched=np.isfinite(paths['comma']).all(axis=(1,2))
    angles={}
    if 'wheel_deg' in data:
        angles={k:np.full((n,6),np.nan) for k in tm.KEYS.values()}
        angles['comma']=np.stack([s['comma_deg'] for s in samples])
        angles['hold']=np.repeat(-data['x'][:,10:11],6,axis=1)
        if 'turn_context' in data:
            paths['legacy']=np.full((n,6,2),np.nan)
            angles['legacy']=np.full((n,6),np.nan)
    visual=np.full(n,np.nan)
    settings={key:{} for key in tm.NAMES}
    gates=[]

    def learn(train,test,percent,title):
        check()
        nets=tm.fit(data,train,settings,check,lambda msg:log(percent,title+'   ·   '+msg))
        if test is not None:
            inp=tm.inputs(data,test)
            for name,k in tm.KEYS.items():
                pred,wheel=tm.predict(name,nets[name],inp)
                paths[k][test]=pred
                if angles:
                    angles[k][test]=wheel
            visual[test]=tm.contribution(nets[tm.FUSION],inp['x'])
            if 'legacy' in paths:
                paths['legacy'][test],angles['legacy'][test]=tm.predict(
                    tm.FUSION,nets[tm.FUSION],inp,legacy=True)
        return nets

    for j,test in enumerate(folds,1):
        if set(routes[test]) & set(routes[~test]):
            raise ValueError('학습과 검증 주행이 겹칩니다.')
        nets=learn(~test,test,73+int(17*(j-1)/len(folds)),f'주행 분리 검증   {j} / {len(folds)}')
        if replay is not None:
            replay[j]=nets[tm.FUSION]
        split[test]=j
        gates.append(dict(fold=j,training_drives=len(set(routes[~test])),
                          inner_folds=nets[tm.FUSION]['folds'],gate=nets[tm.FUSION]['gate'].tolist()))
    final=learn(all_rows,None if folds else all_rows,91,'전체 자료' if folds else '첫 주행 · 예비 모델')
    if (not np.isfinite(visual).all() or (folds and not split.all())
            or any(not np.isfinite(v).all() for d in (paths,angles) for k,v in d.items() if k!='comma')):
        raise ValueError("비교 예측 누락")

    geometry=road.measure(data['y'],{k:v for k,v in paths.items() if k!='basic'},optional=('comma',))

    def score(mask):
        use=mask if folds else np.zeros(n,bool)
        result=dict(samples=int(use.sum()),turns=len(set(ids[use])))
        result['geometry']=road.summarize(geometry,ids,use,() if matched[use].all() else ('comma',))
        for k,pred in paths.items():
            result[k]=(equal_turn_error(data['y'],pred,ids,use)
                       if k!='comma' or matched[use].all() else None)
        # Keep a second, identical intersection for all angular comparisons.
        # If the comma geometry is missing still evaluate the direct readouts.
        if angles:
            valid=use & matched & np.isfinite(angles['comma']).all(axis=1)
            def angular(m):
                return {k:equal_turn_error(data['wheel_deg'][:,:,None],v[:,:,None],ids,m)
                        for k,v in angles.items() if k!='comma' or (m&~valid).sum()==0}
            result.update(wheel=angular(use),wheel_common=angular(valid),
                          wheel_samples=int(valid.sum()),wheel_turns=len(set(ids[valid])))
            result['direction']={k:road.directions(data['wheel_deg'],v,use)
                                 for k,v in angles.items() if k!='comma' or (use&~valid).sum()==0}
            result['direction_common']={k:road.directions(data['wheel_deg'],v,valid)
                                        for k,v in angles.items()}
        return result

    for i,s in enumerate(samples):
        s.update(pred=paths['ai'][i],seq=paths['cnn_gru'][i],motion=paths['motion'][i],
                 fusion=paths['fusion'][i],blend=float(visual[i]),fold=int(split[i]),
                 geometry=road.vector(geometry,i),wheel_predictions={k:v[i] for k,v in angles.items()})
        if 'legacy' in paths:
            s['legacy']=paths['legacy'][i]
        if angles and 'scene' in data and 'turn_context' in data:
            s['review']=turn_review.describe(s)
    overall=score(all_rows)
    seconds=np.array([s.get('sec',0.) for s in samples])
    return final,dict(comparison=score(matched),routes=len(set(routes)),folds=len(folds),
                      driver=turn_review.summarize(samples) if 'review' in samples[0] else None,
                      full=overall,all_ai=overall['ai'],window=seq.STEPS,gate_folds=gates,
                      max_mean_kph=MAX_MEAN_KPH,
                      by_speed={'평균 30 이하':score(np.array([s.get('turn_speed',0.)<=30 for s in samples])),
                                '평균 30 초과~50':score(np.array([s.get('turn_speed',0.)>30 for s in samples]))},
                      steering_truth=bool(angles),
                      by_phase={'진입 전':score(seconds<0),'회전 중':score(seconds>=0)},
                      by_side={side:score(sides==side) for side in ('좌회전','우회전')},
                      by_turn={key:score(ids==key) for key in sorted(set(ids))} if folds else {})


def public_sample(s):
    def vector(v):
        return [round(float(z),3) if np.isfinite(z) else None for z in v]
    return {**{k:s[k] for k in ('key','number','frame','sec','kph','fold','img','main_id','wheel_now')},
            'skew_ms':round((s['stamp_ns']-s['model_ns'])/1.e6,3) if s['model_ns'] else None,
            'blend':round(s['blend'],4),'wheel_deg':vector(s['wheel_deg']),
            'review':s.get('review'),
            'faster':s.get('turn_speed',0.)>30.,
            'opposing':((s['wheel_deg']*s['wheel_predictions']['fusion']<0)&
                         (np.abs(s['wheel_deg'])>=road.ANGLE_LIMIT)&
                         (np.abs(s['wheel_predictions']['fusion'])>=road.ANGLE_LIMIT)).tolist()
                         if 'fusion' in s['wheel_predictions'] else [],
            'wheel_predictions':{k:vector(v) for k,v in s['wheel_predictions'].items()},
            'geometry':dict(span_m=vector(s['geometry']['span_m']),
                            paths={name:{key:vector(line) for key,line in values.items()}
                                   for name,values in s['geometry']['paths'].items()}),
            **{k:(s[k].round(4).tolist() if np.isfinite(s[k]).all() else None)
               for k in ('y','pred','seq','comma','motion','fusion')}}


def example(turn, samples):
    """Summarise measured, right-positive steering at normalised elapsed times.
    Uses no future labels in the network. This separate table is retrospective.
    """
    duration=turn.b-turn.a
    ts=np.array([s['sec'] for s in samples])
    if (len(ts)<5 or ts[0]>.2 or ts[-1]<duration-.26
            or np.diff(ts).max()>.42 or duration<=0):
        return None
    wheel=np.array([s['x'][10] for s in samples]) * (-1 if turn.angle>0 else 1)
    angles=np.interp(np.arange(1,10)/10*duration,ts,wheel,left=np.nan,right=np.nan)
    if not np.isfinite(angles).all():
        return None
    return dict(duration=round(turn.b-turn.a,2),
                radius=round(float(turn.speed*duration/3.6/np.deg2rad(abs(turn.angle))),1),
                peak=round(float(wheel[(ts>=0)&(ts<=duration)].max()),1),
                wheel=angles.round(1).tolist())


def verify_models(out,samples,nets):
    data=tm.pack(samples)
    perf=tm.verify(out,nets,data)
    # Interleave calls, warm up, then time CPU prediction (no video I/O).
    timings={name:[] for name in perf}
    for i in range(110):
        j=i%len(samples)
        inp=tm.inputs(data,slice(j,j+1))
        for name in tm.NAMES:
            start=perf_counter()
            tm.predict(name,nets[name],inp)
            if i>=10:
                timings[name].append((perf_counter()-start)*1.e3)
    for name,t in timings.items():
        perf[name].update(pc_median_ms=round(float(np.median(t)),4),
                          pc_p95_ms=round(float(np.percentile(t,95)),4))
    return perf


def export(out,info,samples,nets):
    info['models']=verify_models(out,samples,nets)
    info['sha256']=info['models']['MLP']['sha256']
    info['times'] = ai.TIMES.tolist()
    info['truth']=dict(path='carState.vEgo + carState.yawRate',wheel='carState.steeringAngleDeg',
                       lateral='normal to last observed half-second segment at each horizon',
                       distance='10 equal arc-length stations over shared span, origin excluded',
                       positive='path right / wheel left',comparison='modelV2.position',
                       equivalent='modelV2.orientationRate.z + velocity.x + carParams + liveParameters',
                       matched=len([s for s in samples if s['model_ns']]),
                       skew_ms=max((abs(s['stamp_ns']-s['model_ns'])/1.e6 for s in samples if s['model_ns']),default=None))
    info['deployment']=False
    info['direction_threshold_deg']=road.ANGLE_LIMIT
    info['scope']='offline_only'
    info['purpose'] = "K5 DL3 24 · 녹화 재생 전용 · 차량 제어용 아님"
    text = json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)
    (out/'summary.json').write_text(text,encoding='utf-8')
    if info.get('driver'):
        turn_review.export(out,info,samples)
    with (out/'회전사례.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['번호','방향','평균 km/h','방향 변화 °','회전 시간 s','등가 반경 m','조향 보조 상태',
                         '회전 쪽 최대 핸들각 °']+[f'시간 {i}0% 핸들각 °' for i in range(1,10)])
        for r in info['records']:
            if e:=r.get('example'):
                writer.writerow([r['id'],r['direction'],r['speed'],abs(r['angle']),e['duration'],
                                 e['radius'],r['mode'],e['peak'],*e['wheel']])
    def numeric(v):
        return round(float(v),5) if np.isfinite(v) else ''
    with (out/'성능비교.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['범위','모델','회전 수','표본 수','1초 오차 m','2초 오차 m','3초 오차 m',
                    'PC 중앙값 ms','PC 95백분위 ms','파일 크기 B','검증 상태',
                    '핸들각 공통 시점','1초 각도 MAE °','2초 각도 MAE °','3초 각도 MAE °']+
                   [f'{sec}초 {unit}' for unit in ('옆방향 m','진행방향 m','동일거리 m','공통 길이 m','옆방향 시점','동일거리 시점') for sec in (1,2,3)])
        for group,row in [('전체',info['full']),*info['by_side'].items(),
                          *info['by_phase'].items(),*info['by_speed'].items(),('콤마 동시 기록',info['comparison'])]:
            for name,key in [*tm.KEYS.items(),('콤마','comma'),('기존 결합 1.7','legacy')]:
                if key not in row:
                    continue
                m=info['models'].get(name,{})
                if key=='comma' and not row[key]:
                    continue
                wheel=row.get('wheel_common' if row.get('wheel_samples') else 'wheel',{}).get(key)
                spatial=row['geometry']
                numbers=spatial['paths'][key]
                w.writerow([group,name,row['turns'],row['samples']]+
                           [row[key][i] if row[key] else '' for i in (1,3,5)]+
                           [m.get(k,'') for k in ('pc_median_ms','pc_p95_ms','bytes')]+
                           ['주행 분리 검증' if row[key] else '검증 자료 없음',row.get('wheel_samples',0)]+
                           [wheel[i] if wheel else '' for i in (1,3,5)]+
                           [line[i] if line else '' for line in
                            (*[numbers[q] for q in road.KEYS],spatial['span_m'],spatial['lateral_n'],spatial['distance_n'])
                            for i in (1,3,5)])
    if info.get('steering_truth') and info.get('folds'):
        with (out/'방향비교.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['범위','모델','예측 시간 초','각도 기준 °','실측 기준 이상','같은 방향',
                        '반대 방향','예측 기준 미만','크기 무관 반대 부호','실측 미만·예측 이상'])
            for scope,entry in [('전체',info['full']),('콤마 동시 기록',info['comparison']),
                                *info['by_side'].items(),*info['by_phase'].items(),*info['by_speed'].items(),
                                *[(f"#{r['id']}",info['by_turn'][r['key']]) for r in info['records'] if r['frames']]]:
                common=scope=='콤마 동시 기록'
                if common and not entry['wheel_samples'] or not entry['samples']:
                    continue
                counts=entry['direction_common' if common else 'direction']
                for name,key in [*tm.KEYS.items(),('콤마 환산','comma'),('기존 결합 1.7','legacy')]:
                    if key in counts:
                        for i,at in enumerate(ai.TIMES):
                            w.writerow([scope,name,at,road.ANGLE_LIMIT]+
                                       [counts[key][v][i] for v in ('measured','same','opposite','weak',
                                                                   'opposite_any','spurious')])
    with (out/'검증.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['회전','구간 번호','광각 프레임','진입 기준 초','검증 그룹','속도 km/h','예측 시간 초']
                        +[name+axis for name in ['복원','MLP','CNN+GRU','차량만','콤마','결합'] for axis in (' 전방 m',' 오른쪽 m')]
                        +['두 MLP 중 광각 비중','주 카메라 프레임','광각 촬영 ns','콤마 촬영 ns','광각-콤마 ms',
                          '입력 직전 센서 °','촬영 시 실측 °','미래 실측 °','콤마 환산 °','광각 MLP °',
                          'CNN+GRU °','차량 MLP °','결합 °','실측 부호','조향 구분','공통 길이 m','실측 길이 m']+
                        [name+' '+unit for name in ('광각 MLP','CNN+GRU','차량 MLP','결합','콤마')
                         for unit in ('옆방향 m','진행방향 m','동일거리 m')]+
                        ['기존 결합 전방 m','기존 결합 오른쪽 m','기존 결합 °','누적 회전 °','회전 이력 초'])
        for s in samples:
            for i,at in enumerate(ai.TIMES):
                writer.writerow([s['key'],s['number'],s['frame'],s['sec'],s['fold'],s['kph'],at]+
                                [numeric(z) for k in ('y','pred','seq','motion','comma','fusion')
                                 for z in s[k][i]]+
                                [numeric(s['blend']),s['main_id'] if s['model_ns'] else '',
                                 s['stamp_ns'],s['model_ns'] or '',
                                 (s['stamp_ns']-s['model_ns'])/1.e6 if s['model_ns'] else '',
                                 numeric(-s['x'][10]),numeric(s['wheel_now']),numeric(s['wheel_deg'][i])]+
                                [numeric(s['wheel_predictions'][k][i]) if k in s['wheel_predictions'] else ''
                                 for k in ('comma','ai','cnn_gru','motion','fusion')]+
                                ['좌 + / 우 −',OFF if s['manual'] else ASSIST]+
                                [numeric(s['geometry'][q][i]) for q in ('span_m','reference_m')]+
                                [numeric(s['geometry']['paths'][key][q][i])
                                 for key in (*tm.KEYS.values(),'comma') for q in road.KEYS]+
                                ([numeric(z) for z in s['legacy'][i]]+
                                 [numeric(s['wheel_predictions']['legacy'][i]),
                                  numeric(np.degrees(s['turn_context'][0])),numeric(s['turn_context'][1])]
                                 if 'legacy' in s else ['']*5))
    template=Path(__file__).with_name('report.html').read_text(encoding='utf-8')
    view=json.dumps(dict(summary=info, frames=[public_sample(a) for a in samples]),
                    ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (out/'결과.html').write_text(template.replace('/*DATA*/',view),encoding='utf-8')


def identity(turn, *, extended=False):
    sig = [FEATURE_VERSION,turn.key,turn.b]
    if turn.prior is not None:
        prior = turn.prior.log
        sig.extend((str(prior.resolve()),prior.stat().st_size,prior.stat().st_mtime_ns))
    if extended:
        sig.append('before-exit')
    for seg in (*turn.segs,*(turn.margins if extended else ())):
        for file in (seg.log,seg.video):
            st=file.stat()
            sig.extend((str(file.resolve()),st.st_size,st.st_mtime_ns))
    return hashlib.sha256(json.dumps(sig).encode()).hexdigest()


def save_examples(file, signature, mode, samples):
    # Keep a portable local training set with the data needed to replay individual examples.
    arrays=('x','y','origin','comma','gray','wheel_deg','comma_deg','turn_context','scene')
    meta=json.dumps([signature,mode,[{k:v for k,v in s.items() if k not in arrays}
                                     for s in samples]],separators=(',',':')).encode()
    with file.open('wb') as stream:
        np.savez_compressed(stream,meta=np.frombuffer(meta,np.uint8),
                            **{k:np.stack([s[k] for s in samples]) for k in arrays})


def load_examples(file, signature):
    try:
        with np.load(file,allow_pickle=False) as f:
            expected,mode,samples=json.loads(f['meta'].tobytes())
            if signature!=expected or mode not in (OFF,ASSIST) or not samples:
                return None
            if 'scene' in f:
                context=scene.validate(f['scene'],len(samples))
                for sample,values in zip(samples,context):
                    if type(sample.get('hybrid')) is not bool:
                        return None
                    sample['scene']=values
            if 'turn_context' in f:
                ctx = f['turn_context']
                if ctx.shape!=(len(samples),memory.CONTEXT) or not np.isfinite(ctx).all():
                    return None
                for sample,history in zip(samples,ctx):
                    sample['turn_context']=history
            if 'wheel_deg' in f:
                wheel,equiv=f['wheel_deg'],f['comma_deg']
                if (wheel.shape!=(len(samples),6) or equiv.shape!=wheel.shape
                        or not np.isfinite(wheel).all() or np.any(abs(wheel)>=760)
                        or np.isinf(equiv).any() or np.any(abs(equiv)>=760)):
                    return None
                for sample,w,c in zip(samples,wheel,equiv):
                    if (not np.isfinite(sample['wheel_now']) or abs(sample['wheel_now'])>=760
                            or not sample['stamp_ns'] or (sample['model_ns']
                            and abs(sample['model_ns']-sample['stamp_ns'])>20_000_000)):
                        return None
                    sample.update(wheel_deg=w,comma_deg=c)
            for k,shape in [('x',(len(samples),408)),('origin',(len(samples),6,2)),
                            ('y',(len(samples),6,2)),('comma',(len(samples),6,2)),
                            ('gray',(len(samples),seq.HEIGHT,seq.WIDTH))]:
                arr=f[k]
                if arr.shape!=shape or (k!='comma' and not np.isfinite(arr).all()):
                    return None
                for s,a in zip(samples,arr):
                    s[k]=a
            return mode,samples
    except (ValueError,KeyError,OSError,EOFError,TypeError,zipfile.BadZipFile):
        return None


def _save_set(where,signature,mode,group):
    where.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=where) as scratch:
        building=Path(scratch)/'examples.npz'
        save_examples(building,signature,mode,group)
        building.replace(where/(signature+'.npz'))


def _extend(turn,examples,cache,check,notes):
    where = examples/'진입복귀'
    signature = identity(turn,extended=True)
    file = where/(signature+'.npz')
    prior = load_examples(file,signature) if file.is_file() else None
    if prior and prior[0]==OFF and all(
            r.get('phase') in ('before','exit') and r.get('key')==turn.key
            and r.get('route')==turn.route and r.get('published_ns') and 'recent_peak' in r
            and 0<=r['published_ns']-r['stamp_ns']<=200_000_000 for r in prior[1]):
        return prior[1],True
    keys = (*turn.segs,*turn.margins)
    for old in list(cache):
        if old not in keys:
            del cache[old]
    for seg in keys:
        if seg not in cache:
            check()
            cache[seg] = archive.detail(seg,check,steering=steering.Signals())
    rows = margins(turn,{k:cache[k] for k in keys},check)
    if rows:
        try:
            _save_set(where,signature,OFF,rows)
        except OSError as exc:
            notes.append(f'진입·복귀 캐시 건너뜀 · {exc}')
    return rows,False


@pc.session
def run(roots, output, manual=False, slow=False, exclude=(), log=lambda *a:None, stop=None,
        automatic=False,coach_home=None):
    import coach
    review=coach.enabled(coach_home)
    def check():
        if stop is not None and stop.is_set():
            raise archive.Stop('중지했습니다. 이전 결과는 보존됩니다.')
    notes=[]
    log(1,'광각 영상과 상세 로그 찾는 중')
    segs = archive.discover(roots,notes,check)
    if not segs:
        raise ValueError("ecamera.hevc와 rlog.zst가 함께 있는 구간을 찾지 못했습니다. realdata 또는 상위 폴더를 선택하세요.")
    turns = archive.scan(segs,notes,check,lambda i,n,t:log(2+int(17*i/n),t))
    if not turns:
        raise NoTurns(f"{len(segs)}개 구간에서 유효한 회전을 찾지 못했습니다. "+(' '.join(notes[:2])))
    samples, records = [], []
    extended, reused_extra = [],0
    examples=output.parent/'학습자료'
    reused=0
    cache={}
    for n,a in enumerate(turns,1):
        check()
        source=None
        log(20+int(52*(n-1)/len(turns)),f"{a.direction} 확인 중   {n} / {len(turns)}   ·   {len(samples):,}장 확보")
        reason = "직접 제외" if a.key in exclude else screen(a,turns,slow)
        kind, group = '미분류', []
        if not reason:
            try:
                signature=identity(a)
                file=examples/(signature+'.npz')
                prior=load_examples(file,signature) if file.is_file() else None
                if prior and all(k in prior[1][0] for k in ('wheel_deg','turn_context','scene','recent_peak')):
                    kind,group=prior
                    if manual and kind!=OFF:
                        reason,group='조향 보조 기록',[]
                    else:
                        reused+=1
                else:
                    cache = {k:v for k,v in cache.items() if k in a.segs}
                    for seg in a.segs:
                        if seg not in cache:
                            cache[seg]=archive.detail(seg,check,steering=steering.Signals())
                    kind,group,reason = extract(a,{k:cache[k] for k in a.segs},check,manual)
                    if group:
                        try:
                            _save_set(examples,signature,kind,group)
                        except OSError as exc:
                            notes.append(f'학습자료 저장 건너뜀 · {exc}')
            except archive.Stop:
                raise
            except Exception as exc:
                reason=f"구간 읽기 실패 · {str(exc)[:130]}"
        paired=list(seq.windows(group))
        if group and (len(paired)<5 or paired[-1]['sec']<(a.b-a.a)*.5):
            reason='연속된 광각 4장으로 구성한 비교 표본 부족'
            paired=[]
        # PC training can replay a verified cache even with online analysis off.
        if (review or (automatic and manual)) and paired and file.is_file():
            try:
                with file.open('rb') as stream:
                    source=[signature,hashlib.file_digest(stream,'sha256').hexdigest()]
            except OSError:
                notes.append('수동 회전 캐시 확인 실패')
        records.append(dict(id=n,key=a.key,direction=a.direction,speed=round(float(a.speed),1),
                            angle=round(float(a.angle),1),mode=kind,frames=len(paired),reason=reason,
                            source=source,example=example(a,group) if paired else None))
        for sample in paired:
            sample['side']=a.direction
            sample['turn_speed']=float(a.speed)
            sample['manual']=kind==OFF
        samples.extend(paired)
        if paired and kind==OFF and any(s.get('hybrid') for s in paired):
            try:
                more,hit = _extend(a,examples,cache,check,notes)
                for row in more:
                    row['manual'] = True
                extended.extend(more)
                reused_extra += int(hit)
            except archive.Stop:
                raise
            except (ValueError,OSError,KeyError) as exc:
                notes.append(f'{n}번 진입·복귀 추가 자료 제외 · {str(exc)[:120]}')
    chosen = [z for z in records if z['frames']]
    if not samples:
        failures=[z['reason'] for z in records if '실패' in z['reason']]
        why = failures[0] if failures else ('조향 보조가 꺼진 상태의 연속 신호가 필요합니다.' if manual else '속도와 기록 조건을 확인하세요.')
        error=ValueError if failures else NoTurns
        raise error(f"후보 {len(turns)}건 중 조건을 통과한 회전이 없습니다. {why} 이전 학습 결과는 유지됩니다.")
    if automatic and (not manual or any(z['mode']!=OFF for z in chosen)):
        raise ValueError('자동 학습에는 조향 보조 꺼짐 기록만 허용됩니다.')
    started=perf_counter()
    replay={}
    nets, scores=fit(samples,check,log,provisional=automatic,replay=replay)
    compute=pc.current().report()
    compute['fit_s']=round(perf_counter()-started,3)
    log(95,compute['label'])
    info=dict(compute=compute,version=VERSION,segments=len(segs), records=records, turns=len(chosen), samples=len(samples),reused=reused,
              manual=manual, slow=slow, automatic=automatic, assist=sum(z['mode']==ASSIST for z in chosen),
              left=sum(z['direction']=='좌회전' for z in chosen), notes=notes,
              when=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), **scores)
    check()
    log(96,'모델 재검사 및 비교 보고서 저장 중')
    output.mkdir(parents=True,exist_ok=True)
    name=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    final=output/name
    # Only publish complete runs. An unfinished export cannot replace an earlier one.
    with tempfile.TemporaryDirectory(dir=output,prefix='.building-') as tmp:
        work=Path(tmp)/name
        work.mkdir()
        # Replay frames between scored exposures must use the held-out fold,
        # never the final model fitted on every drive.
        info['replay']={}
        for j,net in replay.items():
            check()
            path=work/f'replay-{j}.npz'
            tm.save(tm.FUSION,path,net)
            restored=tm.load(tm.FUSION,path)
            held=[s for s in samples if s['fold']==j]
            features={k:np.stack([a[k] for a in held]) for k in ('x','origin')}
            if 'memory' in restored:
                features['turn_context']=np.stack([a['turn_context'] for a in held])
                features['scene']=np.stack([a['scene'] for a in held])
            pred,wheel=tm.predict(tm.FUSION,restored,features)
            if (not np.allclose(pred,[a['fusion'] for a in held]) or
                    (wheel is not None and not np.allclose(wheel,[a['wheel_predictions']['fusion'] for a in held]))):
                raise ValueError('영상용 주행 분리 모델 검증 실패')
            info['replay'][str(j)]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                        turns=sorted({a['key'] for a in held}))
        log(97,'진입·복귀와 기본 조향 부족 구간 비교 중')
        info['supplement']=hybrid_study.run(work,info,samples,extended,replay,check)
        info['supplement']['reused']=reused_extra
        export(work,info,samples,nets)
        if review:
            coach.queue(work)
        check()
        work.rename(final)
    if review:
        try:
            coach.process(coach_home,final,check,lambda message:log(98,message))
        except (OSError,ValueError,KeyError) as exc:
            log(99,'API 재시도 대기 · '+type(exc).__name__)
    log(100, f"학습 완료   ·   회전 {len(chosen)}건   ·   광각 {len(samples):,}장")
    return final,info
