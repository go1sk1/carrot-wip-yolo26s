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
import zipfile

import numpy as np
from PIL import Image
import archive
import trajectory as ai

VERSION = '1.1.0'
ASSIST, OFF, MISSING = '보조 포함', '조향 보조 꺼짐', '신호 불충분'


class NoTurns(ValueError):
    """A valid collection without an eligible turn. Wait for different inputs."""


def groups(routes):
    # Group by ignition session, never by neighbouring video frames.
    unique = sorted(set(routes))
    if len(unique) < 2:
        return []
    return [np.isin(routes, subset) for subset in np.array_split(unique,min(5,len(unique)))]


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
    if not 4 <= turn.speed <= 40:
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


def extract(turn, parts, check, manual):
    def rows(slot, n):
        array = np.array([a for p in parts.values() for a in p[slot]],float).reshape(-1,n)
        return array[array[:,0].argsort()]
    state, control, out = rows(0,5), rows(1,3), rows(2,2)
    kind = status(control, out, turn.a-.5, turn.b)
    if kind == MISSING or manual and kind != OFF:
        return kind, [], '조향 보조 기록 또는 불확실한 구간' if manual else '조향 신호 불충분'
    result = []
    previous = -1
    for seg, (_,_,_,frames,models,road) in parts.items():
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
            selected[idx] = (fid,t,h,dest,recorded(road,models,fid,stamp))
            previous = t
        for idx,rgb in archive.decode(seg,frames,selected,check):
            fid,t,h,dest,comma = selected[idx]
            result.append(dict(route=turn.route, key=turn.key, number=seg.number,
                               frame=fid, sec=round(t-turn.a,3), kph=round(float(h[-1,0]*3.6),2),
                               x=ai.features(rgb,h), origin=ai.baseline(h), y=dest, comma=comma,
                               img=thumbnail(rgb)))
    if len(result) < 8 or result[-1]['sec'] < (turn.b-turn.a)*.5:
        return kind, [], '연속된 유효 표본 부족'
    return kind, result, ''


def equal_turn_error(y, pred, ids, mask):
    take = np.flatnonzero(mask)
    if not len(take):
        return None
    unique = np.unique(ids[take])
    dist = np.linalg.norm((pred-y)[take], axis=2)
    mean = np.mean([dist[ids[take] == uid].mean(axis=0) for uid in unique],axis=0)
    return [round(float(d),4) for d in mean]


def fit(samples, check, log, provisional=False):
    data = {k:np.stack([a[k] for a in samples]) for k in ('x','origin','y','comma')}
    ids = np.array([a['key'] for a in samples])
    routes = np.array([a['route'] for a in samples])
    x, origin, y, comma = (data[k] for k in ('x','origin','y','comma'))
    folds = groups(routes)
    if not folds and not provisional:
        raise ValueError("서로 다른 주행이 2개 이상 필요합니다. 다른 시동에서 녹화한 자료를 추가해 주세요.")
    if not folds:
        log(88,"첫 주행 · 검증 전 예비 모델 학습 중")
        final=ai.train(x,origin,y,ids,check)
        fitted=ai.run_net(final,x,origin)
        reduced=ai.train(x,origin,y,ids,check,True)
        motion=ai.run_net(reduced,x,origin)
        for i,s in enumerate(samples):
            s.update(pred=fitted[i],fold=0,motion=motion[i])
        return final,dict(comparison=dict(samples=0,turns=0,ai=None,comma=None,motion=None,basic=None),
                          routes=1,folds=0,all_ai=None,by_turn={})
    val = np.full_like(y,np.nan)
    motion = np.full_like(y,np.nan)
    split = np.full(len(samples),-1)
    for j,test in enumerate(folds,1):
        check()
        log(73+int(18*(j-1)/len(folds)),f"주행을 분리해 검증 중   {j} / {len(folds)}")
        split[test] = j
        for track, simple in ((val,False),(motion,True)):
            model = ai.train(x[~test],origin[~test],y[~test],ids[~test],check,simple)
            track[test] = ai.run_net(model,x[test],origin[test])
    if not np.isfinite(val).all() or not np.isfinite(motion).all():
        raise ValueError("검증 예측 누락")
    matched = np.isfinite(comma).all(axis=(1,2))
    def score(mask):
        return dict(samples=int(mask.sum()), turns=len(set(ids[mask])),
                    **{k:equal_turn_error(y,v,ids,mask)
                       for k,v in [('ai',val),('motion',motion),('comma',comma),('basic',origin)]})
    log(92,"전체 자료로 최종 신경망 학습 중")
    final = ai.train(x,origin,y,ids,check)
    scores = dict(comparison=score(matched), routes=len(set(routes)), folds=len(folds),
                  all_ai=equal_turn_error(y,val,ids,np.ones(len(y),bool)),
                  by_turn={key:score((ids==key)&matched) for key in set(ids)})
    for i,s in enumerate(samples):
        s.update(pred=val[i],fold=int(split[i]), motion=motion[i])
    return final, scores


def public_sample(s):
    return {**{k:s[k] for k in ('key','number','frame','sec','kph','fold','img')},
            **{k:(s[k].round(4).tolist() if np.isfinite(s[k]).all() else None)
               for k in ('y','pred','comma','motion')}}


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


def export(out, info, samples, net):
    ai.save(out/'turn_model.npz',net)
    again = ai.load(out/'turn_model.npz')
    test_x=np.stack([s['x'] for s in samples])
    test_o=np.stack([s['origin'] for s in samples])
    result = ai.run_net(again,test_x,test_o)
    if not np.isfinite(result).all() or not np.allclose(ai.run_net(net,test_x,test_o),result):
        raise ValueError("저장한 모델을 다시 읽을 수 없습니다.")
    info['sha256'] = hashlib.sha256((out/'turn_model.npz').read_bytes()).hexdigest()
    info['times'] = ai.TIMES.tolist()
    info['purpose'] = "K5 DL3 24 · 녹화 재생 전용 · 차량 제어용 아님"
    text = json.dumps(info,ensure_ascii=False,indent=2,allow_nan=False)
    (out/'summary.json').write_text(text,encoding='utf-8')
    with (out/'회전사례.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['번호','방향','평균 km/h','방향 변화 °','회전 시간 s','등가 반경 m','조향 보조 상태',
                         '회전 쪽 최대 핸들각 °']+[f'시간 {i}0% 핸들각 °' for i in range(1,10)])
        for r in info['records']:
            if e:=r.get('example'):
                writer.writerow([r['id'],r['direction'],r['speed'],abs(r['angle']),e['duration'],
                                 e['radius'],r['mode'],e['peak'],*e['wheel']])
    with (out/'검증.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['회전','구간 번호','광각 프레임','진입 기준 초','검증 그룹','속도 km/h','예측 시간 초']
                        +[name+axis for name in ['복원','AI','차량만','콤마'] for axis in (' 전방 m',' 오른쪽 m')])
        for s in samples:
            for i,at in enumerate(ai.TIMES):
                writer.writerow([s['key'],s['number'],s['frame'],s['sec'],s['fold'],s['kph'],at]+
                                [round(float(z),5) if np.isfinite(z) else '' for k in ('y','pred','motion','comma')
                                 for z in s[k][i]])
    template=Path(__file__).with_name('report.html').read_text(encoding='utf-8')
    view=json.dumps(dict(summary=info, frames=[public_sample(a) for a in samples]),
                    ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (out/'결과.html').write_text(template.replace('/*DATA*/',view),encoding='utf-8')


def identity(turn):
    sig = [VERSION,turn.key,turn.b]
    for seg in turn.segs:
        for file in (seg.log,seg.video):
            st=file.stat()
            sig.extend((str(file.resolve()),st.st_size,st.st_mtime_ns))
    return hashlib.sha256(json.dumps(sig).encode()).hexdigest()


def save_examples(file, signature, mode, samples):
    # Keep a portable local training set with the data needed to replay individual examples.
    meta=json.dumps([signature,mode,[{k:v for k,v in s.items() if k not in ('x','y','origin','comma')}
                                     for s in samples]],separators=(',',':')).encode()
    with file.open('wb') as stream:
        np.savez_compressed(stream,meta=np.frombuffer(meta,np.uint8),
                            **{k:np.stack([s[k] for s in samples]) for k in ('x','y','origin','comma')})


def load_examples(file, signature):
    try:
        with np.load(file,allow_pickle=False) as f:
            expected,mode,samples=json.loads(f['meta'].tobytes())
            if signature!=expected or mode not in (OFF,ASSIST) or not samples:
                return None
            for k,shape in [('x',(len(samples),408)),('origin',(len(samples),6,2)),
                            ('y',(len(samples),6,2)),('comma',(len(samples),6,2))]:
                arr=f[k]
                if arr.shape!=shape or (k!='comma' and not np.isfinite(arr).all()):
                    return None
                for s,a in zip(samples,arr):
                    s[k]=a
            return mode,samples
    except (ValueError,KeyError,OSError,EOFError,TypeError,zipfile.BadZipFile):
        return None


def run(roots, output, manual=False, slow=False, exclude=(), log=lambda *a:None, stop=None,
        automatic=False):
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
    examples=output.parent/'학습자료'
    reused=0
    cache={}
    for n,a in enumerate(turns,1):
        check()
        log(20+int(52*(n-1)/len(turns)),f"{a.direction} 확인 중   {n} / {len(turns)}   ·   {len(samples):,}장 확보")
        reason = "직접 제외" if a.key in exclude else screen(a,turns,slow)
        kind, group = '미분류', []
        if not reason:
            try:
                signature=identity(a)
                file=examples/(signature+'.npz')
                prior=load_examples(file,signature) if file.is_file() else None
                if prior:
                    kind,group=prior
                    if manual and kind!=OFF:
                        reason,group='조향 보조 기록',[]
                    else:
                        reused+=1
                else:
                    cache = {k:v for k,v in cache.items() if k in a.segs}
                    for seg in a.segs:
                        if seg not in cache:
                            cache[seg]=archive.detail(seg,check)
                    kind,group,reason = extract(a,{k:cache[k] for k in a.segs},check,manual)
                    if group:
                        try:
                            examples.mkdir(exist_ok=True,parents=True)
                            with tempfile.TemporaryDirectory(dir=examples) as scratch:
                                building=Path(scratch)/'examples.npz'
                                save_examples(building,signature,kind,group)
                                building.replace(file)
                        except OSError as exc:
                            notes.append(f'학습자료 저장 건너뜀 · {exc}')
            except archive.Stop:
                raise
            except Exception as exc:
                reason=f"구간 읽기 실패 · {str(exc)[:130]}"
        records.append(dict(id=n,key=a.key,direction=a.direction,speed=round(float(a.speed),1),
                            angle=round(float(a.angle),1),mode=kind,frames=len(group),reason=reason,
                            example=example(a,group) if group else None))
        samples.extend(group)
    chosen = [z for z in records if z['frames']]
    if not samples:
        failures=[z['reason'] for z in records if '실패' in z['reason']]
        why = failures[0] if failures else ('조향 보조가 꺼진 상태의 연속 신호가 필요합니다.' if manual else '속도와 기록 조건을 확인하세요.')
        error=ValueError if failures else NoTurns
        raise error(f"후보 {len(turns)}건 중 조건을 통과한 회전이 없습니다. {why} 이전 학습 결과는 유지됩니다.")
    if automatic and (not manual or any(z['mode']!=OFF for z in chosen)):
        raise ValueError('자동 학습에는 조향 보조 꺼짐 기록만 허용됩니다.')
    net, scores=fit(samples,check,log,provisional=automatic)
    info=dict(version=VERSION,segments=len(segs), records=records, turns=len(chosen), samples=len(samples),reused=reused,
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
        export(work,info,samples,net)
        check()
        work.rename(final)
    log(100, f"학습 완료   ·   회전 {len(chosen)}건   ·   광각 {len(samples):,}장")
    return final,info
