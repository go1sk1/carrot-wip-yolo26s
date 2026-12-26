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

VERSION = '1.5.0'
# Feature extraction is unchanged. Existing 1.2.0 caches remain usable.
FEATURE_VERSION = '1.2.0'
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
        if not selected:
            continue
        job=pc.current()
        def read(hardware):
            return archive.decode(seg,frames,selected,check,hardware=hardware)
        decoded=job.decode(read,selected,archive.Stop) if job else read(False)
        for idx,rgb in decoded:
            fid,t,h,dest,comma = selected[idx]
            result.append(dict(route=turn.route, key=turn.key, number=seg.number,
                               frame=fid, sec=round(t-turn.a,3), kph=round(float(h[-1,0]*3.6),2),
                               x=ai.features(rgb,h), origin=ai.baseline(h), y=dest, comma=comma,
                               gray=seq.image(rgb),img=thumbnail(rgb)))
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
    x,origin,y,comma,images,states=(np.stack([a[k] for a in samples])
                                   for k in ('x','origin','y','comma','images','states'))
    ids=np.array([a['key'] for a in samples])
    routes=np.array([a['route'] for a in samples])
    sides=np.array([a['side'] for a in samples])
    folds=groups(routes)
    if not folds and not provisional:
        raise ValueError("서로 다른 주행이 2개 이상 필요합니다. 다른 시동에서 녹화한 자료를 추가해 주세요.")
    all_rows=np.ones(len(ids),bool)
    val,deep,motion=[np.full_like(y,np.nan) for _ in range(3)]
    split=np.zeros(len(ids),int)
    matched=np.isfinite(comma).all(axis=(1,2))

    def score(mask):
        if not folds:
            return dict(samples=0,turns=0,ai=None,cnn_gru=None,motion=None,comma=None,basic=None)
        return dict(samples=int(mask.sum()),turns=len(set(ids[mask])),
                    **{k:equal_turn_error(y,v,ids,mask)
                       for k,v in [('ai',val),('cnn_gru',deep),('motion',motion),('basic',origin)]},
                    comma=equal_turn_error(y,comma,ids,mask) if matched[mask].all() else None)

    def models(train,holdout,percent,title):
        check()
        log(percent,title+'   ·   MLP 학습')
        base=ai.train(x[train],origin[train],y[train],ids[train],check)
        if holdout is not None:
            reduced=ai.train(x[train],origin[train],y[train],ids[train],check,True)
            val[holdout]=ai.run_net(base,x[holdout],origin[holdout])
            motion[holdout]=ai.run_net(reduced,x[holdout],origin[holdout])
        job=pc.current()
        mode=''
        if job:
            mode=('GPU + CPU' if job.enabled and train.sum()>=64 else
                  'CPU' if job.enabled is False or train.sum()<64 else 'GPU 속도 확인')
        log(percent+1,title+'   ·   CNN+GRU   '+mode)
        recurrent=seq.train(images[train],states[train],origin[train],y[train],ids[train],check)
        if holdout is not None:
            deep[holdout]=seq.run_net(recurrent,images[holdout],states[holdout],origin[holdout])
        return base,recurrent

    for j,test in enumerate(folds,1):
        if set(routes[test]) & set(routes[~test]):
            raise ValueError('학습과 검증 주행이 겹칩니다.')
        models(~test,test,73+int(17*(j-1)/len(folds)),f'주행 분리 검증   {j} / {len(folds)}')
        split[test]=j
    # For the single-route preview only, display fitted curves and suppress every score.
    final=models(all_rows,None if folds else all_rows,91,'전체 자료' if folds else '첫 주행 · 예비 모델')
    if not all(np.isfinite(pred).all() for pred in (val,deep,motion)) or (folds and not split.all()):
        raise ValueError("비교 예측 누락")
    for i,s in enumerate(samples):
        s.update(pred=val[i],seq=deep[i],motion=motion[i],fold=int(split[i]))
    overall=score(all_rows)
    return final,dict(comparison=score(matched),routes=len(set(routes)),folds=len(folds),
                      full=overall,all_ai=overall['ai'],window=seq.STEPS,
                      by_side={side:score(sides==side) for side in ('좌회전','우회전')},
                      by_turn={key:score(ids==key) for key in sorted(set(ids))} if folds else {})


def public_sample(s):
    return {**{k:s[k] for k in ('key','number','frame','sec','kph','fold','img')},
            **{k:(s[k].round(4).tolist() if np.isfinite(s[k]).all() else None)
               for k in ('y','pred','seq','comma','motion')}}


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
    paths=[out/'turn_model.npz',out/'cnn_gru.npz']
    ai.save(paths[0],nets[0])
    seq.save(paths[1],nets[1])
    m,g=ai.load(paths[0]),seq.load(paths[1])
    x,origin,images,states=(np.stack([s[k] for s in samples]) for k in ('x','origin','images','states'))
    calls=[lambda model,b:ai.run_net(model,x[b],origin[b]),
           lambda model,b:seq.run_net(model,images[b],states[b],origin[b])]
    perf={}
    for label,net,again,call,path in zip(('MLP','CNN+GRU'),nets,(m,g),calls,paths):
        output=call(again,slice(None))
        if not np.isfinite(output).all() or not np.allclose(output,call(net,slice(None))):
            raise ValueError(label+' 저장 모델 재검사 실패')
        perf[label]=dict(file=path.name,bytes=path.stat().st_size,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # Interleave calls, warm up, then time CPU prediction on a prepared input (no video I/O).
    timings={name:[] for name in perf}
    for i in range(110):
        j=i%len(samples)
        for name,net,call in zip(perf,(m,g),calls):
            start=perf_counter()
            call(net,slice(j,j+1))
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
    with (out/'성능비교.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['범위','모델','회전 수','표본 수','1초 오차 m','2초 오차 m','3초 오차 m',
                    'PC 중앙값 ms','PC 95백분위 ms','파일 크기 B','검증 상태'])
        for group,row in [('전체',info['full']),*info['by_side'].items(),('콤마 동시 기록',info['comparison'])]:
            for name,key in [('MLP','ai'),('CNN+GRU','cnn_gru'),('차량 신호','motion'),('콤마','comma')]:
                m=info['models'].get(name,{})
                if key=='comma' and group!='콤마 동시 기록':
                    continue
                w.writerow([group,name,row['turns'],row['samples']]+
                           [row[key][i] if row[key] else '' for i in (1,3,5)]+
                           [m.get(k,'') for k in ('pc_median_ms','pc_p95_ms','bytes')]+
                           ['주행 분리 검증' if row[key] else '검증 자료 없음'])
    with (out/'검증.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['회전','구간 번호','광각 프레임','진입 기준 초','검증 그룹','속도 km/h','예측 시간 초']
                        +[name+axis for name in ['복원','MLP','CNN+GRU','차량만','콤마'] for axis in (' 전방 m',' 오른쪽 m')])
        for s in samples:
            for i,at in enumerate(ai.TIMES):
                writer.writerow([s['key'],s['number'],s['frame'],s['sec'],s['fold'],s['kph'],at]+
                                [round(float(z),5) if np.isfinite(z) else '' for k in ('y','pred','seq','motion','comma')
                                 for z in s[k][i]])
    template=Path(__file__).with_name('report.html').read_text(encoding='utf-8')
    view=json.dumps(dict(summary=info, frames=[public_sample(a) for a in samples]),
                    ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (out/'결과.html').write_text(template.replace('/*DATA*/',view),encoding='utf-8')


def identity(turn):
    sig = [FEATURE_VERSION,turn.key,turn.b]
    for seg in turn.segs:
        for file in (seg.log,seg.video):
            st=file.stat()
            sig.extend((str(file.resolve()),st.st_size,st.st_mtime_ns))
    return hashlib.sha256(json.dumps(sig).encode()).hexdigest()


def save_examples(file, signature, mode, samples):
    # Keep a portable local training set with the data needed to replay individual examples.
    meta=json.dumps([signature,mode,[{k:v for k,v in s.items() if k not in ('x','y','origin','comma','gray')}
                                     for s in samples]],separators=(',',':')).encode()
    with file.open('wb') as stream:
        np.savez_compressed(stream,meta=np.frombuffer(meta,np.uint8),
                            **{k:np.stack([s[k] for s in samples]) for k in ('x','y','origin','comma','gray')})


def load_examples(file, signature):
    try:
        with np.load(file,allow_pickle=False) as f:
            expected,mode,samples=json.loads(f['meta'].tobytes())
            if signature!=expected or mode not in (OFF,ASSIST) or not samples:
                return None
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
        paired=list(seq.windows(group))
        if group and (len(paired)<5 or paired[-1]['sec']<(a.b-a.a)*.5):
            reason='연속된 광각 4장으로 구성한 비교 표본 부족'
            paired=[]
        if review and paired and file.is_file():
            try:
                with file.open('rb') as stream:
                    source=[signature,hashlib.file_digest(stream,'sha256').hexdigest()]
            except OSError:
                notes.append('AI 분석용 캐시 확인 실패')
        records.append(dict(id=n,key=a.key,direction=a.direction,speed=round(float(a.speed),1),
                            angle=round(float(a.angle),1),mode=kind,frames=len(paired),reason=reason,
                            source=source,example=example(a,group) if paired else None))
        for sample in paired:
            sample['side']=a.direction
        samples.extend(paired)
    chosen = [z for z in records if z['frames']]
    if not samples:
        failures=[z['reason'] for z in records if '실패' in z['reason']]
        why = failures[0] if failures else ('조향 보조가 꺼진 상태의 연속 신호가 필요합니다.' if manual else '속도와 기록 조건을 확인하세요.')
        error=ValueError if failures else NoTurns
        raise error(f"후보 {len(turns)}건 중 조건을 통과한 회전이 없습니다. {why} 이전 학습 결과는 유지됩니다.")
    if automatic and (not manual or any(z['mode']!=OFF for z in chosen)):
        raise ValueError('자동 학습에는 조향 보조 꺼짐 기록만 허용됩니다.')
    started=perf_counter()
    nets, scores=fit(samples,check,log,provisional=automatic)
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
