"""PC-only lane-entry lab. Results, annotations and inputs never share turn labels."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from zipfile import ZipFile

import numpy as np
from PIL import Image

import analysis_api
import archive
import auto_import as auto
import coach
import cutin_detector as detector
import cutin_models as models
import cutin_source as src
import cutin_tracks as tracks
import pipeline

TITLE='측면 끼어들기'
REPORT='끼어들기결과.html'
REVIEWS='장면검토.json'
STATUS='진행상태.json'
ENGINE=2


def output(home):
    return home/src.ROOT/'학습결과'


def latest(home):
    for f in sorted(output(home).glob('20*/summary.json'),reverse=True):
        try:
            if not coach.entry(f.parent) or not (f.parent/REPORT).is_file():
                continue
            info=auto.read_json(f)
            if info.get('task')=='cutin':
                return f.parent,info
        except (ValueError,OSError):
            continue
    return None,{}


def approved(root):
    raw=root/'realdata'
    if raw.is_symlink() or raw.is_junction():
        raise ValueError('수집 원본 경로 확인 필요')
    for name,item in auto.read_json(root/auto.INDEX).items():
        if not auto.validate(name,item.get('meta',{})) or item.get('kind') not in ('off','on','active'):
            continue
        p=raw/name
        if (not p.is_dir() or p.is_symlink() or p.is_junction() or (p/'verified.json').is_symlink()
                or auto.read_json(p/'verified.json')!=item):
            continue
        if set(item.get('sha256',{}))==set(item['meta']) and all(
               (p/k).is_file() and not (p/k).is_symlink() and (p/k).stat().st_size==m[0]
               for k,m in item['meta'].items()):
            yield p,item


def sources(home):
    cfg=src.settings(home)
    if cfg.get('folder'):
        return [Path(cfg['folder'])]
    roots=list(archive.DEFAULTS)
    profile=auto.profile(home)
    if profile:
        roots.extend(p for p,_ in approved(Path(profile['store'])))
    return roots


def fingerprint(segs,edits):
    return sha256(json.dumps([ENGINE,[src.identity(s) for s in segs],edits],
                             sort_keys=True,allow_nan=False).encode()).hexdigest()


def image_crop(pic,box):
    x1,y1,x2,y2=box[:4]
    w,h=x2-x1,y2-y1
    crop=Image.fromarray(pic).crop((int(x1-w*.55),int(y1-h*.45),int(x2+w*.55),int(y2+h*.45)))
    return np.asarray(crop.convert('L').resize((48,24),Image.Resampling.BILINEAR))


def edited(edits,key,kind,mark,length):
    record=edits.get(key)
    if record is None:
        return kind,mark,False
    y=record['label']
    i=record['index']
    if y not in ('skip','enter','pass') or type(i) is not int or not 4<=i<length:
        raise ValueError('장면 검토 위치를 확인하세요.')
    return y,i,True


def examples(paths,edits,check,log):
    clips=[]
    records=[]
    routes=set()
    positive=set()
    samples=[]
    used=set()
    counts=dict(frames=0,boxes=0,radar=0,lanes=0)
    for n,path in enumerate(paths):
        check()
        log(62+int(n*10/len(paths)),f'좌우 차량 추적과 진입 구분   {n+1} / {len(paths)}')
        meta=src.read(path)
        route=meta['route']
        if path.stem!=meta['source']:
            raise ValueError('관측 파일 식별 오류')
        routes.add(route)
        frames=meta['rows']
        counts['frames']+=len(frames)
        counts['boxes']+=sum(len(row['boxes']) for row in frames)
        counts['lanes']+=sum(bool(r['lanes'] and r['cal']) for r in frames)
        clips.append((path,dict(route=route,rows=[dict(i=r['i'],boxes=r['boxes']) for r in frames])))
        with ZipFile(path) as z:
            cache={}
            for key,block,side,kind,mark,code,confirmed in tracks.scenes(meta,evidence=True):
                check()
                if key in used:
                    continue
                used.add(key)
                label,index,manual=edited(edits,key,kind,mark,len(block))
                windows=tracks.windows(block,side,label,index)
                event=len(records)
                rec=dict(key=key,event=event,clip=path.stem,route=route,number=meta['number'],side=side,
                         weak=kind,original=mark,label=label,mark=index,manual=manual,samples=len(windows),
                         evidence=code,reason=tracks.REASONS[code],confirmation=confirmed,
                         frames=[dict(i=p.frame,t=p.t,box=p.box,gap=round(p.gap(side),4),
                                      center=round(side*p.center,4),speed=round(p.speed*3.6,1),
                                      radar=bool(p.radar)) for p in block])
                records.append(rec)
                for i,y in windows:
                    seq=block[i-3:i+1]
                    pix=[]
                    for point in seq:
                        if point.frame not in cache:
                            cache[point.frame]=src.frame(z,point.frame)
                        pix.append(image_crop(cache[point.frame],point.box))
                    counts['radar']+=int(bool(block[i].radar))
                    if y[-1]:
                        positive.add(route)
                    samples.append(dict(images=np.stack(pix),states=tracks.features(seq,side),
                                        route=route,side=side,event=event,tick=i,y=y,manual=manual))
    included={s['route'] for s in samples}
    valid,hold=models.split(included,positive)
    if not hold and len(routes)>1:
        rest=sorted(routes-included)
        hold=set(rest[:max(1,len(rest)//5)])
    for r in records:
        r['split']=2 if r['route'] in hold else 1 if r['route'] in valid else 0
    data=None
    if samples:
        for s in samples:
            s['split']=records[s['event']]['split']
        data={k:np.stack([s[k] for s in samples]) for k in samples[0]}
    return data,clips,records,hold,counts


def verify_files(folder,models_info):
    for model in models.MODELS:
        row=models_info[model]
        f=folder/(models.STEMS[model]+'.npz')
        if f.is_symlink() or auto.file_hash(f)!=row['sha256']:
            raise ValueError('예측 모델 해시 확인 필요')


def review(folder,info,check,say):
    import cutin_report
    verify_files(folder,info['models'])
    file=folder/'windows.npz'
    if file.is_symlink() or auto.file_hash(file)!=info['windows_hash']:
        raise ValueError('학습자료가 변경되었습니다.')
    with np.load(file,allow_pickle=False) as pack:
        data={k:pack[k] for k in pack.files}
    # The original report is local. Recompute numeric development aggregates so that
    # additional keys or text in a report can never enter an API request.
    _,dev,_=models.masks(data)
    safe={}
    for name,stem in models.STEMS.items():
        with np.load(folder/(stem+'.npz'),allow_pickle=False) as f:
            net={k:f[k] for k in f.files}
        pred=models.predict(name,net,data['states'][dev],data['images'][dev]) if dev.any() else None
        safe[name]={'dev':models.metrics(data,dev,pred)}
    stats=models.statistics(data,safe)
    key=sha256(json.dumps(['cutin',ENGINE,analysis_api.MODEL,stats,info['windows_hash']],
                          sort_keys=True,allow_nan=False).encode()).hexdigest()
    cached=coach.saved_plan(folder,key)
    if cached:
        plan,receipt=cached
    else:
        say('진입 예측 검증 통계 분석 중 · API 크레딧')
        plan,receipt=analysis_api.ask(stats,check,prompt=models.PROMPT)
        receipt['when']=auto.now()
    auto.write_json(folder/coach.PLAN,dict(key=key,plan=analysis_api.validate(plan),receipt=receipt))
    check()
    with tempfile.TemporaryDirectory(dir=folder,prefix='.candidate-') as td:
        work=Path(td)/coach.RESULT
        work.mkdir()
        settings=models.trial_settings(plan)
        tuned=models.experiment(data,settings,work,check,say)
        result=dict(task='cutin',status=models.decision(info['models'],tuned),plan=plan,settings=settings,
                    models=tuned,baseline=info['models'],api=receipt,reused_plan=bool(cached),
                    source_version=info['version'],when=auto.now(),deployment=False,scope='offline_only')
        verify_files(work,tuned)
        auto.write_json(work/'analysis.json',result)
        cutin_report.improvement(work,result)
        check()
        work.rename(folder/coach.RESULT)
    return result['status']


def run(home,roots=None,check=lambda:None,log=lambda n,s:None,automatic=False,offline=False):
    import cutin_report
    base=home/src.ROOT
    if base.is_junction() or base.is_symlink() or output(home).is_symlink() or output(home).is_junction():
        raise ValueError('끼어들기 결과 저장 위치 확인 필요')
    base.mkdir(parents=True,exist_ok=True)
    with auto.exclusive(home/'cutin.lock') as acquired:
        if not acquired:
            raise archive.Stop('다른 끼어들기 학습이 진행 중입니다.')
        check()
        stamp=base/STATUS
        def update(n,text):
            log(n,text)
            auto.write_json(stamp,dict(percent=n,message=text,when=auto.now()))
        try:
            update(1,'광각 영상 및 차량 로그 확인 중')
            notes=[]
            segs=archive.discover(roots if roots is not None else sources(home),notes,check)
            if not segs:
                raise ValueError('광각 영상과 상세 로그가 있는 주행 구간을 찾지 못했습니다.')
            edits=auto.read_json(base/REVIEWS)
            token=fingerprint(segs,edits)
            folder,prior=latest(home)
            if prior.get('token')==token and (not prior.get('models') or offline or (folder/coach.JOB).exists()):
                if prior['models']:
                    verify_files(folder,prior['models'])
                if prior['detector']['sha256'] and auto.file_hash(folder/'vehicle_detector.npz')!=prior['detector']['sha256']:
                    raise ValueError('검출 모델 파일이 변경되었습니다.')
                update(100,'같은 자료의 학습 결과를 재사용합니다.')
                return folder,prior
            path=src.model_path(home)
            src.check_model(path)
            incoming={}
            cfg=auto.profile(home)
            if cfg:
                incoming=dict(approved(Path(cfg['store'])))
            for s in segs:
                check()
                if s.path in incoming:
                    for k,sig in incoming[s.path]['sha256'].items():
                        if k not in auto.LIMITS or auto.file_hash(s.path/k)!=sig:
                            raise ValueError('자동 수집 파일 해시 확인 필요')
            paths,skipped,reused=src.collect(home,segs,check,update)
            notes+=skipped
            if not paths:
                raise ValueError('유효한 관측이 없습니다. '+(skipped[0] if skipped else '기록을 확인하세요.'))
            data,clips,records,hold,counts=examples(paths,edits,check,update)
            output(home).mkdir(parents=True,exist_ok=True)
            folder=output(home)/datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            with tempfile.TemporaryDirectory(dir=folder.parent,prefix='.building-') as td:
                work=Path(td)/folder.name
                work.mkdir()
                det=detector.train(clips,hold,work,path,check,update)
                fitted={}
                sig=None
                splits=[]
                if data is not None:
                    np.savez_compressed(work/'windows.npz',**data)
                    sig=auto.file_hash(work/'windows.npz')
                    fitted=models.experiment(data,models.BASE,work,check,lambda msg:update(85,msg))
                    for m in models.masks(data):
                        positive=m & (data['y'][:,-1]>0)
                        splits.append(dict(drives=len(set(data['route'][m])),samples=int(m.sum()),
                                           events=len(set(data['event'][m])),positive=int(positive.sum()),
                                           positive_events=len(set(data['event'][positive])),
                                           positive_drives=len(set(data['route'][positive]))))
                counts.update({k:sum(r['label']==k for r in records) for k in tracks.LABELS})
                counts['verified']=sum(r['manual'] for r in records)
                counts['withheld']=sum(not r['manual'] and r['evidence'] in tracks.HOLD_REASONS for r in records)
                counts['paired']=sum(not r['manual'] and r['evidence']=='paired' for r in records)
                counts['unconfirmed_training']=sum(not r['manual'] and r['label']=='review' and r['samples']>0 for r in records)
                if counts['unconfirmed_training']:
                    raise ValueError('확인 필요 장면이 입력에 섞였습니다.')
                info=dict(version=pipeline.VERSION,engine=ENGINE,task='cutin',token=token,when=auto.now(),
                          automatic=automatic,segments=len(paths),skipped=len(skipped),reused=reused,
                          drives=len({m['route'] for _,m in clips}),detector=det,models=fitted,settings=models.BASE,
                          samples=0 if data is None else len(data['y']),splits=splits,counts=counts,
                          deployment=False,scope='offline_only',notes=notes,windows_hash=sig)
                update(93,'모델 파일과 장면 비교 보고서 확인 중')
                auto.write_json(work/'summary.json',info)
                auto.write_json(work/'scenes.json',records)
                cutin_report.write(work,info,records,data)
                if fitted:
                    verify_files(work,fitted)
                    if not offline:
                        coach.queue(work)
                check()
                if fingerprint(segs,auto.read_json(base/REVIEWS))!=token:
                    raise ValueError('자료나 장면 표시가 바뀌었습니다. 다시 시작하세요.')
                work.rename(folder)
            if fitted and not offline:
                coach.process(home,folder,check,lambda msg:update(97,msg))
            update(100,'PC 학습 완료 · 차량 전송 없음' if fitted else '장면 검토 필요 · 진입과 비진입 자료를 더 모아 주세요.')
            return folder,info
        except archive.Stop:
            update(0,'학습 중지 · 이전 결과 유지')
            raise
        except Exception as exc:
            update(0,'확인 필요 · '+str(exc)[:120])
            raise


def automatic(home,root,check,say):
    """Train once per newly confirmed collection, even if the device is now unplugged."""
    cfg=src.settings(home)
    items=list(approved(root))
    if not items or cfg.get('automatic') is not True:
        return
    base=home/src.ROOT
    base.mkdir(parents=True,exist_ok=True)
    state=base/'자동학습.json'
    signature=sha256(json.dumps([ENGINE,sorted((p.name,r['sha256']) for p,r in items)],
                               sort_keys=True).encode()).hexdigest()
    if auto.read_json(state).get('signature')==signature:
        return
    def poll():
        check()
        if src.settings(home).get('automatic') is not True or (base/'중지.request').is_file():
            raise archive.Stop('끼어들기 학습 중지')
    try:
        roots=[*archive.DEFAULTS,*(p for p,_ in items)]
        if cfg.get('folder'):
            roots.append(Path(cfg['folder']))
        folder,info=run(home,roots,poll,lambda n,s:say('끼어들기 · '+s),automatic=True)
        auto.write_json(state,dict(signature=signature,result=folder.name,when=info['when']))
    except archive.Stop:
        check()
        return
