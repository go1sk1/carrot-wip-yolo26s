"""Evaluate the real-drive readout on excluded drives. The simulator runs separately."""
from __future__ import annotations

import base64
from collections import defaultdict
import csv
from io import BytesIO
import json
from pathlib import Path
import hashlib
from types import SimpleNamespace

import numpy as np
from PIL import Image

import archive
import auto_import as auto
import cnn_gru
import front_capture as front
import hybrid_study
import pipeline
import camera_replay as optics
import turn_replay
import turn_gap
import turn_station
import turn_progress
import turn_history
import turn_return
import road_metrics as road
import turn_models as tm
import turn_motion
import turn_path
from simulation_link import SHA, comparison_path, doc, plain, sha

NAMES={'comma':'콤마','before':'기존 결합','motion':'실주행 재학습','joint':'재학습 + 콤마'}
ANGLES={'comma':'콤마 환산','independent':'독립 결합','paired':'운전자 추정'}
STEPS=(.5,1.,1.5,2.,2.5,3.)
MAX_PREVIEWS=2400


def wheel_rows(folder):
    """Only numeric data from the preceding held-out steering study is consumed."""
    file=plain(folder/'보정비교.csv')
    if not file.is_file():
        return {}
    labels={v:k for k,v in hybrid_study.LABELS.items()}
    rows={}
    with file.open(encoding='utf-8-sig',newline='') as stream:
        for line in csv.DictReader(stream):
            key=(int(line['회전 번호']),int(line['광각 프레임']),int(line['촬영 ns']))
            phase=labels[line['구간']]
            step=float(line['예측 시간 초'])
            row=rows.setdefault(key,dict(phase=phase,fold=int(line['검증 그룹']),
                                         truth=[],comma=[],independent=[],paired=[]))
            n=len(row['truth'])
            if (n>=6 or STEPS[n]!=step or row['phase']!=phase
                    or row['fold']!=int(line['검증 그룹']) or row['fold']<1):
                raise ValueError('핸들각 검증 구간 또는 시각 불일치')
            for name,title in (('truth','수동 실측 °'),('comma','콤마 환산 °'),
                               ('independent','독립 결합 °'),('paired','운전자 추정 °')):
                row[name].append(float(line[title]))
    for r in rows.values():
        if len(r['truth'])!=6 or not np.isfinite([r[k] for k in ('truth',*ANGLES)]).all():
            raise ValueError('핸들각 검증 수치 누락')
    return rows


def _verify_angle(row,wheel):
    if (not np.allclose(row['wheel_deg'],wheel['truth'],atol=.00055,rtol=0)
            or not np.allclose(row['comma_deg'],wheel['comma'],atol=.00055,rtol=0)):
        raise ValueError('실측 또는 콤마 환산 핸들각과 이전 검증 자료가 일치하지 않습니다.')


def _identity(id_,row):
    route=row['route']
    clip=f"{route}--{row['number']}"
    if not auto.SEG.fullmatch(clip) or not row['key'].startswith(route+'--'):
        raise ValueError('회전 주행과 영상 구간 불일치')
    return id_,row['frame'],row['stamp_ns']


def samples(session,check):
    """The supplemental pre/exit rows may be scored, never used as training labels."""
    core=turn_path.manual_examples(session.folder,session.info,supervised=True)
    by_key={r['key']:r for r in session.info['records'] if r['frames']}
    angles=wheel_rows(session.folder)
    cache=plain(session.root/'학습자료')
    used=[]
    for key,r in by_key.items():
        check()
        stem,digest=r['source']
        path=plain(cache/(stem+'.npz'))
        if sha(path)!=digest:
            raise ValueError('수동 주행 원본 불일치')
        data=pipeline.load_examples(path,stem)
        if not data or data[0]!=pipeline.OFF:
            raise ValueError('수동 주행 캐시를 열 수 없습니다.')
        entries=data[1]
        for j in range(cnn_gru.STEPS-1,len(entries)):
            if not cnn_gru.continuous([u['sec'] for u in entries[j+1-cnn_gru.STEPS:j+1]]):
                continue
            entry=entries[j]
            tag=_identity(r['id'],entry)
            if (entry['key']!=key or core['id'][len(used)]!=r['id']
                    or not np.array_equal(entry['y'],core['y'][len(used)])):
                raise ValueError('학습 자료의 실측 경로 순서 불일치')
            wheel=angles.get(tag)
            if wheel:
                _verify_angle(entry,wheel)
            used.append((r,entry,'main',wheel))
    if len(used)!=len(core['x']):
        raise ValueError('학습 자료의 공통 표본 수가 다릅니다.')
    # Old extra caches are not authoritative. Require an exact completed record,
    # both frame and monotonic timestamp, all six manual angles and model timings.
    wanted={k for k,v in angles.items() if v['phase']!='main'}
    extra={}
    if wanted:
        for file in sorted(plain(cache/'진입복귀').glob('*.npz')):
            check()
            if not SHA.fullmatch(file.stem) or file.is_symlink() or file.is_junction():
                continue
            data=pipeline.load_examples(file,file.stem)
            if not data or data[0]!=pipeline.OFF:
                continue
            for item in data[1]:
                rec=by_key.get(item['key'])
                if not rec:
                    continue
                key=_identity(rec['id'],item)
                if key not in wanted or item.get('phase')!=angles[key]['phase']:
                    continue
                _verify_angle(item,angles[key])
                if key in extra and any(not np.array_equal(extra[key][1][n],item[n])
                                        for n in ('x','scene','y','turn_context','comma')):
                    raise ValueError('같은 추가 표본에 서로 다른 주행 자료가 있습니다.')
                extra[key]=(rec,item,item['phase'],angles[key])
    main=len(used)
    used.extend(extra[k] for k in sorted(extra))
    if len(used)>main:
        more=[row[1] for row in used[main:]]
        def ns(name):
            return np.asarray([r.get(name,0) for r in more],np.int64)
        pub=ns('published_ns')
        pairs=turn_motion.paired([r['comma'] for r in more],ns('stamp_ns'),ns('model_ns'),pub,pub,ns('main_id')>0)
        added={'id':[r['id'] for r,*_ in used[main:]],'paired':pairs}
        for key in core:
            tail=added[key] if key in added else np.asarray([r[key] for r in more])
            core[key]=np.concatenate((core[key],tail))
    return core,used,main,len(wanted)-len(extra)


def validation_dir(session):
    return comparison_path(session,session.motion_folder/'분리검증'/session.motion)


def validation_files(session,data):
    """An optional full validation has one network for each held-out set of drives."""
    if not session.motion:
        return {}
    root=validation_dir(session)
    file=plain(root/'목록.json')
    if not file.exists():
        return {}
    index=doc(file)
    groups=tm.groups(data['route'])
    expected=dict(source=sha(session.folder/'summary.json'),model=session.motion,base=session.parent,
                  session=session.folder.name)
    if (any(index.get(k)!=v for k,v in expected.items())
            or len(index['folds'])!=len(groups)):
        raise ValueError('회차와 경로 모델 분리 검증 기록이 다릅니다.')
    models={}
    for i,mask in enumerate(groups,1):
        record=index['folds'][str(i)]
        routes=sorted(set(data['route'][mask]))
        path=plain(root/f'group-{i}.npz')
        if (record['excluded']!=routes or record['train']!=sorted(set(data['route'][~mask]))
                or path.stat().st_size>32<<20 or sha(path)!=record['sha256']):
            raise ValueError('분리 검증 주행 또는 가중치 해시 불일치')
        models[i]=path
    return models


def held_out(data,main,check,progress,files=None):
    """All fit operations, including proposal calibration, exclude the scored drives."""
    core={k:v[:main] for k,v in data.items()}
    groups=tm.groups(core['route'])
    n=len(data['id'])
    split=np.zeros(n,int)
    preds={'comma':data['paired']}
    if len(groups)<3:
        # The motion readout itself needs two separate training drives.
        return preds,split
    for label in ('before','motion','joint'):
        preds[label]=np.full_like(data['y'],np.nan,dtype=np.float64)
    for i,mask in enumerate(groups,1):
        check()
        progress(4+round(24*(i-1)/len(groups)),f'주행 분리 검증 {i} / {len(groups)}')
        test=np.isin(data['route'],core['route'][mask])
        if np.any(split[test]) or not np.array_equal(test[:main],mask):
            raise ValueError('검증용 주행 분리 실패')
        split[test]=i
        feat=tm.inputs(data,test)
        if files:
            full=tm.load(tm.FUSION,files[i])
            base={k:v for k,v in full.items() if k not in ('path','motion')}
        else:
            train={k:v[~mask] for k,v in core.items()}
            base=tm.fit_fusion(core,~mask,turn_motion.PROPOSAL,check)[tm.FUSION]
            full=dict(base,motion=turn_motion.train(train,check))
        preds['before'][test]=tm.predict(tm.FUSION,base,feat)[0]
        preds['motion'][test]=tm.predict(tm.FUSION,full,feat)[0]
        if full['motion']['support'][0]:
            preds['joint'][test]=tm.predict(tm.FUSION,full,dict(feat,paired=data['paired'][test]))[0]
    if not np.all(split):
        raise ValueError('현재 학습 회차와 다른 주행이 섞였습니다.')
    return preds,split


def replay(session,data):
    """Exact model replay is a diagnostic only. Never use this for the held-out score."""
    if not session.motion:
        return {}
    file=plain(session.motion_folder/
               ('fusion_path_'+session.motion+'.npz'))
    payload=file.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=session.motion:
        raise ValueError('경로 재학습 가중치가 바뀌었습니다.')
    model=tm.load(tm.FUSION,BytesIO(payload))
    if not all(k in model for k in ('motion','path')):
        raise ValueError('실제 주행 경로의 가중치 누락')
    batch=tm.inputs(data,slice(None))
    solo=tm.predict(tm.FUSION,model,batch)[0]
    out={'loaded':solo}
    if model['motion']['support'][0]:
        out['loaded_joint']=tm.predict(tm.FUSION,model,dict(batch,paired=data['paired']))[0]
    return out


def _as_list(x):
    return np.asarray(x,dtype=float).round(5).tolist() if np.isfinite(x).all() else None


def summarize(data,pred,used,main):
    ids=data['id']
    real=data['y']
    paths={k:v for k,v in pred.items() if np.isfinite(v).all((1,2)).any()}
    common=np.logical_and.reduce([np.isfinite(v).all((1,2)) for v in paths.values()])
    phases=np.array([r[2] for r in used])
    wheel=np.array([r[-1] is not None for r in used])
    def score(mask):
        stats={}
        match=mask & common
        if len(paths)>1 and match.any():
            keys=ids[match]
            allrows=np.ones(len(keys),bool)
            cur={k:v[match] for k,v in paths.items()}
            geom=road.measure(real[match],cur)
            stats=road.summarize(geom,keys,allrows)
            stats['per_frame']={}
            for name,v in cur.items():
                err=np.linalg.norm(v-real[match],axis=2)
                stats['paths'][name]['position_m']=road.mean_by_turn(err,keys,allrows)
                stats['per_frame'][name]=dict(position_m=err.mean(axis=0).round(6).tolist())
                for col,val in geom['paths'][name].items():
                    stats['per_frame'][name][col]=road.mean_by_turn(val,np.arange(len(val)),allrows)
        w=mask & wheel
        ae={}
        if w.any():
            values=[r[-1] for r,keep in zip(used,w) if keep]
            for name in ANGLES:
                err=np.array([np.abs(np.subtract(v[name],v['truth'])) for v in values])
                ae[name]=road.mean_by_turn(err,ids[w],np.ones(len(err),bool))
        return dict(n=int(mask.sum()),common=int(match.sum()),turns=len(np.unique(ids[match])),
                    geometry=stats,angle_count=int(w.sum()),angles=ae)
    groups={p:score(phases==p) for p in ('main','before','exit')}
    groups.update({str(num):score((ids==num) & (phases=='main')) for num in np.unique(ids[:main])})
    return groups


def _camera_tag(r):
    return f"{r['route']}--{r['number']}"


def _encode(image):
    out=BytesIO()
    Image.fromarray(image).save(out,'JPEG',quality=83)
    return base64.b64encode(out.getvalue()).decode('ascii')


def _front_images(root,segment,entries,check,*,projected=None):
    """Use camera frame IDs and timestamps from the signed-off raw segment only."""
    loc=plain(root/front.FOLDER/segment)
    raw=plain(root/'realdata'/segment)
    if not raw.exists():
        return {}
    proof=doc(raw/'verified.json')
    log=plain(raw/'rlog.zst')
    if proof.get('kind')!='off' or sha(log)!=proof['sha256']['rlog.zst']:
        raise ValueError('촬영 시각 로그 해시 불일치')
    sequence=[]
    calibration=optics.Calibration()
    wide_seq=[]
    by_id={}
    wide={}
    for kind,event in archive.events(log,check):
        if kind=='liveCalibration' and projected is not None:
            calibration.add(event)
        if kind=='roadEncodeIdx':
            e=event.roadEncodeIdx
            if (e.segmentId!=len(sequence) or e.frameId in by_id or e.len<=0
                    or e.segmentNum!=int(segment.rsplit('--',1)[1]) or e.timestampEof<=0
                    or sequence and sequence[-1][2]>=e.timestampEof):
                raise ValueError('일반 전방 프레임 인덱스 불일치')
            by_id[e.frameId]=e.segmentId
            sequence.append((e.segmentId,e.frameId,e.timestampEof,e.len,e.flags))
        elif kind=='wideRoadEncodeIdx':
            e=event.wideRoadEncodeIdx
            if e.frameId in wide or e.segmentNum!=int(segment.rsplit('--',1)[1]):
                raise ValueError('광각 프레임 인덱스 불일치')
            if len(wide_seq)!=e.segmentId or e.len<=0:
                raise ValueError('광각 영상 촬영 순서 불일치')
            wide[e.frameId]=(e.timestampEof,e.segmentId)
            wide_seq.append((e.segmentId,e.frameId,e.timestampEof,e.len,e.flags))
    targets={}
    poses={}
    need={}
    for row in entries:
        fid=row['frame']
        if fid not in wide or wide[fid][0]!=row['stamp_ns']:
            raise ValueError('광각 촬영 시각 불일치')
        if not row.get('img'):
            need[wide[fid][1]]=row
        idx=by_id.get(row.get('main_id',row['frame']))
        if idx is None:
            continue
        skew=sequence[idx][2]-row['stamp_ns']
        if row.get('model_ns') and sequence[idx][2]!=row['model_ns']:
            continue
        if projected is not None and row.get('main_id',0)>0 and row.get('model_ns',0)>0:
            pose=calibration.at(row['stamp_ns'],sequence[idx][2])
            if pose is not None:
                poses[row['frame']]=pose
        if abs(skew)<=20_000_000:
            targets[idx]=(row['frame'],round(skew/1e6,5))
    snapshots={}
    paired=bool(targets and loc.exists() and front._local(root/front.FOLDER,segment,
                proof['sha256']['ecamera.hevc'],proof['sha256']['rlog.zst'],None,{}))
    # In batches so memory usage does not scale with the duration of a recording.
    if paired and poses:
        video=plain(raw/'ecamera.hevc')
        if sha(video)!=proof['sha256']['ecamera.hevc']:
            raise ValueError('광각 파일 해시 불일치')
        def decode_pair(file,records,selection):
            seg=SimpleNamespace(video=file)
            def collect(hardware):
                return {selection[idx]:img for idx,img in archive.decode(
                        seg,records,set(selection),check,(optics.W,optics.H),hardware=hardware)}
            try:
                return collect(True)
            except (OSError,ValueError,RuntimeError,ImportError):
                check()
                return collect(False)
        ids=sorted(poses)
        for i in range(0,len(ids),110):
            check()
            use=set(ids[i:i+110])
            left=decode_pair(loc/front.VIDEO,sequence,{a:b[0] for a,b in targets.items() if b[0] in use})
            right=decode_pair(video,wide_seq,{wide[fid][1]:fid for fid in use})
            if set(left)!=use or set(right)!=use:
                raise ValueError('두 카메라 동일 시점 디코드 누락')
            def preview(rgb):
                return np.asarray(Image.fromarray(rgb).resize((320,200),Image.Resampling.BILINEAR))
            for fid in use:
                projected[segment,fid]=optics.project(left[fid],right[fid],poses[fid])
                snapshots[fid]=_encode(preview(left[fid]))
                j=wide[fid][1]
                if j in need:
                    need.pop(j)['img']=_encode(preview(right[fid]))
            del left,right
    def read(file,frames,select):
        def decode(hardware):
            seg=SimpleNamespace(video=file)
            images={idx:_encode(img) for idx,img in
                    archive.decode(seg,frames,set(select),check,hardware=hardware)}
            if len(images)!=len(select):
                raise ValueError('카메라 사진 수 불일치')
            return images
        try:
            return decode(True)
        except (OSError,ValueError,RuntimeError,ImportError):
            check()
            return decode(False)
    if need:
        video=plain(raw/'ecamera.hevc')
        if sha(video)!=proof['sha256']['ecamera.hevc']:
            raise ValueError('광각 파일 해시 불일치')
        for idx,picture in read(video,wide_seq,need).items():
            need[idx]['img']=picture
    if not paired:
        return {}
    missing={i:val for i,val in targets.items() if val[0] not in snapshots}
    if missing:
        for i,image in read(loc/front.VIDEO,sequence,missing).items():
            snapshots[targets[i][0]]=image
    return {fid:(snapshots[fid],dt) for fid,dt in targets.values()}


def get_images(session,used,check,progress,*,projected=None):
    """Resolve each intersecting minute just once, even for consecutive turns."""
    select=defaultdict(list)
    display=set(np.linspace(0,len(used)-1,min(MAX_PREVIEWS,len(used)),dtype=int).tolist())
    for i,(_,row,_,_) in enumerate(used):
        if i in display:
            select[_camera_tag(row)].append(row)
    camera={}
    notes=[]
    for idx,(tag,need) in enumerate(select.items(),1):
        check()
        progress(30+round(47*(idx-1)/len(select)),f'일반 전방과 광각을 맞추는 중 {idx} / {len(select)}')
        try:
            camera[tag]=_front_images(session.root,tag,need,check,projected=projected)
        except archive.Stop:
            raise
        except (OSError,ValueError,TypeError,KeyError,RuntimeError) as exc:
            notes.append(f"{tag} · {str(exc)[:150]}")
    return camera,display,notes

def course_forecast(session,data,main,forecast,check,progress,*,detail=None):
    """Training labels are limited to paired core frames of other drives."""
    if not session.motion or 'joint' not in forecast:
        return {}
    import course_learning as local
    if not session.weights.get('v5',{}).get('balance') and not local.library(session.root).exists():
        return {}
    progress(28,'가상 코스와 수동 회전을 주행별로 분리해 검증')
    train,meta=local.for_session(session,check)
    _,paired=local.paired_rows(data,main)
    if (not np.isfinite(forecast['joint'][paired]).all()
            or len(set(data['route'][:main][paired[:main]]))<3):
        return {}
    mixed,raw,_=local.folds(train,data,main,forecast['joint'],check)
    check()
    net,count=local.train_full(train,data,main,check=check)
    code=local.save(session,net,meta,count)
    forecast['mixed']=mixed
    release,weights=turn_return.predict(dict(data,comma=data['paired']),raw,mixed)
    forecast['release']=release
    forecast['progress']=turn_progress.predict(data['x'],data['scene'],data['stamp_ns'],data['route'],
                                               data['paired'],raw,release,weights)
    forecast['trace']=turn_history.predict(data['x'],data['scene'],data['stamp_ns'],data['route'],
                                          data['paired'],forecast['progress'])
    if detail is not None:
        detail['raw']=raw
    return dict(sha256=code,manual=count,simulation=len(train[0]),
                courses=len(np.unique(train[2])),format=meta['format'],config=local.CONFIG,
                predictor=turn_return.REV,refinement=turn_progress.REV,history=turn_history.REV,
                approach=int((weights[:,0]>.01).sum()),
                returning=int((weights[:,1]>.01).sum()))


def study(session,check,progress):
    progress(1,'수동 주행 자료와 기록 해시 확인')
    data,used,main,missing=samples(session,check)
    files=validation_files(session,{k:v[:main] for k,v in data.items()})
    forecast,fold=held_out(data,main,check,progress,files)
    observations=turn_replay.prepare(data,used)
    if session.weights.get('v5',{}).get('balance'):
        observations.update(side=np.array([1 if q[0]['direction']=='우회전' else -1 for q in used],np.int8),
                            equiv=np.array([q[1]['comma_deg'][1] for q in used]))
    detail={}
    candidate=course_forecast(session,observations,main,forecast,check,progress,detail=detail)
    names=dict(NAMES)
    if candidate:
        names['mixed']='코스 학습 후보'
        names['release']='진입·복귀 개선 예측'
        names['progress']=turn_progress.NAME
        names['trace']=turn_history.NAME
    audit={}
    alerts=[None]*len(used)
    if session.motion and 'joint' in forecast and np.isfinite(forecast['joint']).all((1,2)).any():
        copies,alerts=turn_replay.evaluate(observations,forecast)
        forecast.update(copies)
        names.update(prior=turn_replay.OLDER,vehicle=turn_replay.NEWER,refined=turn_replay.PROPOSED)
        audit=dict(source=turn_replay.BRANCH,previous=turn_replay.REFERENCE,
                   observer=turn_replay.VOTER,consistency=turn_replay.refined.REV,**turn_replay.counts(alerts,data['id']))
        if 'raw' in detail:
            bank=dict(forecast,**detail)
            first=turn_gap.predict(observations['x'],observations['turn_context'],
                                   bank,copies['refined'],alerts)
            estimates=turn_station.extend(first,bank,alerts)
            audit['first_gap']=turn_gap.score(data['id'],alerts,first)
            audit['gap']=dict(turn_gap.score(data['id'],alerts,estimates),version=turn_station.REV)
            for event,estimate in zip(alerts,estimates):
                if estimate:
                    event['gap']=estimate
    metrics=summarize(data,forecast,used,main)
    loaded=replay(session,data)
    projections={}
    camera,display,notes=get_images(session,used,check,progress,projected=projections)
    progress(77,'실제 카메라 높이와 각도를 반영한 가상 모델 검증')
    transfer=optics.assess(data,used,forecast,projections,check)
    projections.clear()
    progress(78,'실측 핸들각과 예측 경로 대조')
    rows=[]
    for i,(record,item,phase,wheel) in enumerate(used):
        if i%50==0:
            check()
        fid=item['frame']
        stamp=item['stamp_ns']
        picture=item.get('img','') if i in display else ''
        if picture and (len(picture)>200000 or not base64.b64decode(picture,validate=True).startswith(b'\xff\xd8')):
            raise ValueError('광각 사진 형식 오류')
        front_jpeg,dt=camera.get(_camera_tag(item),{}).get(fid,('',None))
        if picture and front_jpeg and abs(dt)>20:
            raise ValueError('두 카메라 촬영 시각 불일치')
        paths={name:_as_list(values[i]) for name,values in forecast.items()}
        paths.update({name:_as_list(values[i]) for name,values in loaded.items()})
        if paths['comma'] is None:
            paths['joint']=paths['loaded_joint']=None
        hand={'truth':_as_list(data['wheel_deg'][i])}
        if wheel:
            hand.update({name:wheel[name] for name in ANGLES})
        rows.append(dict(id=record['id'],direction=record['direction'],phase=phase,
                         frame=fid,ns=stamp,sec=float(item['sec']),fold=int(fold[i]),
                         speed=float(item['kph']),now=round(-float(data['x'][i,10]),3),
                         hand=hand,paths=paths,alert=alerts[i],truth=_as_list(data['y'][i]),
                         wide=picture,front=front_jpeg if picture else '',dt=dt if picture else None))
    rows.sort(key=lambda row:(row['id'],row['ns']))
    for a,b in zip(rows,rows[1:]):
        if a['id']==b['id'] and a['ns']>=b['ns']:
            raise ValueError('동일한 촬영 시각이 중복되었습니다.')
    count={name:sum(bool(r[name]) for r in rows) for name in ('front','wide')}
    count.update(pairs=len({r['id'] for r in rows if r['front']}),total=len(rows),omitted=missing)
    return dict(rows=rows,metrics=metrics,images=count,notes=notes,complete=bool(files),
                audit=audit,transfer=transfer,
                source_hash=sha(session.folder/'summary.json'),names=names,angles=ANGLES,candidate=candidate,
                replay=bool(loaded),folds=len(set(fold)-{0}))


def export_rows(path,rows):
    cols=['회전 번호','구간','검증 그룹','프레임','촬영 ns','진입 기준 초','속도 km/h','전방 광각 차이 ms',
          '예측 시간 초','직전 핸들각','수동 실측 °','콤마 환산 °','독립 결합 °','운전자 추정 °']
    names=dict(NAMES)
    if rows and 'mixed' in rows[0]['paths']:
        names['mixed']='코스 학습 후보'
        names['release']='진입·복귀 개선 예측'
        names['progress']=turn_progress.NAME
        names['trace']=turn_history.NAME
    if rows and 'progress' not in rows[0]['paths']:
        names.pop('progress',None)
    if rows and 'trace' not in rows[0]['paths']:
        names.pop('trace',None)
    if rows and 'vehicle' in rows[0]['paths']:
        names.update(prior=turn_replay.OLDER,vehicle=turn_replay.NEWER,refined=turn_replay.PROPOSED)
    cols.extend(['기준 이동거리 m','수동 편차 m','기존 이동 m','기기판 모의 이동 m','기기판 모의 상태','PC 보완 이동 m','PC 보완 상태',
                 'PC 한 지점 편차 예측 m','PC 한 지점 판단 근거','PC 1차 편차 예측 m','직전 예측 일치로 확장'])
    for label in ['실측',*names.values(),'저장본 재생','저장본 + 콤마 재생']:
        cols.extend([label+' 전방 m',label+' 오른쪽 m'])
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(cols)
        for r in rows:
            head=[r['id'],hybrid_study.LABELS[r['phase']],r['fold'],r['frame'],r['ns'],r['sec'],r['speed'],r['dt']]
            for j,h in enumerate(STEPS):
                angles=[r['hand'].get(key,[None]*6)[j] for key in ('truth',*ANGLES)]
                points=list(r['truth'][j])
                for key in (*names,'loaded','loaded_joint'):
                    path=r['paths'].get(key)
                    points.extend(path[j] if path is not None else [None,None])
                alert=r.get('alert') or {}
                old,new=alert.get('prior',{}),alert.get('vehicle',{})
                audit=[alert.get('station'),alert.get('wanted'),old.get('actual'),new.get('actual'),new.get('reason'),
                       alert.get('refined',{}).get('actual'),alert.get('refined',{}).get('reason'),
                       alert.get('gap',{}).get('estimate_m'),alert.get('gap',{}).get('reason'),
                       alert.get('gap',{}).get('first_m'),alert.get('gap',{}).get('extended')]
                w.writerow(head+[h,r['now']]+angles+audit+points)
