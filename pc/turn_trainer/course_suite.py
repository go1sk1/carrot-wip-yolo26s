"""Deterministic multi-road feedback suite and resumption, on this PC only."""
from __future__ import annotations
import csv
from datetime import datetime
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

import auto_import as auto
import course_drive as drive
import course_aligned as aligned
import turn_progress
import course_extension as extra
import course_learning as learn
import course_report as report
import course_sensor as sensor
import course_run as run
import guide_challenge as challenge
import guide_inference as lens
import simulation_job as job
import simulation_link as link
import turn_replay
import turn_return

EDITION='compare-5'
STUDIES='고정경로검증.json'
CSV='코스별결과.csv'
INDEX='코스시험.json'
PARTS={'test':'기본 시험','stress':'한계 시험','blind':'환경 변화 시험',**sensor.SCENES}
OBSERVED=('aligned',*sensor.LIMITED,'old','adjusted','guided','corridor')


def plan():
    cases=[(group,c,p) for group in ('test','stress','blind') for c in
          (challenge.reserved() if group=='blind' else run.courses(group)) for p in (False,True)]
    if len(cases)!=264 or len({(c.name,p) for g,c,p in cases})!=264:
        raise ValueError('도로 구성 중복')
    return cases


def expanded():
    jobs=plan()+[(mode,c,False) for c in sensor.roads() for mode in sensor.SCENES]
    if len(jobs)!=360 or len({(g,c.name,p) for g,c,p in jobs})!=len(jobs):
        raise ValueError('시야 시험 목록 오류')
    return jobs


def key(session,candidate):
    return dict(edition=EDITION,engine=run.ENGINE,loop=drive.LOOP,protocol=extra.PROTOCOL,
                alignment=aligned.REV,refinement=turn_progress.REV,
                version=job.VERSION,sensor=sensor.EDITION,consistency=turn_replay.refined.REV,
                confirmation_ns=turn_replay.refined.WINDOW_NS,
                base=session.parent,motion=session.motion,candidate=candidate,
                release=turn_return.REV,observer=turn_replay.VOTER,vision=lens.SHA256,
                graph=run.sm.COMMA_SHA,lookahead=report.CAMERA_SETUP)


def reference(c):
    _,s=run.reference(c)
    peak=float(abs(s[:,7]).max())
    outside=float(np.sum(abs(s[:,7])>c.width/2.)*run.DT)
    valid=bool(not outside and not s[:,9].any() and s[-1,6]>=c.length+5.
               and abs(s[-1,2]-math.radians(c.angle)*c.sign)<math.radians(15.))
    return dict(valid=valid,maximum=peak,outside=outside,saturated=int(s[:,9].sum()))


def base_names(part):
    return ('comma','old','adjusted','mixed') if part=='blind' else tuple(drive.NAMES)


def verify(row,c,part,partial,identity):
    if (row['model']!=identity['motion'] or row['candidate']!=identity['candidate']
            or row['loop']!=drive.LOOP or row['case']!=c.info() or row['part']!=part
            or row['partial']!=partial or row['handoff']!=drive.STARTS[int(partial)]
            or type(row['valid'])!=bool or type(row['reference']['valid'])!=bool):
        raise ValueError('코스, 인계 또는 학습본이 다릅니다.')
    scores=row['scores']
    exposure=part in sensor.SCENES
    if exposure and (row.get('mode')!=part or row.get('sensor')!=sensor.EDITION):
        raise ValueError('시야 비교 설정이 다릅니다.')
    expected=set(sensor.CHALLENGE) if exposure else set(base_names(part))|set(extra.NAMES)|set(lens.NAMES)|set(sensor.NAMES)
    expected.update(aligned.NAMES)
    if set(scores)!=expected:
        raise ValueError('비교 모델 누락')
    if identity.get('alignment')!=aligned.REV or identity.get('refinement')!=turn_progress.REV:
        raise ValueError('동일 거리 시험과 가감속 보완 예측의 버전을 확인하세요.')
    aligned.validate(scores)
    first=row['first']
    if (type(first)!=int or first<1 or first>=run.scan_time(c)
            or not np.isfinite(np.asarray(row['route'],float)).all()):
        raise ValueError('시작 시각 또는 도로 좌표 오류')
    shared=scores['comma']['track'][0]
    for name,item in scores.items():
        if name in ('sight','guided','corridor','blend','aligned') and item['camera_model']!=identity['vision']:
            raise ValueError('촬영 조건 모델이 다릅니다.')
        if (exposure or name in sensor.NAMES or name in aligned.NAMES) and item.get('sensor')!=identity['sensor']:
            raise ValueError('시야 비교 버전이 다릅니다.')
        if not exposure and name in extra.NAMES and item['protocol']!=identity['protocol']:
            raise ValueError('비교 규칙이 다릅니다.')
        track=item['track']
        data=np.asarray(track,float)
        if (data.shape!=(len(track),10) or len(track)<2 or not np.isfinite(data).all()
                or item.get('start',first)!=first or track[0][:8]!=shared[:8]
                or not np.array_equal(data[:,0],np.arange(first,first+len(track)))
                or len(track)>run.scan_time(c)+run.FPS*3-first
                or abs(data[:,8]).max()>.1500001 or (name not in OBSERVED and item['active'])
                or not np.isin(data[:,9],(0.,1.)).all()):
            raise ValueError('제어 인계 시점이나 계산 범위가 다릅니다.')
        if item['alias'] is not None and (name not in ('old','adjusted') or item['alias']!='comma'
                                          or track!=scores['comma']['track']):
            raise ValueError('동일 경로 재사용 검사 실패')
        check=drive._result(track,item['result'],c.width,item['reasons'],item['alias'])
        if any(item[k]!=v for k,v in check.items()):
            raise ValueError('비교 결과가 시간별 위치와 일치하지 않습니다.')
    return row


def _hash(body):
    return hashlib.sha256(body).hexdigest()


def cache(folder,identity,group,c,partial,make):
    """Persist only a completed handoff. Reject truncated or interchanged records."""
    suffix='b' if partial else 'a'
    if group in sensor.SCENES:
        suffix+='-'+group
    path=link.plain(folder/(c.name+'-'+suffix+'.json.gz'))
    def load(file):
        if file.stat().st_size>4<<20:
            raise ValueError('코스 캐시 크기 초과')
        with gzip.open(file,'rb') as f:
            data=f.read((12<<20)+1)
        if len(data)>12<<20:
            raise ValueError('코스 기록 압축 해제 크기 초과')
        item=json.loads(data)
        if item['identity']!=identity or item['sha256']!=_hash(learn.encoded(item['row'])):
            raise ValueError('이전 코스 기록의 모델 또는 해시 불일치')
        return verify(item['row'],c,group,partial,identity)
    if path.is_file():
        return load(path)
    row=verify(make(),c,group,partial,identity)
    item=dict(identity=identity,row=row,sha256=_hash(learn.encoded(row)))
    with tempfile.TemporaryDirectory(dir=folder,prefix='.part-') as tmp:
        file=Path(tmp)/path.name
        file.write_bytes(gzip.compress(learn.encoded(item),compresslevel=6,mtime=0))
        if row!=load(file):
            raise ValueError('코스 시험 저장 검증 실패')
        os.replace(file,path)
    return row


def summary(rows):
    groups={}
    for name in dict.fromkeys(['all',*PARTS]):
        block=[r for r in rows if name=='all' or r['part']==name]
        eligible=[r for r in block if r['valid'] and r['reference']['valid']]
        models={}
        for label in dict.fromkeys([*drive.NAMES,*extra.NAMES,*lens.NAMES,*sensor.NAMES,*aligned.NAMES]):
            pairs=[(r['scores'][label],r['scores']['comma']) for r in eligible if label in r['scores']]
            if not pairs:
                continue
            models[label]=dict(n=len(pairs),passed=sum(a['success'] for a,b in pairs),
                               active=sum(a['active']>0 for a,b in pairs),
                               more=sum(a['under'] for a,b in pairs),less=sum(a['over'] for a,b in pairs),
                               rescued=sum(bool(a['success'] and not b['success']) for a,b in pairs),
                               lost=sum(bool(b['success'] and not a['success']) for a,b in pairs),
                               peak_mean=float(np.mean([a['maximum'] for a,b in pairs])),
                               peak_p95=float(np.percentile([a['maximum'] for a,b in pairs],95)),
                               outside_s=float(sum(a['outside'] for a,b in pairs)))
        comparison={}
        for candidate,original in (('aligned','near'),('progress','release'),('refined','prior_pc'),('checked','timed'),('bounded','timed')):
            paired=[(r['scores'][candidate],r['scores'][original]) for r in eligible
                    if candidate in r['scores'] and original in r['scores']]
            if not paired:
                continue
            comparison[candidate]=dict(original=original,n=len(paired),
                before=sum(b['success'] for a,b in paired),after=sum(a['success'] for a,b in paired),
                rescued=sum(bool(a['success'] and not b['success']) for a,b in paired),
                lost=sum(bool(b['success'] and not a['success']) for a,b in paired),
                lower=sum(a['maximum']<b['maximum']-1e-5 for a,b in paired),
                higher=sum(a['maximum']>b['maximum']+1e-5 for a,b in paired),
                begin=float(np.mean([b['maximum'] for a,b in paired])),
                end=float(np.mean([a['maximum'] for a,b in paired])))
        groups[name]=dict(n=len(block),valid=len(eligible),scores=models,paired=comparison)
    return groups


def export(file,rows):
    labels=report.labels()
    with file.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(['시험','코스','인계','기준 통과','방향','곡선','반경 m','최소 반경 m','회전각 °','속도 km/h',
                    '가감속','폭 m','유도선','빛','방향지시등','지연 s','카메라 기울기 °','초기 편차 m','모델',
                    '통과','종료','최대 편차 m','차선 밖 s','한계 시점','추가 시점','감소 시점','시작 프레임','계산 프레임'])
        for r in rows:
            c=r['case']
            for k,m in r['scores'].items():
                w.writerow([PARTS[r['part']],c['name'],r['handoff'],r['valid'] and r['reference']['valid'],
                            c['side'],c['shape_label'],c['radius'],r['min_radius'],c['angle'],c['kph'],
                            c['speed_label'],c['width'],c['mark_label'],c['light_label'],
                            ['정상','늦게 켬','없음','일찍 끔'][c['lamp']],c['lag'],c['tilt'],c['drift'],
                            labels[k],m['success'],m['result'],m['maximum'],m['outside'],m['saturated'],
                            m['under'],m['over'],r['first'],len(m['track'])])


def retain_studies(folder,identity,studies=None):
    """Do not lose an earlier, matched fixed-path study when resuming a drive test."""
    file=link.plain(folder/STUDIES)
    if studies:
        for group,doc in studies.items():
            if (group not in ('manual','external','dense','test','stress') or
                    doc.get('candidate')!=identity['candidate'] or doc.get('model')!=identity['motion']
                    or doc.get('observer')!=identity['observer'] or doc.get('phase')!=identity['release']
                    or doc.get('consistency')!=identity['consistency']
                    or doc.get('refinement')!=identity['refinement']):
                raise ValueError('고정 경로의 비교 모델이 다릅니다.')
        auto.write_json(file,dict(identity=identity,payload=studies,sha256=_hash(learn.encoded(studies))))
    if not file.exists():
        return {}
    info=link.doc(file,12<<20)
    if (info.get('identity')!=identity or info.get('sha256')!=_hash(learn.encoded(info.get('payload')))):
        raise ValueError('코스별 검증 자료에 변경이 있습니다.')
    return info['payload']


def publish(session,identity,rows,studies,check=lambda:None):
    jobs=expanded()
    if (len(rows)!=len(jobs) or identity!=key(session,identity['candidate'])
            or learn.load(session)[1]['sha256']!=identity['candidate']):
        raise ValueError('일부 코스가 빠졌거나 보정 후보가 바뀌었습니다.')
    for item,(part,c,p) in zip(rows,jobs):
        check()
        verify(item,c,part,p,identity)
    root=link.plain(session.output)
    folder=link.plain(root/'코스시험기록'/_hash(learn.encoded(identity)))
    folder.mkdir(parents=True,exist_ok=True)
    studies=retain_studies(folder,identity,studies)
    with tempfile.TemporaryDirectory(dir=root,prefix='.release-') as tmp:
        stage=Path(tmp)
        design=dict(notes='훈련 120코스와 설정 확인 24코스를 분리했습니다. 기본 72코스, 한계 12코스, 환경 변화 24쌍은 시작 위치 두 곳에서 시험했습니다. 이 결과도 참고해 PC 보완판을 만들었습니다. 마지막에 추가한 24개 코스는 진입 전부터 시야 조건 네 가지로 별도 검증했습니다. 가상 카메라 전용 모델 결과는 실차에 전송하지 않습니다.')
        report.document(stage/job.COURSES,session,identity['candidate'],rows,studies,design=design)
        export(stage/CSV,rows)
        record=dict(identity,sha256=link.sha(stage/job.COURSES),csv_sha256=link.sha(stage/CSV),
                    runs=len(rows),updated=datetime.now().isoformat(),groups=summary(rows))
        auto.write_json(stage/INDEX,record)
        check()
        current=link.source(session.folder)
        if current.motion!=session.motion or current.parent!=session.parent:
            raise ValueError('결과를 저장하는 동안 경로 모델이 변경되었습니다.')
        for name in (CSV,job.COURSES,INDEX):
            os.replace(stage/name,link.plain(root/name))
    return root/job.COURSES


def rebuild(session,sim,check,emit):
    """A requested, long-running PC test only. Never launched by the importer."""
    link.installed(sim)
    net,model=learn.load(session)
    identity=key(session,model['sha256'])
    code=_hash(learn.encoded(identity))
    folder=link.plain(session.output/'코스시험기록'/code)
    folder.mkdir(parents=True,exist_ok=True)
    models=run.Models(link.simulation_source(session,check),sim)
    visual=lens.Visual(lens.asset())
    studies=retain_studies(folder,identity)
    if not studies:
        import course_evidence
        studies=course_evidence.simulated(session,models,net,identity,check,
                    lambda p,msg:emit(int(1+p*8),msg))
        retain_studies(folder,identity,studies)
    jobs=expanded()
    rows=[]
    for j,(group,c,partial) in enumerate(jobs):
        check()
        def tick(p,title):
            emit(int(9.+87*(j+p)/len(jobs)),f'전체 시험 {j+1} / {len(jobs)} · {c.name} {drive.STARTS[int(partial)]} · {title}')
        def make():
            if group in sensor.SCENES:
                r=sensor.compare(c,models,visual,kinds=sensor.CHALLENGE,mode=group,
                                 check=check,progress=lambda p,title:tick(.58*p,title))
                r['scores'].update(aligned.compare(c,models,visual,net,learn.CONFIG,partial=partial,
                          mode=group,check=check,progress=lambda p,title:tick(.58+.42*p,title)))
                r.update(candidate=identity['candidate'],reference=reference(c))
                return r
            r=drive.trial(c,models,net,learn.CONFIG,partial=partial,kinds=base_names(group),
                          check=check,progress=lambda p,msg:tick(.34*p,msg))
            r.update(candidate=identity['candidate'],part=group,reference=reference(c))
            for i,(name,title) in enumerate(lens.NAMES.items()):
                check()
                r['scores'][name]=lens.evaluate(c,visual,partial=partial,models=models,mode=name,
                        check=check,progress=lambda p:tick(.34+.075*(i+p),title),**report.CAMERA_SETUP)
            r['scores'].update(extra.compare(c,models,net,learn.CONFIG,visual,partial=partial,
                               check=check,progress=lambda p,msg:tick(.49+.18*p,msg)))
            extra_result=sensor.compare(c,models,visual,partial=partial,
                                        check=check,progress=lambda p,msg:tick(.67+.11*p,msg))
            r['scores'].update(extra_result['scores'])
            r['scores'].update(aligned.compare(c,models,visual,net,learn.CONFIG,partial=partial,
                             check=check,progress=lambda p,msg:tick(.78+.22*p,msg)))
            return r
        tick(0.,'기록 확인')
        rows.append(cache(folder,identity,group,c,partial,make))
    emit(97,'공통 인계 위치와 시험 수 확인')
    return publish(session,identity,rows,studies,check)
