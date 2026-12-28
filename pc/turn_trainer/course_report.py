"""Single-run PC experiments and local-only feedback replay."""
from __future__ import annotations

from dataclasses import fields
from datetime import datetime
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

import auto_import as auto
import course_drive as drive
import course_learning as learning
import course_extension as extension
import course_run as run
import course_sensor as sensor
import course_aligned as aligned
import guide_inference as sight
import simulation_link as link
import simulation_job as job
from turn_courses import Course


def parse(options):
    if isinstance(options,str):
        if len(options)>2048:
            raise ValueError('코스 설정 크기 오류')
        options=json.loads(options)
    if options is None:
        options=dict(sign=1,radius=17,angle=90,kph=18)
    if (not isinstance(options,dict) or set(options)-{f.name for f in fields(Course) if f.name!='name'}
            or not {'sign','radius','angle','kph'}<=set(options)
            or any(type(v) not in (float,int) or not math.isfinite(v) for v in options.values())
            or any(type(options.get(k,0))!=int for k in ('sign','profile','marks','light','shape','lamp','seed'))
            or not 0<=options.get('seed',0)<=2**31-1):
        raise ValueError('코스 설정과 숫자 범위를 확인하세요.')
    return Course(name='직접 지정',**options)


def build(session,sim,check,emit):
    """Optional initial training matrix for an independent PC install.

    Completed reference files are durable and verified to support resumption.
    Only the training split enters the compressed matrix.
    """
    link.installed(sim)
    models=run.Models(link.simulation_source(session,check),sim)
    root=link.plain(session.root/learning.LIBRARY/'기준주행'/run.ENGINE/session.motion)
    cases=run.courses('train')
    for i,c in enumerate(cases):
        check()
        file=run.cache_file(root/'train',c)
        def progress(f):
            emit(int(92*(i+f)/len(cases)),f'훈련 코스 {i+1} / {len(cases)}   ·   {c.side} {c.kph} km/h')
        if file.exists():
            run.verify_case(file,c,session.motion)
        else:
            data=run.record(c,models,check,progress)
            run.save_case(root/'train',c,session.motion,data)
    emit(93,'모델 입력과 정답 분리 · 코스 행렬 검증')
    learning.assemble(session.root,root,session,check)
    return learning.library(session.root)/learning.INDEX


# Selected on the B grid only. Neither speed nor camera pose reveals a course ID.
CAMERA_SETUP=dict(lead=.67,minimum=2.85)


def labels():
    labels=dict(drive.NAMES,**extension.NAMES,**sight.NAMES,**sensor.NAMES,**aligned.NAMES)
    labels['old']='연구용 제한 보정'
    labels['adjusted']='도로 근거 확인 후'
    labels['mixed']='코스 학습 예측'
    return {k:labels[k] for k in ('comma','vehicle','prior_pc','refined','timed','checked','bounded','near','aligned','progress','release','mixed','joint','motion','legacy',
                                  'old','adjusted','sight','blend','guided','corridor')}


def samples(runs):
    """Exactly the same reference pose at handoff, no driver imagery."""
    import base64
    from io import BytesIO
    from PIL import Image
    photos={}
    for row in runs:
        mode=row.get('mode')
        if mode not in sensor.SCENES:
            continue
        spec=row['case']
        course=Course(**{k.name:spec[k.name] for k in fields(Course)})
        route,ref=run.reference(course)
        first=row['first']
        state=ref[first]
        view=sensor.Scene(route,mode)
        key=f'{course.name}-{mode}-{first}'
        photos[key]=[]
        for image in view.frame(state[:2],state[2],first):
            out=BytesIO()
            Image.fromarray(image).resize((320,200),Image.Resampling.BILINEAR).save(out,'JPEG',quality=83)
            photos[key].append(base64.b64encode(out.getvalue()).decode('ascii'))
    return photos


def document(target,session,code,runs,studies,*,design=None):
    body=Path(__file__).with_name('course_report.html').read_text(encoding='utf8')
    marker='/*COURSE_PAYLOAD*/'
    if body.count(marker)!=1 or not runs:
        raise ValueError('코스 결과 구성 파일 오류')
    # No pathname or JavaScript is loaded from a model or log.
    titles=labels()
    for result in runs:
        if any(row.get('camera_model')!=sight.SHA256 for key,row in result['scores'].items() if key in (*sight.NAMES,'corridor','blend','aligned')):
            raise ValueError('가상 카메라 모델과 결과가 다릅니다.')
        if (result['model']!=session.motion or result['candidate']!=code or result['loop']!=drive.LOOP
                or set(result['scores'])-set(titles)):
            raise ValueError('다른 모델 또는 코스 버전이 포함되어 있습니다.')
    data=dict(result=session.folder.name,parent=session.parent,motion=session.motion,candidate=code,
              version=job.VERSION,scenarios=runs,studies=studies,photos=samples(runs),labels=titles,vision=sight.SHA256,design=design)
    target.write_text(body.replace(marker,job.payload(data)),encoding='utf8')


def compact(result):
    return {k:result[k] for k in ('count','matched','turns','forecast','proposals','displacement')}


def options(course):
    if isinstance(course,str):
        if len(course)>2048:
            raise ValueError('코스 설정 크기 오류')
        course=json.loads(course)
    visibility=False
    if isinstance(course,dict):
        clean=dict(course)
        visibility=clean.pop('visibility',False)
        if type(visibility)!=bool:
            raise ValueError('시야 비교 선택을 확인하세요.')
        course=clean
    return parse(course),visibility


def custom(session,sim,course,partial,check,emit):
    case,visibility=options(course)
    emit(2,'모델 해시와 코스 확인')
    link.installed(sim)
    net,code=None,''
    marker=link.plain(session.output/learning.MODEL/session.motion/learning.INDEX)
    if marker.is_file():
        net,meta=learning.load(session)
        code=meta['sha256']
    models=run.Models(link.simulation_source(session,check),sim)
    visual=sight.Visual(sight.asset())
    summary={}
    runs=[]
    if visibility:
        import course_suite as suite
        for j,mode in enumerate(sensor.SCENES):
            check()
            row=sensor.compare(case,models,visual,partial=partial,mode=mode,kinds=sensor.CHALLENGE,
                               check=check,progress=lambda x,msg:emit(
                               3+int((j+.58*x)*94/len(sensor.SCENES)),sensor.SCENES[mode]+' · '+msg))
            row['scores'].update(aligned.compare(case,models,visual,net,learning.CONFIG,partial=partial,
                    mode=mode,check=check,progress=lambda x,msg:emit(
                    3+int((j+.58+.42*x)*94/len(sensor.SCENES)),sensor.SCENES[mode]+' · '+msg)))
            row.update(candidate=code,reference=suite.reference(case))
            runs.append(row)
    else:
        data=run.record(case,models,check,lambda x:emit(3+int(x*11),'같은 경로에서 예측 비교'))
        reference=run.reference_metrics(case,data)
        if net is not None:
            import course_evidence
            import course_gate
            summary['custom']=course_evidence.analyze(course_gate.timestamps(case,data),net,
                                                      valid=reference['valid'])
        check()
        row=drive.trial(case,models,net,learning.CONFIG,partial=partial,check=check,
                        progress=lambda x,msg:emit(14+int(x*27),msg))
        for i,(name,title) in enumerate(sight.NAMES.items()):
            check()
            row['scores'][name]=sight.evaluate(case,visual,partial=partial,models=models,mode=name,
                    check=check,progress=lambda x:emit(42+6*i+int(6*x),title),**CAMERA_SETUP)
            if row['first']!=row['scores'][name]['start']:
                raise ValueError('모델별 인계 시점이 다릅니다.')
        more=extension.compare(case,models,net,learning.CONFIG,visual,partial=partial,check=check,
                               progress=lambda x,msg:emit(54+int(14*x),msg))
        fresh=sensor.compare(case,models,visual,partial=partial,check=check,
                             progress=lambda x,msg:emit(68+int(10*x),msg))
        more.update(fresh['scores'])
        more.update(aligned.compare(case,models,visual,net,learning.CONFIG,partial=partial,
                       check=check,progress=lambda x,msg:emit(78+int(19*x),msg)))
        if any(v['start']!=row['first'] for v in more.values()):
            raise ValueError('비교 모델의 공통 인계 시점 오류')
        row['scores'].update(more)
        row.update(candidate=code,reference=reference,part='custom')
        runs.append(row)
    if len({row['first'] for row in runs})!=1:
        raise ValueError('공통 출발 시각 불일치')
    folder=link.plain(session.output/'직접시험')
    folder.mkdir(parents=True,exist_ok=True)
    stamp=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    target=folder/stamp
    with tempfile.TemporaryDirectory(dir=folder,prefix='.sim-') as tmp:
        stage=Path(tmp)/'out'
        stage.mkdir()
        html=stage/'시험결과.html'
        document(html,session,code,runs,summary)
        info=dict(name=stamp,sha256=link.sha(html),motion=session.motion,candidate=code,
                  visibility=visibility,version=job.VERSION)
        auto.write_json(stage/'주행자료.json',dict(runs=runs,study=summary,record=info))
        check()
        current=link.source(session.folder)
        if current.motion!=session.motion or current.parent!=session.parent:
            raise ValueError('시험 중 학습본이 바뀌었습니다.')
        os.rename(stage,target)
        auto.write_json(link.plain(folder/'최근.json'),info)
    return target/'시험결과.html'
