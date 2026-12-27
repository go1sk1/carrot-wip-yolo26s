"""Post-training desktop experiments. No automatic deployment or baseline replacement."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time

import archive
import auto_import as auto
import analysis_api
import local_key
import experiments as exp
import coach_report
import turn_compute as pc
import turn_models as tm

CONFIG='코덱스.json'
JOB='코덱스상태.json'
RESULT='AI분석'
PLAN='API제안.json'
REPORT='개선결과.html'
ENGINE=4


def enabled(home):
    if home is None:
        return False
    try:
        return auto.read_json(home/CONFIG).get('enabled') is True
    except (OSError,ValueError,AttributeError):
        return False


def queue(work):
    auto.write_json(work/JOB,dict(state='queued',attempt=0,next=0,message='AI 분석 대기'))


def completed(folder):
    target=folder/RESULT
    return not target.is_symlink() and not target.is_junction() and (target/REPORT).is_file() and (
        target/'analysis.json').is_file()


def entry(folder):
    return (re.fullmatch(r'20\d{6}-\d{6}-\d{6}',folder.name) and
            not folder.is_symlink() and not folder.is_junction() and not (folder/JOB).is_symlink())


def latest(output):
    for p in sorted(output.glob('20*/'+JOB),reverse=True):
        if entry(p.parent):
            return p.parent,auto.read_json(p)
    return None,{}


def saved_plan(folder,key):
    # Reuse a paid suggestion only for the same verified data, evaluation and engine version.
    for parent in [folder,*sorted(folder.parent.glob('20*'),reverse=True)]:
        path=parent/PLAN
        if not entry(parent) or not path.is_file() or path.is_symlink() or path.stat().st_size>32768:
            continue
        try:
            obj=auto.read_json(path)
            if obj['key']==key:
                return analysis_api.validate(obj['plan']),obj['receipt']
        except (OSError,KeyError,TypeError,ValueError):
            continue
    return None


@pc.session
def process(home,folder,check=lambda:None,progress=lambda msg:None,force=False):
    if not enabled(home) or not entry(folder) or not (folder/JOB).exists():
        return
    with auto.exclusive(home/'coach.lock') as acquired:
        if not acquired or completed(folder):
            return
        path=folder/JOB
        job=auto.read_json(path)
        if not force and (job['state'] in ('paused','failed') or job.get('next',0)>time.time()):
            return
        tries=1 if force else job['attempt']+1
        job.update(attempt=tries,next=0)
        def say(msg,state='running'):
            job.update(message=msg,state=state,updated=auto.now())
            auto.write_json(path,job)
            progress(msg)
        tick=0
        def poll():
            nonlocal tick
            check()
            if time.monotonic()>=tick:
                tick=time.monotonic()+.5
                if not enabled(home):
                    raise archive.Stop('AI 분석 중지')
        try:
            poll()
            if not local_key.read():
                raise analysis_api.NoKey()
            say('AI 분석용 자료 확인 중')
            info=auto.read_json(folder/'summary.json')
            if info.get('task')=='cutin':
                import cutin
                say(cutin.review(folder,info,poll,say)+' · 차량 전송 없음','done')
                return
            files=tm.FILES if 'steering_truth' in info else {k:tm.FILES[k] for k in (tm.VISION,tm.GRU)}
            for k,file in files.items():
                if (folder/file).is_symlink() or exp.digest(folder/file)!=info['models'][k]['sha256']:
                    raise ValueError('기준 모델 파일 확인 필요')
            data=exp.inputs(folder,info,poll)
            dev,_=exp.partition(data)
            base=exp.forecast(data,dev,exp.DEFAULT,poll,say,'분석 전')
            # No route names, identifiers, imagery, GPS, filenames, free-text logs or hidden scores.
            stats={'metrics':exp.comparison(data,{'base':base})['base'],'assistance_present':bool(info['assist'])}
            sources=[r['source'] for r in info['records'] if r['frames']]
            key=hashlib.sha256(json.dumps([ENGINE,analysis_api.MODEL,stats,sources],
                                          sort_keys=True,allow_nan=False).encode()).hexdigest()
            saved=saved_plan(folder,key)
            if saved:
                plan,receipt=saved
            else:
                say('AI가 검증 통계를 분석하고 학습 설정을 정하는 중')
                plan,receipt=analysis_api.ask(stats,poll)
                receipt['when']=auto.now()
            auto.write_json(folder/PLAN,dict(key=key,plan=analysis_api.validate(plan),receipt=receipt))
            poll()
            say('AI 제안 확인 완료 · 후보 재학습 시작')
            with tempfile.TemporaryDirectory(dir=folder,prefix='.candidate-') as td:
                output=Path(td)/RESULT
                output.mkdir()
                result=exp.run(data,base,plan,output,poll,say)
                result.update(compute=pc.current().report(),source_version=info['version'],engine=ENGINE,when=auto.now(),api_model=analysis_api.MODEL,
                              api=receipt,reused_plan=bool(saved),
                              assist=info['assist'],turns=info['turns'],automatic=info['automatic'])
                auto.write_json(output/'analysis.json',result)
                coach_report.write(output,result)
                poll()
                output.rename(folder/RESULT)
            say(result['status']+' · PC 후보 저장 완료 · 차량 전송 없음','done')
        except analysis_api.NoKey:
            job.update(attempt=0,next=0)
            say('기본 학습 완료 · API 키 등록 대기','key')
        except archive.Stop:
            say('기본 학습 완료 · AI 분석 중지','paused')
        except Exception as exc:
            wait=tries<3 and getattr(exc,'retryable',True)
            job['next']=time.time()+(900 if tries==1 else 7200) if wait else 0
            detail=str(exc)[:120] if isinstance(exc,(RuntimeError,ValueError,TimeoutError)) else type(exc).__name__
            prefix='기본 학습 완료 · '+('재시도 대기' if wait else '분석 확인 필요')
            say(f'{prefix} · {detail}','retry' if wait else 'failed')


def resume(home,outputs,check=lambda:None,progress=lambda msg:None):
    if not enabled(home):
        return
    for output in outputs:
        if not output.is_dir() or output.is_symlink() or output.is_junction():
            continue
        for p in sorted(output.glob('20*/'+JOB),reverse=True):
            if not entry(p.parent) or completed(p.parent):
                continue
            try:
                job=auto.read_json(p)
                if job.get('state')=='key' and not local_key.read():
                    continue
                if job.get('state') in ('queued','retry','running','key') and job.get('next',0)<=time.time():
                    process(home,p.parent,check,progress)
                    return
            except (KeyError,OSError,ValueError):
                continue
