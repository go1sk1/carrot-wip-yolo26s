"""Opt-in local integration with the existing import watcher. No paid requests here."""
from __future__ import annotations
from contextlib import contextmanager
import ctypes
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import auto_import as auto
import simulation_link as link
import simulation_review as review
from pipeline import VERSION

HTML='통합비교.html'
CSV='실측.csv'
SUMMARY='요약.json'
COURSES='다양한코스.html'
STATE='가상비교상태.json'
LOCK='simulation.lock'
CANCEL='가상비교중지'
ACTIONS=('run','report','course','library','suite','balance','restore')
FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'BELOW_NORMAL_PRIORITY_CLASS',0)


def latest(home):
    cfg=auto.profile(home)
    root=link.plain(Path(cfg['store'])) if cfg else link.plain(home/'자동수집')
    item=link.doc(root/auto.TRAIN)
    name=item.get('result')
    if not isinstance(name,str) or not link.RESULT.fullmatch(name):
        raise ValueError('완료한 자동 수동 회전을 찾을 수 없습니다.')
    return link.plain(root/'학습결과'/name)


def settings(home):
    cfg=auto.read_json(link.plain(home/link.SETTINGS))
    if not isinstance(cfg,dict):
        raise ValueError('가상 비교 설정을 확인하세요.')
    return cfg


def configure(home,value):
    cfg=settings(home)
    try:
        after=latest(home).name
    except (ValueError,OSError,KeyError):
        after=''
    auto.write_json(link.plain(home/link.SETTINGS),dict(cfg,enabled=bool(value),after=after))


def command(home,action,folder,*,course=None,partial=False,automatic=False):
    if action not in ACTIONS:
        raise ValueError('실행 항목을 확인하세요.')
    args=[sys.executable]
    if not getattr(sys,'frozen',False):
        args.append(str(Path(__file__).with_name('turnlab.py')))
    args+=['--home',str(home),'--sim-'+action,str(folder)]
    if course is not None:
        args+=['--course-json',json.dumps(course,ensure_ascii=False,separators=(',',':'))]
    if automatic:
        args.append('--sim-automatic')
    if partial:
        args.append('--sim-partial')
    return args


def launch(home,action,folder,**options):
    env=dict(os.environ)
    if getattr(sys,'frozen',False):
        env['PYINSTALLER_RESET_ENVIRONMENT']='1'
    return subprocess.Popen(command(home,action,folder,**options),cwd=home,creationflags=FLAGS,env=env)


@contextmanager
def independent_dlls():
    # A frozen program resets the PyInstaller DLL search path when launching
    # an unrelated installation. This happens only inside the comparison worker.
    if os.name!='nt' or not getattr(sys,'frozen',False):
        yield
        return
    kernel=ctypes.windll.kernel32
    if not kernel.SetDllDirectoryW(None):
        raise OSError('실행 파일 환경 초기화 실패')
    try:
        yield
    finally:
        kernel.SetDllDirectoryW(str(sys._MEIPASS))


def spawn(exe,args):
    env={k:v for k,v in os.environ.items() if not k.startswith('_PYI_') and k not in
         ('_MEIPASS2','PYTHONPATH','PYTHONHOME','TCL_LIBRARY','TK_LIBRARY')}
    env['PYINSTALLER_RESET_ENVIRONMENT']='1'
    with independent_dlls():
        return subprocess.Popen([str(exe),*args],cwd=exe.parent,creationflags=FLAGS,env=env)


def open_sim(home,folder):
    exe=link.installed(link.simulator(home))
    entry=link.simulation_source(link.source(folder))
    return spawn(exe,['--result',str(entry.folder)])


def sim_args(session,sim,job):
    model='path' if session.motion else session.kind
    return ['--run','--result',str(session.folder),'--model',model,
            '--expect',session.motion or session.parent,'--direction','양방향',
            '--speed',str(link.DEFAULT),'--layout','auto','--output',str(sim/'시뮬레이션결과'),
            '--job',str(job)]+([] if session.motion else ['--train'])


def standard(home,session,check,progress):
    sim=link.simulator(home)
    if link.standard(link.reports(session,sim)):
        progress(50,'동일한 v5 모델의 양방향 시험을 재사용합니다.')
        return session
    check()
    exe=link.installed(sim)
    signature=link.sha(session.folder/'summary.json')
    with tempfile.TemporaryDirectory(prefix='K5-compare-') as tmp:
        job=Path(tmp)
        entry=link.simulation_source(session,check)
        child=spawn(exe,sim_args(entry,sim,job))
        state={}
        try:
            while child.poll() is None:
                check()
                try:
                    r=link.doc(job/'progress')
                    if r!=state:
                        state=r
                        progress(3+int(.45*max(0,min(100,int(r.get('percent',0))))),
                                 str(r.get('message','시뮬레이터 실행 중'))[:170])
                except (OSError,ValueError,TypeError,OverflowError):
                    pass
                time.sleep(.6)
        finally:
            if child.poll() is None:
                (job/'cancel').touch()
                child.wait()
        check()
        final=link.doc(job/'progress')
        if final.get('cancelled'):
            raise InterruptedError
        crashed=(child.returncode & 0xffffffff)==0xc0000005
        if (crashed and not session.motion and not final.get('error') and not final.get('report')
                and final.get('message')=='모델 두 개의 SHA-256 확인 중'):
            # MetaDrive 1.3 can exit in its native runtime between persisting
            # a v5 and loading the comparison graph. Do not retry training.
            check()
            flushed=link.source(session.folder)
            original={k:v for k,v in flushed.weights.items() if k!='v5'}
            if (not flushed.motion or 'balance' in flushed.weights['v5']
                    or (flushed.parent,flushed.kind,flushed.alternate)!=(session.parent,session.kind,session.alternate)
                    or original!=session.weights or signature!=link.sha(session.folder/'summary.json')):
                raise ValueError('시뮬레이터 종료 후 저장된 v5와 원래 회차를 대조할 수 없습니다.')
            saved=link.plain(flushed.motion_folder/('fusion_path_'+flushed.motion+'.npz'))
            # Validate the native model, not only its digest and receipt.
            if 'motion' not in link.tm.load(link.tm.FUSION,saved):
                raise ValueError('저장된 v5의 경로 모델 형식을 확인하세요.')
            check()
            progress(3,'시뮬레이터 종료 · 저장한 v5 검증 완료, 학습 없이 비교만 한 번 재개')
            # flushed.motion is non-empty, so the next call always uses
            # --model path --expect <sha> and cannot enter this branch.
            return standard(home,flushed,check,progress)
        if child.returncode or final.get('error') or not final.get('report'):
            if child.returncode and not final.get('error'):
                raise ValueError(f'시뮬레이터 종료 0x{child.returncode & 0xffffffff:08X} · '+str(final.get('message',''))[:170])
            raise ValueError(str(final.get('message') or '시뮬레이션 완료 기록 누락')[:250])
        current=link.source(session.folder)
        if (signature!=link.sha(session.folder/'summary.json') or current.parent!=session.parent
                or (session.motion and session.motion!=current.motion)):
            raise ValueError('비교 도중 모델이 바뀌었습니다. 새 회차에서 다시 실행하세요.')
        verified=link.standard(link.reports(current,sim))
        if not verified or link.plain(Path(final['report'])).as_uri()!=verified['url']:
            raise ValueError('이번 양방향 시험의 유효성 또는 모델 일치를 확인할 수 없습니다.')
        return current


def payload(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<','\\u003c')


def compatible_version(session,version):
    # Restore the immutable 1.12.1 reports only for the pre-balance graph.
    # Source, model, inputs and asset digests are verified separately.
    # A recalculated comparison uses its own folder; older results stay intact.
    if session.weights.get('v5',{}).get('balance',{}).get('layout')==link.FOLD_LAYOUT:
        return version in (VERSION,'1.18.0','1.17.0','1.16.0','1.15.0','1.14.0','1.13.3')
    return version in (VERSION,'1.18.0','1.17.0','1.16.0','1.15.0','1.14.0','1.13.3','1.13.2','1.13.1','1.13.0') or (version=='1.12.1' and bool(session.motion)
                               and not session.weights.get('v5',{}).get('balance'))


def _extra(session):
    out=link.plain(session.output/COURSES)
    meta=link.plain(session.output/'코스시험.json')
    if meta.is_file() and out.is_file():
        import course_suite as suite
        import course_learning as learning
        try:
            info=link.doc(meta,8<<20)
            _,model=learning.load(session)
            want=suite.key(session,model['sha256'])
            if (compatible_version(session,info.get('version')) and info.get('runs')==len(suite.expanded())
                    and all(info.get(k)==v for k,v in want.items() if k!='version')
                    and info.get('sha256')==link.sha(out)
                    and info.get('csv_sha256')==link.sha(link.plain(session.output/suite.CSV))):
                return out.as_uri()
        except (OSError,TypeError,KeyError,ValueError):
            # Never link a stale suite into an otherwise valid new replay.
            return None


def report(session,sim,study,check=lambda:None):
    root=session.output
    root.mkdir(exist_ok=True,parents=True)
    latest=link.source(session.folder)
    if (session.weights!=latest.weights or link.sha(session.folder/'summary.json')!=study['source_hash']):
        raise ValueError('저장 전에 학습 모델 또는 회차 변경이 확인되었습니다.')
    runs=link.reports(session,sim)
    result=dict(study,run=dict(when=session.info['when'],id=session.folder.name,parent=session.parent),
                motion=session.motion,alternate=session.alternate,kind=session.kind,version=VERSION,runs=runs,extra=_extra(session))
    marker='/*COMBINED_DATA*/'
    source=Path(__file__).with_name('simulation_review.html').read_text(encoding='utf8')
    if source.count(marker)!=1:
        raise ValueError('통합 보고서 구성 파일 오류')
    with tempfile.TemporaryDirectory(prefix='.report-',dir=root) as tmp:
        temp=Path(tmp)
        review.export_rows(temp/CSV,result['rows'])
        check()
        (temp/HTML).write_text(source.replace(marker,payload(result)),encoding='utf8')
        info={k:v for k,v in result.items() if k!='rows'}
        info.update(created=auto.now(),sha256={k:link.sha(temp/k) for k in (HTML,CSV)})
        auto.write_json(temp/SUMMARY,info)
        check()
        for name in (CSV,HTML,SUMMARY):
            os.replace(temp/name,link.plain(root/name))
    return ready(session)


def ready(session):
    root=session.output
    data=link.doc(root/SUMMARY,64<<20)
    if (not compatible_version(session,data.get('version'))
            or data['run']['id']!=session.folder.name or data['run']['parent']!=session.parent
            or data.get('motion')!=session.motion or data.get('source_hash')!=link.sha(session.folder/'summary.json')
            or any(link.sha(root/k)!=data['sha256'][k] for k in (HTML,CSV))):
        raise ValueError('기존 통합 비교를 새로 계산하세요.')
    return root/HTML



def status(home):
    obj=auto.read_json(link.plain(home/STATE))
    return obj if isinstance(obj,dict) else {}


def active(home):
    with auto.exclusive(link.plain(home/LOCK)) as acquired:
        return not acquired


def cancel(home):
    if active(home):
        link.plain(home/CANCEL).touch()


def resume(home):
    """One local comparison per new automatic run after any paid analysis.

    Never start the watcher, repeat billing, or retry failed jobs in a loop.
    A failed or interrupted trial remains available for manual restart.
    """
    import coach
    cfg=settings(home)
    if cfg.get('enabled') is not True:
        return
    try:
        folder=latest(home)
    except (ValueError,FileNotFoundError,KeyError):
        return
    if folder.name<=cfg.get('after','') or folder.name<=cfg.get('submitted',''):
        return
    if coach.enabled(home) and (folder/coach.JOB).exists() and not coach.completed(folder):
        return
    # This hook runs only in the existing watch/sync process under agent.lock.
    if active(home):
        return
    session=link.source(folder)
    with auto.exclusive(link.plain(home/'simulation-settings.lock')) as ok:
        if not ok or cfg!=settings(home):
            return
        auto.write_json(home/link.SETTINGS,dict(cfg,submitted=folder.name))
    try:
        return launch(home,'run',session.folder,automatic=True)
    except Exception as err:
        auto.write_json(home/STATE,dict(result=folder.name,state='error',percent=0,at=auto.now(),
                                        message='가상 시험 실행 실패 · '+str(err)[:180]))
        raise


def worker(home,folder,action,*,course=None,partial=False,automatic=False):
    if action not in ACTIONS:
        raise ValueError('알 수 없는 가상 시험입니다.')
    home=link.plain(home)
    home.mkdir(exist_ok=True,parents=True)
    with auto.exclusive(link.plain(home/LOCK)) as acquired:
        if not acquired:
            return 3
        stop=link.plain(home/CANCEL)
        stop.unlink(missing_ok=True)
        state=dict(action=action,result=folder.name,automatic=automatic,pid=os.getpid(),started=auto.now())
        def check():
            if stop.exists() or (automatic and not settings(home).get('enabled')):
                raise InterruptedError
        def emit(n,text,phase='running',**values):
            detail=dict(state,state=phase,at=auto.now(),percent=int(n),message=str(text)[:320],**values)
            auto.write_json(link.plain(home/STATE),detail)
            if sys.stdout:
                print(f'{int(n):3d}%  {text}',flush=True)
        try:
            emit(0,'학습 회차와 검증 기록 확인')
            if automatic and (latest(home)!=folder or settings(home).get('submitted')!=folder.name):
                raise InterruptedError
            session=link.source(folder)
            sim=link.simulator(home)
            check()
            auto_fit=False
            needs_prior=action=='balance' and not session.motion
            if needs_prior and session.info['routes']<3:
                raise ValueError('v5 균형 학습을 하려면 수동 회전이 포함된 주행이 3건 이상 필요합니다.')
            if action=='run' or needs_prior:
                session=standard(home,session,check,emit)
            if action=='run' and automatic and not session.weights.get('v5',{}).get('balance'):
                import balance_train
                auto_fit=(session.weights.get('v5',{}).get('drives',0)>=3
                          and balance_train.available(session.root))
            revised=False
            complete='비교 완료'
            if action=='restore':
                import balance_publish
                session,target=balance_publish.restore(session,check)
                complete='이전 PC v5로 복구 완료'
            if action=='balance' or auto_fit:
                import balance_train
                comparing=action=='balance' and bool(session.weights.get('v5',{}).get('balance'))
                previous=session.output if comparing else None
                def training(n,t):
                    emit(50+.29*n if auto_fit else (50+.5*n if needs_prior else .80*n if comparing else n),t)
                session,target=balance_train.run(session,sim,check,training)
                revised=comparing and session.output!=previous
                complete=('가중치 유지 · 19개 교차로 기준 분리 검증 완료' if revised else
                          '기존 PC v5와 비교 결과 확인 완료' if comparing else '1,200코스 균형 학습 · PC v5 반영 완료')
                if auto_fit:
                    session=standard(home,session,check,lambda n,t:emit(79+.14*n,t))
            if action in ('course','library','suite'):
                import course_report
                if action=='course':
                    target=course_report.custom(session,sim,course,partial,check,emit)
                elif action=='suite':
                    import course_suite
                    target=course_suite.rebuild(session,sim,check,emit)
                else:
                    target=course_report.build(session,sim,check,emit)
            elif action in ('run','report') or revised:
                start=80 if revised else 86 if auto_fit else (50 if action=='run' else 1)
                def stage(p,t):
                    emit(start+(95-start)*p/80,t)
                check()
                data=review.study(session,check,stage)
                check()
                emit(96,'실측 경로와 시뮬레이션 결과 통합')
                combined=report(session,sim,data,check)
                if not revised:
                    target=combined
            emit(100,complete if action!='library' else '기존 비교용 코스 준비 완료','done',
                 parent=session.parent,motion=session.motion,file=str(target),sha256=link.sha(target))
            return 0
        except InterruptedError:
            emit(0,'중지했습니다. 완료한 모델과 시험 기록은 유지됩니다.','cancelled')
            return 2
        except Exception as err:
            if sys.stderr:
                import traceback
                traceback.print_exc()
            emit(0,str(err) or type(err).__name__,'error')
            return 1
        finally:
            stop.unlink(missing_ok=True)
