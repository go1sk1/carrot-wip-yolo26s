"""PC-side signed-host recording pull. Only the local installation has a connection profile."""
from __future__ import annotations
from contextlib import contextmanager
from datetime import datetime
import hashlib
from io import BytesIO
import ipaddress
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import archive
import pipeline

PROFILE='자동수집.json'
STATUS='연결상태.json'
INDEX='수집목록.json'
REQUEST='지금확인.request'
SEG=re.compile(r'[0-9a-fA-F]{8}--[0-9a-fA-F]{10}--[0-9]{1,6}')
LIMITS={'ecamera.hevc':512<<20,'rlog.zst':128<<20,'qlog.zst':16<<20}
RESERVE=5*1024**3


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8-sig'))
    except FileNotFoundError:
        return {}


def write_json(path,value):
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.turn-',suffix='.json',delete=False) as f:
        tmp=Path(f.name)
    try:
        tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
        for attempt in range(5):
            try:
                os.replace(tmp,path)
                break
            except PermissionError:
                if attempt==4:
                    raise
                time.sleep(.08)
    finally:
        tmp.unlink(missing_ok=True)


def now():
    return datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def profile(home):
    cfg=read_json(home/PROFILE)
    if not cfg:
        return {}
    p=Path(cfg['store'])
    if not p.is_absolute() or p==p.parent or p.is_symlink() or p.is_junction():
        raise ValueError('저장 위치 확인 필요')
    return cfg


@contextmanager
def exclusive(path):
    import msvcrt
    with path.open('a+b') as fp:
        fp.seek(0)
        try:
            msvcrt.locking(fp.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fp.seek(0)
            msvcrt.locking(fp.fileno(),msvcrt.LK_UNLCK,1)


def active(home):
    if not (home/'agent.lock').exists():
        return False
    with exclusive(home/'agent.lock') as ok:
        return not ok


def launch(home):
    if active(home):
        return
    cmd=[sys.executable]
    if not getattr(sys,'frozen',False):
        cmd+=[str(Path(__file__).with_name('turnlab.py'))]
    subprocess.Popen(cmd+['--watch','--home',str(home)],creationflags=subprocess.CREATE_NO_WINDOW,
                     stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)


def host(value):
    if not re.fullmatch(r'(?:[A-Za-z0-9][A-Za-z0-9-]{0,62}\.)+local',value):
        addr=ipaddress.ip_address(value)
        if addr.version!=4 or not addr.is_private or addr.is_loopback or addr.is_unspecified:
            raise ValueError('로컬 연결 주소를 확인하세요')
    return value


def routes(cfg):
    # Only the owner's named, pre-paired endpoints. No subnet search or key enrollment.
    for address in cfg['direct']:
        yield '직접 연결',host(address),False
    if cfg.get('relay'):
        yield '젯슨 경유',host(cfg['relay']),True


def ssh_args(cfg,addr,relay):
    name=cfg['ssh_host']
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9._-]{0,80}',name):
        raise ValueError('SSH 장치 이름 오류')
    config=Path(cfg['ssh_config'])
    if not config.is_file():
        raise ValueError('PC의 기존 SSH 설정이 없습니다')
    ssh=Path(os.environ['SystemRoot'])/'System32'/'OpenSSH'/'ssh.exe'
    opts=['BatchMode=yes','StrictHostKeyChecking=yes','UpdateHostKeys=no','IdentitiesOnly=yes',
          'ForwardAgent=no','ConnectTimeout=3','ConnectionAttempts=1','PasswordAuthentication=no',
          'ServerAliveInterval=6','ServerAliveCountMax=2','ControlMaster=no',
          'HostKeyAlias='+host(cfg['pin_alias']),'HostName='+host(addr)]
    if not relay:
        opts.append('ProxyJump=none')
    return [str(ssh),'-T','-F',str(config)]+[x for opt in opts for x in ('-o',opt)]+[name]


class Channel:
    def __init__(self,cfg,route):
        self.name,addr,use_relay=route
        code=Path(__file__).with_name('read_comma.py').read_bytes()
        command=("nice -n 15 ionice -c 3 python3 -Bu -c "
                 "'import sys;exec(compile(sys.stdin.buffer.read(%d),\"turn-reader\",\"exec\"))'"%len(code))
        self.p=subprocess.Popen(ssh_args(cfg,addr,use_relay)+[command],stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            with self.timeout(24):
                self.p.stdin.write(code)
                self.p.stdin.flush()
                hello=self.read_line(8<<20)
            self.parked=hello['status']=='parked'
            self.files=hello.get('files',{})
            self.pending=hello.get('pending',0)
        except BaseException:
            self.close()
            raise

    @contextmanager
    def timeout(self,seconds):
        timer=threading.Timer(seconds,self.p.kill)
        timer.daemon=True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()

    def read_line(self,limit=1024):
        buf=self.p.stdout.readline(limit)
        if not buf.endswith(b'\n'):
            if not buf and self.p.poll() is not None:
                text=self.p.stderr.read(4096).lower()
                if any(key in text for key in (b'host key verification failed',b'permission denied',
                                                 b'host identification has changed')):
                    raise PermissionError('기존 SSH 인증 또는 장치 키 확인 필요')
            raise ConnectionError('응답 없음')
        return json.loads(buf)

    def copy(self,folder,key,target,check):
        size=self.files[folder][key][0]
        with self.timeout(max(55,size//(256*1024)+40)):
            self.p.stdin.write(json.dumps([folder,key]).encode()+b'\n')
            self.p.stdin.flush()
            head=self.read_line()
            if head.get('status')!='sending' or head.get('bytes')!=size:
                raise ConnectionError('녹화 변경 또는 주행 재개')
            left=size
            digest=hashlib.sha256()
            while left:
                check()
                buf=self.p.stdout.read(min(512*1024,left))
                if not buf:
                    raise ConnectionError('연결이 끊겼거나 주행이 재개됨')
                target.write(buf)
                digest.update(buf)
                left-=len(buf)
            if self.read_line().get('sha256')!=digest.hexdigest():
                raise IOError('수신 해시 불일치')
            return digest.hexdigest()

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.p.stdout.close()
        self.p.stderr.close()


def connect(cfg,check,prefer=''):
    failed=False
    for route in sorted(routes(cfg),key=lambda r:r!=prefer):
        check()
        try:
            ch=Channel(cfg,route)
            ch.route=route
            return ch
        except FileNotFoundError:
            raise
        except PermissionError:
            failed=True
        except (OSError,ValueError):
            continue
    if failed:
        raise PermissionError('SSH 인증·장치 키를 확인하세요')
    return None


def validate(name,files):
    return (SEG.fullmatch(name) and set(files) in (set(LIMITS),{'ecamera.hevc','rlog.zst'})
            and all(isinstance(v,list) and len(v)==2 and type(v[0]) is int and type(v[1]) is int
                    and 0<v[0]<=LIMITS[k] and v[1]>0 for k,v in files.items()))


def check_log(buf,check,*,require_k5=False):
    options=set()
    models=set()
    off=0
    for kind,e in archive.read_events(BytesIO(buf),check):
        if kind=='initData':
            for item in e.initData.params.entries:
                if item.key=='AlwaysLateral':
                    options.add(bytes(item.value).strip())
        elif kind=='carParams':
            if e.carParams.fingerprint:
                models.add(str(e.carParams.fingerprint))
        elif kind=='carControl':
            c=e.carControl
            if not c.latActive and abs(c.actuators.torque)<.0001:
                off+=1
    if models and models!={archive.FINGERPRINT}:
        return 'vehicle'
    if require_k5 and models!={archive.FINGERPRINT}:
        return 'unknown'
    if options!={b'0'}:
        return 'on' if b'1' in options else 'unknown'
    if not off:
        return 'active'
    return 'off' if models=={archive.FINGERPRINT} else 'unknown'


def file_hash(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def inspect_segment(ch,name,files,root,check,progress,assisted=False):
    # Inspect the small qlog in memory. Refuse to assume that a missing flag means off.
    key='qlog.zst' if 'qlog.zst' in files else 'rlog.zst'
    summary=BytesIO()
    sig=ch.copy(name,key,summary,check)
    condition=check_log(summary.getvalue(),check)
    if condition=='unknown' and key=='qlog.zst':
        full=BytesIO()
        ch.copy(name,'rlog.zst',full,check)
        condition=check_log(full.getvalue(),check)
    allowed=('off','on','active') if assisted else ('off',)
    if condition not in allowed:
        return dict(meta=files,kind=condition)
    dest=root/'realdata'/name
    hashes={}
    progress(f"{name[-8:]}  ·  주행 기록 확인")
    if dest.exists() or dest.is_symlink():
        raise ValueError('원본과 이름이 같은 다른 폴더가 있습니다. 덮어쓰지 않았습니다.')
    if shutil.disk_usage(root).free < RESERVE + sum(v[0] for v in files.values()):
        raise OSError('저장 드라이브의 여유 공간이 5GB 미만입니다')
    with tempfile.TemporaryDirectory(dir=root,prefix='.receiving-') as td:
        temp=Path(td)/name
        temp.mkdir()
        for k in (key,*[z for z in ('rlog.zst','ecamera.hevc') if z!=key]):
            check()
            f=temp/k
            with f.open('xb') as sink:
                if k==key:
                    sink.write(summary.getbuffer())
                    hashes[k]=sig
                else:
                    hashes[k]=ch.copy(name,k,sink,check)
                sink.flush()
                os.fsync(sink.fileno())
            if f.stat().st_size!=files[k][0] or file_hash(f)!=hashes[k]:
                raise IOError('PC 파일 대조 실패')
            if k=='rlog.zst':
                reason=check_log(f.read_bytes(),check,require_k5=assisted)
                if reason not in allowed or (condition!='off' and reason=='off'):
                    if reason=='off':
                        reason='unknown'
                    return dict(meta=files,kind=reason)
        record=dict(meta=files,kind=reason,sha256=hashes)
        write_json(temp/'verified.json',record)
        check()
        temp.rename(dest)
    return record


def sync(ch,root,check,progress,assisted=False):
    if not ch.parked:
        raise ValueError('주행이 끝나면 자동으로 다시 확인합니다')
    raw=root/'realdata'
    if raw.is_symlink() or raw.is_junction():
        raise ValueError('저장 폴더 링크 확인 필요')
    raw.mkdir(parents=True,exist_ok=True)
    idx=read_json(root/INDEX)
    new=skipped=failed=0
    first=''
    for n,name in enumerate(sorted(ch.files,reverse=True),1):
        check()
        # Keep the wide/log receipt (also used by cut-in training) independent
        # of a front camera that can appear or expire at a different time.
        files={k:v for k,v in ch.files[name].items() if k!='fcamera.hevc'}
        if not validate(name,files):
            continue
        item=idx.get(name,{})
        dest=raw/name
        if dest.is_symlink() or dest.is_junction():
            raise ValueError('개별 녹화 폴더가 링크입니다')
        if dest.is_dir():
            receipt=read_json(dest/'verified.json')
            if (receipt.get('meta')==files and receipt.get('kind') in ('off','on','active')
                and not (dest/'verified.json').is_symlink()
                and set(receipt.get('sha256',{}))==set(files)
                and all((dest/k).is_file() and not (dest/k).is_symlink() and
                        (dest/k).stat().st_size==v[0] for k,v in files.items())):
                if item!=receipt:
                    idx[name]=receipt
                    write_json(root/INDEX,idx)
                continue
            failed+=1
            first=first or '이미 있는 다른 파일은 덮어쓰지 않았습니다'
            continue
        skip=('vehicle','unknown') if assisted else ('on','vehicle','active','unknown')
        if item.get('meta')==files and item.get('kind') in skip:
            continue
        progress(f"녹화 확인   {n} / {len(ch.files)}   ·   새 구간 {new}개")
        try:
            record=inspect_segment(ch,name,files,root,check,progress,assisted)
        except (OSError,archive.Stop):
            raise
        except Exception as exc:
            failed+=1
            first=first or type(exc).__name__
            continue
        idx[name]=record
        write_json(root/INDEX,idx)
        if 'sha256' in record:
            new+=1
        else:
            skipped+=1
    return dict(new=new,skipped=skipped,failed=failed,pending=ch.pending,reason=first)


TRAIN='학습상태.json'


def approved(root):
    raw=root/'realdata'
    paths=[]
    if raw.is_symlink() or raw.is_junction():
        raise ValueError('저장 위치를 확인하세요')
    for name,item in sorted(read_json(root/INDEX).items()):
        if item.get('kind')!='off' or not validate(name,item.get('meta',{})):
            continue
        dest=raw/name
        if not dest.is_dir():
            continue
        if (dest.is_junction() or dest.is_symlink() or (dest/'verified.json').is_symlink()
            or read_json(dest/'verified.json')!=item):
            raise ValueError('자동 수집 기록과 폴더가 다릅니다')
        files={}
        for key,(size,_) in item['meta'].items():
            p=dest/key
            st=p.lstat()
            if p.is_symlink() or not p.is_file() or st.st_size!=size:
                raise ValueError('수집 파일 크기가 달라졌습니다')
            files[key]=[size,st.st_mtime_ns,item['sha256'][key]]
        paths.append((dest,files))
    return paths


def training_token(items,exclude):
    # Keep the old encoding so a completed run can be reused after an update.
    inputs=[pipeline.TRAINING_REVISION,sorted(exclude),[(p.name,files) for p,files in items]]
    return hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()


def _previous_run(root,last,coach_home):
    """Require a usable automatic result before considering a no-op."""
    import coach
    name=last.get('result')
    if (not isinstance(name,str) or not re.fullmatch(r'20\d{6}-\d{6}-\d{6}',name)
            or not last.get('summary') or last['summary'].startswith('추가 주행 대기')):
        return None
    folder=root/'학습결과'/name
    if any(p.is_symlink() or p.is_junction() for p in (folder.parent,folder)):
        return None
    for p in (folder/'summary.json',folder/'결과.html'):
        if p.is_symlink() or not p.is_file() or not p.stat().st_size:
            return None
    info=read_json(folder/'summary.json')
    if (info['automatic'] is not True or info['manual'] is not True or info['assist']!=0
            or info['notes'] or info['turns']<1 or info['samples']<1
            or (coach.enabled(coach_home) and not coach.completed(folder))):
        return None
    for key,file in pipeline.tm.FILES.items():
        meta=info['models'][key]
        p=folder/file
        if (meta['file']!=file or p.is_symlink() or not p.is_file()
                or p.stat().st_size!=meta['bytes'] or file_hash(p)!=meta['sha256']):
            return None
    return info['segments']


def _unchanged_turns(root,items,exclude,last,check,progress,coach_home):
    # Modification time only proposes a partition. The original token must
    # authenticate the complete old data set, exclusions and scoring revision.
    try:
        used=_previous_run(root,last,coach_home)
        n=last.get('scanned_segments',used)
        if not used or not used<=n<len(items):
            return False
        order=sorted(items,key=lambda item:(item[0]/'verified.json').stat().st_mtime_ns)
        previous=sorted(order[:n],key=lambda item:item[0].name)
        if training_token(previous,exclude)!=last['token']:
            return False
    except (OSError,ValueError,KeyError,TypeError,AttributeError):
        return False
    old_routes={p.name.rsplit('--',1)[0] for p,_ in previous}
    added=[p for p,_ in order[n:]]
    # Another segment of a known route can change the detection, camera
    # history, entry and exit windows even when it contains no turn itself.
    if any(p.name.rsplit('--',1)[0] in old_routes for p in added):
        return False
    notes=[]
    segs=archive.discover(added,notes,check)
    if notes or len(segs)!=len(added) or {s.path for s in segs}!=set(added):
        return False
    turns=archive.scan(segs,notes,check,lambda i,n,msg:progress('추가 주행 · '+msg))
    return not notes and not turns


def train(root,exclude,check,progress,coach_home=None):
    items=approved(root)
    if not items:
        return '상시조향을 끄고 녹화한 주행을 기다립니다.'
    token=training_token(items,exclude)
    last=read_json(root/TRAIN)
    if token==last.get('token'):
        return last['summary']
    # Check the receipts before training. Existing files are never updated on a mismatch.
    for i,(dest,files) in enumerate(items,1):
        progress(f'수신 파일 확인   {i} / {len(items)}')
        for key,(_,_,sig) in files.items():
            check()
            if file_hash(dest/key)!=sig:
                raise ValueError('저장된 파일 해시 불일치 · 이전 결과를 유지합니다')
        if check_log((dest/'rlog.zst').read_bytes(),check)!='off':
            raise ValueError('상시조향 설정을 재확인할 수 없습니다')
    if _unchanged_turns(root,items,exclude,last,check,progress,coach_home):
        check()
        if training_token(approved(root),exclude)!=token or read_json(root/TRAIN)!=last:
            raise ValueError('수집 또는 학습 기록이 확인 중 바뀌었습니다. 다음 점검에서 다시 확인합니다.')
        check()
        write_json(root/TRAIN,dict(last,token=token,scanned_segments=len(items),when=now()))
        progress('추가 주행에 회전 없음 · 이전 회전 학습 결과 유지')
        return last['summary']
    class Stopper:
        @staticmethod
        def is_set():
            check()
            return False
    try:
        out,data=pipeline.run([p for p,_ in items],root/'학습결과',manual=True,automatic=True,coach_home=coach_home,
                              exclude=exclude,stop=Stopper(),log=lambda n,s:progress(f'{n}%   {s}'))
    except pipeline.NoTurns as exc:
        summary='추가 주행 대기 · '+str(exc)[:140]
        last.pop('scanned_segments',None)
        last.update(token=token,summary=summary,when=now())
    else:
        stage='예비 모델 · 검증 전' if not data['folds'] else f"{data['routes']}개 주행 분리 검증"
        summary=f"{stage}   ·   회전 {data['turns']}건   ·   {data['samples']:,}시점"
        if data.get('supplement',{}).get('ready'):
            m=data['supplement']['groups']['main']
            summary+=(f"\n운전자 추정 3초 오차 {m['mae']['paired'][-1]:.1f}° · 가상 추가 {m['changed']}장"
                      f" · 실측도 부족 {m['confirmed']}장 (PC 비교)")
        elif driver:=data.get('driver'):
            summary+=(f"\n전방 곡률 {driver['geometry']}개 · 가감속 실측 {driver['measured']}개"
                      f" · 회전 부족 후보 {driver['candidates']}개 (PC 비교)")
        if data['folds']:
            s=data['full']
            summary+=(f"\n3초 위치   차량 {s['motion'][-1]:.2f} m   ·   광각 {s['ai'][-1]:.2f} m"
                      f"   ·   CNN+GRU {s['cnn_gru'][-1]:.2f} m   ·   결합 {s['fusion'][-1]:.2f} m")
            pair=data['comparison']
            if pair['comma']:
                scores=pair.get('geometry',{}).get('paths',{})
                summary+=f"\n콤마 동시 기록 {pair['samples']:,}개"
                if scores and scores['comma']['lateral_m'][-1] is not None:
                    summary+=f"   ·   3초 옆방향   콤마 {scores['comma']['lateral_m'][-1]:.2f} m   ·   결합 {scores['fusion']['lateral_m'][-1]:.2f} m"
        if 'compute' in data:
            summary+='   ·   '+('GPU + CPU' if data['compute']['cnn_gpu'] else 'CPU')
        last=dict(token=token,summary=summary,when=now(),result=out.name)
    write_json(root/TRAIN,last)
    return summary


class Monitor:
    def __init__(self,home):
        self.home=home
        self.state=read_json(home/STATUS)
        self.prefer=''
        self.last=0
        self.next_check=0
        self.front_cache={}

    def say(self,text,force=False):
        if force or time.monotonic()-self.last>.65:
            self.state.update(message=text,updated=now())
            write_json(self.home/STATUS,self.state)
            self.last=time.monotonic()

    def check(self):
        if time.monotonic()>=self.next_check:
            if profile(self.home)!=self.cfg:
                raise archive.Stop('자동 수집 설정 변경')
            self.next_check=time.monotonic()+1

    def cycle(self,cfg):
        import cutin_source as src
        import cutin
        import front_capture
        self.cfg=cfg
        root=Path(cfg['store'])
        cut_cfg=src.settings(self.home)
        enabled=cut_cfg.get('automatic') is True
        root.mkdir(exist_ok=True,parents=True)
        front=cfg.get('front_turns') is True
        if not front:
            self.state.pop('front',None)
        self.say('콤마 연결 확인 중',True)
        ch=None
        try:
            ch=connect(cfg,self.check,self.prefer)
            if ch is None:
                self.prefer=''
                message='콤마 연결 대기 중'
            elif not ch.parked:
                message=ch.name+'   ·   주행 종료 대기 중'
            else:
                self.prefer=ch.route
                result=sync(ch,root,self.check,self.say,assisted=enabled and cut_cfg.get('assisted') is True)
                totals={}
                for rec in read_json(root/INDEX).values():
                    k=rec['kind']
                    totals[k]=totals.get(k,0)+1
                self.state.update(checked=now(),via=ch.name,total=totals,**result)
                if result['new']:
                    self.state.update(received=now(),count=result['new'])
                    self.say(f"복사 완료   ·   새 구간 {result['new']}개",True)
                message=ch.name+'   ·   수집 확인 완료'
                if result['failed']:
                    message=f"확인 필요 {result['failed']}개 · {result['reason']}"
                if front:
                    try:
                        excluded=read_json(self.home/'설정.json').get('exclude',[])
                        self.state['front']=front_capture.sync(
                            ch,root,excluded,self.check,self.say,self.front_cache)
                    except archive.Stop:
                        raise
                    except Exception as exc:
                        # Front-only failures should not prevent wide training.
                        self.state['front']=dict(summary=f'일반 전방 확인 필요 · {str(exc)[:100]}',failed=1)
                    if self.state['front']['failed']:
                        message+='   ·   일반 전방 확인 필요'
        except (ConnectionError,TimeoutError) as exc:
            message=f'{exc} · 재연결 대기 중'
        except OSError as exc:
            message=f'연결·저장 확인 필요 · {exc}'
        finally:
            if ch:
                ch.close()
        # A completed transfer is enough. Disconnect before the PC starts fitting.
        self.check()
        if self.state.get('count') and self.state.get('received'):
            self.state['last_copy']=f"{self.state['received']}   ·   {self.state['count']}개"
        import coach
        try:
            self.state['training']=train(root,read_json(self.home/'설정.json').get('exclude',[]),
                                         self.check,self.say,self.home)
        finally:
            if enabled:
                cutin.automatic(self.home,root,self.check,self.say)
        coach.resume(self.home,[root/'학습결과',self.home/'학습결과',cutin.output(self.home)],self.check,self.say)
        try:
            import simulation_job
            simulation_job.resume(self.home)
        except (OSError,KeyError,ValueError,TypeError,AttributeError):
            message+='   ·   가상 비교 설정 또는 결과 확인 필요'
        self.say(message,True)
        return message


def watch(home,once=False):
    with exclusive(home/'agent.lock') as acquired:
        if not acquired:
            (home/REQUEST).touch()
            return 0
        agent=Monitor(home)
        while True:
            cfg={}
            try:
                cfg=profile(home)
                if cfg.get('enabled') is not True:
                    agent.say('자동 수집 꺼짐',True)
                    return 0
                (home/REQUEST).unlink(missing_ok=True)
                agent.cycle(cfg)
            except archive.Stop:
                # A checkbox can change the profile during a transfer. launch()
                # saw this process owning the lock, so resume with the new
                # enabled profile instead of silently losing the watcher.
                if not once:
                    try:
                        current=profile(home)
                        if current.get('enabled') is True and current!=cfg:
                            agent=Monitor(home)
                            continue
                    except (ValueError,OSError,KeyError):
                        pass
                agent.say('자동 수집 중단됨',True)
                return 0
            except Exception as exc:
                agent.say(f'다시 확인 예정 · {str(exc)[:160]}',True)
                if once:
                    return 1
            if once:
                return 0
            for _ in range(60):
                time.sleep(2)
                if (home/REQUEST).exists():
                    break
                try:
                    if profile(home)!=cfg:
                        break
                except (ValueError,OSError,KeyError):
                    break
