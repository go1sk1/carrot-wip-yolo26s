"""Single writer, transactional replay and bounded PC-only checkpoints."""
from __future__ import annotations

import contextlib
import ctypes
import io
import json
import os
import shutil
import sqlite3
import time

import numpy as np

import loop_data as data
from simulation_link import plain,doc


class Busy(Exception):
    pass


class Stopped(Exception):
    pass


@contextlib.contextmanager
def mutex(root):
    path=plain(root/'worker.lock')
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if not path.stat().st_size:
            f.write(b'L')
            f.flush()
        f.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as e:
            raise Busy('이미 독립 학습이 실행 중입니다.') from e
        try:
            yield
        finally:
            f.seek(0)
            if os.name=='nt':
                msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(f,fcntl.LOCK_UN)


def busy(root):
    if not (root/'worker.lock').exists():
        return False
    try:
        with mutex(root):
            return False
    except Busy:
        return True


def training_priority():
    """Windows High + Highest is priority 15, at the top of the variable range."""
    if os.name=='nt':
        k=ctypes.windll.kernel32
        proc=ctypes.c_void_p(-1)
        thread=ctypes.c_void_p(-2)
        if (not k.SetPriorityClass(proc,0x80) or not k.SetThreadPriority(thread,2)
                or k.GetPriorityClass(proc)!=0x80 or k.GetThreadPriority(thread)!=2):
            raise OSError('학습 프로세스의 높은 우선순위를 확인할 수 없습니다.')
        return 'High / Highest'
    return 'normal'


class Signal:
    def __init__(self,root):
        self.root=root
        self.file=plain(root/'상태.json')
        self.last=0.
        self.guard=0.
        self.phase='준비'
        self.note=''
        self.run=None
        self.start=time.time()
        self.token=f'{os.getpid()}-{time.time_ns()}'
        self.stop=plain(root/'pause.json')
        self.sleeping=0.
        self.priority=''
        self.parallel=1
        self.report('시작 중','기준 사본 확인 중')

    def report(self,phase,note,*,state='active',force=True):
        self.phase,self.note=phase,note
        if not force and time.monotonic()-self.last<3:
            return
        data.write(self.file,dict(phase=phase,note=note,state=state,time=time.time(),pid=os.getpid(),
                   token=self.token,worker_start=self.start,run=self.run,priority=self.priority,
                   parallel=self.parallel,waiting=round(self.sleeping,2)))
        self.last=time.monotonic()

    def check(self):
        if time.monotonic()-self.guard<.4:
            return
        self.guard=time.monotonic()
        if self.stop.exists() and doc(self.stop).get('token')==self.token:
            raise Stopped()
        if shutil.disk_usage(self.root).free<2*1024**3:
            raise Stopped('여유 공간이 2 GiB보다 작아 일시 정지했습니다.')
        if os.name=='nt':
            buf=(ctypes.c_ulonglong*8)()
            buf[0]=64
            while ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(buf)) and buf[2]<2*1024**3:
                self.report('자원 대기','사용 가능한 메모리가 2 GiB 아래입니다.')
                time.sleep(3.)
                self.sleeping+=3.
                if self.stop.exists() and doc(self.stop).get('token')==self.token:
                    raise Stopped()
        self.report(self.phase,self.note,force=False)


def request_stop(root):
    if not busy(root):
        return False
    s=doc(root/'상태.json')
    data.write(root/'pause.json',dict(time=time.time(),token=s['token']))
    return True


def connection(root):
    path=plain(root/'실험.sqlite3')
    for ext in ('-wal','-shm','-journal'):
        plain(root/(path.name+ext))
    db=sqlite3.connect(str(path),timeout=12.)
    db.execute('PRAGMA synchronous=FULL')
    db.execute('PRAGMA journal_mode=WAL')
    db.executescript("""
    CREATE TABLE IF NOT EXISTS live(id INTEGER PRIMARY KEY CHECK(id=1), meta TEXT NOT NULL,
      learner BLOB NOT NULL, winner BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS log(id INTEGER PRIMARY KEY, t REAL NOT NULL, kind TEXT NOT NULL, detail TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS replay(id INTEGER PRIMARY KEY, digest TEXT NOT NULL, sample BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS trajectory(id INTEGER PRIMARY KEY CHECK(id=1), digest TEXT NOT NULL,
      weights BLOB NOT NULL, bank BLOB NOT NULL);
    CREATE TABLE IF NOT EXISTS saved(id INTEGER PRIMARY KEY, digest TEXT NOT NULL, weights BLOB NOT NULL);
    """)
    return db


def read_only(root):
    p=plain(root/'실험.sqlite3')
    return sqlite3.connect(p.as_uri()+'?mode=ro',uri=True,timeout=3.)


def event(db,kind,detail):
    db.execute('INSERT INTO log(t,kind,detail) VALUES (?,?,?)',(time.time(),kind,data.encode(detail).decode()))


def commit(db,state,learner,winner,kind,detail,batch=None,save=False,*,experiment=None):
    """The model, replay, launch counters and history always advance together."""
    a=data.bytes_of(learner)
    b=data.bytes_of(winner)
    data.read_model(a)
    data.read_model(b)
    st=dict(state,learner=data.digest(a),winner=data.digest(b),committed=time.time())
    with db:
        if batch:
            raw=data.pack(**batch)
            db.execute('INSERT INTO replay VALUES (?,?,?)',(st['cycle'],data.digest(raw),raw))
            db.execute('DELETE FROM replay WHERE id<=?',(st['cycle']-24,))
        if experiment is not None:
            import loop_field_fit
            loop_field_fit.persist(db,st,experiment)
        if save:
            db.execute('INSERT INTO saved VALUES (?,?,?)',(st['cycle'],st['winner'],b))
            db.execute('DELETE FROM saved WHERE id NOT IN (SELECT id FROM saved ORDER BY id DESC LIMIT 8)')
        event(db,kind,dict(detail,cycle=st['cycle'],learner=st['learner'],winner=st['winner']))
        db.execute('INSERT OR REPLACE INTO live VALUES (1,?,?,?)',(data.encode(st).decode(),a,b))
        db.execute('DELETE FROM log WHERE id<= (SELECT MAX(id)-30000 FROM log) AND kind="train"')
    return st


def load(db,seed):
    row=db.execute('SELECT meta,learner,winner FROM live').fetchone()
    if not row:
        return None
    st=json.loads(row[0])
    if (st['seed']!=seed or st['learner']!=data.digest(row[1]) or st['winner']!=data.digest(row[2])):
        raise ValueError('저장된 독립 학습의 기준 해시 또는 가중치가 다릅니다.')
    return st,data.read_model(row[1]),data.read_model(row[2])


def history(db):
    parts=[]
    for sha,raw in db.execute('SELECT digest,sample FROM replay ORDER BY id'):
        if data.digest(raw)!=sha:
            raise ValueError('저장된 훈련 기록이 변경됐습니다.')
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            parts.append(dict(z))
    return parts


def publish(root,db):
    """Publish a private, content-checked PC candidate, never a live model pointer."""
    row=db.execute('SELECT meta,winner FROM live').fetchone()
    info=json.loads(row[0])
    if data.digest(row[1])!=info['winner']:
        raise ValueError('보관 모델 검증 실패')
    data.atomic(root/'PC-후보.npz',row[1])
    data.write(root/'후보정보.json',dict(sha256=info['winner'],seed=info['seed'],cycle=info['best_at'],
                                     mode='simulation-only',time=info['committed']))
