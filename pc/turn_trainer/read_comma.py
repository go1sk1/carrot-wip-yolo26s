"""Read-only helper streamed to the pinned comma over SSH. No remote files installed."""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import time

DATA = Path('/data/media/0/realdata')
PARAMS = Path('/data/params/d')
BASE = {'ecamera.hevc', 'qlog.zst', 'rlog.zst'}
FRONT = 'fcamera.hevc'
ALLOWED = BASE | {FRONT}
SEGMENT = re.compile(r'[0-9a-fA-F]{8}--[0-9a-fA-F]{10}--[0-9]{1,6}')


def parked():
    return all((PARAMS/key).read_bytes().strip()==value for key,value in
               [('IsOffroad',b'1'),('IsOnroad',b'0'),('IsEngaged',b'0')])


def info(path):
    s=path.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_size<=0:
        raise ValueError('not a recording')
    return [s.st_size,s.st_mtime_ns]


def inventory():
    ans={}
    pending=0
    cutoff=time.time_ns()-30_000_000_000
    for p in DATA.iterdir():
        if not SEGMENT.fullmatch(p.name) or p.is_symlink() or not p.is_dir():
            continue
        try:
            names={q.name for q in p.iterdir()}
            if not {'ecamera.hevc','rlog.zst'}.issubset(names):
                continue
            files={k:info(p/k) for k in BASE & names}
            if any(k.endswith('.lock') for k in names) or any(v[1]>cutoff for v in files.values()):
                pending+=1
                continue
            # An absent, damaged or still settling front file must not mask a
            # completed wide recording. Only advertise metadata at this stage.
            if FRONT in names:
                try:
                    front=info(p/FRONT)
                    if front[1]<=cutoff:
                        files[FRONT]=front
                except (OSError,ValueError):
                    pass
            ans[p.name]=files
        except (OSError,ValueError):
            pending+=1
    return ans,pending


def send(obj):
    sys.stdout.buffer.write(json.dumps(obj,separators=(',',':')).encode()+b'\n')
    sys.stdout.buffer.flush()


def serve():
    if not parked():
        send({'status':'driving'})
        return
    files,pending=inventory()
    send({'status':'parked','files':files,'pending':pending})
    for line in sys.stdin.buffer:
        name,key=json.loads(line)
        if name not in files or key not in files[name] or key not in ALLOWED:
            raise ValueError('not in inventory')
        src=DATA/name/key
        expected=files[name][key]
        if not parked() or src.parent.is_symlink() or info(src)!=expected:
            send({'status':'changed'})
            return
        with os.fdopen(os.open(src,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
            st=os.fstat(f.fileno())
            if [st.st_size,st.st_mtime_ns]!=expected:
                send({'status':'changed'})
                return
            send({'status':'sending','bytes':st.st_size})
            left=st.st_size
            digest=hashlib.sha256()
            while left:
                if not parked():
                    return
                data=f.read(min(left,1024*1024))
                if not data:
                    return
                digest.update(data)
                sys.stdout.buffer.write(data)
                left-=len(data)
            if not parked() or info(src)!=expected:
                return
            send({'sha256':digest.hexdigest()})


if __name__=='__main__':
    serve()
