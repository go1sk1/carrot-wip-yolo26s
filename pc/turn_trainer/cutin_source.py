"""Off-car wide-video YOLO observations with causal car, lane and radar readings."""
from bisect import bisect_right
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import tempfile
import time
from zipfile import ZipFile, BadZipFile, ZIP_DEFLATED

import numpy as np
from PIL import Image
import archive
import auto_import as auto

MODEL='cutin-384x256.onnx'
WEIGHTS='e346ca593cc5b42d09b9b2c0456fe94b24afb0db618c51fbee7b11231a23585a'
FORMAT=1
SIZE=(384,240)
ROOT='끼어들기'
CACHE='차량관측'
CONFIG='끼어들기설정.json'


def settings(home):
    return auto.read_json(home/CONFIG)


def model_path(home):
    return Path(settings(home).get('model') or home/'models'/MODEL)


def check_model(path):
    if not path.is_file():
        raise ValueError('PC YOLO26s 모델을 선택하세요. '+MODEL)
    if path.stat().st_size>50_000_000 or auto.file_hash(path).lower()!=WEIGHTS:
        raise ValueError('기준 YOLO26s 파일의 SHA-256이 다릅니다. 사용 방법을 확인하세요.')


class Teacher:
    def __init__(self,path):
        check_model(path)
        ort=archive.ort
        if ort is None:
            raise ValueError('ONNX Runtime 로드 실패 · PC 학습기 설치 파일을 확인하세요.')
        opt=ort.SessionOptions()
        opt.intra_op_num_threads=max(1,min(4,(os.cpu_count() or 2)//2))
        opt.add_session_config_entry('session.intra_op.allow_spinning','0')
        self.engine=ort.InferenceSession(str(path),opt,providers=['CPUExecutionProvider'])
        inp=self.engine.get_inputs()[0]
        if inp.shape!=[1,3,256,384] or self.engine.get_outputs()[0].shape[-1]!=6:
            raise ValueError('지원하지 않는 YOLO26s 입력 또는 출력입니다.')
        self.name=inp.name

    def detect(self,rgb):
        x=np.full((1,3,256,384),114,np.float32)
        x[0,:,8:-8,:]=rgb.transpose(2,0,1)
        x/=255
        raw=self.engine.run(None,{self.name:x})[0][0]
        return decode_boxes(raw)


def decode_boxes(raw):
    boxes=[]
    for a,b,c,d,conf,kind in raw[raw[:,4]>=.25].tolist():
        if kind not in (2,3,5,7) or not all(math.isfinite(x) for x in (a,b,c,d,conf)):
            continue
        x1,y1,x2,y2=max(0,a),max(0,b-8),min(384,c),min(240,d-8)
        if x2-x1>=8 and y2-y1>=7:
            boxes.append([round(x,3) for x in (x1,y1,x2,y2,conf)]+[int(kind)])
    return sorted(boxes,key=lambda q:-q[4])[:32]


def nearest(history,t,limit):
    i=bisect_right(history,t,key=lambda a:a[0])-1
    if i>=0 and 0<=t-history[i][0]<=limit:
        return history[i][1]


class Signals:
    def __init__(self):
        self.radar=[]
        self.calib=[]
        self.lanes=[]

    def __call__(self,k,e,t):
        if k=='liveTracks':
            r=e.liveTracks
            err=r.errors
            points=[]
            if not (err.can or err.fault or err.wrong or err.unavailable):
                for p in r.points:
                    if (p.measured and p.source==0 and .5<p.d<65 and abs(p.y)<9 and
                        abs(p.v)<65 and math.isfinite(p.vy) and abs(p.vy)<30):
                        points.append([int(p.id),round(p.d,3),round(p.y,3),round(p.v,3),round(p.vy,3)])
            self.radar.append((t,points))
        elif k=='liveCalibration':
            c=e.liveCalibration
            angles=list(c.rpy)+list(c.wide)
            ok=c.status==1 and len(angles)==6 and all(abs(a)<.25 for a in angles)
            self.calib.append((t,angles if ok else None))
        elif k=='modelV2':
            m=e.modelV2
            lanes=[]
            if (len(m.laneLines)==4 and len(m.laneLineProbs)==4 and
                0<m.timestampEof<=e.logMonoTime and e.logMonoTime-m.timestampEof<220_000_000):
                for j in (1,2):
                    line=m.laneLines[j]
                    pts=[[round(x,3),round(y,3),round(z,3)] for x,y,z in zip(line.x,line.y,line.z)
                         if 1.5<=x<=65 and abs(y)<18 and -3<z<6]
                    prob=m.laneLineProbs[j]
                    if len(pts)>=4 and .3<=prob<=1 and all(q[0]<r[0] for q,r in zip(pts,pts[1:])):
                        lanes.append(pts)
            self.lanes.append((t,lanes if len(lanes)==2 else None))


def identity(seg):
    return sha256(json.dumps([FORMAT,WEIGHTS,seg.route,seg.number,
        [[p.stat().st_size,p.stat().st_mtime_ns] for p in (seg.log,seg.video)]]).encode()).hexdigest()


def read(path):
    with ZipFile(path) as z:
        return json.loads(z.read('index.json'))


def frame(z,idx):
    with Image.open(BytesIO(z.read(f'{idx}.jpg'))) as pic:
        if pic.size!=SIZE:
            raise ValueError('관측 영상 크기 오류')
        return np.array(pic.convert('RGB'))


def extract(seg,teacher,dest,check,progress):
    sig=Signals()
    state,_,_,frames,_,_=archive.detail(seg,check,sig)
    state=[(row[0],list(row[1:])) for row in state]
    for h in (state,sig.radar,sig.calib,sig.lanes):
        h.sort(key=lambda a:a[0])
    selected={}
    last=-1.
    for i,(_,fid,ns,*_) in enumerate(frames):
        t=ns*1.e-9
        if t-last<.225:
            continue
        car=nearest(state,t,.1)
        if car is None:
            continue
        last=t
        selected[i]=dict(i=i,f=fid,t=round(t,6),car=car,cal=nearest(sig.calib,t,1.1),
                         lanes=nearest(sig.lanes,t,.25),radar=nearest(sig.radar,t,.15) or [])
    if not selected:
        raise ValueError('촬영 시각에 맞는 차량 신호 없음')
    key=identity(seg)
    rows=[]
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix='.read-') as tmp:
        path=Path(tmp)/'clip.zip'
        with ZipFile(path,'w') as z:
            for i,rgb in archive.decode(seg,frames,selected,check,size=SIZE):
                check()
                row=selected[i]
                start=time.perf_counter()
                row['boxes']=teacher.detect(rgb)
                row['ms']=round((time.perf_counter()-start)*1000,4)
                rows.append(row)
                buf=BytesIO()
                Image.fromarray(rgb).save(buf,format='JPEG',quality=88)
                z.writestr(f'{i}.jpg',buf.getvalue())
                if len(rows)%32==0:
                    progress(len(rows),len(selected))
            meta=dict(version=FORMAT,source=key,route=seg.route,number=seg.number,rows=rows)
            z.writestr('index.json',json.dumps(meta,allow_nan=False,separators=(',',':')),ZIP_DEFLATED)
        check()
        if len(rows)!=len(selected) or identity(seg)!=key or read(path)['source']!=key:
            raise ValueError('녹화 파일이 분석 중 변경되었습니다.')
        path.replace(dest)
    return meta


def collect(home,segs,check,log):
    cache=home/ROOT/CACHE
    cache.mkdir(parents=True,exist_ok=True)
    if cache.is_symlink() or cache.is_junction():
        raise ValueError('관측 저장 위치 확인 필요')
    paths=[]
    notes=[]
    teacher=None
    reused=0
    for n,seg in enumerate(segs):
        check()
        key=identity(seg)
        path=cache/(key+'.zip')
        def report(i=0,m=1):
            log(2+int(60*(n+i/m)/len(segs)),f'YOLO26s 차량 검출   {n+1} / {len(segs)}   ·   {int(100*i/m)}%')
        report()
        if path.is_file() and not path.is_symlink():
            try:
                rec=read(path)
                if rec.get('source')==key and rec.get('rows'):
                    paths.append(path)
                    reused+=1
                    continue
            except (BadZipFile,ValueError,OSError,KeyError):
                pass
        if teacher is None:
            teacher=Teacher(model_path(home))
        try:
            extract(seg,teacher,path,check,report)
            paths.append(path)
        except archive.Stop:
            raise
        except (ValueError,RuntimeError,OSError,archive.capnp.KjException) as exc:
            if isinstance(exc,OSError) and exc.errno==28:
                raise
            notes.append(f'{seg.path.name} · {str(exc)[:120]}')
    return paths,notes,reused
