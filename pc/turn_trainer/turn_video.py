"""Local dual-camera-panel replay. No uploads, network or vehicle interfaces.

The underlying footage is one recording. Use the fold that excluded this
drive on intermediate exposures. Keep the scored CSV values at the anchors.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import archive
from cutin_tracks import rotation
import pipeline
import steering
import trajectory
import turn_models as tm
import turn_memory as memory
import turn_scene

FPS=20
SIZE=(1920,1080)
PREVIEW=(912,460)
SENSOR=(1928,1208)
# Crop to the road and bonnet. The wide imager also sees much of the cabin.
CROP=(414,214,1514,770)
TURN_SHIFT=180
GAP_NS=85_000_000


def route(key):
    return key.rsplit('@',1)[0].rsplit('--',1)[0]


def read_work(folder, ids=None):
    info=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
    if not info.get('folds') or not info.get('replay'):
        raise ValueError('두 주행 이상으로 1.7 이상 버전에서 다시 검증하세요.')
    by_key=defaultdict(lambda:defaultdict(list))
    with (folder/'검증.csv').open(encoding='utf-8-sig',newline='') as stream:
        for row in csv.DictReader(stream):
            by_key[row['회전']][int(row['광각 촬영 ns'])].append(row)
    turns=[]
    networks={}
    route_folds={}
    for rec in info['records']:
        if not rec['frames']:
            continue
        key=rec['key']
        points=by_key[key]
        if (len(points)!=rec['frames'] or
                any([float(r['예측 시간 초']) for r in g]!=trajectory.TIMES.tolist() for g in points.values())):
            raise ValueError('검증 CSV의 프레임 또는 시간 순서를 확인하세요.')
        folds={int(r['검증 그룹']) for g in points.values() for r in g}
        if len(folds)!=1:
            raise ValueError('검증 그룹 중복')
        fold=folds.pop()
        if not 1<=fold<=5 or route_folds.setdefault(route(key),fold)!=fold:
            raise ValueError('주행 분리 정보가 일치하지 않습니다.')
        meta=info['replay'][str(fold)]
        if key not in meta['turns']:
            raise ValueError('검증 그룹이 다른 예측입니다.')
        if ids is not None and rec['id'] not in ids:
            continue
        # Never mix different cohorts in the two panels' turn averages.
        if not all(r['콤마 전방 m'] for g in points.values() for r in g):
            continue
        if fold not in networks:
            path=folder/f'replay-{fold}.npz'
            with path.open('rb') as f:
                if hashlib.file_digest(f,'sha256').hexdigest()!=meta['sha256']:
                    raise ValueError('영상용 모델 무결성 확인 실패')
                f.seek(0)
                networks[fold]=tm.load(tm.FUSION,f)
        turns.append((rec,points,networks[fold],info['by_turn'][key]))
    if not turns:
        raise ValueError('모든 검증 시점에 콤마 예측이 있는 회전이 필요합니다.')
    if ids is not None:
        if {rec['id'] for rec,*_ in turns}!=set(ids):
            raise ValueError('지정한 회전 중 비교할 수 없는 자료가 있습니다.')
        turns.sort(key=lambda a:ids.index(a[0]['id']))
    return info,turns


class Calibration:
    def __init__(self):
        self.rows=[]

    def observe(self,k,event,t):
        if k!='liveCalibration':
            return
        c=event.liveCalibration
        angles=list(c.rpy)+list(c.wide)
        height=list(c.height)
        pose=None
        if (c.status==1 and len(angles)==6 and all(abs(a)<.25 for a in angles)
                and height and .65<height[0]<2.5):
            pose=rotation(angles[3:])@rotation(angles[:3]),height[0]
        self.rows.append((t,pose))

    def at(self,t):
        return next((p for ts,p in reversed(self.rows) if 0<=t-ts<=1.),None)


def _join(parts,slot,cols):
    x=np.array([r for part in parts.values() for r in part[slot]],float).reshape(-1,cols)
    return x[x[:,0].argsort()]


def _anchor(rows,seg,fid,main,model_ns,dest,comma,fusion,angle,actual):
    """Recheck identity and labels before using the validated predictions."""
    def values(k):
        return np.array([float(row[k]) for row in rows])
    def path(k):
        return np.column_stack([values(k+' 전방 m'),values(k+' 오른쪽 m')])
    if any((int(r['구간 번호']),int(r['광각 프레임']),int(r['주 카메라 프레임']),int(r['콤마 촬영 ns']))
           !=(seg.number,fid,main,model_ns) for r in rows):
        raise ValueError('검증과 다른 카메라 또는 로그입니다.')
    saved=path('결합')
    if (np.max(abs(dest-path('복원')))>1.e-4 or np.max(abs(comma-path('콤마')))>1.e-4
            or np.max(abs(actual[1:]-values('미래 실측 °')))>1.e-4
            or np.max(abs(fusion-saved))>.015):
        raise ValueError('계산한 경로와 검증 자료가 일치하지 않습니다.')
    if angle is not None:
        if np.max(abs(angle-values('결합 °')))>.15:
            raise ValueError('검증 핸들각 불일치')
        angle=values('결합 °')
    return saved,angle


def scenes(segments,item,check):
    rec,anchors,net,scores=item
    drive=route(rec['key'])
    numbers=sorted({int(g[0]['구간 번호']) for g in anchors.values()})
    if numbers[-1]-numbers[0]>2 or any((drive,n) not in segments for n in numbers):
        raise ValueError(f"#{rec['id']} 광각 원본과 로그가 있는 수집 폴더를 확인하세요.")
    parts={}
    calibration=Calibration()
    a,b=min(anchors),max(anchors)
    # Only include adjacent segments if history or the last 3 s requires it.
    def read(n):
        seg=segments[drive,n]
        parts[seg]=archive.detail(seg,check,calibration.observe,steering=steering.Signals())
    for n in numbers:
        read(n)
    if (drive,numbers[0]-1) in segments and a-min(p[3][0][2] for p in parts.values())<1.e9:
        read(numbers[0]-1)
    if (drive,numbers[-1]+1) in segments and max(p[3][-1][2] for p in parts.values())-b<3.3e9:
        read(numbers[-1]+1)
    calibration.rows.sort(key=lambda r:r[0])
    state,control,out=(_join(parts,i,n) for i,n in enumerate((5,3,2)))
    if 'memory' in net:
        prior=segments.get((drive,min(seg.number for seg in parts)-1))
        history=archive.prefix_motion(state,prior,a*1.e-9,check)
        surroundings=turn_scene.History(parts.values())
    found=set()
    prev=None
    for seg,part in sorted(parts.items(),key=lambda pair:pair[0].number):
        frames,models,road,signals=part[3:]
        indices={i for i,_,ns,_,_ in frames if a<=ns<=b}
        for i,rgb,large in archive.decode(seg,frames,indices,check,preview=SENSOR):
            check()
            _,fid,stamp,_,_=frames[i]
            if prev is not None and not 0<stamp-prev<=GAP_NS:
                raise ValueError('광각 프레임이 불연속입니다. 이전 영상은 보존됩니다.')
            prev=stamp
            t=stamp*1.e-9
            h=trajectory.history(state,t)
            actual=steering.measured(state,t)
            dest=trajectory.reference(state,t)
            comma=pipeline.recorded(road,models,fid,stamp)
            if (h is None or actual is None or dest is None or not np.isfinite(comma).all()
                or (rec['mode']==pipeline.OFF and pipeline.status(control,out,t-.5,t+3.)!=pipeline.OFF)):
                raise ValueError(f"#{rec['id']} 광각 프레임 {fid}의 동기화 또는 차량 기록 누락")
            main,ns,_=models[fid]
            equivalent=signals.compare(fid,stamp,main,ns)
            features={'x':trajectory.features(rgb,h)[None,:],'origin':trajectory.baseline(h)[None,:]}
            if 'memory' in net:
                features['turn_context']=memory.context(history,t)[None,:]
                features['scene']=surroundings.sample(stamp,h)[None,:]
            prediction,angle=tm.predict(tm.FUSION,net,features)
            fusion=prediction[0]
            angle=None if angle is None else angle[0]
            rows=anchors.get(stamp)
            if rows:
                fusion,angle=_anchor(rows,seg,fid,main,ns,dest,comma,fusion,angle,actual)
                found.add(stamp)
            x0,y0,x1,y1=CROP
            shift=-TURN_SHIFT if rec['direction']=='좌회전' else TURN_SHIFT
            yield dict(rgb=large[y0:y1,x0+shift:x1+shift].copy(),actual=dest,comma=comma,fusion=fusion,
                       pose=calibration.at(t),shift=shift,
                       steer=(actual[-1],equivalent[-1],angle[-1] if angle is not None else None),
                       kph=h[-1,0]*3.6,frame=fid,elapsed=(stamp-a)*1.e-9,
                       frac=(stamp-a)/max(1,b-a),skew_ms=(stamp-ns)*1.e-6,anchor=bool(rows))
    if found!=set(anchors):
        raise ValueError('원본에서 일부 검증 프레임을 찾지 못했습니다.')


INK='#091626'
PANEL='#122539'
GRID='#254154'
WHITE='#f6fbff'
SUB='#b2c8d8'
AMBER='#ffc05c'
TEAL='#44ead6'
SIDES=(('comma','콤마',AMBER),('fusion','결합 AI',TEAL))


@lru_cache(maxsize=48)
def font(size,bold=False,latin=False):
    path=Path(os.environ.get('WINDIR','C:/Windows'))/'Fonts'
    name=(('segoeuib' if bold else 'segoeui') if latin else ('malgunbd' if bold else 'malgun'))
    return ImageFont.truetype(str(path/(name+'.ttf')),size)


def text(d,x,y,s,size=25,color=WHITE,bold=False,anchor='lm'):
    d.text((x,y),s,font=font(size,bold,s.isascii()),fill=color,anchor=anchor)


def _dots(d,p,q,dash,offset,fill,width):
    v=np.asarray(q)-p
    n=np.linalg.norm(v)
    if n<.01:
        return offset
    start=-offset
    while start<n:
        if start+dash>0:
            a=p+max(start,0)*v/n
            b=p+min(start+dash,n)*v/n
            d.line([tuple(a),tuple(b)],fill,width)
        start+=dash*1.72
    return (offset+n)%(dash*1.72)


def traces(size,actual,predicted,color):
    # Supersample the two polyline strokes. The solid centreline is the
    # forecast, the white dashes and hollow end point the recorded motion.
    layer=Image.new('RGBA',(2*size[0],2*size[1]))
    d=ImageDraw.Draw(layer)
    a,p=np.asarray(actual)*2,np.asarray(predicted)*2
    if len(p)>1:
        points=list(map(tuple,p))
        d.line(points,fill=(1,16,27,190),width=21,joint='curve')
        d.line(points,fill=color,width=13,joint='curve')
        for x,y in p[1:-1]:
            d.ellipse((x-7,y-7,x+7,y+7),fill=color)
        x,y=p[-1]
        d.ellipse((x-16,y-16,x+16,y+16),fill=color,outline=INK,width=4)
    if len(a)>1:
        for ink,width in (((7,25,34,198),11),(WHITE,6)):
            offset=0.
            for x,y in zip(a,a[1:]):
                offset=_dots(d,x,y,20,offset,ink,width)
        x,y=a[-1]
        for ink,w in ((INK,10),(WHITE,6)):
            d.ellipse((x-19,y-19,x+19,y+19),outline=ink,width=w)
    return layer.resize(size,Image.Resampling.LANCZOS)


def ground(path,pose,shift=0):
    """Flat-ground illustration only. Do not use image pixels for scoring."""
    if pose is None:
        return np.empty((0,2))
    rot,height=pose
    xy=np.vstack(([0.,0.],path))
    xyz=np.column_stack([xy,np.full(len(xy),height)])@rot.T
    # Clip the start at the near plane instead of connecting behind the camera.
    points=[]
    for a,b in zip(xyz,xyz[1:]):
        if b[0]<=.64:
            if points:
                break
            continue
        if not points:
            points.append(a if a[0]>=.64 else a+(.64-a[0])/(b[0]-a[0])*(b-a))
        points.append(b)
    if not points:
        return np.empty((0,2))
    points=np.array(points)
    offset=np.array(CROP[:2])
    return (points[:,1:]/points[:,:1]*567.+[964.-shift,604.]-offset)*PREVIEW/(np.array(CROP[2:])-offset)


def draw_camera(img,frame,x,y,key,title,color):
    view=Image.fromarray(frame['rgb']).resize(PREVIEW,Image.Resampling.BILINEAR)
    if frame['pose'] is not None:
        ref=ground(frame['actual'],frame['pose'],frame['shift'])
        line=ground(frame[key],frame['pose'],frame['shift'])
        # Only points near the ground within the picture can be visible.
        if len(ref) and len(line):
            pts=np.vstack((ref,line))
            box=np.clip([pts[:,0].min()-15,pts[:,1].min()-15,pts[:,0].max()+15,
                         pts[:,1].max()+15],0,[*PREVIEW,*PREVIEW]).astype(int)
            start,end=box[:2],box[2:]
            if np.all(end>start):
                overlay=traces(tuple(end-start),ref-start,line-start,color)
                view.paste(overlay,tuple(start),overlay)
    img.paste(view,(x,y))
    d=ImageDraw.Draw(img)
    d.rounded_rectangle((x+18,y+18,x+264,y+80),radius=12,fill=INK)
    d.rounded_rectangle((x+34,y+35,x+41,y+63),radius=3,fill=color)
    text(d,x+58,y+47,title,31,color,True)
    text(d,x+237,y+48,'예측',22,SUB,False,'rm')
    if frame['pose'] is None:
        d.rectangle((x,y+408,x+912,y+460),fill=INK)
        text(d,x+18,y+433,'광각 보정값 누락  ·  아래 평면도에서 경로를 비교하세요.',21,SUB)


def map_scale(anchors):
    points=[(float(row[name+' 전방 m']),float(row[name+' 오른쪽 m']))
            for rows in anchors.values() for row in rows for name in ('복원','콤마','결합')]
    x,y=np.abs(np.asarray(points)).max(axis=0)
    return min(363/max(x,10.),186/max(y,4.))*.97


def top_down(frame,key,color,scale):
    width,height=426,422
    img=Image.new('RGB',(width,height),INK)
    d=ImageDraw.Draw(img)
    origin=np.array([width/2.,height-30.])
    step=5 if scale>=6.3 else 10
    for i in range(-int(width/scale/step/2),int(width/scale/step/2)+1):
        x=origin[0]+i*step*scale
        d.line((x,0,x,height),GRID,1)
    for i in range(int(origin[1]/scale/step)+1):
        y=origin[1]-i*step*scale
        d.line((0,y,width,y),GRID,1)
    def points(coords):
        p=np.vstack(([0.,0.],coords))
        return origin+np.column_stack([p[:,1],-p[:,0]])*scale
    overlay=traces(img.size,points(frame['actual']),points(frame[key]),color)
    img.paste(overlay,mask=overlay)
    x,y=origin
    d.polygon([(x,y-8),(x-11,y+17),(x,y+12),(x+11,y+17)],WHITE,INK,2)
    d.rectangle((0,0,144,34),fill=INK)
    text(d,11,16,f'한 칸  {step} m',19,SUB,True)
    return img


def degrees(a):
    if a is None or not math.isfinite(a):
        return '—'
    if abs(a)<.5:
        return '0°'
    return f"{'좌' if a>0 else '우'} {abs(a):.0f}°"


def number(a,degrees=False):
    if a is None or not np.isfinite(a):
        return '—'
    return f'{a:.1f}°' if degrees else f'{a:.2f} m'


def metrics(group,key):
    geo=group['geometry']['paths'][key]
    wheel=group.get('wheel_common',{}).get(key)
    return geo['lateral_m'][-1],wheel[-1] if wheel else None,geo['equal_distance_m'][-1]


def render(frame,item,index,count,scale):
    rec,_,_,scores=item
    img=Image.new('RGB',SIZE,INK)
    d=ImageDraw.Draw(img)
    text(d,36,43,rec['direction']+f"   {abs(rec['angle']):.1f}°",40,WHITE,True)
    text(d,347,44,f"#{rec['id']}   /   평균 {rec['speed']:.1f} km/h",26,SUB,True)
    text(d,988,44,'3초 예측',29,WHITE,True)
    text(d,1190,43,'현재 속도',23,SUB)
    text(d,1340,44,f"{frame['kph']:.1f} km/h",32,WHITE,True)
    text(d,1884,45,f"{index:02d}  /  {count:02d}",30,SUB,True,'rm')
    scale=min(scale,*(364/max(1,abs(frame[k][:,0]).max()) for k in ('actual','fusion','comma')),
              *(189/max(1,abs(frame[k][:,1]).max()) for k in ('actual','fusion','comma')))
    for j,(key,title,color) in enumerate(SIDES):
        x=36+j*936
        draw_camera(img,frame,x,91,key,title,color)
        d.rounded_rectangle((x,568,x+912,1018),radius=16,fill=PANEL)
        img.paste(top_down(frame,key,color,scale),(x+14,582))
        bx=x+464
        text(d,bx,614,'회전 평균 오차',27,WHITE,True)
        text(d,x+884,615,f"{scores['samples']}개 시점",21,SUB,False,'rm')
        for k,(name,value) in enumerate(zip(('옆 방향','핸들각','동일 거리'),metrics(scores,key))):
            y=678+54*k
            text(d,bx,y,name,26,SUB)
            text(d,x+882,y,number(value,k==1),32,color,True,'rm')
        d.line((bx,830,x+882,830),GRID,2)
        text(d,bx,868,'3초 뒤 핸들각',26,WHITE,True)
        text(d,bx,922,'실측',25,SUB)
        text(d,x+884,922,degrees(frame['steer'][0]),30,WHITE,True,'rm')
        text(d,bx,973,'콤마 환산' if j==0 else '결합 예측',25,SUB)
        text(d,x+884,973,degrees(frame['steer'][j+1]),30,color,True,'rm')
    d.line((36,559,1884,559),GRID,4)
    d.line((36,559,36+1848*frame['frac'],559),TEAL,4)
    for q in (36,55,74):
        d.line((q,1050,q+11,1050),WHITE,4)
    text(d,104,1049,'실측 경로',22,WHITE,True)
    d.line((273,1050,313,1050),AMBER,5)
    d.line((320,1050,360,1050),TEAL,5)
    text(d,381,1049,'모델 예측',22,WHITE,True)
    mode='수동운전' if rec['mode']==pipeline.OFF else '보조 포함'
    text(d,612,1049,f'같은 {mode} 영상   ·   광각 투영은 평지 가정   ·   이 주행은 학습에서 제외',22,SUB)
    text(d,1884,1050,f"{frame['elapsed']:.1f} s",24,SUB,True,'rm')
    return img


def recap(turns,heading):
    """Report only these turns, and never infer an angle from a position."""
    card=Image.new('RGB',SIZE,INK)
    d=ImageDraw.Draw(card)
    text(d,120,109,'K5    /    TURN LAB',29,TEAL,True)
    text(d,120,220,heading+'   ·   3초 예측 오차',56,WHITE,True)
    left=sum(a[0]['direction']=='좌회전' for a in turns)
    samples=sum(a[0]['frames'] for a in turns)
    text(d,120,309,f'좌회전 {left}건   /   우회전 {len(turns)-left}건     ·     검증 {samples:,}개 시점     ·     회전마다 같은 비중',30,SUB)
    for x,name in zip((990,1340,1720),('옆 방향','핸들각','동일 거리')):
        text(d,x,417,name,31,SUB,True,'rm')
    names=(*SIDES,('motion','차량 MLP',WHITE),('ai','광각 MLP',WHITE),('cnn_gru','CNN + GRU',WHITE))
    for i,(key,title,color) in enumerate(names):
        y=500+i*85
        if i<=1:
            d.rounded_rectangle((120,y-38,1800,y+40),radius=12,fill=PANEL)
        text(d,161,y,title,35,color,True)
        values=np.array([metrics(item[3],key) for item in turns],float)
        for j,(x,mu) in enumerate(zip((990,1340,1720),values.mean(axis=0))):
            text(d,x,y,number(mu,j==1),39,color,True,'rm')
    text(d,120,944,'작을수록 실측에 가깝습니다. 콤마 핸들각은 예측 속도와 회전율로 환산했습니다.',27,SUB)
    text(d,120,990,'같은 기록을 이용한 오프라인 예측입니다. 모델이 차량을 실제로 운전한 결과는 아닙니다.',27,SUB)
    return card


def encode(path,images,check):
    count=0
    with av.open(str(path),mode='w',format='mp4',options={'movflags':'+faststart'}) as target:
        stream=target.add_stream('libx264',rate=FPS)
        codec=stream.codec_context
        codec.width,codec.height=SIZE
        codec.pix_fmt='yuv420p'
        codec.options={'preset':'veryfast','crf':'17','threads':'4'}
        for img,repeat in images:
            check()
            frame=av.VideoFrame.from_image(img).reformat(format='yuv420p')
            for _ in range(repeat):
                check()
                frame.pts=count
                frame.time_base=Fraction(1,FPS)
                for packet in stream.encode(frame):
                    target.mux(packet)
                count+=1
        for packet in stream.encode():
            target.mux(packet)
    with av.open(str(path)) as result:
        s=result.streams.video[0]
        if (not count or s.frames!=count or (s.codec_context.width,s.codec_context.height)!=SIZE or
                s.average_rate!=FPS or len(result.streams)!=1 or s.codec_context.name!='h264'):
            raise ValueError('비교 영상 저장 검증 실패')
        if next(result.decode(s)).is_corrupt:
            raise ValueError('저장한 영상을 열 수 없습니다.')
    return count


def export(folder,roots,log,cancel=None,*,ids=None,target=None,audit=None,heading='회전 비교'):
    folder=Path(folder)
    def check():
        if cancel and cancel.is_set():
            raise archive.Stop('비교 영상 생성을 중지했습니다.')
    check()
    log(1,'주행 분리 검증 결과와 비교 시점 확인 중')
    info,turns=read_work(folder,ids)
    segments={(s.route,s.number):s for s in archive.discover(roots,[],check)}
    if target is None:
        target=folder/('회전비교-'+datetime.now().strftime('%Y%m%d-%H%M%S-%f')+'.mp4')
    else:
        target=Path(target)
    if target.exists() or target.suffix.lower()!='.mp4':
        raise ValueError('새 MP4 파일 이름이 필요합니다.')
    total=len(turns)
    def images():
        position=0
        for index,item in enumerate(turns,1):
            rec=item[0]
            title=f"{index} / {total}   ·   #{rec['id']} {rec['direction']}"
            log(3+int(91*(index-1)/total),'광각 원본 대조 중   '+title)
            scale=map_scale(item[1])
            report=dict(id=rec['id'],start_frame=position,frames=0,anchors=0,calibrated=0,max_skew_ms=0.)
            for frame in scenes(segments,item,check):
                img=render(frame,item,index,total,scale)
                if report['frames']%20==0:
                    log(3+int(91*(index-1+frame['frac'])/total),'콤마와 결합 모델 비교 영상 저장 중   '+title)
                report['max_skew_ms']=max(report['max_skew_ms'],abs(frame['skew_ms']))
                report['frames']+=1
                report['anchors']+=int(frame['anchor'])
                report['calibrated']+=int(frame['pose'] is not None)
                repeat=1+int(report['frames']==1)*10+int(frame['frac']==1.)*10
                yield img,repeat
                position+=repeat
            if audit is not None:
                audit.append(report)
        log(96,'회전별 평균 점검 중')
        yield recap(turns,heading),FPS*5
    with tempfile.TemporaryDirectory(dir=target.parent,prefix='.building-video-') as workspace:
        work=Path(workspace)/'compare.mp4'
        encode(work,images(),check)
        check()
        if target.exists():
            raise ValueError('같은 이름의 파일이 이미 있습니다.')
        work.rename(target)
    log(100,f'영상 저장 완료   ·   회전 {total} / {info["turns"]}건')
    return target
