"""Local preview, synchronized on simulation time. A slow or closed viewer never stalls a trial."""
from __future__ import annotations

import base64
from io import BytesIO
import json
import math
import os
from time import monotonic

from PIL import Image, ImageTk

BLUE, GREEN, AMBER, INK = '#2664d9','#00806c','#bb561c','#112e40'
PAIRS = {
    'shared': (('shared','comma','콤마 예측',BLUE),('shared','learned','자동학습 예측',GREEN)),
    'comma': (('shared',None,'기준 차량','#4e6977'),('comma','comma','콤마',BLUE)),
    'learned': (('comma','comma','콤마',BLUE),('learned','learned','자동학습 원본',AMBER)),
    'tracked': (('learned','learned','자동학습 원본',AMBER),('tracked','learned','자동학습 보정',GREEN)),
    'before': (('comma','comma','콤마',BLUE),('before','learned','재학습 전',AMBER)),
    'direct': (('before','learned','재학습 전',AMBER),('learned','learned','재학습 후',GREEN)),
}
PHASES = {'shared':'같은 장면 예측','comma':'콤마 주행','learned':'자동학습 주행','tracked':'보정 전후 비교',
          'before':'원본 주행  ·  보정 없음','direct':'재학습 전후  ·  보정 없음'}


def frame_pair(sign,kind,tick,rows,images,route,completed):
    panels = []
    stage = 'direct' if kind=='learned' and 'before' in completed else kind
    for case,model,label,color in PAIRS[stage]:
        history,photos = (rows,images) if case==kind else (completed[case]['rows'],completed[case]['photos'])
        index = min(tick,len(history)-1)
        row = history[index]
        trail = [item['xy'] for item in history[:index:3]]+[row['xy']]
        panels.append(dict(label=label,color=color,still=tick>index,photo=photos[index],
                           trail=trail,heading=row['hd'],forecast=row.get(model),wheel=row['wheel'],
                           speed=row['kph'],dev=row['dev'],feedback=row['feedback']))
    return dict(sign=sign,phase=PHASES[stage],shared=kind=='shared',time=rows[-1]['t'],
                center=route.center[::18].round(2).tolist(),panels=panels)


class Publisher:
    def __init__(self,job):
        self.job = job
        self.last = 0.

    def __call__(self,sign,kind,tick,rows,images,route,completed):
        now = monotonic()
        if tick and now-self.last<.075:
            return
        self.last = now
        pair = frame_pair(sign,kind,tick,rows,images,route,completed)
        tmp = self.job/'preview.tmp'
        try:
            tmp.write_text(json.dumps(pair,separators=(',',':'),allow_nan=False),encoding='utf8')
            os.replace(tmp,self.job/'preview')
        except OSError:
            pass  # Windows may have the previous frame open. Drop this update only.


class LiveView:
    def __init__(self,parent,job,training=False):
        import tkinter as tk
        self.job = job
        self.win = tk.Toplevel(parent)
        self.win.title('K5   /   실시간 비교 시험')
        self.win.protocol('WM_DELETE_WINDOW',self.win.withdraw)
        self.scale = min(1.,(self.win.winfo_screenwidth()-42)/904,(self.win.winfo_screenheight()-102)/668)
        self.canvas = tk.Canvas(self.win,width=int(904*self.scale),height=int(668*self.scale),
                                bg='#edf2f5',highlightthickness=0)
        self.canvas.pack()
        self.win.resizable(False,False)
        self.last = None
        self.images = []
        self.training = training
        self.text(452,310,'경로 재학습' if training else '가상 카메라를 준비하고 있습니다',19,INK,'center')
        self.text(452,347,'차량을 차례로 계산하고 같은 시각에 맞춰 보여줍니다.',14,'#516775','center')
        self.win.after(80,self.poll)

    def show(self):
        self.win.deiconify()
        self.win.lift()

    def poll(self):
        path = self.job/'preview'
        try:
            if self.training and not path.exists():
                state = json.loads((self.job/'progress').read_text(encoding='utf8'))
                self.box(100,369,804,460,'#edf2f5')
                self.text(452,391,state['message'],15,GREEN,'center')
                self.box(185,424,719,432,'#d5dfe4')
                self.box(185,424,185+534*min(1.,state.get('percent',0)/50),432,GREEN)
            modified = path.stat().st_mtime_ns
            if self.last!=modified and self.win.winfo_viewable():
                self.paint(json.loads(path.read_text(encoding='utf8')))
                self.last = modified
        except (OSError,ValueError):
            pass
        self.win.after(80,self.poll)

    def text(self,x,y,value,size,color=INK,anchor='w'):
        self.canvas.create_text(x*self.scale,y*self.scale,text=value,fill=color,anchor=anchor,
                                font=('맑은 고딕',-max(10,int(size*self.scale)),'bold'))

    def box(self,x,y,x2,y2,color):
        self.canvas.create_rectangle(*(v*self.scale for v in (x,y,x2,y2)),fill=color,outline='')

    def line(self,points,width,color,**opts):
        if len(points)>1:
            self.canvas.create_line(*(v*self.scale for p in points for v in p),
                                    width=width*self.scale,fill=color,**opts)

    def paint(self,d):
        self.canvas.delete('all')
        self.images.clear()
        self.box(0,0,904,54,INK)
        turn = '좌회전' if d['sign']==1 else '우회전'
        self.text(18,27,'●  LIVE',15,'#78e9cf')
        self.text(109,27,turn+'    /    '+d['phase'],18,'white')
        self.text(882,27,f"가상 시각   {d['time']:.2f} 초",16,'white','e')
        self.box(16,430,888,651,'white')
        self.text(32,454,'차량 위치와 경로',16)
        self.text(32,487,'실선    주행 궤적',13,'#516775')
        self.text(32,512,'점선    3초 예측',13,'#516775')
        self.text(32,537,'회색    목표 차로',13,'#516775')
        self.text(32,604,'같은 가상 시각에 맞춘',13,'#516775')
        self.text(32,625,'순차 시험입니다.',13,'#516775')
        center = d['center']
        # The approach and connector can exceed 100 metres on the wide course.
        bounds = center+[xy for p in d['panels'] for xy in (p['forecast'] or [])+p['trail']]
        xs,ys = zip(*bounds)
        scale = min(388/max(1,max(xs)-min(xs)),175/max(1,max(ys)-min(ys)))
        mx,my = (min(xs)+max(xs))*.5,(min(ys)+max(ys))*.5
        def point(p):
            return 385+(p[0]-mx)*scale,540-(p[1]-my)*scale
        self.line([point(p) for p in center],max(6,3.5*scale),'#d8e1e4')
        self.line([point(p) for p in center],2,'#8399a5',dash=(5,4))
        self.text(613,454,'차로 중심에서 벗어난 거리',15)
        for j,p in enumerate(d['panels']):
            x = 16+444*j
            color = p['color']
            self.box(x,68,x+428,417,'white')
            self.text(x+12,88,p['label']+('   ·   종료' if p['still'] else ''),17,color)
            self.text(x+415,88,f"{p['speed']:.1f} km/h",14,INK,'e')
            photo = Image.open(BytesIO(base64.b64decode(p['photo'])))
            image = ImageTk.PhotoImage(photo.resize((int(428*self.scale),int(267*self.scale)),
                                                     Image.Resampling.BILINEAR))
            self.images.append(image)
            self.canvas.create_image(x*self.scale,109*self.scale,image=image,anchor='nw')
            hd = p['heading']
            self.text(x+12,395,f"핸들각   {p['wheel']:+.1f}°",15)
            self.text(x+415,395,f"차체 방향   {math.degrees(hd):+.1f}°",14,INK,'e')
            xy = p['trail'][-1]
            self.line([point(a) for a in p['trail']],4,color)
            c,s = math.cos(hd),math.sin(hd)
            if p['forecast']:
                self.line([point(a) for a in [xy,*p['forecast']]],2,color,dash=(5,3))
                pts = []
                for a,b in p['forecast']:
                    dx,dy = a-xy[0],b-xy[1]
                    f = dx*c+dy*s
                    if f<1.65:
                        break
                    u = 320+184.75*(dx*s-dy*c)/f
                    if 0<=u<640:
                        pts.append((x+u*428/640,109+(198.4+323.3/f)*267/400))
                self.line(pts,7,'white')
                self.line(pts,4,color)
            ax,ay = point(xy)
            self.line([(ax-8*c,ay+8*s),(ax+8*c,ay-8*s)],5,color,arrow='last')
            y = 491+59*j
            self.text(613,y,p['label'],14,color)
            dev = p['dev']
            self.text(862,y,f"{dev:.2f} m",16,'#b32c20' if dev>1.75 else color,'e')
            self.box(613,y+15,862,y+23,'#e4ecee')
            self.box(613,y+15,613+min(dev/5,1)*249,y+23,color)
            self.box(699,y+11,701,y+27,'#a4462b')
        self.text(613,604,'세로선    이탈 기준  1.75 m',13,'#a4462b')
        fit = d['panels'][1]['feedback']
        self.text(613,626,f"관측 반경  {fit['radius']:.2f} m" if fit else '완료 후 구간별로 다시 볼 수 있습니다.',13,'#516775')
