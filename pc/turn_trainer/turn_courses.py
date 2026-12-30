"""Procedural PC-only road laboratory. Coordinates are forward and left in metres.

The map supplies images and scoring. Predictors receive pixels, causal measurements
and optionally the already published six-point path, never an ideal trajectory.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np
from PIL import Image, ImageDraw, ImageChops

FPS=20
DT=1./FPS
BASE=2.85
REAR=1.71
RATIO=14.
SIZE=(640,400)
SHAPES=('원호','완화곡선','점점 급하게','점점 완만하게','복합 곡선','반대 굽이')
LIGHT=('맑음','흐림','해질녘','그늘')
MARK=('양쪽 유도선','한쪽 유도선','유도선 없음','끊긴 유도선')
SPEED=('일정','진입 감속','복귀 가속','감속 후 가속')


@dataclass(frozen=True)
class Course:
    name:str
    sign:int
    radius:float
    angle:float
    kph:float
    shape:int=0
    width:float=3.5
    marks:int=0
    light:int=0
    profile:int=0
    lamp:int=0
    lag:float=.12
    tilt:float=.5
    drift:float=0.
    seed:int=0

    def __post_init__(self):
        if (self.sign not in (1,-1) or not 6<=self.radius<=120 or not 40<=self.angle<=145
                or not 8<=self.kph<=(60 if self.sign==1 else 40) or not 2.8<=self.width<=4.4
                or not 0<=self.shape<len(SHAPES) or not 0<=self.lag<=.4
                or self.marks not in range(4) or self.profile not in range(4)
                or self.light not in range(4) or self.lamp not in range(4)
                or not -2<=self.tilt<=3 or not -1.2<=self.drift<=1.2):
            raise ValueError('회전 방향과 속도, 도로 형상 범위를 확인하세요.')

    @property
    def length(self):
        return self.radius*math.radians(self.angle)

    @property
    def side(self):
        return '좌회전' if self.sign==1 else '우회전'

    @property
    def duration(self):
        return self.length/(self.kph/3.6)

    def info(self):
        return dict(**asdict(self),side=self.side,shape_label=SHAPES[self.shape],
                    speed_label=SPEED[self.profile],mark_label=MARK[self.marks],light_label=LIGHT[self.light])

    def speed(self,t):
        # t=0 is the nominal entry time. Speed and indicator are scripted inputs.
        v=self.kph/3.6
        extra=min(2.,.32*v, max(0,(60 if self.sign==1 else 40)/3.6-v))
        if self.profile in (1,3) and t<0:
            return v+extra*min(1.,-t/2.5)
        if self.profile in (2,3) and t>self.duration-.6:
            return v+extra*min(1.,(t-self.duration+.6)/2.8)
        return v

    def indicator(self,t):
        if self.lamp==2:
            return 0
        start=.35 if self.lamp==1 else -3.0
        return self.sign if start<=t<self.duration+(.55 if self.lamp!=3 else -1.25) else 0


def courses(part):
    """Disjoint design grids. A held-out radius is never a training radius."""
    banks={
        'train':([9,12,15,19,23,28,34,41,49,58,68,79,94],
                 [10,13,16,19,22,25,28,32,36,39,43,47,51,55,59],
                 [54,63,74,81,88,96,102,113,124,136],120,12310),
        'tune':([10.5,14,18,24,31,38,52,65,86],
                [11,14,17,21,26,29,34,38,44,52,57],
                [50,68,84,94,110,130],24,22510),
        'test':([8,11,13,17,21,26,33,40,46,54,63,72,82,99],
                [12,15,18,20,24,30,35,40,45,50,60],
                [45,60,70,75,85,90,95,105,115,120,135,145],72,33910)}
    if part=='stress':
        params=[(1,17,60,90),(-1,10,40,90),(1,26,50,105),(-1,11,35,75),
                (1,33,60,90),(-1,13,40,90),(1,8,24,120),(-1,8,24,60),
                (1,21,30,135),(-1,21,30,135),(1,72,60,90),(-1,40,40,90)]
        return [Course(f'X{i+1:02d}',s,r,a,v,shape=0 if i<8 else 5,marks=i%4,light=i%4,
                       lamp=2 if i in (8,9) else 0,lag=.2 if i>=8 else .12,seed=44410+i)
                for i,(s,r,v,a) in enumerate(params)]
    radii,speeds,angles,n,seed=banks[part]
    rng=np.random.default_rng(seed)
    out=[]
    for i in range(n):
        sign=1 if i%2==0 else -1
        shape=(i//2)%6
        legal=[v for v in speeds if sign==1 or v<=40]
        block,index=divmod(i//2,len(legal))
        perm=np.random.default_rng(seed+block*71+sign).permutation(legal)
        speed=int(perm[index])
        # Span lateral acceleration levels at physically distinct bends.
        target=(speed/3.6)**2 / rng.uniform(1.05,3.65)
        factor=(1.,1.18,1.50,1.50,1.52,2.15)[shape]
        options=[v for v in radii if v>=factor*6.2 and v>=factor*(speed/3.6)**2/5.15]
        radius=float(min(options or radii,key=lambda r:abs(r-target*factor)))
        angle=angles[(i//2*5+i//12+sign)%len(angles)]
        # Include explicit matched left/right controls at widely different radii.
        if part=='test' and i<12:
            speed,radius,angle=[(18,17,90),(18,11,90),(12,8,90),(12,8,90),
               (24,26,75),(24,21,75),(30,33,105),(30,33,105),
               (50,63,90),(40,46,90),(60,72,90),(40,40,90)][i]
            shape=0 if i<4 or i>=8 else (2 if sign==1 else 3)
        ident={'train':'A','tune':'B','test':'C'}[part]+f'{i+1:03d}'
        out.append(Course(ident,sign,radius,angle,speed,shape,
                   width=float(rng.choice((3.05,3.25,3.5,3.75,4.))),
                   marks=int(rng.integers(4)),light=int(rng.integers(4)),
                   profile=int(rng.integers(4)),lamp=(i//3)%4 if i%5==3 else 0,
                   lag=float(rng.choice((.07,.12,.18,.24))),tilt=float(rng.uniform(-.28,1.2)),
                   drift=float(rng.uniform(-.38,.38)),seed=seed+i))
    return out


class Route:
    """Continuous tangent. Integration is at most 5 cm per step."""
    def __init__(self,course):
        self.c=course
        total=course.length
        s=np.linspace(0,total,1+math.ceil(total/.05))
        u=s/total
        ramp=np.minimum(1.,np.minimum(u,1-u)/.13)
        curves=[np.ones_like(u),ramp,ramp*(.57+.86*u),ramp*(1.43-.86*u),
                ramp*(1.+.46*np.sin(4*np.pi*u-.8)),np.where(u<=.70,1.70,-.64)*ramp]
        k=curves[course.shape]
        integral=np.r_[0.,np.cumsum((k[1:]+k[:-1])*.5)]
        theta=integral/integral[-1]*math.radians(course.angle)*course.sign
        self.min_radius=float(np.diff(s)[0]/np.max(abs(np.diff(theta))))
        pre=np.arange(-140.,-.001,.05)
        post=np.arange(.05,146.,.05)+total
        self.s=np.r_[pre,s,post]
        self.angle=np.r_[np.zeros_like(pre),theta,np.full_like(post,theta[-1])]
        mean=(self.angle[:-1]+self.angle[1:])*.5
        delta=np.stack([np.cos(mean),np.sin(mean)],axis=1)*np.diff(self.s)[:,None]
        self.xy=np.vstack((np.zeros(2),np.cumsum(delta,axis=0)))
        self.xy-=self.xy[len(pre)].copy()
        self.normal=np.stack([-np.sin(self.angle),np.cos(self.angle)],axis=1)
        self.end=len(pre)+len(s)-1

    def point(self,s,lateral=0.):
        return np.stack([np.interp(s,self.s,p+lateral*n)
                         for p,n in zip(self.xy.T,self.normal.T)],axis=-1)

    def nearest(self,p):
        d=self.xy-p
        idx=int(np.argmin(d[:,0]**2+d[:,1]**2))
        a=float(self.angle[idx])
        diff=p-self.xy[idx]
        dxy=diff[0]*math.cos(a)+diff[1]*math.sin(a)
        return self.s[idx]+dxy, float(diff@self.normal[idx])

    def guide(self,p,hd,v):
        # Used only by the reference driver or the common approach.
        axis=np.array([math.cos(hd),math.sin(hd)])
        rear=p-REAR*axis
        s,_=self.nearest(rear)
        d=self.point(s+max(3.2,.8*v))-rear
        return math.degrees(math.atan2(2*BASE*(d[1]*axis[0]-d[0]*axis[1]),float(d@d)))


class Bicycle:
    """Rate-limited steering, first order actuator and lateral acceleration envelope."""
    def __init__(self,c):
        self.c=c
        self.hd=self.steer=self.yaw=0.
        self.v=c.speed(-5.)
        self.rear=np.array([-sum(c.speed(t)*DT for t in np.arange(-100,0)*DT)-REAR,c.drift])
        self.position=self.rear+np.array([REAR,0.])
        self.saturated=False

    def step(self,target,v_next,*,held=0,previous=0.):
        """Advance 50 ms. Keep a previously issued goal for held 10 ms substeps."""
        if type(held)!=int or not 0<=held<=5:
            raise ValueError('가상 목표의 대기 간격을 확인하세요.')
        dt=DT/5.
        old=self.hd
        self.saturated=False
        for j in range(5):
            v=self.v+(v_next-self.v)*(j+.5)/5.
            rate=(min(32.,max(-32.,previous if j<held else target))-self.steer)/max(dt,self.c.lag)
            self.steer+=dt*max(-28.,min(28.,rate))
            ideal=v*math.tan(math.radians(self.steer))/BASE
            self.saturated |= abs(ideal*v)>7.
            dh=min(7./v,max(-7./v,ideal))*dt
            self.rear[0]+=dt*v*math.cos(self.hd+.5*dh)
            self.rear[1]+=dt*v*math.sin(self.hd+.5*dh)
            self.hd+=dh
        self.yaw=(self.hd-old)/DT
        self.v=v_next
        self.position=self.rear+REAR*np.array([math.cos(self.hd),math.sin(self.hd)])


def _color(rgb,gain):
    return tuple(int(max(0,min(255,round(c*gain)))) for c in rgb)


class Cameras:
    """A ground texture fixed in world coordinates and two forward pinhole views."""
    def __init__(self,route,*,height=1.75,paint=1.):
        if not .65<height<2.5 or not 0.<=paint<=1.:
            raise ValueError("가상 카메라 높이와 도색 대비 오류")
        self.height=float(height)
        c=route.c
        self.c=c
        spacing=c.width
        gain=(1.,.87,.66,.92)[c.light]
        rng=np.random.default_rng(c.seed)
        self.scale=11
        self.origin=route.xy.min(axis=0)-85
        self.maxy=route.xy[:,1].max()+85
        dims=np.ceil((route.xy.max(axis=0)+85-self.origin)*self.scale).astype(int)
        ground=Image.new('RGB',tuple(dims),_color((112,132,92),gain))
        draw=ImageDraw.Draw(ground)
        def pts(xy):
            v=xy.copy()
            v[:,0]-=self.origin[0]
            v[:,1]=self.maxy-v[:,1]
            return [tuple(a) for a in np.rint(v*self.scale).astype(int).tolist()]
        def line(xy,w,color):
            draw.line(pts(xy),_color(color,gain),width=max(1,round(w*self.scale)),joint='curve')
        gray=(80,83,86)
        white=(231,231,220)
        yellow=(245,187,54)
        path=route.xy[::6]
        end=route.xy[route.end]
        t=route.angle[-1]
        axis=np.array([math.cos(t),math.sin(t)])
        arms=[np.array([[-180.,0.],[170.,0.]]),np.stack([end-175*axis,end+175*axis])]
        for w,col in ((4*spacing+3.3,(152,148,136)),(4*spacing+.5,(194,193,180)),(4*spacing,gray)):
            for road in arms+[path]:
                line(road,w,col)
        for j,arm in enumerate(arms):
            direction=(arm[1]-arm[0])/np.linalg.norm(arm[1]-arm[0])
            normal=np.array([-direction[1],direction[0]])
            anchor=end if j else np.zeros(2)
            for sign in (-1,1):
                lo,hi=(.4,140.) if (j==0 and sign==-1 or j==1 and sign==1) else (max(c.radius*1.8,19),160.)
                if lo>=hi:
                    continue
                for k in (-1.5,1.5,-.5,.5):
                    p=anchor+normal*k*spacing
                    solid=abs(k)==1.5 or (k==.5 if c.sign>0 else k==1.5)
                    color=yellow if (k==.5 if c.sign>0 else k==1.5) else white
                    seq=[[lo,hi]] if solid else [[d,d+2.8] for d in np.arange(lo,hi,7.5)]
                    for a,b in seq:
                        line(np.stack([p+direction*sign*a,p+direction*sign*b]),.14 if solid else .12,color)
            if (c.seed+j)%3:
                base=anchor+direction*(3.5 if j else -3.5)
                for lateral in np.arange(-1.6*spacing,1.65*spacing,.95):
                    p=base+normal*lateral
                    line(np.stack([p-direction*1.6,p+direction*1.6]),.39,(188,187,179))
        for s in np.arange(.0,c.length,3.85):
            for edge in (-1,1):
                if c.marks==2 or (c.marks==1 and edge!=c.sign) or (c.marks==3 and .28<s/c.length<.70):
                    continue
                points=route.point(np.linspace(s,min(s+1.65,c.length),10),edge*spacing*.5)
                tone=tuple(round(a+paint*(b-a)) for a,b in zip(gray,(197,207,212)))
                line(points,.13,tone)
        if c.light==3:
            shadow=ImageDraw.Draw(ground,'RGBA')
            for _ in range(15):
                x,y=(rng.random(2)*dims).astype(int)
                shadow.line([(x,y),(x+440,y+570)],(17,28,46,61),int(rng.integers(25,125)))
        # Fixed, seeded asphalt detail supplies optic flow on blank stretches.
        tile=Image.fromarray(np.clip(rng.normal(127.,6.2,(448,448)),0,255).astype('uint8'))
        grain=Image.new('L',ground.size)
        for y in range(0,ground.height,tile.height):
            for x in range(0,ground.width,tile.width):
                grain.paste(tile,(x,y))
        self.ground=ImageChops.add(ground,grain.convert('RGB'),offset=-127)
        del grain,ground,draw
        # Sparse roadside scenery is fixed in the world, never tied to a camera pixel.
        self.objects=[]
        for key in np.arange(-110,c.length+105,10):
            for sgn in (-1,1):
                d=float(rng.uniform(10.,22.))
                p=route.point(key,d*sgn)
                if abs(p[1])<spacing*2.5 or abs((p-end)@np.array([-axis[1],axis[0]]))<spacing*2.5:
                    continue
                self.objects.append((*p,float(rng.uniform(4.,11.)),int(rng.integers(5))))
        self.objects=np.array(self.objects).reshape(-1,4)
        sky=[((108,164,204),(212,223,227)),((144,154,162),(209,208,203)),
             ((80,92,130),(220,160,121)),((110,172,215),(209,221,224))][c.light]
        self.sky=Image.fromarray(np.repeat(np.linspace(*sky,250).astype('uint8')[:,None,:],640,axis=1))
        self.gain=gain

    def view(self,p,heading,wide):
        focal=320/math.tan(math.radians(60 if wide else 20))
        x0=(p[0]-self.origin[0])*self.scale
        y0=(self.maxy-p[1])*self.scale
        c,s=math.cos(heading),math.sin(heading)
        pitch=math.radians(self.c.tilt)
        horizon=200-focal*math.tan(pitch)
        height=self.height
        top=max(1,math.ceil(horizon+focal*height/130))
        q=top-horizon
        k=height*self.scale/math.cos(pitch)
        vx=focal*math.cos(pitch)-(top-200)*math.sin(pitch)
        co=(s*k/q,(x0-c*k*math.sin(pitch))/q,x0+k*(c*vx-s*320)/q,
            c*k/q,(y0+s*k*math.sin(pitch))/q,y0+k*(-s*vx-c*320)/q,0.,1./q)
        result=Image.new('RGB',SIZE,(133,152,157))
        result.paste(self.sky.crop((0,0,640,top)),(0,0))
        floor=self.ground.transform((640,400-top),Image.Transform.PERSPECTIVE,co,
                        Image.Resampling.BILINEAR,fillcolor=_color((100,118,94),self.gain))
        result.paste(floor,(0,top))
        draw=ImageDraw.Draw(result)
        obj=self.objects
        dx,dy=obj[:,0]-p[0],obj[:,1]-p[1]
        depth=dx*c+dy*s
        offset=dx*s-dy*c
        visible=(depth>1.)&(depth<125)&(abs(offset)<depth*320/focal+3.)
        for i in np.flatnonzero(visible)[np.argsort(-depth[visible])]:
            z=focal/depth[i]
            mid=320+offset[i]*z
            ground=horizon+height*z
            r=z*obj[i,2]
            if obj[i,3] in (0,1):
                draw.rectangle((mid-.11*z,ground-.7*r,mid+.11*z,ground),_color((86,76,67),self.gain))
                draw.ellipse((mid-.32*r,ground-r,mid+.32*r,ground-.34*r),_color((52,97,65),self.gain))
            else:
                color=[(128,149,152),(174,162,149),(154,159,165)][int(obj[i,3])-2]
                draw.rectangle((mid-2.8*z,ground-r,mid+2.8*z,ground),_color(color,self.gain))
                for h in range(2,int(obj[i,2]),3):
                    draw.rectangle((mid-1.9*z,ground-h*z,mid+1.9*z,ground-(h-1)*z),
                                   _color((74,96,111),self.gain))
        return np.asarray(result)
