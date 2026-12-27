"""Label independent training scenes. This module is never used for inference."""
from __future__ import annotations

import math
import numpy as np
from PIL import Image
import trajectory as tr
from sim_world import BASE, RATIO, REAR, Route, environment, reset

# No default test junction. None of the selectable evaluation speeds are training speeds.
TIGHT = (8.,9.25,10.75,12.,14.5)
CORNERS = TIGHT+(17.5,21.,23.,27.,30.5,35.,38.5,42.,49.,58.,63.,68.,76.,85.)
LOW = (10.,13.,16.,19.,22.,25.,28.)
SPEEDS = LOW+(32.,36.,39.,43.,47.,51.,55.,59.,62.)


def training_speeds(route):
    corner = route.radius-(7. if route.sign>0 else 0.)
    if corner<15.:
        return LOW
    return tuple(k for k in SPEEDS if 16<=k<= (62 if route.sign>0 else 43)
                 and .38 <= (k/3.6)**2/route.radius <= 6.6)


def point(route,s):
    d = s+route.start
    return np.stack([np.interp(d,route.dist,col) for col in route.center.T],axis=-1)


def observation(route,rng,sign):
    """Randomize lateral drift, yaw error, steering lag, indicator timing and speed."""
    v = float(rng.choice(training_speeds(route)))/3.6
    end = route.end-route.start
    station = rng.uniform(*[(-15,-3),(-4,4),(0,end),(end-5,end+5),(end+3,end+12)][
        rng.choice(5,p=[.09,.22,.38,.2,.11])])
    start = point(route,station)
    tangent = math.atan2(*(point(route,station+.1)-point(route,station-.1))[::-1])
    # Pose perturbations are sampled independently of the steering history. The same
    # road image can require recovery from a range of prior handwheel positions.
    tight = rng.random()<.36
    offset = np.clip(rng.normal(0.,.22 if tight else .79),-1.65,1.65)
    location = start+offset*np.array([-math.sin(tangent),math.cos(tangent)])
    lag = float(np.clip((station+.5)/3.,0,1)*np.clip((end+2-station)/3.,0,1))
    hd = tangent-sign*lag*math.atan(REAR/route.radius)+rng.normal(0.,.031 if tight else .103)
    steer = sign*math.degrees(math.atan(BASE/route.radius))*RATIO
    fraction = lag*rng.uniform(.48,1.36)
    if rng.random()<.16:
        fraction = rng.uniform(-.15,1.)
    current = fraction*steer+rng.normal(0.,17.)
    rate = rng.uniform(-180.,180.)
    lamp = -sign if -rng.uniform(8.,23.)<station<end+rng.uniform(-3.,7.) else 0
    h = []
    for dt in [-.5,-.25,0.]:
        wheel = np.clip(current+dt*rate,-390,390)
        yaw = v*math.tan(math.radians(wheel/RATIO))/BASE+rng.normal(0.,.018)
        h.append([v,-yaw,-wheel,lamp])
    progress = hd+rng.normal(0.,.04)
    if rng.random()<.24 or abs(h[-1][1])<.045:
        progress = 0.
    recent = bool(lamp or 0<station<end+v*2.6)
    ctx = np.array([progress,min(15.,abs(progress)*route.radius/v),current, float(recent and sign==1),
                    float(recent and sign==-1)])
    # Absolute future positions are labels only. No station, map angle or radius is saved as input.
    future = point(route,station+v*tr.TIMES)-location
    c,s = math.cos(hd),math.sin(hd)
    return location,hd,np.array(h),ctx,future@np.array([[c,s],[s,-c]])


def render(corner, count, seed, progress, check):
    if corner not in CORNERS:
        raise ValueError('학습 전용 교차로 반경을 확인하세요.')
    env = environment(1,5.,corner)
    rng = np.random.default_rng(seed)
    x,y,ctx = [],[],[]
    try:
        _,wide = reset(env,1)
        car = env.agent
        for sign in [1,-1]:
            route = Route(env,sign,corner)
            for i in range(count):
                if i%25==0:
                    check()
                    progress(len(x)/(count*2))
                pos,hd,h,history,target = observation(route,rng,sign)
                car.origin.setPos(float(pos[0]),float(pos[1]),.536+rng.normal(0.,.012))
                car.origin.setHpr(math.degrees(hd)-90.,rng.normal(-.5,.12),rng.normal(0.,.15))
                env.engine.graphicsEngine.renderFrame()
                rgb = Image.fromarray(wide.perceive(to_float=False))
                small = np.asarray(rgb.resize((320,200),Image.Resampling.BILINEAR))
                x.append(tr.features(small,h))
                ctx.append(history)
                y.append(target)
    finally:
        env.close()
    return dict(x=np.stack(x),turn_context=np.stack(ctx),y=np.stack(y))


def generate(count=900,progress=lambda f,s:None,check=lambda:None):
    parts = []
    for j,r in enumerate(CORNERS):
        parts.append(render(r,count,5101+j,
                            lambda f:progress((j+f)/len(CORNERS),f'훈련 장면 생성  ·  반경 {r:g} m'),check))
    return {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
