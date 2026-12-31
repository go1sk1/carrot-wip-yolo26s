"""Reference drives used only to train the two near-field motion heads.

The map is available to the virtual teacher. A V5 input sees only the
current rendered frame, past motion and indicator. The snapshot and the
reference trajectory never enter the feature network.
"""
from __future__ import annotations

import math

import numpy as np

import k5_control as k
import k5_response as plant
import loop_road as road

WIDTH = 11+plant.PIPE


def guide(route, car):
    """A longer lookahead for the torque-limited teacher than the ideal bicycle."""
    at = route.nearest(car.rear)[0]
    dx,dy = route.point(at+max(6.,1.85*car.v))-car.rear
    lateral = dy*math.cos(car.hd)-dx*math.sin(car.hd)
    return math.degrees(math.atan2(2*road.W.BASE*lateral,dx*dx+dy*dy))


def samples(scene, identifier, check):
    route,camera,first,end,car,obs = scene
    course = route.c
    dt = road.W.DT
    ticks = set(np.linspace(first+14,end-60,12,dtype=int))
    steer = plant.Steering(car,road.W.RATIO)
    last = car.steer
    queue = road.GoalDelay(last,road.DELAY_MS)
    pending = []
    motion = []
    for step in range(first,end):
        if step%40==0:
            check()
        t = step*dt-5.
        station,error = route.nearest(car.position)
        if abs(error)>course.width/2. or car.saturated:
            return []
        obs.sample(step,car,course.indicator(t))
        motion.append((*car.position,steer.wheel))
        cmd = guide(route,car)
        if (step in ticks and car.v>=2.65 and abs(car.yaw)>.045
                and abs(steer.wheel)>15. and steer.wheel*car.yaw>0.):
            state = steer.snapshot(car.v,last,cmd)+(queue.previous,)
            pending.append((road.clone(car),obs.past.copy(),step-first,state))
        queue.advance(car,cmd,course.speed(t+dt),steer)
        last = cmd
    station,error = route.nearest(car.position)
    if (len(pending)<3 or station<course.length+3 or abs(error)>course.width/2. or car.saturated
            or abs(car.hd-route.angle[-1])>=math.radians(15)):
        return []
    # Render only after the complete course has passed. Restore the causal
    # history from the exposure, including the previous command and FIFO.
    motion.append((*car.position,steer.wheel))
    trajectory = np.array(motion,float)
    seq = []
    for past,history,index,state in pending:
        check()
        observer = road.Observer()
        observer.past = history
        f = observer.see(camera.view(past.position,past.hd,True))
        # Only the constrained teacher's achieved positions and wheel
        # angles are labels. Do not substitute a kinematic ideal trajectory.
        future = trajectory[index+10:index+61:10]
        c,s = math.cos(past.hd),math.sin(past.hd)
        y = (future[:,:2]-past.position) @ np.array([[c,s],[s,-c]])
        seq.append({key:v[0] for key,v in f.items()} |
                   dict(y=y,id=identifier,k5_state=state,k5_wheel=future[:,2]))
    return seq


def verify(rows):
    z = rows['k5_state']
    if ((abs(rows['k5_wheel'])>720.).any() or not np.allclose(z[:,0],rows['x'][:,8],rtol=1.e-6,atol=1.e-5)
            or not np.allclose(z[:,1],-rows['x'][:,10],rtol=1.e-6,atol=1.e-4)
            or (z[:,0]<2.65).any() or (z[:,0]>60.).any() or (abs(z[:,3])>.2).any()
            # Anti-windup bounds I to [-1-pff, 1-pff] with pff in [-1,1].
            or (abs(z[:,4])>2.).any() or (abs(z[:,5])>k.MAX).any()
            or not np.isin(z[:,6],[0.,1.]).all() or (z[:,7]<0.).any() or (z[:,7]>90.).any()
            or (abs(z[:,10:-1])>k.MAX).any() or (abs(z[:,[8,9,-1]])>90.).any()
            or not np.equal(z[:,5:8],np.rint(z[:,5:8])).all()
            or not np.equal(z[:,10:-1],np.rint(z[:,10:-1])).all()):
        raise ValueError('가상 차량의 조향 이력 오류')
