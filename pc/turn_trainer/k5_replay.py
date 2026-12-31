"""Counterfactual manual demonstrations, with frozen native model targets.

The driver made the actual turn with assist off. The controller state, torque
and path here are hypothetical. Never treat them as measured vehicle output.
"""
from __future__ import annotations

from collections import deque
import copy

import numpy as np

import k5_control as k
import k5_response as plant
from k5_records import PRE, POST

CAMERA_MS = 70
TRAIN_DELAYS = (50,60,CAMERA_MS,80)
# A plan must complete strictly before 45 ms from the model publication.
# controlsd must still see that exact publication and be within its own age.
START_NS = 38_000_000
PLAN_NS = 45_000_000
# Rounded stage times from the d40b3daf C3X replay. The nominal delay
# runs from exposure to target. Retain the original 100 Hz grid.
OBS_NS = 12_000_000
POLL_TO_PLAN_NS = 11_000_000
SOLVE_NS = 5_000_000
RECEIPT_AND_CONTROL_NS = 5_000_000
CONTROL_NS = 100_000_000


def frame_index(rows, indexes, future, camera_ms):
    """Offline join by turn, exposure and exact archived model publication.

    Return a sentinel on missing, pre-window, late or expired frames. Only
    the original 5 Hz anchors start trials, even for a 20 Hz replay.
    """
    stamps = rows['stamp_ns'][indexes,None]
    ticks = stamps+np.arange(future.shape[1])*10_000_000
    result = np.full(ticks.shape,-1,int)
    for identifier in np.unique(rows['id'][indexes]):
        ix = np.flatnonzero(rows['id'][indexes]==identifier)
        group = np.flatnonzero(rows['id']==identifier)
        group = group[np.argsort(rows['published_ns'][group])]
        pubs = rows['published_ns'][group]
        if (np.diff(pubs)<=0).any():
            raise ValueError('같은 회전의 모델 발행 시각이 중복됩니다.')
        wanted = future[ix,:,0]
        found = pubs.searchsorted(wanted).clip(0,len(group)-1)
        frame = group[found]
        capture = rows['stamp_ns'][frame]
        ready = capture+camera_ms*1_000_000
        if 'k5_plan_ns' in rows:
            # The native plan is published first. The observation can
            # finish concurrently. No read of a newer model fills a gap.
            poll = np.maximum(rows['k5_plan_ns'][frame],wanted+OBS_NS)
            planned = np.maximum(poll+POLL_TO_PLAN_NS,ready-RECEIPT_AND_CONTROL_NS)
            ready = planned+RECEIPT_AND_CONTROL_NS
        else:
            # Clock-only fixtures explicitly supply a complete plan.
            planned = ready = np.maximum(ready,wanted+7_000_000)
        valid = ((pubs[found]==wanted)&rows['k5_valid'][frame]&(capture>=stamps[ix])
                 &(planned-wanted<PLAN_NS)&(ready<=ticks[ix])&(ticks[ix]-wanted<CONTROL_NS)
                 &(ticks[ix]-capture<200_000_000))
        if 'k5_native' in rows:
            valid &= planned-SOLVE_NS-wanted<START_NS
            valid &= rows['k5_native'][frame] & rows['k5_same'][indexes[ix]]
        result[ix] = np.where(valid,frame,-1)
    return result


class Replay:
    """Warm up from past measurements, then close the angle loop for one second."""
    def __init__(self, rows, check=lambda:None):
        self.rows = rows
        self.index = np.flatnonzero(rows['k5_ready'] & rows.get('k5_anchor',True))
        if not len(self.index):
            raise ValueError('조향 재생에 정렬된 실측 이력이 없습니다.')
        self.check = check
        get = lambda name: rows[name][self.index]
        past = get('k5_history')
        empty = np.zeros((len(past),PRE+POST),bool)
        self.lanes = get('k5_lane_ticks') if 'k5_lane_ticks' in rows else empty
        self.changes = get('k5_change') if 'k5_change' in rows else empty
        _,ratio,stiff,roll,offset,_ = get('k5_live').T
        self.roll, self.offset = roll[:,None],offset[:,None]

        def geometry(v):
            return k.Geometry(v,ratio=ratio,stiffness=stiff,roll=roll,offset=offset,batch=True)

        # Assume the counterfactual assist is enabled. No human torque is added.
        # Do not seed the virtual controller with future measured steering.
        c = k.Control(geometry(past[:,0,0]).actual(past[:,0,1]))
        pending = deque(maxlen=plant.PIPE)
        for t in range(PRE):
            if t%30 == 0:
                check()
            v,angle,_,base = past[:,t].T
            pending.append(c.tick(geometry(v),angle,base,lane=self.lanes[:,t],lane_change=self.changes[:,t]))
        for name in ('output','desired','integral','high_frames','limited'):
            setattr(c,name,np.asarray(getattr(c,name))[:,None])
        self.state = c
        self.pending = tuple(q[:,None] for q in pending)
        self.speed = get('x')[:,8:9].astype(float)
        self.wheel = -get('x')[:,10:11].astype(float)
        self.rate = past[:,-1,2:3]
        self.vm = k.Geometry(self.speed,ratio=ratio[:,None],stiffness=stiff[:,None],
                             roll=self.roll,offset=self.offset,batch=True)
        self.track = None
        if 'k5_speed' in rows:
            self.track = k.Geometry(get('k5_speed'),ratio=ratio[:,None],stiffness=stiff[:,None],
                                    roll=self.roll,offset=self.offset,batch=True)
            self.permit = get('k5_permit')
            self.indicator = get('k5_indicator')
            self.measurements = rows['x'][:,[8,10,11]].astype(float)
        self.future = get('k5_future')
        self.frames = frame_index(rows,self.index,self.future,CAMERA_MS)
        self.schedule = {CAMERA_MS:self.frames}
        self.goal = get('wheel_deg')[:,:2]
        self.center = get('y')[:,:2,1]

    def run(self, corrections, *, camera_ms=CAMERA_MS, sequence=True, bounds=None, trace=False,
            first_block=False):
        """One edit per exposure. Expire at the next model publication.

        Branches start with exactly the same PI state, pending commands and
        actuator history. Subsequent unedited native targets remain frozen.
        """
        corrections = np.asarray(corrections,float)
        if (corrections.ndim!=2 or len(corrections)!=len(self.rows['id']) or not np.isfinite(corrections).all()
                or type(camera_ms)!=int or camera_ms%10 or not 0<=camera_ms<200):
            raise ValueError('조향 비교의 보정값과 대기 시간을 확인하세요.')
        edits = corrections[self.index]
        if camera_ms not in self.schedule:
            self.schedule[camera_ms] = frame_index(self.rows,self.index,self.future,camera_ms)
        frames = self.schedule[camera_ms]
        if not sequence:
            frames = np.where(frames==self.index[:,None],frames,-1)
        if first_block:
            # A 5 Hz training label covers the following 200 ms of camera
            # exposures. Keep each one's true delay, including any expiry.
            dt = self.rows['stamp_ns'][frames]-self.rows['stamp_ns'][self.index,None]
            frames = np.where((dt>=0)&(dt<200_000_000),frames,-1)
        source = np.vstack((corrections,np.zeros((1,edits.shape[1]))))
        if bounds is not None:
            if bounds.shape!=(*corrections.shape,2) or not np.isfinite(bounds).all():
                raise ValueError('보정의 이전 곡률 범위 오류')
            bounds = np.concatenate((bounds,np.zeros((1,len(source[0]),2))))
        c,queue = copy.copy(self.state),deque(self.pending)
        wheel,rate = self.wheel,self.rate
        vm = copy.copy(self.vm)
        full,slew = np.zeros_like(edits),np.zeros_like(edits)
        pulses = np.zeros(len(edits),int)
        offered = np.zeros_like(edits,dtype=np.int32)
        admitted = np.zeros_like(offered)
        effective = np.zeros_like(offered)
        cuts = np.zeros_like(offered)
        yaw,y = np.zeros_like(edits),np.zeros_like(edits)
        angles,offsets,outputs = [],[],[]
        targets,requests,permitted,filtered = [],[],[],[]
        if self.track is not None:
            # Compare the virtual wheel to that same branch at model
            # publication. The human's later wheel angles are labels only.
            previous_wheel = np.empty((*edits.shape,POST))
            published = self.rows['published_ns'][frames]
            origin = self.rows['stamp_ns'][self.index,None]
            pub_tick = ((published-origin)//10_000_000).clip(0,POST-1)
            pairs = np.arange(len(edits))
        for j in range(POST):
            if j%25==0:
                self.check()
            if self.track is not None:
                previous_wheel[:,:,j] = wheel
                for key in ('v','v2','slope','gravity','low2','extra','change','left','right'):
                    setattr(vm,key,getattr(self.track,key)[:,j,None])
            target = self.future[:,j,1]
            pulses += frames[:,j]>=0
            addition = source[frames[:,j]]
            base = target[:,None]
            offered += addition!=0.
            lane = self.lanes[:,PRE+j,None]
            accepted = addition
            if np.any(addition):
                if self.track is not None:
                    frame = frames[:,j]
                    turn = np.sign(self.rows['k5_live'][frame,0,None])
                    speed,_,signal = self.measurements[frame].T
                    measured = previous_wheel[pairs,:,np.minimum(pub_tick[:,j],j)]
                    # Counterfactual controller, no driver torque. Preserve
                    # other measured vetoes, current motion and speed limits.
                    allow = (self.permit[:,j,None] & ~self.changes[:,PRE+j,None]
                             & (self.indicator[:,j,None]==signal[:,None])
                             & (abs(vm.v-speed[:,None])<=.5) & (vm.v<=np.where(turn<0,60.,40.)/3.6)
                             & (-turn*wheel>15.) & (-turn*measured>15.) & (-turn*(wheel-measured)>=-1.)
                             & (-turn*plant.yaw_rate(vm.v,wheel-self.offset)>.045))
                    allow = allow & ((turn*addition>=0.) | (-turn*rate<=40.))
                    addition = np.where(allow,addition,0.)
                else:
                    turn = base
                admitted += addition!=0.
                accepted = addition
                before = vm.filtered(base,c.desired,lane=lane)
                after = vm.filtered(base,c.desired,addition,lane=lane)
                valid = ((after-before)*np.sign(addition)>1.e-10)&(after*turn>0.)
                valid &= before.astype('f')!=after.astype('f')
                if bounds is not None:
                    # For a model-referenced reduction recheck all lag knots
                    # against the actual previous target of this branch.
                    lo,hi = np.moveaxis(bounds[frames[:,j]],2,0)
                    valid &= (lo==hi) | (~lane & (c.desired>=lo) & (c.desired<=hi) & (turn*c.desired>0.))
                addition = np.where(valid,addition,0.)
            applied = c.tick(vm,wheel,base,correction=addition,lane=lane,
                             lane_change=self.changes[:,PRE+j,None])
            effective += addition!=0.
            cuts += ~np.asarray(c.request,bool)
            outputs.append(applied)
            if trace:
                targets.append(c.desired.astype('f'))
                requests.append(c.requested.astype(np.int16))
                permitted.append(accepted)
                filtered.append(addition)
            full += abs(c.torque) >= 1.-1.e-6
            slew += c.requested!=c.output
            queue.append(applied)
            wheel,rate = plant.dynamics(wheel,rate,queue.popleft(),vm.v2,
                                        roll=self.roll,offset=self.offset,batch=True)
            dyaw = plant.yaw_rate(vm.v,wheel-self.offset)*k.DT
            y += vm.v*np.sin(yaw+.5*dyaw)*k.DT
            yaw += dyaw
            if j+1 in (50,100):
                angles.append(wheel)
                offsets.append(-(y+(k.BASE-k.FRONT)*np.sin(yaw)))
        angles = np.stack(angles,axis=2)
        offsets = np.stack(offsets,axis=2)
        angle_error = abs(angles-self.goal[:,None,:])
        path_error = abs(offsets-self.center[:,None,:])
        if not np.isfinite([angle_error,path_error]).all():
            raise ValueError('제한 후 조향 비교에 누락된 수치가 있습니다.')
        # Wheel error in degrees and displacement in metres. A larger raw
        # change is never a reward. Mixed units are loss weights only.
        loss = angle_error @ np.array([.4,.6]) + path_error @ np.array([12.,8.])
        loss += .6*full/POST + .2*slew/POST
        result = dict(angle=angle_error,path=path_error,wheel=angles,position=offsets,loss=loss,
                      output=np.stack(outputs,axis=2),pulses=pulses,full=full,slew=slew,
                      offered=offered,admitted=admitted,effective=effective,cuts=cuts)
        if trace:
            result.update(target=np.stack(targets,axis=2),request=np.stack(requests,axis=2),
                          permitted=np.stack(permitted,axis=2),filtered=np.stack(filtered,axis=2))
        return result
