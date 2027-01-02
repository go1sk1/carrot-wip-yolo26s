"""One-way processing of local, already published car, camera and model samples."""
from __future__ import annotations

from collections import deque
import math
import time

import numpy as np
from PIL import Image

from . import assist_contract, inference, turn_observer as checks
from .learned import trajectory, turn_memory, turn_scene
from openpilot.common.internal_identity import INTERNAL_BY_HASH

MS = 1_000_000
PERIOD = 165*MS
MAX_PUBLICATION = 50*MS
MAX_CAMERA_SKEW = 8*MS
TOPICS = ('carState','carControl','roadCameraState','wideRoadCameraState','modelV2','deviceState')


def clock():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def read_image(buf, frame):
    """Use the wide Y plane. The learned RGB descriptor only uses BT.601 luma."""
    if int(buf.frame_id)!=frame:
        raise ValueError('reused image')
    w,h,stride = int(buf.width),int(buf.height),int(buf.stride)
    pixels = buf.data
    if ((w,h) not in ((1928,1208),(1344,760)) or not w<=stride<=4096
            or int(buf.uv_offset)<h*stride or len(pixels)<h*stride):
        raise ValueError('invalid wide buffer')
    image = Image.frombuffer('L',(w,h),pixels,'raw','L',stride,1)
    small = image.resize((320,96),Image.Resampling.BILINEAR,
                         box=(0.,.22*h,float(w),.70*h),reducing_gap=1.25)
    y = np.asarray(small,dtype=np.float32)
    if int(buf.frame_id)!=frame or y.std()<3.:
        raise ValueError('image unavailable')
    return np.clip((y-16.)*(255./219.),0.,255.)


def sensor_row(cs, stamp):
    v,yaw,wheel,accel = float(cs.vEgo),-float(cs.yawRate),-float(cs.steeringAngleDeg),float(cs.aEgo)
    if (not cs.canValid or cs.canTimeout or not stamp or not 0<=v<75
            or not abs(yaw)<=2. or not abs(wheel)<760 or not math.isfinite(accel)):
        raise ValueError('carState')
    indicator = int(cs.rightBlinker)-int(cs.leftBlinker)
    return stamp,v,yaw,wheel,indicator,accel


def permit(cs,cc,scene):
    """Scope of a *comparison*, always isolated from the active control path."""
    if not cc.latActive or not cs.latEnabled:
        return 'lateral_inactive'
    if cs.steeringPressed or cs.gasPressed or cs.brakePressed:
        return 'driver'
    if cs.steerFaultTemporary or cs.steerFaultPermanent or cs.standstill:
        return 'steering'
    if int(scene[6]) not in (1,2,3) or not .0<scene[5]<=1.:
        return 'road'
    return ''


class History:
    def __init__(self):
        self.rows = np.empty((4000,6),float)
        self.n = 0
        self.last = 0
        self.roads = deque(maxlen=12)

    def add(self,row):
        gap = self.last != 0 and not 0 < row[0]-self.last <= 55*MS
        if gap:
            self.n = 0
            self.roads.clear()
        self.last = row[0]
        # Compact once every 20 seconds. Keep at least the complete 15 s lookback.
        if self.n==len(self.rows):
            self.rows[:2000] = self.rows[2000:]
            self.n = 2000
        self.rows[self.n] = row
        self.n += 1
        return gap

    def sample(self,stamp,image):
        start,end = np.searchsorted(self.rows[:self.n,0],[stamp-15_500*MS,stamp],side='right')
        rows = self.rows[start:end]
        if len(rows)==0 or stamp-rows[0,0]<500*MS:
            return None
        state = rows.copy()
        state[:,0] *= 1.e-9
        t = stamp*1.e-9
        h = trajectory.history(state,t)
        if h is None:
            return None
        history = turn_scene.History([])
        history.accel = [(r[0],r[5]) for r in rows[-96:] if r[0]>=stamp-550*MS]
        history.at = [r[0] for r in history.accel]
        history.road = list(self.roads)
        history.rt = [r[0] for r in history.road]
        return dict(x=trajectory.road_features(image,h)[None], origin=trajectory.baseline(h)[None],
                    turn_context=turn_memory.context(state,t)[None], scene=history.sample(stamp,h)[None])


def fresh(sm,name,now,ms):
    return sm.valid[name] and sm.alive[name] and 0<=now-int(sm.logMonoTime[name])<=ms*MS


class CarSamples:
    """Collect actual samples skipped by the latest-only reader during inference.

    The main reader still owns the live state. Only use complete, ordered
    batches ending at that exact state. Never extrapolate across a real gap.
    """
    def __init__(self,messaging):
        self.sock=messaging.sub_sock('carState',conflate=False)
        self.recv=messaging.recv_one_or_none
        self.next_event=None

    def between(self,previous,current):
        rows=[]
        for _ in range(16):
            event=self.next_event
            self.next_event=None
            if event is None:
                event=self.recv(self.sock)
            if event is None:
                return rows,False
            stamp=int(event.logMonoTime)
            if stamp>current:
                self.next_event=event
                return rows,False
            if stamp==current:
                return rows,True
            if not previous or stamp<=previous:
                continue
            if not event.valid or (rows and stamp<=rows[-1][0]):
                raise ValueError('unordered car history')
            rows.append((stamp,event.carState))
        raise ValueError('car history backlog')


class ReadOnly:
    """No publisher, planner, service request, vehicle parameter or writable frame."""
    def __init__(self,cfg,net,now=clock,*,period_ns=PERIOD,min_evidence_ns=90_000_000,assist=False):
        self.left,self.right = cfg['left_kph'],cfg['right_kph']
        self.model,self.net,self.now = cfg['sha256'],net,now
        self.period_ns = period_ns
        self.min_evidence_ns = min_evidence_ns
        self.voter = checks.Observer(self.left,self.right)
        self.history = History()
        self.owner = ''
        self.road,self.wide,self.images = (deque(maxlen=8) for _ in range(3))
        self.last_image = self.last_model = self.blocked_until = 0
        self.reason = 'starting'
        self.samples = None
        self.features = None
        self.assist = assist
        self.pending_road = None
        self.prepared = None
        self.readout = None

    def reset(self,reason,*,clear=False):
        self.reason = reason
        self.prepared = None
        self.readout = None
        self.voter.reset()
        if clear:
            self.pending_road = None
            self.images.clear()
            self.history = History()
            self.last_image = self.last_model = 0
            self.road.clear()
            self.wide.clear()

    def update_history(self,cs,current,now):
        previous=self.history.last
        delayed=previous>0 and current-previous>55*MS
        if delayed:
            # Even with intact measured history, start a new confirmation.
            self.images.clear()
            self.reset('history')
        if self.samples is not None:
            rows,complete=self.samples.between(previous,current)
            for stamp,item in rows:
                if (not item.latEnabled or item.steeringPressed or item.gasPressed or item.brakePressed
                        or item.steerFaultTemporary or item.steerFaultPermanent or item.standstill):
                    self.blocked_until=now+300*MS
                    self.reset('recent_override')
                # Do not alter the normal sampling grid or catch up stale bursts.
                row=sensor_row(item,stamp)
                if delayed and complete and current-previous<=100*MS:
                    self.history.add(row)
        if self.history.add(sensor_row(cs,current)):
            self.images.clear()
            self.reset('history')

    def road_at(self,stamp):
        # History.sample uses the last road published *by exposure*, not the
        # geometry published later with the model we are waiting for.
        return next((row for row in reversed(self.history.roads) if row[0]<=stamp),None)

    def complete_road(self):
        """Materialize the next road observation before another frame can use it."""
        if self.pending_road is not None:
            published,exposure,md = self.pending_road
            self.pending_road = None
            self.history.roads.append((published,exposure,turn_scene.geometry(md)))

    def prepare_wide(self,now):
        self.complete_road()
        if not self.assist or not self.images or now<self.blocked_until:
            return
        fid,stamp,image = self.images[-1]
        if (self.history.last<stamp or not 0<=now-stamp<50*MS
                or (self.prepared is not None and self.prepared[0]==(fid,stamp))):
            return
        if self.prepared is not None:
            # At 20 Hz the next exposure can arrive before the pending model
            # is read. Its geometry is not in history yet. Avoid evicting
            # useful work or blocking that read with a speculative regression.
            pending = self.prepared[0][1]
            latest = pending+MAX_CAMERA_SKEW+MAX_PUBLICATION+assist_contract.MAX_SOLVE_START_NS
            if (self.last_model+MAX_CAMERA_SKEW<pending<stamp and now<latest
                    and any((k,t)==self.prepared[0] for k,t,_ in self.images)):
                return
        # Once a measured sample covers the exposure, later CAN samples
        # cannot change this window. No vote, permission or request is cached.
        f = self.history.sample(stamp,image)
        if f is not None:
            self.prepared = ((fid,stamp),self.road_at(stamp),f,inference.prepare(self.net,f))

    def collect(self,sm,client):
        # Some replay clients do not run the outer loop. Never let a queued
        # geometry survive a second collect or a change of source.
        self.complete_road()
        self.features = None
        self.readout = None
        now = self.now()
        if not fresh(sm,'carState',now,55):
            self.reset('can',clear=True)
            return
        cs = sm['carState']
        if sm.updated['carState']:
            self.update_history(cs,int(sm.logMonoTime['carState']),now)
        if (not fresh(sm,'deviceState',now,3000) or sm['deviceState'].thermalStatus.raw not in (0,1)
                or sm['deviceState'].memoryUsagePercent>88):
            self.reset('resources',clear=True)
            return
        cc_ok = fresh(sm,'carControl',now,100)
        if (not cs.latEnabled or cs.steeringPressed or cs.gasPressed or cs.brakePressed or not cc_ok
                or not sm['carControl'].latActive or cs.steerFaultTemporary or cs.steerFaultPermanent):
            self.blocked_until = now+300*MS
            self.reset('recent_override')
        for topic,q in (('roadCameraState',self.road),('wideRoadCameraState',self.wide)):
            if sm.updated[topic] and fresh(sm,topic,now,160):
                ref = sm[topic]
                q.append((int(ref.frameId),int(ref.timestampEof)))
        # Only the intrinsic driving model which produced this exact modelV2 can opt in.
        md = sm['modelV2']
        if not fresh(sm,'modelV2',now,180):
            self.reset('model')
            return
        owner = INTERNAL_BY_HASH.get(str(md.meta.cutinModelSha256))
        if owner!=self.owner:
            self.owner = owner
            self.reset('owner',clear=True)
            return
        if not owner:
            self.reset('not_internal')
            return
        indicator = int(cs.rightBlinker)-int(cs.leftBlinker)
        side=checks.current_side(cs,md)
        if not checks.eligible(float(cs.vEgo),side,self.left,self.right):
            self.images.clear()
            self.reset('speed_or_indicator')
            return
        if md.meta.laneChangeState.raw!=0:
            self.images.clear()
            self.reset('lane_change')
            return
        if not client.is_connected() and not client.connect(False):
            self.reset('camera')
            return
        # A new exposure may already be available when a delayed model arrives.
        # Complete its matched pair first, then receive the next wide frame.
        have_image = sm.updated['modelV2'] and any(k==md.frameIdExtra for k,_,_ in self.images)
        buf = None if have_image else client.recv(0)
        if buf is not None:
            fid,stamp = int(client.frame_id),int(client.timestamp_eof)
            if (stamp-self.last_image>=self.period_ns and 0<=now-stamp<=110*MS
                    and 0<int(client.timestamp_sof)<=stamp and fid>0):
                self.images.append((fid,stamp,read_image(buf,fid)))
                self.last_image = stamp
        if not sm.updated['modelV2']:
            self.prepare_wide(now)
            return
        pub = int(sm.logMonoTime['modelV2'])
        road,wide,ts = int(md.frameId),int(md.frameIdExtra),int(md.timestampEof)
        candidates = [t for k,t in self.wide if k==wide]
        if (ts<=self.last_model or
                sum(pair==(road,ts) for pair in self.road)!=1 or len(candidates)!=1
                or min(road,wide,ts)<=0 or not 0<=pub-ts<MAX_PUBLICATION or
                not 0<md.modelExecutionTime<.050 or abs(candidates[0]-ts)>MAX_CAMERA_SKEW
                or candidates[0]>pub or not 0<=now-min(candidates[0],ts)<=200*MS):
            self.reset('sync')
            return
        self.last_model = ts
        stamp = candidates[0]
        # History.sample uses publication <= exposure. Geometry published
        # strictly after this exposure is only an input to a future image.
        # The native path, camera pairing and live permission still run now.
        self.pending_road = (pub,min(ts,stamp),md)
        if not self.assist or pub<=stamp:
            self.complete_road()
        found = [im for k,t,im in self.images if (k,t)==(wide,stamp)]
        if len(found)!=1:
            self.reason = 'image_wait'
            return
        while self.images and self.images[0][1]<=stamp:
            self.images.popleft()
        prepared,self.prepared = self.prepared,None
        early = (prepared is not None and prepared[0]==(wide,stamp)
                 and prepared[1] is self.road_at(stamp))
        f = prepared[2] if early else self.history.sample(stamp,found[0])
        if f is None:
            # Waiting for a full half-second after a gap is normal. Throwing
            # here would discard the partial history on every 50 ms exposure.
            self.reset('history')
            return
        native = inference.forecast(md.position)
        curvature=float(getattr(getattr(md,'action',None),'desiredCurvature',0.))
        if not math.isfinite(curvature):
            self.reset('invalid')
            return
        sampled_side=checks.turn_side(float(f['x'][0,11]),*map(float,f['x'][0,8:11]),native,curvature)
        # Only the two paths are used by the observer. Avoid six extra
        # steering readouts while the same-frame MPC deadline is running.
        readout = None
        if self.assist:
            # Even a late image uses exactly one motion basis. Retain the
            # separately computed paths for diagnostics only after submission.
            readout = prepared[3] if early else inference.prepare(self.net,f)
            a,b,_ = inference.finish(self.net,f,native[None],readout)
        else:
            a,b,_ = inference.predict(self.net,f,native[None],with_wheel=False)
        decision = self.now()
        reason = permit(cs,sm['carControl'],f['scene'][0]) if cc_ok else 'car_control'
        guide = int(f['scene'][0,6])
        path_only = self.assist and reason=='road' and guide in (0,4)
        if path_only:
            # A missing guide can only be replaced by a verified model path.
            # Keep driver, sensor, recency and evidence checks common.
            reason = ''
        if not reason and (now<self.blocked_until or indicator!=f['x'][0,11] or side!=sampled_side):
            reason = 'recent_override'
        if decision-min(ts,stamp)>200*MS or decision<pub or not fresh(sm,'carState',decision,55):
            self.reset('expired')
            return
        if reason:
            self.reset(reason)
            vote = dict(reason=reason,raw=0,confirmed=0,proposal=0,count=0)
        else:
            vote = self.voter.observe(stamp,ts,pub,decision,f['x'][0],f['turn_context'][0],
                                      native,a[0],b[0],matched=True,curvature=curvature)
            if path_only and vote['raw'] and not checks.model_path_support(
                    md,native,a[0],b[0],sampled_side,*map(float,f['x'][0,8:11]),vote['raw'],vote['station']):
                self.reset('road')
                vote = dict(reason='road',raw=0,confirmed=0,proposal=0,count=0)
            if vote['proposal'] and stamp-self.voter.start < self.min_evidence_ns:
                vote = dict(vote,proposal=0,reason='waiting')
        rounded=native.round(5)
        independent=a[0].round(5)
        paired=b[0].round(5)
        v_kph=round(float(f['x'][0,8])*3.6,3)
        yaw_rate=float(f['x'][0,9])
        # The planner must reconstruct the same shape from the serialized
        # coordinates, including at the near-gap boundaries.
        approach=bool(self.assist and vote['proposal'])
        if approach:
            copied,delta=checks.supported_path(rounded,vote,sampled_side,independent,paired,v_kph/3.6,yaw_rate)
        else:
            copied,delta=checks.shadow_path(native,vote,sampled_side)
        self.reason = vote['reason']
        self.features = f
        self.readout = readout
        return dict(version=1,weight=self.model,source=owner,frame=road,wide=wide,
                    capture_ns=stamp,model_ns=ts,published_ns=pub,decision_ns=decision,
                    model_seen_ns=now,wide_prepared=early,
                    v_kph=v_kph,indicator=indicator,
                    turn_side=sampled_side,direction_inferred=indicator==0,
                    yaw_rate=yaw_rate,model_curvature=curvature,
                    lateral_active=bool(sm['carControl'].latActive),measured_deg=float(cs.steeringAngleDeg),
                    guide=guide,path_only=path_only and bool(vote['raw']),vote=vote,peak_m=delta,
                    evidence_ns=max(0,stamp-self.voter.start) if self.voter.last==stamp else 0,
                    native=rounded.tolist(),independent=independent.tolist(),
                    paired=paired.tolist(),shadow=copied.round(5).tolist(),approach=approach,
                    sent_to_planner=False,steering_request=False)
