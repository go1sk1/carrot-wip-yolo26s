"""Read-only camera observation."""
import json,logging,time
from dataclasses import dataclass

@dataclass(frozen=True)
class Obs:
    t: float
    frame: int
    u: float
    x: float
    width: float
    box: tuple

@dataclass(frozen=True)
class Flank:
    t: float
    frame: int
    origin: tuple
    gap: float       # Positive outside, in projected lane widths.
    edge: float      # Image coordinates signed towards the ego lane.
    center: float
    span: float


def flank_motion(history):
    """Causal display evidence only. Reject box growth and moving lane lines alone."""
    if len(history)<3:return None
    o=history[-1]
    prior=[p for p in history[:-1] if p.gap>=.03]
    if len(prior)<2:return None
    history=[p for p in history if o.t-p.t<=.70+1e-6]
    if len(history)<3:return None
    a=history[0]
    dt=o.t-a.t
    if not .08-1e-6<=dt<=.70+1e-6 or not .70<=o.span/a.span<=1.45:return None
    b=min(history[1:-1],key=lambda p:abs(p.t-a.t-dt/2))
    travel=o.edge-a.edge
    # Farther out, require a larger shift of the whole vehicle. Near
    # contact the visible box may expand rapidly, even during a real merge.
    minimum_motion=max(.004,.50*travel) if o.gap<=.08 else max(.007,.55*travel)
    if (travel<.035*o.span or o.center-a.center<minimum_motion
            or a.gap-o.gap<.04 or not a.edge<b.edge<o.edge
            or o.center<=b.center or not a.gap>b.gap>o.gap):
        return None
    # Check for a reversal even if the net displacement is still inwards.
    p=history[-2]
    if p.edge-o.edge>.01*o.span or o.gap-p.gap>.025:return None
    if o.gap<=-.015 and p.gap<0 and o.t-p.t<=.30:
        return dict(side=o.origin[1],last_outside_s=prior[-1].t,
                    first_inside_s=p.t,confirmed_s=o.t,
                    first_inside_frame=p.frame,confirmed_frame=o.frame)
    # Require both the image motion and lane-relative motion to project
    # a crossing within 1.8 s at the observed average speed.
    if -.04<=o.gap<=.16 and o.gap*dt<=1.8*min(travel/o.span,a.gap-o.gap):
        return dict(stage='approach',side=o.origin[1],observed_s=o.t,frame=o.frame)


class LaneEntry:
    """Debounce outside-to-inside transitions; emit on confirmation, never backdate."""
    def __init__(self):
        self.states = {}
        self.done = set()

    def advance(self, t):
        self.states = {k:s for k,s in self.states.items() if t-s['last'].t<=0.90}

    def approaching(self, track, o):
        # Three inward observations in both image and lane coordinates.
        # A shifting lane projection or a single overlapping box is insufficient.
        state=self.states.get(track)
        if not state or track in self.done or len(state['out'])<2:return False
        a,b=state['out'][-2:]
        d=1 if state['side']=='left' else -1
        gap=-o.u if d==1 else o.u-1
        return (-.02<gap<=.22 and .08<=o.t-a.t<=.65 and a.t<b.t<o.t
                and .70<=o.width/a.width<=1.45 and d*(o.u-a.u)>=.04 and d*(o.x-a.x)>=.012
                and d*(o.u-b.u)>0 and d*(b.u-a.u)>0 and d*(o.x-b.x)>0 and d*(b.x-a.x)>0)

    def update(self, track, o):
        if track in self.done or not -0.9<o.u<1.9:
            return
        s=self.states.setdefault(track,dict(last=o,side=None,out=[],first=None))
        if o.t-s['last'].t>0.90 or o.t<s['last'].t:
            s.update(side=None,out=[],first=None)
        s['last']=o
        side='right' if o.u>=1.06 else 'left' if o.u<=-0.06 else None
        if side:
            if s['side']!=side:
                s.update(side=side,out=[],first=None)
            s['first']=None
            s['out']=[v for v in s['out'] if o.t-v.t<=1.2][-5:]+[o]
            return
        if len(s['out'])<2 or o.t-s['out'][-1].t>2.3:
            s.update(side=None,out=[],first=None)
            return
        if not 0.02<=o.u<=0.98:
            s['first']=None
            return
        prior=s['out'][-1]
        direction=1 if s['side']=='left' else -1
        if (o.x-prior.x)*direction<.024 or not .55<=o.width/prior.width<=1.85:
            s['first']=None
            return
        first=s['first']
        if first is None or o.t-first.t>.55:
            s['first']=o
            return
        if o.t<=first.t:
            return
        self.done.add(track)
        return dict(track=track,side=s['side'],last_outside_s=prior.t,
                    first_inside_s=first.t,confirmed_s=o.t,
                    first_inside_frame=first.frame,confirmed_frame=o.frame,
                    box_xyxy_normalized=o.box)

def lane_bounds(mask, y, np, *, projected=False):
    h,w=mask.shape[:2]
    row=np.any(mask[max(0,y-2):min(h,y+3)],axis=0)
    ids=np.flatnonzero(row)
    if len(ids)<2:return None
    groups=np.split(ids,np.where(np.diff(ids)>3)[0]+1)
    lines=[float(g.mean()) for g in groups if .002*w<=len(g)<.13*w]
    if projected:
        # Only the ego pair is projected; on curves it need not straddle image centre.
        if len(lines)==2 and .075*w<lines[1]-lines[0]<.94*w:
            return tuple(lines)
        return None
    lhs=[x for x in lines if x<.494*w]; rhs=[x for x in lines if x>.506*w]
    if not lhs or not rhs:return None
    a,b=lhs[-1],rhs[0]
    if .075*w<b-a<.94*w:return a,b
    return None


class Observer:
    """Optional viewer sidecar; consumes completed results and never sends commands."""
    def __init__(self, path):
        self.path=path
        self.enabled=True
        self.sensitivity=0
        self.side_percent=25
        self.epoch=0
        self.session=None
        self.resume=None
        self.latest=None
        self.next=0.
        self.approach=None

    def set_enabled(self,value):
        return self.configure(value,self.sensitivity,self.side_percent)

    def configure(self, enabled, sensitivity, side_percent):
        if (enabled,sensitivity,side_percent)!=(self.enabled,self.sensitivity,self.side_percent):
            self.epoch+=1
            self.enabled,self.sensitivity,self.side_percent=enabled,sensitivity,side_percent
            self.resume=self.session=self.latest=self.approach=None
        return self.enabled

    def unavailable(self, record, reason):
        # Never emit on missing geometry. Across a single missing lane pair
        # keep only outside motion for IDs still observed in this frame.
        self.resume=None
        if (self.session and reason=='no_reliable_boundaries'
                and self.session==(self.epoch,record['session'],True,record.get('route_id'))):
            keep={}
            for v in record.get('detections',[])[:100]:
                tid=v['track_id']
                past=self.flanks.get(tid)
                if (past and past[-1].origin[0]==v['class_id'] and v['confidence']>=(.45,.35,.25)[self.sensitivity+1]
                        and 2<=v['box'][0]<v['box'][2]<=record['width']-2
                        and 0<record['received_monotonic_s']-past[-1].t<=.22 and past[-1].gap>=0):
                    keep[tid]=past
            self.resume=(self.session,keep)
        self.session=self.latest=self.approach=None

    def flank(self, record, v, masks, np):
        """Follow the inside bottom corner of an unclipped vehicle from outside."""
        tid=v['track_id']
        history=self.flanks.pop(tid,[])
        x1,y1,x2,y2=v['box']
        h,w=record['height'],record['width']
        if not .50*h<y2<.94*h or x2-x1<.018*w or y2-y1<8:return None
        bounds=lane_bounds(masks[1],int(y2),np,projected=True)
        if not bounds:return None
        lo,hi=bounds
        span=hi-lo
        center=(x1+x2)/2
        left=center<(lo+hi)/2
        origin=(v['class_id'],'left' if left else 'right')
        gap=(lo-x2 if left else x1-hi)/span
        if not -.35<=gap<.90:return None
        t=record['received_monotonic_s']
        o=Flank(t,record['index'],origin,gap,(x2 if left else -x1)/w,
                (center if left else -center)/w,span/w)
        if history and (history[-1].origin!=origin or not 0<t-history[-1].t<=.45
                        or history[-1].frame>=o.frame):
            history=[]
        history=[s for s in history if t-s.t<=1.0+1e-6]+[o]
        self.flanks[tid]=history
        return flank_motion(history)

    def observe(self, record, masks, epoch):
        if not self.enabled or epoch!=self.epoch or masks is None:return None
        from .core import Tracker,iou
        import numpy as np
        h,w=record['height'],record['width']
        if masks.shape!=(2,h,w):return None
        t=record['received_monotonic_s']
        projected = record.get('road_source') == 'modelV2-v1'
        session=(epoch,record['session'],projected,record.get('route_id'))
        if session!=self.session:
            self.session=session
            self.latest=self.approach=None
            self.next=0.
            self.tracker=Tracker(threshold=.23,max_gap_s=.65)
            self.logic=LaneEntry()
            continuing=self.resume and self.resume[0]==session
            self.flanks=self.resume[1] if continuing else {}
            self.resume=None
            self.sides={}
        if self.latest and t-self.latest['confirmed_s']>1.2:self.latest=None
        if t+1e-6<self.next:return self.latest or self.approach
        previous=self.approach
        self.approach=None
        # Leave room for timestamp jitter at 20 Hz.
        self.next=t+(.035 if projected and 'detections' in record else .198)
        # Native packets have already been filtered and tracked at detector rate.
        # Use the same IDs and scores as the optional comma track policy.
        native=projected and 'detections' in record
        threshold=(.45,.35,.25)[self.sensitivity+1]
        if native:
            tracks=[v for v in record['detections'][:100] if v['class_id'] in (2,3,5,7)]
            active={v['track_id'] for v in tracks}
            self.flanks={k:s for k,s in self.flanks.items() if k in active}
            self.logic.states={k:s for k,s in self.logic.states.items() if k in active and 0<t-s['last'].t<=.55}
        else:
            ds=[]
            for z in sorted(record.get('raw_detections',[])[:300],key=lambda x:-x['confidence']):
                if z['class_id'] in (2,3,5,7) and z['confidence']>=threshold and not any(iou(z['box'],q['box'])>.76 for q in ds):
                    ds.append(dict(z,class_id=2))
                    if len(ds)>=48:break
            tracks=self.tracker.update(ds,t)
            active=self.tracker.tracks
        self.logic.advance(t)
        self.logic.done.intersection_update(active)
        self.sides={k:v for k,v in self.sides.items() if k in active}
        for v in tracks:
            tid=v['track_id']
            x1,y1,x2,y2=v['box']; x=(x1+x2)/2; y=int(y2+.015*h)
            left,right=x1<2,x2>w-2
            if native and left!=right:
                origin=(v['class_id'],'left' if left else 'right')
                if self.sides.get(tid)!=origin:
                    self.logic.states.pop(tid,None)
                self.sides[tid]=origin
            side=self.sides.get(tid)
            if native and not side and not (left or right) and tid not in self.logic.done and v['confidence']>=threshold:
                early=self.flank(record,v,masks,np)
                if (not early and previous and previous.get('track')==tid and not self.approach
                        and 0<t-previous['observed_s']<.55):
                    # Smooth small projection jitter without refreshing the HUD timestamp.
                    hst=self.flanks.get(tid,[])
                    if (len(hst)>=2 and hst[0].t<=previous['observed_s'] and -.04<=hst[-1].gap<=.19
                            and hst[-1].edge>=hst[-2].edge-.01*hst[-1].span):
                        self.approach=previous
                if early:
                    if early.get('stage')=='approach':
                        self.approach=dict(early,track=tid,session=record['session'])
                    else:
                        self.logic.done.add(tid)
                        self.flanks.pop(tid,None)
                        box=tuple(round(q/n,3) for q,n in zip(v['box'],(w,h,w,h)))
                        self.confirm(dict(early,track=tid,box_xyxy_normalized=box),record,epoch,'normal')
                        continue
            else:
                self.flanks.pop(tid,None)
            # Preserve the centre fallback for tracks acquired mid-entry and
            # the existing clipped-box and non-native paths. Emit once per ID.
            if side and side[0]!=v['class_id']:
                self.logic.states.pop(tid,None)
                self.sides.pop(tid)
                continue
            if side:
                y=int(y2)
            if (v['confidence']<(self.side_percent/100. if side else threshold) or (left and right)
                    or not .60*h<y<=(h-2 if side else .94*h) or x2-x1<(8 if side else .018*w) or y2-y1<8):
                self.logic.states.pop(tid,None)
                continue
            if side:
                # Keep measuring the visible inner flank after it clears the frame edge.
                # Switching to the box centre mid-track would create a false lateral jump.
                x=x2 if side[1]=='left' else x1
            b=lane_bounds(masks[1],y,np,projected=projected)
            if not b:
                self.logic.states.pop(tid,None)
                continue
            lo,hi=b
            point=Obs(t,record['index'],(x-lo)/(hi-lo),x/w,(hi-lo)/w,
                      tuple(round(q/n,3) for q,n in zip(v['box'],(w,h,w,h))))
            if self.logic.approaching(tid,point):
                self.approach=dict(stage='approach',session=record['session'],observed_s=t,frame=record['index'])
            item=self.logic.update(tid,point)
            if item:
                self.confirm(item,record,epoch,'side' if side else 'normal')
        if not self.enabled or epoch!=self.epoch:return None
        return self.latest or self.approach

    def confirm(self, item, record, epoch, kind):
        if not self.enabled or epoch!=self.epoch:return
        self.latest=item={**item,'kind':kind,'schema':'sidevision-cutin-observation-v1','session':record['session'],
              'source_frame_id':record.get('source_frame_id'),'logged_utc_s':time.time()}
        try:
            if self.path.exists() and self.path.stat().st_size>=262144:
                self.path.replace(self.path.with_suffix('.previous.jsonl'))
            with self.path.open('a',encoding='utf-8') as f:
                f.write(json.dumps(item,allow_nan=False,separators=(',',':'))+'\n')
        except OSError:logging.warning('Cannot save lane entry observation; viewer continues')
