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

class LaneEntry:
    """Debounce outside-to-inside transitions; emit on confirmation, never backdate."""
    def __init__(self):
        self.states = {}
        self.done = set()

    def advance(self, t):
        self.states = {k:s for k,s in self.states.items() if t-s['last'].t<=0.90}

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
        self.epoch=0
        self.session=None
        self.latest=None
        self.next=0.

    def set_enabled(self,value):
        if value!=self.enabled:
            self.epoch+=1
            self.enabled=value
        return self.enabled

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
            self.latest=None
            self.next=0.
            self.tracker=Tracker(threshold=.23,max_gap_s=.65)
            self.logic=LaneEntry()
        if self.latest and t-self.latest['confirmed_s']>1.2:self.latest=None
        if t+1e-6<self.next:return self.latest
        self.next=t+.198
        ds=[]
        for z in sorted(record.get('raw_detections',[])[:300],key=lambda x:-x['confidence']):
            if z['class_id'] in (2,3,5,7) and z['confidence']>=.35 and not any(iou(z['box'],q['box'])>.76 for q in ds):
                ds.append(dict(z,class_id=2))
                if len(ds)>=48:break
        self.logic.advance(t)
        tracks=self.tracker.update(ds,t)
        self.logic.done.intersection_update(self.tracker.tracks)
        for v in tracks:
            x1,y1,x2,y2=v['box']; x=(x1+x2)/2; y=int(y2+.015*h)
            if not .60*h<y<.94*h or x2-x1<.018*w:continue
            b=lane_bounds(masks[1],y,np,projected=projected)
            if not b:continue
            lo,hi=b
            item=self.logic.update(v['track_id'],Obs(t,record['index'],(x-lo)/(hi-lo),x/w,(hi-lo)/w,
                tuple(round(q/n,3) for q,n in zip(v['box'],(w,h,w,h)))))
            if not item:continue
            if not self.enabled or epoch!=self.epoch:return None
            self.latest=item={**item,'schema':'sidevision-cutin-observation-v1','session':record['session'],
                  'source_frame_id':record.get('source_frame_id'),'logged_utc_s':time.time()}
            try:
                if self.path.exists() and self.path.stat().st_size>=262144:
                    self.path.replace(self.path.with_suffix('.previous.jsonl'))
                with self.path.open('a',encoding='utf-8') as f:
                    f.write(json.dumps(item,allow_nan=False,separators=(',',':'))+'\n')
            except OSError:logging.warning('Cannot save lane entry observation; viewer continues')
        return self.latest
