"""Read-only paired-path snapshots for Carrot Web. No camera or control writer."""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np

from openpilot.common.internal_identity import INTERNAL_BY_HASH
from . import assist_contract as contract,turn_observer as observer,diagnostics
from .assist import clock,fresh

PROTOCOL='carrot-turnlab-view-v1'
DISPLAY_AGE_NS=300_000_000


def points(value):
    array=np.asarray(value,float)
    if array.shape!=(6,2) or not np.isfinite(array).all() or np.max(abs(array))>150:
        raise ValueError('display path')
    return array.tolist()


def display_revision():
    # The observer publishes by atomic replacement. Poll metadata only while
    # waiting for the matching comparison, never open the JSON on every tick.
    try:
        st=contract.VIEW.lstat()
        return st.st_ino,st.st_mtime_ns
    except OSError:
        return None


def paired(value,cfg,boot,now,owner):
    if not isinstance(value,dict) or value.get('schema')!=1 or value.get('boot')!=boot:
        raise ValueError('display boot')
    rec=value['record']
    for key in ('frame','wide','capture_ns','model_ns','published_ns','decision_ns','indicator'):
        if type(rec[key]) is not int or (key!='indicator' and rec[key]<=0):
            raise ValueError('display identity')
    if (rec['weight']!=cfg['sha256'] or rec['source']!=owner or owner not in INTERNAL_BY_HASH.values()
            or rec['indicator'] not in (-1,0,1) or abs(rec['capture_ns']-rec['model_ns'])>8_000_000
            or not max(rec['capture_ns'],rec['model_ns'])<=rec['published_ns']<=rec['decision_ns']<=now
            or now-min(rec['capture_ns'],rec['model_ns'])>=DISPLAY_AGE_NS
            or rec['sent_to_planner'] is not False or rec['steering_request'] is not False):
        raise ValueError('display stale or mismatched')
    native,proposed=points(rec['native']),points(rec['shadow'])
    side=contract.record_side(rec)
    if side not in (-1,1):
        raise ValueError('display turn direction')
    vote=rec['vote'];kind=vote['proposal'];peak=float(rec['peak_m'])
    if type(kind) is not int or kind not in (-1,0,1) or not math.isfinite(peak) or abs(peak)>.150001:
        raise ValueError('display proposal')
    if kind:
        if kind*peak<=0 or vote['reason']!='shadow' or kind!=vote['confirmed'] or vote['count']<3:
            raise ValueError('display confirmation')
        regenerated,amount=observer.shadow_path(native,vote,side)
        if not np.allclose(regenerated,proposed,rtol=0,atol=.000031) or abs(amount-peak)>.00001:
            raise ValueError('display changed displacement')
    elif peak!=0 or native!=proposed:
        raise ValueError('display idle path')
    return dict(frame=rec['frame'],model_ns=rec['published_ns'],capture_ns=rec['capture_ns'],
                source=owner,weight=rec['weight'],native=native,proposed=proposed if kind else None,proposal=kind,
                peak_m=peak,side=side,indicator=rec['indicator'],
                direction_inferred=rec.get('direction_inferred',False),reason=str(vote['reason'])[:40])


def applied(sm,data,now):
    """Only the normal published controlsState can confirm a target contribution."""
    try:
        if not all(fresh(sm,key,now,100) for key in ('controlsState','carState','carControl')):
            return False
        cs,cc,trace=sm['carState'],sm['carControl'],sm['controlsState'].turnlabAssist
        return bool(cc.latActive and cs.latEnabled and not any((cs.steeringPressed,cs.gasPressed,cs.brakePressed))
                    and not (cs.leftBlinker and cs.rightBlinker)
                    and contract.trace_direction(trace,int(cs.rightBlinker)-int(cs.leftBlinker),data['side'])
                    and bool(getattr(trace,'directionInferred',False))==data.get('direction_inferred',False)
                    and trace.active and trace.status=='control_target' and trace.frame==data['frame']
                    and trace.modelMonoTime==data['model_ns'] and trace.weight==data['weight']
                    and trace.side==data['side'] and trace.mode==data['proposal']
                    and 0<trace.curvatureDelta*trace.side*trace.mode
                    and math.isclose(trace.pathPeakM,data['peak_m'],rel_tol=0,abs_tol=1.e-6))
    except (AttributeError,KeyError,TypeError,ValueError):
        return False


class Feed:
    def __init__(self,*,root=Path('/data/k5-turnlab'),now=clock,sm=None,boot=None):
        self.root,self.now,self.sm=Path(root),now,sm
        self.boot=boot or Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        self.last_poll=-1
        self.last_full=-1
        self.full_key=None
        self.pending_view=False
        self.view_revision=None
        self.evidence=None
        self.evidence_attempted=False

    def snapshot(self,*,fast=False):
        now=self.now()
        out=dict(protocol=PROTOCOL,boot=self.boot,state='waiting',reason='model',valid_for_ms=0,
                 data=None,vehicle=None,enabled=False)
        try:
            cfg=contract.read_private(self.root/'observer.json',1024)
            if cfg.get('role')!='observe' or not re.fullmatch('[a-f0-9]{64}',str(cfg.get('sha256',''))):
                raise ValueError('display profile')
            try:
                out['enabled']=contract.profile(self.root)['sha256']==cfg['sha256']
            except (OSError,ValueError,KeyError,TypeError):
                pass
        except (OSError,ValueError,KeyError,TypeError):
            out['reason']='profile_missing'
            return out
        try:
            if self.sm is None:
                from openpilot.cereal import messaging
                self.sm=messaging.SubMaster(['modelV2','carState','carControl','controlsState'])
                if not self.evidence_attempted:
                    self.evidence_attempted=True
                    try:
                        self.evidence=diagnostics.Evidence(messaging,root=self.root,boot=self.boot)
                    except Exception:
                        self.evidence=None
            # Aiohttp callers run serially on one event loop, sharing a nonblocking poll.
            if now-self.last_poll>=(6_000_000 if fast else 45_000_000):
                self.sm.update(0);self.last_poll=now
            # A message published during the poll is not a future sample.
            now=self.now()
            sm=self.sm
            if fresh(sm,'carState',now,100):
                cs=sm['carState']
                if np.isfinite((cs.vEgo,cs.steeringAngleDeg)).all():
                    valid_control=fresh(sm,'carControl',now,100)
                    control_until=min(sm.logMonoTime['carState'],sm.logMonoTime['carControl'])+100_000_000
                    out['vehicle']=dict(speed_kph=cs.vEgo*3.6,steering_deg=cs.steeringAngleDeg,
                        valid_for_ms=max(0,int((sm.logMonoTime['carState']+100_000_000-now)//1_000_000)),
                        stamp_ns=int(sm.logMonoTime['carState']),yaw_rate=cs.yawRate if math.isfinite(cs.yawRate) else None,
                        control_valid_for_ms=max(0,int((control_until-now)//1_000_000)) if valid_control else 0,
                        lat_active=bool(sm['carControl'].latActive and cs.latEnabled) if valid_control else None,
                        left=bool(cs.leftBlinker),right=bool(cs.rightBlinker),
                        override=bool(cs.steeringPressed or cs.gasPressed or cs.brakePressed))
            # While the same model is on screen, only send the new instruments.
            # Keep the independent event queues intact for the next full record.
            # A stalled model still gets a full health/diagnostic read within 80 ms.
            key=(sm.logMonoTime['modelV2'],cfg['sha256'],out['enabled'])
            revision=display_revision() if fast else None
            late=self.pending_view and revision is not None and revision!=self.view_revision
            if fast and self.full_key==key and 0<=now-self.last_full<70_000_000 and not late:
                out['state']='instruments'
                out.pop('reason')
                return out
            self.last_full=now
            self.full_key=key
            self.view_revision=revision
            self.pending_view=False
            if self.evidence is not None:
                try:
                    out['events']=self.evidence.sample(self.now())
                except Exception:
                    out['events']=None
            if not fresh(sm,'modelV2',now,200):
                return out
            md=sm['modelV2'];owner=INTERNAL_BY_HASH.get(str(md.meta.cutinModelSha256))
            if owner is None:
                out['reason']='not_internal'
                return out
            try:
                self.pending_view=fast
                value=contract.read_private(contract.VIEW,16384)
                data=paired(value,cfg,self.boot,now,owner)
                if (data['model_ns']!=sm.logMonoTime['modelV2'] or data['frame']!=md.frameId
                        or abs(data['capture_ns']-int(md.timestampEof))>8_000_000):
                    raise ValueError('different model frame')
                self.pending_view=False
                out['comparison']=diagnostics.comparison(value,data,self.boot,now)
            except (OSError,ValueError,TypeError,KeyError):
                # The original path remains visible before the next comparison arrives.
                t,x,y=[np.asarray(list(v),float) for v in (md.position.t,md.position.x,md.position.y)]
                if any(v.shape!=(33,) for v in (t,x,y)) or not np.isfinite((t,x,y)).all() or not np.array_equal(t,contract.TIMES):
                    return out
                native=np.column_stack([np.interp(np.arange(1,7)*.5,t,q-q[0]) for q in (x,y)]).tolist()
                data=dict(frame=md.frameId,model_ns=int(sm.logMonoTime['modelV2']),capture_ns=int(md.timestampEof),
                          source=owner,native=points(native),proposed=None,proposal=0,peak_m=0.,reason='comparison_waiting')
            age=now-data['capture_ns']
            if not 0<=age<DISPLAY_AGE_NS:
                return out
            active=bool(out['enabled'] and data['proposal'] and applied(sm,data,now))
            out.update(state='applied' if active else 'proposal' if data['proposal'] else 'native',
                       reason=data['reason'],data=data,age_ms=round(age/1e6),
                       valid_for_ms=int((DISPLAY_AGE_NS-age)//1_000_000),
                       applied_for_ms=max(0,int(min(sm.logMonoTime[k]+100_000_000-now for k in ('controlsState','carState','carControl'))//1_000_000)) if active else 0)
            return out


        except (AttributeError,OSError,ValueError,TypeError,KeyError):
            out.update(reason='input_unavailable',data=None,valid_for_ms=0)
            return out


def main():
    """One bounded stdout reply per local server request; exits after five idle seconds."""
    import contextlib
    import json
    import select
    import signal
    import sys
    output=sys.stdout
    feed=None
    def stop(*_):
        raise SystemExit(0)
    previous=signal.signal(signal.SIGTERM,stop)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            feed=Feed()
        while select.select([sys.stdin],[],[],5.)[0]:
            line=sys.stdin.readline(32)
            if line not in ('snapshot\n','live\n'):
                return
            with contextlib.redirect_stdout(sys.stderr):
                value=feed.snapshot(fast=True) if line=='live\n' else feed.snapshot()
            output.write(json.dumps(value,allow_nan=False,separators=(',',':'))+'\n');output.flush()
    except BrokenPipeError:
        try:
            output.close()
        except BrokenPipeError:
            pass
    finally:
        if feed is not None:
            feed.sm=None
            feed.evidence=None
        signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':
    main()
