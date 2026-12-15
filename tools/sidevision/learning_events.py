"""Bounded, receive-only review candidates. A reason is never a ground-truth label."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import time
import uuid
import zipfile

from .core import iou, io_checkpoint
from .diagnostics import emit, status_event

SCHEMA = 'sidevision-review-event-v1'


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.pending')
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        temporary.replace(path)
    except Exception as exc:
        emit('storage_write_failed',file=path.name,error_type=type(exc).__name__,reason=str(exc))
        raise
    if path.name.endswith('-status.json'):status_event(path,value)


class CandidateRules:
    """Temporal checks reset on gaps/reconnects. No manual-override-only trigger."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = None
        self.tracks = {}
        self.duplicates = 0
        self.mask_changes = 0
        self.mask_anchor = None
        self.flips = deque()

    def update(self, row, masks=None):
        import numpy as np
        t = float(row['received_monotonic_s'])
        if not math.isfinite(t):
            self.reset(); return []
        previous = self.last
        if previous and (row['session'] != previous['session'] or not 0 < t-previous['received_monotonic_s'] <= .3):
            self.reset(); previous = None
        # A disagreement is a review recommendation, never an automatic label.
        shadow = row.get('shadow_decision', {})
        reasons = [r for r in shadow.get('review_reasons', [])
                   if r in ('fusion_numerical_rejection','fusion_persistent_decision_disagreement')
                   and shadow.get('vehicle_control_enabled') is False]
        detections = row.get('detections', [])
        # Raw overlapping vehicle classes persist before flagging. Filtered boxes
        # alone hide the evidence of car/truck duplicates.
        raw = row.get('raw_detections', detections)
        duplicates = any(a['class_id'] in (2,5,7) and b['class_id'] in (2,5,7)
                         and a['class_id'] != b['class_id'] and iou(a['box'], b['box']) >= .8
                         for i,a in enumerate(raw) for b in raw[i+1:])
        self.duplicates = self.duplicates+1 if duplicates else 0
        if self.duplicates == 3:
            reasons.append('vehicle_class_duplicate')
        seen = set()
        for d in detections:
            key = d.get('track_id')
            if key is None: continue
            seen.add(key)
            old = self.tracks.get(key)
            self.tracks[key] = {'first': old['first'] if old else t, 'last': t,
                                'count': old['count']+1 if old else 1, 'd': d,
                                'bounded_start': previous is not None if not old else old['bounded_start']}
            if previous:
                best = max(previous.get('detections', []), key=lambda p:iou(p['box'],d['box']), default=None)
                if best and best['class_id'] != d['class_id'] and iou(best['box'],d['box']) >= .65:
                    self.flips.append(t)
        while self.flips and t-self.flips[0] > 1: self.flips.popleft()
        if len(self.flips) >= 3:
            reasons.append('repeated_class_flip'); self.flips.clear()
        for key, item in list(self.tracks.items()):
            if key in seen or t-item['last'] < .35: continue
            box = item['d']['box']; w,h = row['width'],row['height']
            inside = .08*w < box[0] < box[2] < .92*w and .08*h < box[1] < box[3] < .92*h
            # Reappearance/occlusion under a replacement ID is not a flash.
            replaced = any(iou(box,d['box']) > .25 for d in detections)
            if item['bounded_start'] and inside and not replaced and item['count'] <= 3 and item['last']-item['first'] <= .25 and item['d'].get('confidence',1) < .8:
                reasons.append('brief_object_flash')
            del self.tracks[key]
        context = row.get('context', {})
        car_item = context.get('carState', {})
        car = car_item.get('value', {})
        age=car_item.get('received_age_ms');angle=car.get('steeringAngleDeg');brightness=row.get('brightness_jump')
        finite=lambda v:isinstance(v,(int,float)) and math.isfinite(v)
        stable = (finite(age) and 0 <= age <= 200 and
                  finite(angle) and abs(angle) < 15 and
                  not car.get('leftBlinker') and not car.get('rightBlinker') and
                  finite(brightness) and 0 <= brightness < .12)
        if masks is not None and stable:
            small = np.asarray(masks, bool)[:, ::max(1,masks.shape[1]//40), ::max(1,masks.shape[2]//64)]
            if self.mask_anchor is not None and small.shape == self.mask_anchor.shape:
                # Require sustained disagreement to the pre-change baseline.
                change = np.logical_xor(small[0],self.mask_anchor[0]).mean()
                lane_before, lane_now = self.mask_anchor[1].mean(),small[1].mean()
                unstable = change > .20 or (lane_before > .015 and lane_now < lane_before*.15)
                self.mask_changes = self.mask_changes+1 if unstable else 0
                if self.mask_changes == 2: reasons.append('road_or_lane_discontinuity')
                if not unstable or self.mask_changes >= 2: self.mask_anchor = small.copy()
            else: self.mask_anchor = small.copy()
        else:
            self.mask_anchor = None; self.mask_changes = 0
        self.last = row
        return sorted(set(reasons))


def publish_archive(pending, destination):
    """Publish only a closed, flushed ZIP. Preserve the pending file on failure."""
    with pending.open('r+b') as handle:
        os.fsync(handle.fileno())
    pending.replace(destination)
    if os.name != 'nt':
        fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def event_archive(destination, samples, meta, reasons, truncated=False):
    """JPEG sequence is the original received video, with exact per-frame clocks."""
    import cv2
    destination = Path(destination)
    temporary = destination.with_suffix('.pending')
    files = {}
    records = []
    with zipfile.ZipFile(temporary, 'x', compression=zipfile.ZIP_STORED) as archive:
        def add(name, data):
            archive.writestr(name, data)
            files[name] = {'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest()}
        for index,(row,jpeg,masks) in enumerate(samples):
            record = {**row, 'event_index':index}
            record['image'] = f'images/{index:06d}.jpg'
            add(record['image'], jpeg)
            if masks is not None:
                record['masks'] = []
                for label,mask in zip(('road','lane'),masks):
                    ok,png = cv2.imencode('.png',mask.astype('uint8')*255)
                    if not ok: raise ValueError('Mask encoding failed')
                    name=f'masks/{index:06d}-{label}.png';add(name,png.tobytes());record['masks'].append(name)
            records.append(record)
        add('observations.jsonl', ''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in records).encode('utf-8'))
        manifest={'schema':SCHEMA,'created_utc':datetime.now(timezone.utc).isoformat(),
                  'route_id':samples[0][0].get('route_id'),
                  'source_segments':sorted({r.get('source_segment_index') for r,_,_ in samples if type(r.get('source_segment_index')) is int}),
                  'session':samples[0][0]['session'],'frames':len(records),'reasons':reasons,
                  'human_review_required':True,'control_enabled':False,'truncated_post_roll':truncated,
                  'confirmed_false_positive':False,
                  'recording_mode':meta.get('recording_mode','events'),
                  'sample_kind':'research_observation' if reasons and all(r['code'].startswith('research_') for r in reasons) else 'review_candidate',
                  'log_kind':'received compact-state JSONL, not a complete rlog',
                  'perception':meta,'files':files}
        archive.writestr('event.json',json.dumps(manifest,ensure_ascii=False,allow_nan=False))
    publish_archive(temporary, destination)
    return destination


class EventRecorder:
    def __init__(self, spool, meta, pre=5, post=5, max_mb=None, reserve_mb=None):
        self.spool=Path(spool); self.spool.mkdir(parents=True,exist_ok=True)
        self.meta=meta; self.pre=pre; self.post=post; self.max_mb=max_mb; self.reserve_mb=reserve_mb
        self.rules=CandidateRules();self.ring=deque();self.pending=None;self.end=0;self.reasons=[]
        from .research_sampling import ResearchSampler
        from .perception_summary import SCHEMA as FEATURE_SCHEMA
        self.research=ResearchSampler(enabled=meta.get('research_capture_schema')==FEATURE_SCHEMA)
        self.next_event=0;self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='review-writer')
        self.future=None;self.future_frames=0;self.record_all=False;self.full_identity=None
        self.retry_after=0.
        self.state={'state':'ready','saved':0,'skipped':0,'frames_saved':0,'frames_accepted':0,'frames_dropped':0,'capture_mode':'events'}
        from .research_frames import FrameAssessment
        self.assessment=FrameAssessment()

    def poll(self):
        if self.future is not None and self.future.done():
            try:
                self.state.update(state='ready',last_archive=str(self.future.result()),saved=self.state['saved']+1,
                                  frames_saved=self.state['frames_saved']+self.future_frames)
            except Exception as e:self.state.update(state='write_failed',error=str(e),
                                                    frames_dropped=self.state['frames_dropped']+self.future_frames)
            self.future=None
        write_json(self.spool/'recorder-status.json',self.state)

    def flush(self, truncated=False):
        if self.pending:
            if self.record_all and self.future is not None:return
            samples,self.pending=self.pending,None
            if self.future is not None:
                self.state['skipped']+=1;return
            from .storage_policy import configuration, recording_reserve
            storage_policy=configuration(self.spool)
            used=0
            # Production recordings rotate on free space. Explicit export limits still apply.
            # Scanning every archived ZIP here blocks the inference executor
            # on each retry while the storage worker is reclaiming space.
            if not self.record_all and self.max_mb is not None:
                for p in self.spool.glob('*.zip'):
                    try:used+=p.stat().st_size
                    except FileNotFoundError:pass  # A verified USB transfer retired it.
            sizes=[len(s[1])+s[0]['width']*s[0]['height']*2+s[0].get('_record_bytes',8192) for s in samples]
            estimated=sum(sizes)
            reasons=list(self.reasons)
            free=shutil.disk_usage(self.spool).free
            reserve=recording_reserve(storage_policy,self.reserve_mb)
            budget=free-reserve
            if estimated>budget:
                # Never lower the reserve. After a partial reclaim, save the
                # oldest complete frames that fit, keeping the rest ordered.
                fit=0
                if self.record_all:
                    for size in sizes:
                        if size>budget:break
                        budget-=size
                        fit+=1
                if not fit:
                    self.pending=samples
                    if not self.record_all:
                        # Freeze this event. Never append another camera frame
                        # to a failed flush or start a second pre-roll in RAM.
                        self.ring.clear()
                        self.rules.reset()
                        self.research.reset()
                        self.retry_after=time.monotonic()+1.
                    self.state.update(state='storage_reclaim_pending',waiting_frames=len(samples),
                                      required_bytes=estimated,free_bytes=free,reserve_bytes=reserve)
                    return
                samples,self.pending=samples[:fit],samples[fit:]
                estimated=sum(sizes[:fit])
                boundary=self.pending[0][0]['received_monotonic_s']
                reasons=[r for r in self.reasons if r['time_s']<boundary]
                self.reasons=[r for r in self.reasons if r['time_s']>=boundary]
            for key in ('waiting_frames','required_bytes','free_bytes','reserve_bytes'):
                self.state.pop(key,None)
            if (not self.record_all and self.max_mb is not None and used+estimated > self.max_mb*1024**2) or free-estimated < reserve:
                self.state.update(state='storage_limit',skipped=self.state['skipped']+1,
                                  frames_dropped=self.state['frames_dropped']+len(samples));return
            path=self.spool/(datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex+'.zip')
            self.future_frames=len(samples)
            self.future=self.worker.submit(event_archive,path,samples,dict(self.meta),reasons,truncated)
            if self.state['state']=='storage_reclaim_pending':self.state['state']='writing'

    def observe_all(self,row,jpeg,masks):
        self.state['capture_mode']='continuous'
        self.meta['recording_mode']='continuous'
        identity=(row['session'],row.get('route_id'))
        if self.pending and identity!=self.full_identity:
            self.flush(True)
            if self.pending:
                self.note_backlog()
                return []
        if self.pending and len(self.pending)>=40:self.flush()
        if self.pending:
            used=sum(len(s[1])+(s[2].nbytes if s[2] is not None else 0)+s[0].get('_record_bytes',8192) for s in self.pending)
            if len(self.pending)>=110 or used>120*1024**2:
                self.note_backlog()
                return []
        self.full_identity=identity
        if self.pending is None:
            self.pending=[];self.reasons=[]
        try:row['research_assessment']=self.assessment.observe(row,masks)
        except Exception as error:row['research_assessment']={'available':False,'reason':str(error)[:160]}
        row['recording_coverage']={'mode':'all_produced_inference_frames','dropped_before':self.state['frames_dropped']}
        reasons=self.rules.update(row,masks)
        row['review_reasons']=reasons
        self.reasons.append({'time_s':row['received_monotonic_s'],'code':'research_continuous'})
        self.reasons.extend({'time_s':row['received_monotonic_s'],'code':r} for r in reasons)
        self.pending.append((row,jpeg,masks));self.state['frames_accepted']+=1
        if len(self.pending)>=40:self.flush()
        return reasons

    def note_backlog(self):
        # A full in-memory batch can be waiting for disk space even when
        # there is no active ZIP writer. Retain the actual blocking reason.
        if self.future is not None or self.state['state']!='storage_reclaim_pending':
            self.state['state']='writer_backlog'
        self.state['frames_dropped']+=1

    def observe(self,row,jpeg,masks=None):
        if not self.record_all and self.pending and self.state['state']=='storage_reclaim_pending':
            if time.monotonic() < self.retry_after:
                self.note_backlog()
                return []
            self.flush(True)
            if self.pending:
                self.note_backlog()
                self.poll()
                return []
        self.poll()
        # The original masks are stored as separate lossless images. Live
        # overlay PNGs are redundant and can exceed the JSONL evidence limit.
        if (masks is not None or row.get('road_source')=='modelV2-v1') and 'road_layers' in row:
            row = {k:v for k,v in row.items() if k!='road_layers'}
        row['_record_bytes']=len(json.dumps(row,ensure_ascii=False,allow_nan=False).encode('utf-8'))+256
        if self.record_all:return self.observe_all(row,jpeg,masks)
        t=row['received_monotonic_s']
        if self.ring and (row['session'] != self.ring[-1][0]['session'] or row.get('route_id') != self.ring[-1][0].get('route_id') or not 0<t-self.ring[-1][0]['received_monotonic_s']<=.3):
            self.flush(True); self.ring.clear(); self.rules.reset()
            if self.pending:
                self.note_backlog()
                return []
        sample=(row,jpeg,masks)
        self.ring.append(sample)
        def memory(samples):
            return sum(len(s[1])+(s[2].nbytes if s[2] is not None else 0)+s[0].get('_record_bytes',8192) for s in samples)
        while self.ring and (t-self.ring[0][0]['received_monotonic_s']>self.pre or len(self.ring)>50 or memory(self.ring)>120*1024**2): self.ring.popleft()
        reasons=sorted(set(self.rules.update(row,masks)+self.research.update(row)))
        if self.pending is not None:
            self.pending.append(sample)
            self.reasons.extend({'time_s':t,'code':r} for r in reasons)
            limited=len(self.pending)>=110 or memory(self.pending)>240*1024**2
            if t>=self.end or limited:
                self.flush(limited);self.next_event=t+20
        elif reasons and t>=self.next_event and self.future is None:
            self.pending=list(self.ring);self.end=t+self.post
            self.reasons=[{'time_s':t,'code':r} for r in reasons]
        return reasons

    def close(self):
        if self.record_all:
            # A resumed writer may have split a backlog into several ZIPs.
            # Stop on no progress and account for every remaining frame.
            while self.pending or self.future is not None:
                if self.future is not None:
                    try:self.future.result()
                    except Exception:pass
                    self.poll()
                self.flush(True)
                if self.pending and self.future is None:
                    self.state.update(state='storage_limit',skipped=self.state['skipped']+1,
                                      frames_dropped=self.state['frames_dropped']+len(self.pending))
                    self.pending=None
                    self.state['waiting_frames']=0
        else:
            self.poll();self.flush(True)
            if self.pending:
                self.state.update(state='storage_limit',skipped=self.state['skipped']+1,
                                  frames_dropped=self.state['frames_dropped']+len(self.pending),waiting_frames=0)
                self.pending=None
        self.worker.shutdown(wait=True);self.poll()


def read_event(path):
    """Verify all bytes and names before consumers create files. No extractall."""
    with zipfile.ZipFile(path) as archive:
        members=archive.infolist(); names=[m.filename for m in members]
        if len(names)>1000 or len(set(names))!=len(names) or sum(m.file_size for m in members)>512*1024**2:
            raise ValueError('Event size or duplicate members')
        for m in members:
            p=PurePosixPath(m.filename)
            if p.is_absolute() or '..' in p.parts or '\\' in m.filename or ':' in m.filename or m.is_dir() or stat.S_ISLNK(m.external_attr>>16) or m.flag_bits&1 or m.file_size>32*1024**2:
                raise ValueError('Unsafe event member')
            if m.filename not in ('event.json','observations.jsonl') and not (len(p.parts)==2 and p.parts[0] in ('images','masks') and p.suffix in ('.jpg','.png')):
                raise ValueError('Unexpected event member')
        meta=json.loads(archive.read('event.json'))
        if meta.get('schema')!=SCHEMA or set(names)!=set(meta['files'])|{'event.json'}:
            raise ValueError('Invalid event manifest')
        data={}
        for name,item in meta['files'].items():
            io_checkpoint(active=True)
            payload=archive.read(name)
            if len(payload)!=item['bytes'] or hashlib.sha256(payload).hexdigest()!=item['sha256']:
                raise ValueError('Event checksum mismatch')
            data[name]=payload
        rows=[json.loads(s) for s in data['observations.jsonl'].decode('utf-8').splitlines()]
        if not 0<len(rows)<=110 or len(rows)!=meta['frames']: raise ValueError('Invalid event frame count')
        previous=None
        for i,row in enumerate(rows):
            if row['event_index']!=i or row['image']!=f'images/{i:06d}.jpg' or row['image'] not in data:
                raise ValueError('Invalid frame mapping')
            if row['session']!=meta['session'] or not 0<row['width']<=4096 or not 0<row['height']<=2160:
                raise ValueError('Invalid frame geometry/session')
            if row.get('route_id') != meta.get('route_id'):
                raise ValueError('Event route changed')
            t=row['received_monotonic_s']
            if not math.isfinite(t) or previous is not None and t<=previous: raise ValueError('Invalid event clock')
            previous=t
            if row.get('masks') and len(row['masks']) != 2:
                raise ValueError('Invalid mask count')
            for label,name in zip(('road','lane'),row.get('masks',[])):
                if name!=f'masks/{i:06d}-{label}.png' or name not in data: raise ValueError('Invalid mask mapping')
        return meta,rows,data
