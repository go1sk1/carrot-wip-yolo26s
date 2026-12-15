"""Opt-in exact-frame driving-model evidence. No control outputs or GPU work.

Driving remains on the installed original policy. Captures are unreviewed data,
not false-positive labels or approvals for a correction model.
"""
import asyncio
from collections import Counter
from contextlib import suppress
import json
import math
from pathlib import Path
import time
import aiohttp
from .gpu_schedule import MODE
from .driving_models import SCARAB, SCARAB_NAME, SCARAB_SHA256, identity

SCHEMA='sidevision-cd210-trial-v1'
MODEL_SCHEMA='sidevision-driving-model-trial-v2'
CD210='9fcb367ed46e9da9fb73dfbd6c9ebf73a7fc6457dd5bafcb15b5fd96e816bbcc'
FEATURE_SCHEMA='sidevision-frozen-perception-164-v1'
CONTEXT_TIMEOUT_S=.20
JOIN_TIMEOUT_S=.06

def configuration(root):
    path=Path(root)/'research-trial.json'
    if not path.exists():return None
    if path.is_symlink() or path.stat().st_size>8192:raise ValueError('invalid_trial_configuration_file')
    value=json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value,dict) or value.get('schema')!=1 or value.get('mode')!='cd210-observation' or type(value.get('enabled')) is not bool:
        raise ValueError('invalid_trial_configuration')
    if value.get('expected_cd210_sha256')!=CD210:raise ValueError('unexpected_trial_baseline')
    if 'capture_all_frames' in value and type(value['capture_all_frames']) is not bool:raise ValueError('invalid_full_recording_policy')
    period=value.get('normal_period_s',180)
    if type(period) not in (int,float) or not math.isfinite(period) or not 60<=period<=600:
        raise ValueError('invalid_trial_sampling_period')
    return value if value['enabled'] else None

def selected_model(model):
    if not isinstance(model,dict) or model.get('ok') is not True:return None
    library=model.get('library',{});link=model.get('jetlink',{})
    if not isinstance(library,dict) or not isinstance(link,dict):return None
    if library.get('mode')==MODE:
        if (library.get('effective')==SCARAB and library.get('local_running') is True
                and link.get('fresh') is True and link.get('auxiliary_only') is True
                and library.get('sha256')==SCARAB_SHA256):
            return {'id':SCARAB,'name':SCARAB_NAME,'sha256':SCARAB_SHA256}
        if (library.get('effective')=='comma-internal' and library.get('local_running') is True
                and link.get('fresh') is True and link.get('auxiliary_only') is True
                and library.get('sha256')=='f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'):
            return {'id':'comma-internal','name':'콤마 내장 주행 모델','sha256':library['sha256']}
        return None
    # Keep the identity of historical trial data without allowing any model load.
    models=library.get('models')
    if not isinstance(models,list) or len(models)>64:return None
    entries=[x for x in models if isinstance(x,dict) and x.get('id')==library.get('effective')]
    entry=entries[0] if len(entries)==1 else None
    if not (isinstance(entry,dict) and link.get('active') is True and link.get('fresh') is True and link.get('state')=='ready'):
        return None
    try:return identity(entry.get('id'),entry.get('jetson_sha256'))
    except ValueError:return None


def selection(model):
    return bool(selected_model(model))

def verify(packet,row):
    from .shadow_decision import verify_context
    if not isinstance(packet,dict):raise ValueError('invalid_context_document')
    age=verify_context(packet,row)
    car=packet['state']['car'];action=packet['state']['model']['action']
    if type(car.get('vEgo')) not in (int,float) or not math.isfinite(car['vEgo']):raise ValueError('invalid_vehicle_speed')
    for key in ('gasPressed','brakePressed'):
        if type(car.get(key)) is not bool:raise ValueError('missing_driver_input_'+key)
    if row.get('road_source') == 'modelV2-v1':
        # The native-road pipeline has no independent segmenter logits.
        if type(row.get('source_timestamp_eof_ns')) is not int or row['source_timestamp_eof_ns'] != packet['timestamp_ns']:
            raise ValueError('context_timestamp_mismatch')
        return age,car,action
    features=row.get('perception_features')
    if not isinstance(features,dict):raise ValueError('original_yolo26s_yolop_features_unavailable')
    values=features.get('values')
    if (features.get('schema')!=FEATURE_SCHEMA or features.get('available') is not True or
        features.get('vehicle_control_enabled') is not False or not isinstance(values,list) or len(values)!=164 or
        not all(type(v) in (int,float) and math.isfinite(v) for v in values)):
        raise ValueError('original_yolo26s_yolop_features_unavailable')
    return age,car,action

class TrialCapture:
    def __init__(self,config,endpoint,clock=time.monotonic):
        self.config=config;self.endpoint=endpoint;self.clock=clock;self.http=None
        self.model_confirmed=False;self.driving_model=None;self.model_checked=None;self.last=None;self.counts=Counter()
        self.pending=None
        self.last_result={'available':False,'reason':'camera_waiting'}
    def update_selection(self,model):
        current=selected_model(model)
        if current!=self.driving_model:self.last=None
        self.driving_model=current;self.model_confirmed=bool(current);self.model_checked=self.clock()
    async def start(self):
        self.http=aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=CONTEXT_TIMEOUT_S))
    async def close(self):
        pending=self.pending
        self.cancel_prefetch()
        if pending:
            with suppress(asyncio.CancelledError):await pending[1]
        if self.http:await self.http.close()
    def cancel_prefetch(self):
        if self.pending:self.pending[1].cancel()
        self.pending=None
    def prefetch(self,session,frame_id,deadline):
        """One exact-frame request overlaps optional inference, never a FIFO backlog.

        Frame sync can arrive with the next video frame. Resolve that mapping,
        never guess the newest model/frame. The normal post-inference wait stays
        capped at 60 ms even if the network takes longer than 60 ms in total.
        """
        self.cancel_prefetch()
        if not self.model_confirmed:return
        async def fetch():
            try:
                # The resident worker can immediately defer an optional frame.
                # Let that rejection cancel us before spending a network query.
                await asyncio.sleep(.015)
                fid=frame_id()
                while fid is None and self.clock()<deadline:
                    await asyncio.sleep(.005)
                    fid=frame_id()
                if type(fid) is not int:raise ValueError('source_frame_or_route_unavailable')
                started=self.clock()
                async def request():
                    packet=await self.request_context(fid)
                    # The video mapping can precede the collector's next poll.
                    # Retry that same missing frame once, within the same budget;
                    # never substitute another frame or retry invalid/stale data.
                    if (isinstance(packet,dict) and packet.get('available') is False
                            and packet.get('reason') in ('exact_frame_unavailable','preceding_context_unavailable')):
                        await asyncio.sleep(.015)
                        packet=await self.request_context(fid)
                    return packet
                packet=await asyncio.wait_for(request(),CONTEXT_TIMEOUT_S)
                return fid,packet,started,None
            except Exception as error:
                return None,None,None,error
        self.pending=(session,asyncio.create_task(fetch()),self.driving_model)
    async def request_context(self,fid):
        async with self.http.get(self.endpoint+'/api/sidevision/shadow_context',params={'frame_id':fid}) as response:
            if response.status!=200:raise ValueError('context_http_'+str(response.status))
            raw=bytearray()
            async for block in response.content.iter_chunked(8192):
                raw.extend(block)
                if len(raw)>128*1024:raise ValueError('context_too_large')
            return json.loads(raw)
    def evaluate(self,row):
        # Transfer this exact request before the next prefetch replaces it.
        # Only the ordered evidence task awaits it in the active resident path.
        pending,self.pending=self.pending,None
        return self._evaluate(row,pending,self.driving_model,self.clock())

    async def _evaluate(self,row,pending,selected,began):
        result={'schema':SCHEMA,'vehicle_control_enabled':False,'mode':'cd210-observation',
                'available':False,'confirmed_false_positive':False,'human_review_required':True,
                'correction_applied':None,'control_application_verified':False,'correction_evaluation':'original_rlog_required',
                'expected_cd210_sha256':CD210,'model_selection_confirmed':False}
        result['driving_model']=self.driving_model
        if self.driving_model and self.driving_model['id']!='cd210-research':
            result.update(schema=MODEL_SCHEMA,mode='driving-model-observation')
            result.pop('expected_cd210_sha256')
        try:
            if not self.model_confirmed or self.model_checked is None or not 0<=began-self.model_checked<=3:
                raise ValueError('driving_model_active_selection_unconfirmed')
            fid=row.get('source_frame_id')
            if type(fid) is not int or not row.get('route_id'):raise ValueError('source_frame_or_route_unavailable')
            requested=began
            if pending and pending[0]==row.get('session'):
                if pending[2]!=selected:raise ValueError('driving_model_active_selection_changed')
                fetched,packet,requested,error=await asyncio.wait_for(pending[1],JOIN_TIMEOUT_S)
                if error:raise error
                if fetched!=fid:raise ValueError('context_frame_mismatch')
            else:
                if pending:pending[1].cancel()
                packet=await asyncio.wait_for(self.request_context(fid),JOIN_TIMEOUT_S)
            if (selected!=self.driving_model or not self.model_confirmed or self.model_checked is None
                    or not 0<=self.clock()-self.model_checked<=3):
                raise ValueError('driving_model_active_selection_changed')
            age,car,action=verify(packet,row)
            # Include a conservative local request-to-validation bound. Prefetch
            # must not turn an old response into a newly fresh source context.
            if age+(self.clock()-requested)*1000>700:raise ValueError('context_stale_or_future')
            # Do not pass non-finite optional source fields to durable JSON.
            json.dumps(packet,allow_nan=False)
            key=(row['session'],row['route_id'],packet['epoch'])
            stamp=packet['timestamp_ns']
            if self.last and self.last[0]==key and (fid<=self.last[1] or stamp<=self.last[2]):
                raise ValueError('duplicate_or_reordered_context')
            self.last=(key,fid,stamp)
            cd210=self.driving_model['id']=='cd210-research'
            result.update(available=True,reason='exact_cd210_observation' if cd210 else 'exact_driving_model_observation',model_selection_confirmed=True,
                source_frame_id=fid,source_timestamp_ns=stamp,source_frame_age_ms=age,source_context=packet,
                published_driving_model_action={k:action[k] for k in ('desiredCurvature','desiredAcceleration','desiredVelocity')},
                driver_input={k:car.get(k) if type(car.get(k)) is bool else None for k in ('gasPressed','brakePressed','steeringPressed')},
                missing_driver_fields=[k for k in ('steeringPressed',) if type(car.get(k)) is not bool],
                driver_state_source='exact-frame preceding carState; missing fields require attached original rlog',
                camera_to_result_ms=None,timing_scope='source age on comma; receive-to-result on Jetson; no cross-device clock subtraction')
            if cd210:result['published_cd210_action']=result['published_driving_model_action']
        except Exception as error:
            result['reason']=str(error)[:200] or type(error).__name__
        finally:
            if pending and not pending[1].done():pending[1].cancel()
        result['extra_ms']=(self.clock()-began)*1000
        reason=result['reason']
        self.counts[reason if reason in self.counts or len(self.counts)<32 else 'other_context_error']+=1
        self.last_result=result
        return result
    def status(self):
        return {'schema':MODEL_SCHEMA,'enabled':True,'mode':'driving-model-observation','vehicle_control_enabled':False,
                'driving_model':self.driving_model,
                'correction_applied':None,'capture_mode':'continuous' if self.config.get('capture_all_frames') else 'events',
                'normal_period_s':self.config.get('normal_period_s',180),
                'model_selection_confirmed':self.model_confirmed and self.model_checked is not None and 0<=self.clock()-self.model_checked<=3,
                'counts':dict(self.counts),'last_reason':self.last_result['reason'],
                'frames_with_exact_context':self.counts['exact_cd210_observation']+self.counts['exact_driving_model_observation'],'requires_human_review':True}

def compact(value):
    return {k:v for k,v in value.items() if k!='source_context'}
