"""Periodic PC research pass. It has no authority to replace the loop winner."""
from __future__ import annotations

import io
import json
import sqlite3
import time
import zipfile

import numpy as np

import k5_field
import k5_loss
import k5_study
import loop_data as data
import loop_followup as followup
import loop_store as store
import loop_transfer_data as corpus
import loop_transfer_eval as evaluation


FORMAT=1
INTERVAL=64
START=4096
FIRST=48
ADD=24
LIMIT=144
RESEARCH='pc-research-only'
FILE='연구후보.npz'
FIELD_FILE='운행조건실험.npz'
RECEIPT='평가.json'


def experiment(db,detail):
    """Never conflate an experimental head with the selected trajectory."""
    if not detail.get('field_weights'):
        return None
    row = db.execute('SELECT digest,weights FROM field_trial WHERE id=1').fetchone()
    if (not row or row[0]!=detail['field_weights'] or data.digest(row[1])!=row[0]
            or detail.get('enabled') is not False or detail.get('mode')!=RESEARCH):
        raise ValueError('운행 조건 실험 가중치가 평가 기록과 다릅니다.')
    data.read_model(row[1])
    return row[1]


def commit(db,state,*,result=None,weights=None,bank=None,problem=None,field_weights=None):
    """CAS against the current checkpoint. Do not reserialize its two models."""
    row=db.execute('SELECT meta FROM live WHERE id=1').fetchone()
    stored=json.loads(row[0]) if row else {}
    guarded=('cycle','seed','winner','learner','manual_extension','transfer','transfer_issue')
    if not stored or any(stored.get(k)!=state.get(k) for k in guarded):
        raise ValueError('독립 학습 체크포인트가 변경됐습니다.')
    updated=dict(state)
    if problem:
        updated['transfer_issue']=dict(cycle=state['cycle'],problem=problem,when=time.time())
    else:
        if (not result or result['cycle']!=state['cycle'] or result['prior']!=state['winner']
                or result['weights']!=data.digest(weights) or result['bank']!=data.digest(bank)
                or result['mode']!=RESEARCH or result['enabled'] is not False):
            raise ValueError('경로 검증 기록이 일치하지 않습니다.')
        if field_weights is not None:
            data.read_model(field_weights)
        if result.get('field_weights')!=(data.digest(field_weights) if field_weights is not None else None):
            raise ValueError('운행 조건 실험 결과가 일치하지 않습니다.')
        updated.pop('transfer_issue',None)
        updated['transfer']=result
    with db:
        q=db.execute('UPDATE live SET meta=? WHERE id=1 AND meta=?',(data.encode(updated).decode(),row[0]))
        if q.rowcount!=1:
            raise ValueError('저장 도중 독립 학습 체크포인트가 변경됐습니다.')
        if problem:
            store.event(db,'transfer_issue',updated['transfer_issue'])
        else:
            db.execute('INSERT OR REPLACE INTO trajectory VALUES (1,?,?,?)',
                       (data.digest(data.encode(result)),weights,bank))
            db.execute('CREATE TABLE IF NOT EXISTS field_trial (id INTEGER PRIMARY KEY CHECK(id=1), '
                       'digest TEXT NOT NULL, weights BLOB NOT NULL)')
            if field_weights is not None:
                db.execute('INSERT OR REPLACE INTO field_trial VALUES(1,?,?)',
                           (result['field_weights'],field_weights))
            else:
                db.execute('DELETE FROM field_trial WHERE id=1')
            store.event(db,'transfer',result)
    return updated


def restore(db,state):
    """One bounded bank, separate from simulation replay and selected models."""
    row=db.execute('SELECT digest,weights,bank FROM trajectory WHERE id=1').fetchone()
    detail=state.get('transfer')
    if row is None and detail is None:
        return None,None
    if (not row or not detail or detail['format']!=FORMAT or detail['mode']!=RESEARCH
            or detail['enabled'] is not False or detail['cycle']>state['cycle']
            or detail['evidence']['seed']!=state['seed']
            or data.digest(data.encode(detail))!=row[0] or data.digest(row[1])!=detail['weights']
            or data.digest(row[2])!=detail['bank']):
        raise ValueError('별도 경로 학습의 가중치 또는 기록을 확인하세요.')
    data.read_model(row[1])
    experiment(db,detail)
    with np.load(io.BytesIO(row[2]),allow_pickle=False) as f:
        bank=corpus.merge(None,dict(f),LIMIT)
    if (len(bank['id'])!=detail['virtual_samples'] or len(set(bank['id']))!=detail['virtual_turns']
            or int(max(bank['id']))+1!=detail['next']):
        raise ValueError('별도 경로 학습의 회전 번호를 확인하세요.')
    return row[1],bank


def export(root,detail,weights,field_weights=None):
    if detail['weights']!=data.digest(weights) or detail['enabled'] is not False or detail['mode']!=RESEARCH:
        raise ValueError('PC 연구용 모델 해시를 확인하세요.')
    folder=root/corpus.DIRECTORY
    # The DB is authoritative. Publish the matching receipt last, repair
    # interrupted writes from the committed row on the next launch.
    if detail.get('field_weights')!=(data.digest(field_weights) if field_weights is not None else None):
        raise ValueError('운행 조건 실험 파일이 일치하지 않습니다.')
    if field_weights is not None:
        data.atomic(folder/FIELD_FILE,field_weights)
    data.atomic(folder/FILE,weights)
    data.write(folder/RECEIPT,detail)


class Trainer:
    def __init__(self,home,info,bank):
        self.home=home
        self.info=info
        self.bank=bank
        self.ready=False
        self.cache=None
        self.field=None
        self.controls=None
        self.source=None
        self.key=None

    def due(self,state):
        if not state['cycle'] or not state['best_count']:
            return False
        latest=state.get('transfer_issue') or state.get('transfer')
        return not self.ready or not latest or state['cycle']>=latest['cycle']+INTERVAL

    def step(self,db,state,winner,signal):
        self.ready=True
        try:
            weights,bank=restore(db,state)
            prior=state.get('transfer')
            signal.report('수동 회전 확인','수동 시범과 분리 검증 기록을 확인합니다.')
            rows,cases,evidence=corpus.load(self.home,self.info,self.bank,state)
            if data.digest(data.bytes_of(winner))!=state['winner']:
                raise ValueError('선발 모델이 현재 저장본과 다릅니다.')
            if prior and prior['evidence']!=evidence:
                raise ValueError('기준 주행 또는 수동 학습 자료가 변경됐습니다.')
            selection=k5_field.select(self.home,rows['route'])
            source_id=selection[3] if selection else None
            if (prior and prior.get('revision')==k5_loss.REVISION
                    and prior.get('field',{}).get('source')==source_id
                    and state['cycle']<prior['cycle']+INTERVAL):
                export(signal.root,prior,weights,experiment(db,prior))
                if state.get('transfer_issue'):
                    # Re-publish only. Do not count another fit or advance the stream.
                    return clear_issue(db,state)
                return state
            signal.check()
            start=prior['next'] if prior else START
            # Never assign invented PI or actuator history to an old
            # trajectory. Regenerate a balanced bank on new training roads.
            refresh=bank is not None and 'k5_state' not in bank
            count=LIMIT if refresh else ADD if prior else FIRST
            if refresh:
                bank=None
            signal.report('회전 경로 학습',f'새 가상 코스 {count}개 · 좌우 동수')
            fresh=corpus.windows(start,count,signal.check)
            bank=corpus.merge(bank,fresh,LIMIT)
            signal.report('주행 분리 검증','기존 모델 · 수동 시범 · 시뮬레이션 결합 비교')
            if self.key!=evidence:
                signal.report('광각 원본 대조','중간 프레임과 조향 기록을 읽습니다. 첫 실행은 시간이 걸립니다.')
                controls,source=k5_study.controls(self.home,rows,signal.check)
                if (prior and prior.get('revision')==k5_loss.REVISION
                        and prior.get('control_source',{}).get('status') in ('complete','partial')
                        and source!=prior['control_source']):
                    raise ValueError('검증한 광각 영상 또는 조향 시계열이 변경됐습니다.')
                self.cache=evaluation.prepare(rows,cases,signal.check)
                self.controls,self.source=controls,source
                self.key=evidence
            if (self.field or {}).get('source')!=source_id:
                signal.report('실차 운행 조건','검증한 최근 주행에서 페달 해제와 토크 여유를 집계합니다.')
                self.field=k5_field.profile(selection,signal.check)
            signal.report('K5 조향 검증','주행별로 분리해 토크 제한 후의 반응을 비교합니다.')
            variants,report=evaluation.compare_variants(winner,rows,self.cache,bank,signal.check,
                                                        controls=self.controls,field=self.field)
            # Seal the fitted candidate before reading any later observations.
            weights=data.bytes_of(variants['combined'])
            data.read_model(weights)
            field_weights=None
            if 'field' in variants:
                field_weights=data.bytes_of(variants['field'])
                data.read_model(field_weights)
                report['field_weights']=data.digest(field_weights)
            signal.check()
            signal.report('추가 주행 확인','학습에 포함되지 않은 주행에서만 재생합니다.')
            report['followup']=followup.assess(self.home,self.info,rows,variants,signal.check)
            later=report['followup'].get('steering',{})
            report['unresolved'].extend('followup.'+key for key in later.get('problems',['no_windows']))
            blob=data.pack(**bank)
            result=dict(report,format=FORMAT,mode=RESEARCH,enabled=False,evidence=evidence,
                        revision=k5_loss.REVISION,control_source=self.source,
                        weights=data.digest(weights),bank=data.digest(blob),prior=state['winner'],
                        cycle=state['cycle'],prior_cycle=state['best_at'],when=time.time(),
                        step=1+(prior['step'] if prior else 0),first=start,next=int(max(bank['id']))+1,
                        refreshed=refresh,torque_samples=len(bank.get('k5_state',[])),
                        added=count,total=count+(prior['total'] if prior else 0))
            signal.check()
            state=commit(db,state,result=result,weights=weights,bank=blob,field_weights=field_weights)
            export(signal.root,result,weights,field_weights)
            return state
        except (ValueError,KeyError,IndexError,TypeError,AttributeError,OSError,OverflowError,
                zipfile.BadZipFile,EOFError,np.linalg.LinAlgError,FloatingPointError) as exc:
            # Bad or unavailable optional inputs must not corrupt or stall the
            # independent simulation. Stops and database failures propagate.
            problem=str(exc)[:180] or type(exc).__name__
            return commit(db,state,problem=problem)


def clear_issue(db,state):
    previous=db.execute('SELECT meta FROM live WHERE id=1').fetchone()[0]
    stored=json.loads(previous)
    if stored.get('transfer')!=state['transfer'] or stored['cycle']!=state['cycle']:
        raise ValueError('검증 중 체크포인트가 바뀌었습니다.')
    del stored['transfer_issue']
    with db:
        q=db.execute('UPDATE live SET meta=? WHERE id=1 AND meta=?',(data.encode(stored).decode(),previous))
        if q.rowcount!=1:
            raise sqlite3.OperationalError('경로 검증의 저장 시점이 바뀌었습니다.')
    return stored
