"""Optional PC archive of the minute files that intersect a manual turn.

The transport is the existing read-only, pinned comma connection. This archive
is never a training input, a new trigger for analysis, or a steering request.
"""
from __future__ import annotations

from collections import defaultdict, Counter
import os
from pathlib import Path
import re
import shutil
import tempfile

import numpy as np

import archive
import auto_import as auto
import pipeline


FOLDER = '일반전방영상'
VIDEO = 'fcamera.hevc'
STATUS = '자동저장현황.json'
BEFORE, AFTER = 3.2, 2.
MAX_BYTES = 512 << 20


def _plain(path):
    if path.is_symlink() or path.is_junction():
        raise ValueError('일반 전방 저장 경로에 링크가 있습니다')
    return path


def _source(value):
    return (isinstance(value,list) and len(value)==2 and all(type(x) is int for x in value)
            and 0<value[0]<=MAX_BYTES and value[1]>0)


def _plan(items,excluded,check,progress):
    """Apply the training turn screen and the recorded lateral-control checks.

    Only wide exposure times select files. A history-only neighbouring segment
    and a segment used only for future labels must never cause a transfer.
    """
    notes=[]
    segments=archive.discover([p for p,_ in items],notes,check)
    receipts=dict(items)
    def verify(path):
        check()
        if auto.file_hash(path)!=receipts[path.parent][path.name][2]:
            raise ValueError('일반 전방 구간 선택용 로그 해시 불일치')
    for seg in segments:
        qlog=seg.path/'qlog.zst'
        if qlog.is_file() and qlog.name not in receipts[seg.path]:
            raise ValueError('수집 기록에 없는 요약 로그')
        verify(qlog if qlog.is_file() else seg.log)
    turns=archive.scan(segments,notes,check,lambda i,n,_:progress(f'일반 전방 · 수동 회전 찾기 {i}/{n}'))
    targets=defaultdict(set)
    parts={}
    count=0
    for turn in turns:
        check()
        if turn.key in excluded or pipeline.screen(turn,turns,False):
            continue
        group=(*turn.segs,*turn.margins)
        # Several turns can use the same minute. Keep just the current windows.
        parts={k:v for k,v in parts.items() if k in group}
        for seg in group:
            if seg in parts:
                continue
            progress(f'일반 전방 · 수동 조향 확인 {seg.number}번 구간')
            verify(seg.log)
            if auto.check_log(seg.log.read_bytes(),check)!='off':
                raise ValueError('상시조향 또는 차종 확인 필요')
            _,control,output,frames,_,_=archive.detail(seg,check)
            parts[seg]=(control,output,[f[2]*1.e-9 for f in frames])
        control=np.asarray(sorted(row for cc,_,_ in parts.values() for row in cc),float)
        output=np.asarray(sorted(row for _,co,_ in parts.values() for row in co),float)
        if pipeline.status(control,output,turn.a-.5,turn.b)!=pipeline.OFF:
            continue
        count+=1
        for seg,(_,_,times) in parts.items():
            for t in times:
                if not turn.a-BEFORE<=t<=turn.b+AFTER:
                    continue
                if turn.a<=t<=turn.b or pipeline.status(control,output,t-.5,t+3.)==pipeline.OFF:
                    targets[seg.path.name].add(turn.key)
                    break
    if notes:
        raise ValueError(f'수동 회전 확인 중 {len(notes)}개 기록을 읽지 못했습니다')
    return count,{name:sorted(keys) for name,keys in targets.items()}


def _select(items,excluded,check,progress,memo):
    # In-memory only. A new minute can complete a turn crossing a file boundary.
    # Re-evaluate the affected ignition session, even for previously skipped files.
    routes=defaultdict(list)
    for path,files in items:
        routes[path.name.rsplit('--',1)[0]].append((path,files))
    previous=memo.get('plans',{})
    plans={}
    errors={}
    selected={}
    turns=0
    for route,group in routes.items():
        check()
        drop=frozenset(key for key in excluded if key.startswith(route+'--'))
        key=(group,drop)
        old=previous.get(route)
        if old is not None and old[0]==key:
            n,choice=old[1:]
        else:
            try:
                n,choice=_plan(group,drop,check,progress)
            except (OSError,ValueError,KeyError) as exc:
                # Never reuse stale selections for a changed route. Other
                # verified drives can still be copied before they expire.
                errors[route]=str(exc)[:150]
                continue
        plans[route]=(key,n,choice)
        selected.update(choice)
        turns+=n
    memo['plans']=plans
    memo['route_errors']=errors
    return turns,selected


def _local(folder,name,wide,log,source,cache):
    path=_plain(folder/name)
    if not path.exists():
        return False
    video=_plain(path/VIDEO)
    record=auto.read_json(_plain(path/'verified.json'))
    origin=record.get('source_meta')
    digest=record.get('sha256','')
    if (record.get('verified') is not True or record.get('segment')!=name
            or record.get('file')!=VIDEO or record.get('wide_sha256')!=wide
            or record.get('rlog_sha256')!=log or not _source(origin)
            or not re.fullmatch('[0-9a-f]{64}',digest)
            or not video.is_file() or video.stat().st_size!=origin[0]
            or (source is not None and source!=origin)):
        raise ValueError('기존 일반 전방 파일 또는 수집 기록 충돌 · 보존함')
    st=video.stat()
    key=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,digest)
    if cache.get(video)!=key:
        if auto.file_hash(video)!=digest:
            raise ValueError('기존 일반 전방 해시 불일치 · 보존함')
        cache[video]=key
    return True


def _receive(ch,folder,name,wide,log,source,check):
    if shutil.disk_usage(folder).free<auto.RESERVE+source[0]:
        raise OSError('일반 전방 저장 여유 공간 5GB 필요')
    with tempfile.TemporaryDirectory(dir=folder,prefix='.receiving-') as td:
        part=Path(td)/name
        part.mkdir()
        video=part/VIDEO
        with video.open('xb') as sink:
            digest=ch.copy(name,VIDEO,sink,check)
            sink.flush()
            os.fsync(sink.fileno())
        if video.stat().st_size!=source[0] or auto.file_hash(video)!=digest:
            raise OSError('일반 전방 수신 파일 대조 실패')
        auto.write_json(part/'verified.json',dict(segment=name,file=VIDEO,source_meta=source,
                        sha256=digest,wide_sha256=wide,rlog_sha256=log,received=auto.now(),verified=True))
        check()
        if _plain(folder/name).exists():
            raise ValueError('일반 전방 파일이 이미 있습니다 · 보존함')
        part.rename(folder/name)


def sync(ch,root,excluded,check,progress,memo):
    if not ch.parked:
        raise ValueError('일반 전방 수집 대기 중')
    items=auto.approved(root)
    folder=_plain(root/FOLDER)
    folder.mkdir(exist_ok=True)
    index=auto.read_json(root/auto.INDEX)
    turns,targets=_select(items,excluded,check,progress,memo)
    counts=Counter()
    counts['확인 필요']=len(memo['route_errors'])
    detail={}
    cache=memo.setdefault('verified',{})
    for i,name in enumerate(sorted(targets,reverse=True),1):
        check()
        record=index[name]
        remote=ch.files.get(name,{})
        source=remote.get(VIDEO)
        wide=record['sha256']['ecamera.hevc']
        log=record['sha256']['rlog.zst']
        error=''
        try:
            if _local(folder,name,wide,log,source,cache):
                state='보관'
            elif source is None:
                state='미수신'
            elif (not _source(source) or not auto.SEG.fullmatch(name)
                  or {k:v for k,v in remote.items() if k!=VIDEO}!=record['meta']):
                raise ValueError('광각·로그와 일반 전방의 원본 구간 불일치')
            else:
                progress(f'일반 전방 · 회전 구간 {i}/{len(targets)} 저장 중')
                _receive(ch,folder,name,wide,log,source,check)
                state='보관'
                counts['new']+=1
        except (ConnectionError,TimeoutError,archive.Stop):
            raise
        except (OSError,ValueError,TypeError) as exc:
            state='확인 필요'
            error=str(exc)[:150]
        counts[state]+=1
        detail[name]=dict(turns=targets[name],state=state,error=error)
    summary=(f"일반 전방 · 수동 회전 {turns}건 · {counts['보관']}/{len(targets)}구간 보관"
             f" · 미수신 {counts['미수신']} · 확인 필요 {counts['확인 필요']}")
    result=dict(turns=turns,selected=len(targets),saved=counts['보관'],new=counts['new'],
                missing=counts['미수신'],failed=counts['확인 필요'],summary=summary)
    path=_plain(folder/STATUS)
    # Only the selected subset is indexed. Unselected archive files are retained.
    doc=dict(before_s=BEFORE,after_s=AFTER,records=detail,route_errors=memo['route_errors'],summary=summary)
    if auto.read_json(path)!=doc:
        auto.write_json(path,doc)
    return result
