"""Read committed PC training records without ever locking out a writer."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import time

import loop_data as data
import loop_store as store
import simulation_link as link

REPORT='무한학습현황.html'


def local(ts):
    return datetime.fromtimestamp(ts).strftime('%m/%d %H:%M')


def hours(db,state,now,limit=24):
    """Exact hour buckets anchored to training start. Only whole, committed rounds count."""
    origin=state['start']
    end=max(0,int((now-origin)//3600))
    start=max(0,end-limit+1)
    bins={}
    for num in range(start,end+1):
        t=origin+num*3600.
        bins[num]=dict(num=num+1,start=t,label=local(t),end=local(min(t+3600.,now)),
                       turns=0,frames=0,retry=0,teacher=0,steps=0,proposals=0,checks=0,passed=0,exam=0,
                       old=0,new=0,wins=0,losses=0,active=num==end)
    for t,kind,detail in db.execute('SELECT t,kind,detail FROM log WHERE t>=? AND t<=? ORDER BY id',
                                      (origin+3600*start,now)):
        rec=bins[int((t-origin)//3600)]
        d=json.loads(detail)
        if kind=='train':
            rec['turns']+=d['n']
            rec['frames']+=d['observed']
            rec['retry']+=d['retry']
            rec['teacher']+=d['interventions']
            rec['steps']+=1
        if kind=='select':
            rec['proposals']+=1
            rec['checks']+=d['new']['n']
            rec['passed']+=int(d['accepted'])
        if kind=='audit':
            rec['exam']+=d['new']['n']
            rec['old']+=d['old']['success']
            rec['new']+=d['new']['success']
            rec['wins']+=d['wins']
            rec['losses']+=d['losses']
    return list(bins.values())


def snapshot(root,now=None,limit=24):
    now=time.time() if now is None else now
    pulse=link.doc(root/'상태.json') if (root/'상태.json').exists() else {}
    db=store.read_only(root)
    try:
        db.execute('BEGIN')
        row=db.execute('SELECT meta FROM live').fetchone()
        if row is None:
            raise ValueError('아직 저장된 학습 회차가 없습니다.')
        st=json.loads(row[0])
        stats=hours(db,st,max(now,st['committed']+.01),limit)
        audit=[]
        for t,s in db.execute("SELECT t,detail FROM log WHERE kind='audit' ORDER BY id DESC LIMIT 48"):
            d=json.loads(s)
            audit.append({k:v for k,v in d.items() if k not in ('base','test')})
        log=[]
        for t,s in db.execute("SELECT t,detail FROM log WHERE kind='select' ORDER BY id DESC LIMIT 30"):
            d=json.loads(s)
            log.append({k:v for k,v in d.items() if k not in ('base','test')})
    finally:
        db.close()
    record=steering_trace=None
    trace_file=root/'주행비교.json'
    if trace_file.exists():
        value=link.doc(trace_file)
        if value.get('audit')==st['audit']:
            record=value.get('trace')
            if st['audit'] and st['audit'].get('steering'):
                steering_trace=value.get('steering_trace')
    return dict(now=now,clock=local(now),start=local(st['start']),time=local(st['committed']),
                status=pulse.get('phase','준비 중'),state=st,hours=stats,audits=audit,selections=log,trace=record,
                steering_trace=steering_trace)


def render(root):
    snap=snapshot(root)
    template=Path(__file__).with_name('loop_report.html').read_text(encoding='utf-8')
    encoded=data.encode(snap).decode().replace('<',r'\u003c').replace('>',r'\u003e').replace('&',r'\u0026')
    out=link.plain(root/REPORT)
    data.atomic(out,template.replace('__TURNLAB_LOOP_DATA__',encoded).encode())
    return out
