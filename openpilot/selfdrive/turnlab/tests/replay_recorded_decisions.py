"""Score frozen, locally held predictions after all causal decisions have been made."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from openpilot.selfdrive.turnlab import turn_observer as observer

INPUTS=('x','scene','turn_context','comma','new','joint','id','stamp_ns','model_ns','published_ns','hybrid','side','frame')


def decisions(data,min_evidence):
    voter=observer.Observer()
    previous=None
    result=[]
    for i,identity in enumerate(data['id']):
        if identity != previous:
            voter.reset()
        previous=identity
        stamp,model,published=[int(data[k][i]) for k in ('stamp_ns','model_ns','published_ns')]
        guide=data['scene'][i]
        match=bool(data['hybrid'][i]) and int(guide[6]) in (1,2,3) and 0 < guide[5] <= 1
        vote=voter.observe(stamp,model,published,published,data['x'][i],data['turn_context'][i],
                           data['comma'][i],data['new'][i],data['joint'][i],matched=match)
        span=max(0,stamp-voter.start) if voter.last==stamp else 0
        if vote['proposal'] and span < min_evidence:
            vote=dict(vote,proposal=0,reason='waiting')
        path,peak=observer.shadow_path(data['comma'][i],vote,int(data['x'][i,11]))
        result.append((vote,path,peak,span))
    return result


def evaluate(rows):
    inputs={key:rows[key] for key in INPUTS}
    for value in inputs.values():
        value.flags.writeable=False
    # The decision function never receives the later measured trajectory.
    original=decisions(inputs,90_000_000)
    linked=decisions(inputs,330_000_000)
    scores=[]
    for chosen in (original,linked):
        adverse=[]; evaluated=better=0
        for i,(vote,path,peak,span) in enumerate(chosen):
            if not vote['proposal']:
                continue
            side=int(rows['x'][i,11])
            d=vote['station']
            desired=observer.offset(rows['comma'][i],rows['y'][i],d,side)
            achieved=observer.offset(rows['comma'][i],path,d,side)
            if desired is None or achieved is None:
                continue
            error=abs(desired-achieved)-abs(desired)
            evaluated+=1
            better+=error < -1.e-6
            if error > 1.e-6:
                adverse.append(dict(turn=int(rows['id'][i]),frame=int(rows['frame'][i]),
                                    increase_m=float(error),span_ms=span/1.e6))
        scores.append(dict(evaluated=evaluated,better=int(better),adverse=adverse))
    unchanged=0
    for before,after in zip(original,linked):
        if after[0]['proposal']:
            assert after[0]['proposal']==before[0]['proposal']
            np.testing.assert_array_equal(after[1],before[1])
            assert after[2]==before[2]
            unchanged+=1
    return dict(frames=len(rows['id']),turns=len(np.unique(rows['id'])),
                original_fast=scores[0],linked=scores[1],unchanged_raw_proposals=unchanged)


def run(root):
    def load(name):
        with np.load(root/(name+'.npz'),allow_pickle=False) as file:
            return dict(file)
    tests={name:load('twin/all-'+name) for name in ('cd210','scarab','k-model')}
    manual=load('real'); manual.update(load('fullcv'))
    tests.update(manual=manual,dense=load('dense_metrics'),external_reference=load('external_metrics'))
    report=dict(mode='offline frozen predictions; no control, timing or real vehicle eligibility proof',
                observer_sha256=hashlib.sha256(Path(observer.__file__).read_bytes()).hexdigest(),
                minimum_evidence_ns=330_000_000,sets={})
    for name,rows in tests.items():
        report['sets'][name]=evaluate(rows)
    return report


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    result=run(args.root)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    for name,row in result['sets'].items():
        print(name,'frames',row['frames'],'original',row['original_fast']['evaluated'],
              'original_adverse',len(row['original_fast']['adverse']),'linked',row['linked']['evaluated'],
              'linked_adverse',len(row['linked']['adverse']),'unchanged',row['unchanged_raw_proposals'])
