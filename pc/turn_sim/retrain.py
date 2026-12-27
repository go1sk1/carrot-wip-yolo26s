"""Local retraining. A new weight file is discoverable only after round-trip validation."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile
import os

import numpy as np

from sim_models import choices, json_file, path_store, tm
import turn_path
import turn_motion
import training_views


def retrain(parent, progress=lambda f,s:None, check=lambda:None, generate=training_views.generate):
    if parent.key=='path' or parent.name!=tm.FUSION:
        raise ValueError('수동 회전 결합 모델의 원본을 선택하세요.')
    progress(0.,'완료된 수동 주행 자료와 원본 가중치 확인')
    base = parent.load()
    real = turn_path.manual_examples(parent.folder,json_file(parent.folder/'summary.json'),supervised=True)
    progress(.01,'실제 주행을 나누어 진행 방향과 이동 거리 학습')
    motion = turn_motion.train(real,check)
    check()
    views = generate(progress=lambda f,s:progress(.02+.74*f,s),check=check)
    def notify(f):
        progress(.76+.22*f,'경로 신경망 학습  ·  %.0f%%'%(100*f))
    head = turn_path.train(base,real,views,check,notify)
    check()
    net = dict(base,path=head,motion=motion)
    path = path_store(parent)
    if path.resolve()!=path.absolute():
        raise ValueError('외부에 연결된 경로 재학습 저장소입니다.')
    path.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=path,prefix='.fit-') as tmp:
        target = Path(tmp)/'model.npz'
        tm.save(tm.FUSION,target,net)
        restored = tm.load(tm.FUSION,target)
        for features in (tm.inputs(real,slice(None)),real):
            for expected,actual in zip(tm.predict(tm.FUSION,net,features),tm.predict(tm.FUSION,restored,features)):
                np.testing.assert_allclose(expected,actual,rtol=1.e-6,atol=1.e-7)
        sha = hashlib.sha256(target.read_bytes()).hexdigest()
        record = dict(format=tm.MOTION_PATH,parent_sha256=parent.digest,result=parent.folder.name,
                      sha256=sha,bytes=target.stat().st_size,turns=parent.turns,manual=len(real['x']),
                      paired=int(np.isfinite(real['paired']).all(axis=(1,2)).sum()),
                      drives=len(np.unique(real['route'])),proposal=turn_motion.PROPOSAL,
                      views=len(views['x']),epochs=turn_path.EPOCHS,created=datetime.now().isoformat(),
                      corners=training_views.CORNERS,speeds=training_views.SPEEDS)
        if hashlib.sha256(parent.file.read_bytes()).hexdigest()!=parent.digest:
            raise ValueError('재학습 도중 원본이 변경됐습니다.')
        check()
        final = path/('fusion_path_'+sha+'.npz')
        if not final.exists():
            target.rename(final)
        if hashlib.sha256(final.read_bytes()).hexdigest()!=sha:
            raise ValueError('재학습 가중치 검증 실패')
        manifest = Path(tmp)/'ready.json'
        manifest.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8')
        os.replace(manifest,path/'current-v5.json')
    trained = choices(parent.folder)[0]
    if trained.key!='path' or trained.digest!=sha:
        raise ValueError('새로 저장한 경로 모델을 다시 확인하세요.')
    progress(1.,'경로 재학습 완료')
    return trained
