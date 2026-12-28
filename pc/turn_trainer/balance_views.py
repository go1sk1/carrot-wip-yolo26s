"""Fixed auxiliary views for v5 validation. No user images or fitted parameters.

The runtime reads the frozen synthetic features only. The developer exporter
requires the same separate MetaDrive environment as turn_sim/training_views.
"""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np

REV='metadrive-19-v1'
CORNERS=(8.,9.25,10.75,12.,14.5,17.5,21.,23.,27.,30.5,35.,38.5,42.,49.,58.,63.,68.,76.,85.)
SPEEDS=(10.,13.,16.,19.,22.,25.,28.,32.,36.,39.,43.,47.,51.,55.,59.,62.)
PER_SIDE=900
SIZE=2*PER_SIDE*len(CORNERS)
ENGINE='2716f55a9c7b928ce957a497a15c2c19840c08bc'
# Two immutable NumPy files, under 32 MiB per file. No pickle, model or RGB.
PACKS=(
    ('junctions-01-10.npz',10,28554316,'4fd3c05d3567b38b49b4d80d0727cfadc31435f8b3806768fae34c6f155d11b7'),
    ('junctions-11-19.npz',9,25733621,'74ca5e9499c2f433022e557af4a48c967bd825c0502ed23a6d7365125eb87bf3'),
)
FIELDS={'x':((408,),'<f4'),'turn_context':((5,),'<f8'),'y':((6,2),'<f8')}


def provenance():
    return dict(method=REV,frames=SIZE,intersections=len(CORNERS),per_side=PER_SIDE,
                engine=ENGINE,packs={name:sha for name,_,_,sha in PACKS})


def check_recipe(record):
    """Do not silently compare a new simulator recipe to the fixed v1.3 basis."""
    if (record.get('views')!=SIZE or tuple(record.get('corners') or ())!=CORNERS
            or tuple(record.get('speeds') or ())!=SPEEDS or record.get('epochs')!=115):
        raise ValueError('원본 v5의 학습 조건과 19개 교차로의 분리 검증 기준이 다릅니다.')


def _validate(data,n):
    if set(data)!=set(FIELDS):
        raise ValueError('교차로 검증 자료 항목을 확인하세요.')
    for key,(shape,kind) in FIELDS.items():
        a=data[key]
        if a.dtype!=np.dtype(kind) or a.shape!=(n,*shape) or not np.isfinite(a).all():
            raise ValueError('교차로 검증 자료의 형식 또는 길이가 다릅니다.')


def _read(folder,item):
    name,n,size,digest=item
    source=folder/name
    if (not source.is_file() or source.is_symlink() or source.resolve()!=source.absolute()
            or size>32<<20 or source.stat().st_size!=size):
        raise ValueError('19개 교차로 검증 파일을 확인하세요.')
    raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('교차로 검증 파일의 해시가 다릅니다.')
    with np.load(BytesIO(raw),allow_pickle=False) as saved:
        values={name:saved[name] for name in saved.files}
    _validate(values,n*2*PER_SIDE)
    return values


def load(check=lambda:None,folder=None):
    base=Path(__file__).with_name('simulation_assets') if folder is None else Path(folder)
    parts=[]
    for item in PACKS:
        check()
        parts.append(_read(base,item))
    out={k:np.concatenate([p[k] for p in parts]) for k in FIELDS}
    _validate(out,SIZE)
    for value in out.values():
        value.flags.writeable=False
    return out
