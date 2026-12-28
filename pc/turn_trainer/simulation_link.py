"""Turn Lab and MetaDrive share immutable PC results. No network or vehicle interface."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile

import turn_models as tm

RESULT = re.compile(r'20\d{6}-\d{6}-\d{6}')
SHA = re.compile('[0-9a-f]{64}')
SIDES = ('좌회전','우회전')
REPORT = '시뮬레이션.html'
SETTINGS = '시뮬레이션설정.json'
INDEX = '실측가상비교'
ONNX = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
DEFAULT = 18
FOLD_LAYOUT = 'folds-2'


def plain(path):
    path = Path(path)
    if path.is_symlink() or path.is_junction() or path.resolve()!=path.absolute():
        raise ValueError('연결된 경로 대신 원본 폴더를 사용하세요.')
    return path


def doc(path,limit=4<<20):
    if not plain(path).is_file() or path.stat().st_size>limit:
        raise ValueError(f'{path.name} 파일을 확인하세요.')
    data=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(data,dict):
        raise ValueError('비교 기록 형식 오류')
    return data


def sha(path):
    with plain(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def checked(path,item):
    size=item.get('bytes')
    digest=item.get('sha256','')
    if (type(size)!=int or not 0<size<32<<20 or not isinstance(digest,str)
            or not SHA.fullmatch(digest) or plain(path).stat().st_size!=size or sha(path)!=digest):
        raise ValueError(f'{path.name} 모델과 완료 기록이 다릅니다.')
    return digest


def comparison_path(session,root):
    # Never overwrite legacy measurements when only validation inputs change.
    tag=session.weights.get('v5',{}).get('balance',{})
    if 'layout' not in tag:
        return plain(root)
    if tag.get('layout')!=FOLD_LAYOUT:
        raise ValueError('지원하지 않는 분리 검증 기록입니다.')
    return plain(root/FOLD_LAYOUT)


@dataclass(frozen=True)
class Source:
    folder: Path
    info: dict
    kind: str
    parent: str
    weights: dict
    alternate: bool=False

    @property
    def sim_folder(self):
        if self.alternate:
            return plain(self.root/'결합경로입력'/self.folder.name/self.parent/'학습결과'/self.folder.name)
        return self.folder

    @property
    def motion_folder(self):
        return plain(self.sim_folder.parent.parent/'경로재학습'/self.folder.name/self.parent)

    @property
    def root(self):
        return self.folder.parent.parent

    @property
    def output(self):
        # Keep the previous v5's reports and resume cache intact on activation.
        version=self.motion if self.weights.get('v5',{}).get('balance') else self.parent
        return comparison_path(self,self.root/INDEX/self.folder.name/version)

    @property
    def motion(self):
        return self.weights.get('v5',{}).get('sha256','')


def source(folder):
    folder=plain(folder)
    if not RESULT.fullmatch(folder.name) or folder.parent.name!='학습결과':
        raise ValueError('완료된 자동 학습 회차를 선택하세요.')
    s=doc(folder/'summary.json',128<<20)
    if (s.get('automatic') is not True or s.get('assist')!=0 or s.get('manual') is not True
            or s.get('routes',0)<2 or not s.get('folds') or not s.get('samples')
            or not s.get('turns') or any(r.get('frames') and r.get('mode')!='조향 보조 꺼짐'
                                         for r in s.get('records',[]))):
        raise ValueError('서로 다른 수동 주행 2회 이상으로 자동 학습한 결과가 필요합니다.')
    weights={}
    def parent(key,base,mapping,files):
        item=mapping.get(tm.FUSION,{})
        if item.get('file')!=files[tm.FUSION]:
            raise ValueError('결합 모델 완료 기록이 필요합니다.')
        checked(base/item['file'],item)
        weights[key]=item
    parent('base',folder,s['models'],tm.FILES)
    kind='base'
    alternate=False
    file=plain(folder/'AI분석'/'analysis.json')
    if file.exists():
        study=doc(file,32<<20)
        if (study.get('automatic') is not True or study.get('source_version')!=s['version']
                or study.get('turns')!=s['turns'] or study.get('candidate') not in (*tm.NAMES,None)
                or study.get('assist')!=0):
            raise ValueError('같은 회차의 결합 모델 AI 분석이 필요합니다.')
        if study.get('candidate')==tm.FUSION:
            parent('candidate',file.parent,study['weights'],tm.CANDIDATES)
            kind='candidate'
        elif study.get('candidate') in tm.NAMES:
            alternate=True
    digest=weights[kind]['sha256']
    session=Source(folder,s,kind,digest,weights,alternate)
    root=session.motion_folder
    for key,name,fmt in (('v4','current.json',4),('v5','current-v5.json',5)):
        pointer=plain(root/name)
        if not pointer.exists():
            continue
        rec=doc(pointer)
        code=rec.get('sha256','')
        if (rec.get('format')!=fmt or rec.get('result')!=folder.name
                or rec.get('parent_sha256')!=digest or rec.get('manual')!=s['samples']
                or rec.get('turns')!=s['turns'] or not isinstance(code,str)
                or not SHA.fullmatch(code) or type(rec.get('views'))!=int or rec['views']<1):
            raise ValueError(f'{key} 경로 모델이 이 학습 회차와 일치하지 않습니다.')
        if 'balance' in rec:
            tag=rec['balance']
            if (fmt!=5 or not isinstance(tag,dict) or tag.get('layout',FOLD_LAYOUT)!=FOLD_LAYOUT
                    or not isinstance(tag.get('previous'),str)
                    or not SHA.fullmatch(tag['previous']) or tag['previous']==code
                    or tag.get('courses')!=1200 or type(tag.get('frames'))!=int or tag['frames']<=0):
                raise ValueError('v5 추가 학습 기록이 잘못됐습니다.')
        checked(root/('fusion_path_'+code+'.npz'),rec)
        weights[key]=rec
    return session


def simulation_source(session,check=lambda:None):
    """v1.3 retrains only its preferred model. Retain the actual AI ranking.

    When a different architecture wins, use an explicitly separate immutable
    input tree with the original fusion network, no substitute analysis.json
    and the exact cache files named in the original completion receipt.
    """
    if not session.alternate:
        return session
    folder=session.sim_folder
    destination=folder.parent.parent
    name=tm.FILES[tm.FUSION]
    files=[(session.folder/name,Path('학습결과')/folder.name/name,session.parent),
           (session.folder/'summary.json',Path('학습결과')/folder.name/'summary.json',
            sha(session.folder/'summary.json'))]
    for r in session.info['records']:
        if not r.get('frames'):
            continue
        stem,digest=r['source']
        if not (SHA.fullmatch(stem) and SHA.fullmatch(digest)):
            raise ValueError('잘못된 주행 자료 이름 또는 해시')
        rel=Path('학습자료')/(stem+'.npz')
        files.append((session.root/rel,rel,digest))
    if not destination.exists():
        plain(destination.parent).mkdir(exist_ok=True,parents=True)
        with tempfile.TemporaryDirectory(prefix='.fusion-',dir=destination.parent) as t:
            draft=Path(t)/'input'
            for src,rel,h in files:
                check()
                if sha(src)!=h:
                    raise ValueError('수동 회전 캐시 해시 불일치')
                f=draft/rel
                f.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(src,f)
                if sha(f)!=h:
                    raise ValueError('결합 모델 입력 복사 검증 실패')
            try:
                os.rename(draft,destination)
            except FileExistsError:
                pass
    for _,rel,h in files:
        check()
        if sha(destination/rel)!=h:
            raise ValueError('분리된 시뮬레이터 입력 자료가 변경되었습니다.')
    if plain(folder/'AI분석').exists():
        raise ValueError('경로 전용 입력에는 별도 AI 분석을 넣을 수 없습니다.')
    other=source(folder)
    if (other.kind!='base' or other.parent!=session.parent or other.motion!=session.motion
            or other.info['samples']!=session.info['samples']):
        raise ValueError('결합 모델 전용 회차 불일치')
    return other


def simulator(home):
    # Never execute a path read from a training result, a report or a job message.
    return plain(home.parent/'K5-MetaDrive')


def installed(sim):
    exe=plain(sim/'K5MetaDrive.exe')
    guide=plain(sim/'사용방법.md')
    if not exe.is_file() or not guide.is_file():
        raise ValueError('학습기 옆 K5-MetaDrive 폴더에 시뮬레이터 1.3 이상이 필요합니다.')
    entries={}
    for row in plain(sim/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        h,sep,path=row.partition('  ')
        if not sep or not SHA.fullmatch(h) or path in entries:
            raise ValueError('시뮬레이터 설치 확인표 형식 오류')
        entries[path]=h
    if (entries.get(exe.name)!=sha(exe) or entries.get(guide.name)!=sha(guide)
            or entries.get('models/driving_supercombo.onnx')!=ONNX
            or sha(sim/'models/driving_supercombo.onnx')!=ONNX):
        raise ValueError('시뮬레이터 설치 파일 또는 콤마 모델 해시 불일치')
    version=re.search(r'\b(\d+)\.(\d+)\.(\d+)\b',guide.read_text(encoding='utf-8-sig').splitlines()[0])
    if not version or tuple(map(int,version.groups()))<(1,3,0):
        raise ValueError('새 경로 비교에는 시뮬레이터 1.3 이상이 필요합니다. 기존 결과는 볼 수 있습니다.')
    return exe


def _metric(x):
    return type(x) in (float,int) and math.isfinite(x) and 0<=x<10000


def _check_run(session,directory):
    q=doc(directory/'summary.json',1<<20)
    m=q['meta']
    if m.get('result')!=session.folder.name:
        return
    code=m.get('learned_sha256')
    kinds=[kind for kind,item in session.weights.items() if code==item['sha256']]
    if not kinds:
        return
    kind=kinds[-1]
    path=kind in ('v4','v5')
    info=session.info
    rev=m.get('version')
    if (not isinstance(rev,str) or not re.fullmatch(r'\d+\.\d+\.\d+',rev)
            or (kind=='v5' and tuple(map(int,rev.split('.')))<(1,3,0))
            or type(m.get('paired',False))!=bool or not isinstance(m.get('handoff'),str)):
        return
    if (m.get('turnlab')!=info['version'] or m.get('samples')!=info['samples']
            or m.get('turns')!=info['turns'] or m.get('comma_sha256')!=ONNX
            or m.get('loop') is not True or m.get('fps')!=20
            or m.get('retrained',False)!=path or not _metric(m.get('kph')) or m['kph']<=0):
        return
    if path and (m.get('controller')!='raw_1s' or m.get('parent_sha256')!=session.parent
                 or m.get('motion',False)!=(kind=='v5') or m.get('views')!=session.weights[kind]['views']):
        return
    if not path and m.get('controller','raw_and_camera')!='raw_and_camera':
        return
    runs=q['runs']
    if not runs or set(runs)-set(SIDES):
        return
    metrics={}
    for side,run in runs.items():
        if not isinstance(run,dict) or not isinstance(run.get('shared'),dict):
            raise ValueError('시뮬레이션 기준 경로 누락')
        current={}
        for key in (('comma','before','learned') if path else ('comma','learned','tracked')):
            entry=run[key]
            if (not _metric(entry['maximum']) or not _metric(entry['outside'])
                    or not isinstance(entry['result'],str)):
                raise ValueError('시뮬레이션 주행 요약 형식 오류')
            current[key]={k:entry[k] for k in ('maximum','outside','result')}
        radius=q.get('roads',{}).get(side,{}).get('radius')
        metrics[side]=dict(scores=current,radius=radius if _metric(radius) else None,
                          valid=(run['shared'].get('valid') if type(run['shared'].get('valid'))==bool else None))
    replay=plain(directory/REPORT)
    if not replay.is_file() or replay.stat().st_size==0:
        return
    return dict(kind=kind,code=code,version=m['version'],id=directory.name,
                kph=m['kph'],layout=m.get('layout','standard'),handoff=m['handoff'],
                paired=m.get('paired',False) is True,controller=m.get('controller','raw_and_camera'),
                url=replay.as_uri(),runs=metrics)


def reports(session,sim):
    root=plain(sim/'시뮬레이션결과')
    items=[]
    # Do not follow directory links, unfinished jobs or unrelated model files.
    if root.is_dir():
        for here,dirs,files in os.walk(root):
            directory=Path(here)
            dirs[:]=[d for d in dirs if not d.startswith('.') and not (directory/d).is_symlink()
                     and not (directory/d).is_junction()]
            if not RESULT.fullmatch(directory.name) or 'summary.json' not in files:
                continue
            dirs.clear()
            try:
                item=_check_run(session,directory)
            except (OSError,KeyError,TypeError,ValueError,AttributeError,OverflowError):
                continue
            if item:
                items.append(item)
    return sorted(items,key=lambda r:r['id'],reverse=True)


def standard(items):
    return next((r for r in items if r['kind']=='v5' and r['kph']==DEFAULT and not r['paired']
                 and r['layout']=='auto' and r['handoff']=='교차로 2 m 전'
                 and set(r['runs'])==set(SIDES) and all(v['valid'] for v in r['runs'].values())),None)
