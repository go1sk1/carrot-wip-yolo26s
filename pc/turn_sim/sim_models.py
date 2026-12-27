"""Two local predictors. Forward/right positions, radians and seconds in simulation time."""
from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

if not getattr(sys, 'frozen', False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'turn_trainer'))
    if os.name == 'nt':
        _runtime = os.add_dll_directory(str(Path(sys.executable).parent))

import trajectory as tr
import turn_memory
import turn_models as tm
import turn_scene
import cnn_gru

CARROT = 'a0d1a3666ffac3c489d9806e3a21072645575dac'
ENGINE = '2716f55a9c7b928ce957a497a15c2c19840c08bc'
COMMA_SHA = 'f73a9e535523d5e9acb9e642c64e33d631825dc8ba74123757d107cedd047bb5'
ONNX = 'driving_supercombo.onnx'
FPS = 20
T = 10. * (np.arange(33) / 32.)**2
X = 192. * (np.arange(33) / 32.)**2


def json_file(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def latest(home):
    """Only inspect the completed automatic training pointer. Never scan for a loose npz."""
    profile = home / '자동수집.json'
    store = Path(json_file(profile)['store']) if profile.is_file() else home
    if not (store / '학습상태.json').is_file() and (store / '자동수집').is_dir():
        store /= '자동수집'
    name = json_file(store / '학습상태.json')['result']
    if not re.fullmatch(r'\d{8}-\d{6}-\d{6}', name):
        raise ValueError('자동학습 완료 기록을 확인하세요.')
    return store / '학습결과' / name


@dataclass(frozen=True)
class Choice:
    folder: Path
    key: str
    name: str
    file: Path
    digest: str
    size: int
    status: str
    version: str
    turns: int
    samples: int
    parent_sha256: str = ''
    views: int = 0
    format: int = 0

    @property
    def label(self):
        if self.key=='path':
            return ('실주행 재학습 · 결합 (보정 없음)' if self.format==tm.MOTION_PATH
                    else '경로 재학습 · 결합 (보정 없음)')
        return ('AI 개선 후보' if self.key == 'candidate' else '기존 학습본') + ' · ' + self.name

    def load(self):
        if not 0 < self.size < 32 << 20 or self.file.stat().st_size != self.size:
            raise ValueError('자동학습 모델 크기가 기록과 다릅니다.')
        data = self.file.read_bytes()
        if hashlib.sha256(data).hexdigest() != self.digest:
            raise ValueError('자동학습 파일 해시 불일치. 완료된 결과를 다시 선택하세요.')
        # Load precisely the bytes whose digest was verified. No training or candidate search.
        model = tm.load(self.name, BytesIO(data))
        if self.key=='path' and 'path' not in model:
            raise ValueError('재학습 경로 가중치가 없습니다.')
        if self.key=='path' and (self.format==tm.MOTION_PATH)!=('motion' in model):
            raise ValueError('실주행 경로 가중치 버전이 다릅니다.')
        return model


def path_store(choice):
    return choice.folder.parent.parent/'경로재학습'/choice.folder.name/choice.digest


def choices(folder):
    summary = json_file(folder / 'summary.json')
    if summary.get('automatic') is not True or summary.get('assist') != 0:
        raise ValueError('수동 회전으로 자동학습을 완료한 결과 폴더를 선택하세요.')
    study = folder / 'AI분석' / 'analysis.json'
    info = json_file(study) if study.is_file() else {}
    options = []

    def add(kind, name, parent, entry, files):
        if name not in files or entry.get('file') != files[name]:
            raise ValueError('학습 모델과 완료 기록이 일치하지 않습니다.')
        path = parent / files[name]
        if path.resolve().parent != folder.resolve() / parent.relative_to(folder):
            raise ValueError('학습결과 외부로 연결된 파일입니다.')
        options.append(Choice(folder, kind, name, path, entry['sha256'], int(entry['bytes']),
                              info.get('status', 'AI 분석 전'), summary['version'],
                              int(summary['turns']), int(summary['samples'])))

    if (info.get('automatic') is True and info.get('source_version') == summary['version']
            and info.get('turns') == summary['turns'] and info.get('candidate') in tm.NAMES):
        name = info['candidate']
        add('candidate', name, study.parent, info['weights'][name], tm.CANDIDATES)
    # One trained model at a time. Never load all four learners to select one.
    base = summary['models']
    name = next(k for k in (tm.FUSION, tm.GRU, tm.VISION, tm.STATE) if k in base)
    add('base', name, folder, base[name], tm.FILES)
    parent = options[0]
    root = path_store(parent)
    record = root/'current-v5.json'
    fmt = tm.MOTION_PATH
    if not record.is_file():
        record = root/'current.json'
        fmt = tm.DIRECT_PATH
    if record.is_file() and parent.name==tm.FUSION:
        if record.resolve()!=record.absolute():
            raise ValueError('경로 재학습 기록이 외부에 연결되어 있습니다.')
        trained = json_file(record)
        sha = trained.get('sha256','')
        if (trained.get('parent_sha256')!=parent.digest or trained.get('result')!=folder.name
                or trained.get('format')!=fmt or not re.fullmatch('[0-9a-f]{64}',sha)):
            raise ValueError('경로 재학습 기록과 원본이 다릅니다.')
        path = root/('fusion_path_'+sha+'.npz')
        if path.resolve().parent!=root.resolve() or root.resolve()!=root.absolute():
            raise ValueError('경로 가중치가 외부에 연결되어 있습니다.')
        options.insert(0,Choice(folder,'path',tm.FUSION,path,sha,int(trained['bytes']),parent.status,
                                parent.version,parent.turns,parent.samples,parent.digest,int(trained['views']),fmt))
    return options


class Projection:
    """Level pinhole camera -> Carrot MED/SBIG plane -> 4 Y, U, V (BT.601)."""
    def __init__(self, width, height, wide):
        focal = width / (2 * np.tan(np.radians(60 if wide else 20)))
        f, cy = (455., 151.8) if wide else (910., 47.6)
        self.u = np.rint(width / 2 + (np.arange(512) - 256) * focal / f).astype(int).clip(0, width-1)
        self.v = np.rint(height / 2 + (np.arange(256) - cy) * focal / f).astype(int).clip(0, height-1)
        self.uv_x = 2*np.rint(width / 4 + (np.arange(256) - 128) * focal / f).astype(int).clip(0, width//2-1)
        self.uv_y = 2*np.rint(height / 4 + (np.arange(128) - cy/2) * focal / f).astype(int).clip(0, height//2-1)

    def pack(self, rgb):
        r,g,b = rgb[self.v[:, None], self.u].astype(np.int32).transpose(2,0,1)
        y = ((33*r + 65*g + 13*b + 64) >> 7) + 16
        # NV12 chroma is subsampled before warping, in the source pixel grid.
        i,j = self.uv_y[:,None],self.uv_x
        uv = rgb[i,j].astype(np.int32) + rgb[i+1,j] + rgb[i,j+1] + rgb[i+1,j+1]
        r,g,b = ((uv+2)>>2).transpose(2,0,1)
        u = (56*b - 37*g - 19*r + 0x8080) >> 8
        v = (56*r - 47*g - 9*b + 0x8080) >> 8
        return np.stack((y[::2,::2], y[1::2,::2], y[::2,1::2], y[1::2,1::2], u,v)).clip(0,255).astype('uint8')


def decode(raw):
    # Slices of the pinned graph. Never deserialize pickled ONNX metadata.
    if raw.shape != (2576,) or not np.isfinite(raw).all():
        raise ValueError('콤마 예측값이 올바르지 않습니다.')
    plan = raw[1576:2071].reshape(33,15)
    path = np.stack([np.interp(tr.TIMES, T, c-c[0]) for c in plan[:,:2].T], axis=1)

    def lines(start, end, n):
        mean, log_std = raw[start:end].reshape(2,n,33,2)
        return [SimpleNamespace(x=X, y=v[:,0]) for v in mean], np.exp(np.minimum(11.,log_std[:,0,0]))
    lanes, ls = lines(117,645,4)
    edges, es = lines(653,917,2)
    prob = 1. / (1. + np.exp(np.clip(-raw[646:653:2],-60,60)))
    scene = turn_scene.geometry(SimpleNamespace(laneLines=lanes, laneLineStds=ls, laneLineProbs=prob,
                                                roadEdges=edges, roadEdgeStds=es))
    return path, scene


class Comma:
    def __init__(self, model, size):
        import onnxruntime as ort
        if model.stat().st_size != 60792584:
            raise ValueError('캐롯 콤마 모델 크기를 확인하세요.')
        data = model.read_bytes()
        if hashlib.sha256(data).hexdigest() != COMMA_SHA:
            raise ValueError('지정된 캐롯 콤마 모델의 SHA-256과 다릅니다.')
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        self.session = ort.InferenceSession(data, sess_options=options, providers=['CPUExecutionProvider'])
        self.cameras = [Projection(*size, wide) for wide in (False,True)]
        self.reset()

    def reset(self):
        self.images = deque([np.zeros((2,6,128,256),np.uint8)] * 4, maxlen=4)
        self.features = np.zeros((96,512),np.float16)
        self.desires = np.zeros((100,8),np.float16)
        self.previous = 0

    def run(self, road, wide, signal):
        now = np.stack([cam.pack(img) for cam,img in zip(self.cameras,(road,wide))])
        pair = np.concatenate((self.images[0], now),axis=1)
        self.images.append(now)
        self.desires[:-1] = self.desires[1:]
        self.desires[-1] = 0.
        if signal and signal != self.previous:
            self.desires[-1, 1 if signal > 0 else 2] = 1.
        self.previous = signal
        inputs = dict(img=pair[:1], big_img=pair[1:], features_buffer=self.features[::4][None],
                      desire_pulse=self.desires.reshape(1,25,4,8).max(2),
                      traffic_convention=np.array([[1.,0.]],np.float16),
                      action_t=np.array([[.275,.575]],np.float16))
        raw = self.session.run(['outputs'],inputs)[0][0].astype(float)
        path, scene = decode(raw)
        self.features[:-1] = self.features[1:]
        self.features[-1] = raw[1064:1576]
        return path, scene


class Learned:
    def __init__(self, choice):
        self.name = choice.name
        self.net = choice.load()
        self.reset()

    def reset(self):
        self.motion = deque(maxlen=310)
        self.frames = deque(maxlen=13)
        self.last_geometry = None
        self.last_features = None
        self.original = False

    def run(self, tick, wide, speed, yaw, wheel, signal, scene):
        # Simulator (left +) -> archived TurnLab input (right +). No map or future labels.
        t = tick / FPS
        self.motion.append([t,speed,-yaw,-wheel,-signal])
        past = self.last_geometry
        self.last_geometry = scene
        if len(self.motion) < 11:
            return None, None
        samples = np.asarray(self.motion)
        h = samples[[-11,-6,-1],1:5]
        rgb = np.asarray(Image.fromarray(wide).resize((320,200), Image.Resampling.BILINEAR))
        x = tr.features(rgb,h)
        f = dict(x=x[None],origin=tr.baseline(h)[None])
        if self.name == tm.GRU:
            self.frames.append((cnn_gru.image(rgb), x[:tr.N_STATE]))
            if len(self.frames) < 13:
                return None,None
            images, states = zip(*list(self.frames)[::4])
            f.update(images=np.stack(images)[None],states=np.stack(states)[None])
        if self.name == tm.FUSION:
            f['turn_context'] = turn_memory.context(samples,t)[None]
            # Previous synchronized perception only. Missing lines stay missing.
            a = np.clip(4. * np.diff(h[:,0]),-12.,12.)
            g = (*past,1./FPS) if past and past[2] > 0 else turn_scene.MISSING
            f['scene'] = np.array([[a[1],a[0],0.,*g]])
        net = self.net if not self.original else {k:v for k,v in self.net.items() if k not in ('path','motion')}
        # Expose only this exposure's causal inputs for optional paired PC replay.
        self.last_features = f
        path,wheel = tm.predict(self.name,net,f)
        return path[0], None if wheel is None else wheel[0]
