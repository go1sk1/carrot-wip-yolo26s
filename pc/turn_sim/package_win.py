"""Produce standalone Windows and source ZIPs from clean, separated inputs."""
from __future__ import annotations
import argparse
from pathlib import Path
import hashlib
import zipfile
from sim_models import COMMA_SHA, ONNX
from simulation import VERSION

ROOT = Path(__file__).resolve().parent
TRAINER = ('cnn_gru.py','turn_compute.py','gpu_conv.py','turn_models.py','turn_scene.py',
           'turn_memory.py','trajectory.py','turn_path.py','turn_motion.py','road_metrics.py')
SOURCES = ('README.md','build.py','turn_sim.py','sim_models.py','sim_world.py','simulation.py','live_view.py','turn_feedback.py',
           'test_turn_sim.py','test_motion.py','package_win.py','requirements.txt','replay.html','training_views.py','retrain.py',
           'export_runtime.py','turn_observer.py','review_paths.py','review_paths.html')
NAME = f'K5-MetaDrive-{VERSION}'


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def package(out):
    dist = ROOT/'dist/K5MetaDrive'
    model = dist/'models'/ONNX
    if digest(model) != COMMA_SHA:
        raise ValueError('콤마 모델 해시 확인 필요')
    if (dist/'_internal/replay.html').read_bytes() != (ROOT/'replay.html').read_bytes():
        raise ValueError('화면 파일과 빌드가 다릅니다.')
    out.mkdir(parents=True,exist_ok=True)
    files = [dist/'K5MetaDrive.exe',model]
    for f in ('_internal','licenses'):
        files.extend(p for p in sorted((dist/f).rglob('*')) if p.is_file())
    binary,source = [out/(NAME+'-'+suffix+'.zip') for suffix in ('win64','source')]
    manifest = []
    with zipfile.ZipFile(binary,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files+[ROOT/'README.md']:
            if p==ROOT/'README.md':
                name = '사용방법.md'
            else:
                name = p.relative_to(dist).as_posix()
                if (not p.resolve().is_relative_to(dist) or p.is_symlink() or
                        (p!=model and p.suffix.lower() in ('.onnx','.npz','.mp4','.hevc','.key','.csv',
                                                          '.html','.log','.zst','.ytr','.zip')) and
                        name not in ('_internal/base_library.zip','_internal/replay.html')):
                    raise ValueError(name)
            z.write(p,'K5-MetaDrive/'+name)
            manifest.append(digest(p)+'  '+name)
        z.writestr('K5-MetaDrive/SHA256SUMS.txt','\n'.join(manifest)+'\n')
    with zipfile.ZipFile(source,'x',zipfile.ZIP_DEFLATED) as z:
        for p in [ROOT/x for x in SOURCES] + [ROOT.parent/'turn_trainer'/x for x in TRAINER]:
            z.write(p,'pc/'+p.relative_to(ROOT.parent).as_posix())
        z.write(dist/'licenses/openpilot.txt','licenses/openpilot.txt')
    (out/'SHA256SUMS.txt').write_text(''.join(digest(p)+'  '+p.name+'\n' for p in (binary,source)),encoding='utf8')
    for p in (source,binary):
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:
                raise ValueError(p)
        print(p.name,p.stat().st_size,digest(p))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    package(parser.parse_args().output.resolve())
