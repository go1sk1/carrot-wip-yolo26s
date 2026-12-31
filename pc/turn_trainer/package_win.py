"""Build the allowlisted PC package without user data or personal models."""
from pathlib import Path
from importlib.metadata import distribution
import hashlib
import sys
import zipfile
from pipeline import VERSION
import guide_inference as vision
import balance_views
import k5_mpc

root = Path(__file__).resolve().parent
dist = root/'dist'/'K5TurnLab'
target = Path(sys.argv[1]) if len(sys.argv)>1 else root/'dist'
target.mkdir(exist_ok=True, parents=True)
output = target/f'K5-TurnLab-{VERSION}-win64.zip'
files = [dist/'K5TurnLab.exe']+[p for p in sorted((dist/'_internal').rglob('*')) if p.is_file()]
docs={'사용방법.txt':(root/'guide.txt').read_bytes(),
      'licenses/k5-control/NOTICE.txt':(root/'K5_NOTICES.txt').read_bytes()}
for package in ('acados','blasfeo','hpipm'):
    name='LICENSE.'+package
    docs['licenses/k5-control/'+name]=(root/'native_lateral'/name).read_bytes()
dll=dist/'_internal'/'native_lateral'/'K5Lateral.dll'
if dll not in files or dll.is_symlink() or hashlib.sha256(dll.read_bytes()).hexdigest()!=k5_mpc.SHA256:
    raise ValueError('검증된 Windows K5 경로 계산기가 필요합니다.')
for path in [Path(sys.base_prefix)/'LICENSE.txt',Path(sys.base_prefix)/'tcl'/'tk8.6'/'license.terms']:
    if path.is_file():
        docs['licenses/python/'+path.name]=path.read_bytes()
for key in ('numpy','av','pillow','pycapnp','pyinstaller','markupsafe','jinja2','pyopencl','pytools','platformdirs','typing_extensions','onnxruntime','msvc-runtime','protobuf','flatbuffers'):
    pkg=distribution(key)
    for file in pkg.files:
        if ('licenses' in file.parts and 'numpy'!=key) or (key=='onnxruntime' and file.name in ('LICENSE','ThirdPartyNotices.txt')):
            docs['licenses/'+key+'/'+file.name]=pkg.locate_file(file).read_bytes()
# PyOpenCL's license file also contains the Apache-2.0 text for the ICD loader.
docs['licenses/siphash24/NOTICE.txt']=distribution('siphash24').read_text('METADATA').encode('utf8')
docs['licenses/siphash24/LICENSE.APACHE']=next(
    distribution('packaging').locate_file(f).read_bytes() for f in distribution('packaging').files
    if f.name=='LICENSE.APACHE')
docs['licenses/SOURCES.txt']=b"""K5 Turn Lab PC
https://github.com/go1sk1/carrot-wip-yolo26s/tree/k5-turnlab-pc/pc/turn_trainer
Python https://www.python.org/
NumPy https://numpy.org/
PyOpenCL https://github.com/inducer/pyopencl
pytools https://github.com/inducer/pytools
platformdirs https://github.com/tox-dev/platformdirs
typing_extensions https://github.com/python/typing_extensions
siphash24 https://github.com/dnicolodi/python-siphash24
PyAV https://github.com/PyAV-Org/PyAV
FFmpeg https://ffmpeg.org/   PyAV binary builds https://github.com/PyAV-Org/pyav-ffmpeg
Pillow https://github.com/python-pillow/Pillow
pycapnp https://github.com/capnproto/pycapnp
Cap'n Proto https://github.com/capnproto/capnproto
K5 offline lateral planning (pinned revisions and build instructions in native_lateral/)
https://github.com/acados/acados
https://github.com/giaf/hpipm
https://github.com/giaf/blasfeo
Openpilot wire field definitions https://github.com/commaai/openpilot
Car data fields https://github.com/commaai/opendbc
PyInstaller https://pyinstaller.org/
ONNX Runtime https://onnxruntime.ai/
MSVC runtime https://pypi.org/project/msvc-runtime/
Synthetic intersection features from the local turn_sim generator with MetaDrive
https://github.com/commaai/metadrive/tree/2716f55a9c7b928ce957a497a15c2c19840c08bc
Ultralytics YOLO26s is supplied separately by the user. https://github.com/ultralytics/ultralytics
"""
synthetic=dist/'_internal'/'simulation_assets'/vision.FILE
for needed in ('K5LoopWorker.exe','loop_report.html'):
    p=dist/'_internal'/needed
    if p not in files or p.is_symlink() or not p.stat().st_size:
        raise ValueError('독립 학습 실행 파일과 보고서가 필요합니다.')
if (synthetic not in files or synthetic.is_symlink() or synthetic.stat().st_size!=vision.BYTES
        or hashlib.sha256(synthetic.read_bytes()).hexdigest()!=vision.SHA256):
    raise ValueError('검증한 가상 도로 전용 CNN을 확인하세요.')
public_features={synthetic.parent/name for name,_,_,_ in balance_views.PACKS}
balance_views.load(folder=synthetic.parent)
if not public_features.issubset(files):
    raise ValueError('19개 교차로 합성 입력 파일이 없습니다.')
hashes=[]
with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    def write(name,data):
        z.writestr('K5-TurnLab/'+name,data)
        hashes.append(hashlib.sha256(data).hexdigest()+'  '+name)
    for p in files:
        if p.is_symlink() or (p!=synthetic and p not in public_features and p.suffix.lower() in ('.onnx','.npz','.hevc','.zst','.ytr','.key','.log','.csv','.sqlite3','.sqlite3-shm','.sqlite3-wal','.zip') and
                             p.relative_to(dist).as_posix() != '_internal/base_library.zip'):
            raise ValueError(p)
        write(p.relative_to(dist).as_posix(),p.read_bytes())
    for name,data in docs.items():
        write(name,data)
    z.writestr('K5-TurnLab/SHA256SUMS.txt','\n'.join(hashes)+'\n')
print(output,output.stat().st_size,hashlib.sha256(output.read_bytes()).hexdigest())
