"""Private CPU-only worker for the parked NV12 benchmark. No vehicle or control API."""
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import stat
import struct
import sys
import tempfile
import time
import urllib.request
import zipfile

MODEL = 'ba7d9c5ecd2762fd431c1bcb5cd3b024685b96a8b22248fc5979cc13f3eb07a5'
RUNTIME = '8f7d1fe034090a1e371b7f3ca9d3ccae2fabae8c1d8844fb7371d1ea38e8e8d2'
MODEL_URL = ('https://raw.githubusercontent.com/go1sk1/carrot-wip-yolo26s/jetson-updates/'
             'updates/models/' + MODEL + '.onnx')
WHEEL_URL = ('https://files.pythonhosted.org/packages/2e/4d/a382452b17cf70a2313153c520ea4c96ab670c996cb3a95cc5d5ac7bfdac/'
             'onnxruntime-1.23.2-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl')
ASSETS = ((MODEL, 9793771, MODEL_URL), (RUNTIME, 15219883, WHEEL_URL))
HEADER = struct.Struct('!IHH')
SIZES = ((672, 380), (642, 402))
META = {'names': {'0':'person', '1':'bicycle', '2':'car', '3':'motorcycle', '5':'bus', '7':'truck'},
        'classes':[0, 1, 2, 3, 5, 7], 'conf':.25}
RULES = {'vehicle_duplicate_filter':True, 'vehicle_duplicate_iou':.8}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def asset(directory, spec, *, fetch=False):
    """Neither names nor origins can come from the UI. Recheck before using cached bytes."""
    digest, size, url = spec
    path = directory / digest
    if path.exists():
        mode = path.lstat()
        require(stat.S_ISREG(mode.st_mode) and mode.st_uid == os.getuid(), '시험 파일 경로를 확인하세요.')
        if mode.st_size == size:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == digest:
                return data
    require(fetch, 'CPU 시험 파일 검증에 실패했습니다.')
    request = urllib.request.Request(url, headers={'Accept-Encoding':'identity'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=15) as stream:
        require(stream.geturl() == url and stream.status == 200, '시험 파일 주소를 확인하세요.')
        data = stream.read(size + 1)
    require(len(data) == size and hashlib.sha256(data).hexdigest() == digest, '시험 파일 무결성 오류')
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return data


def cache_directory(root):
    path = Path(root) / 'sessions' / 'cpu-yolo26n'
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o077,
            '시험 폴더 접근 권한을 확인하세요.')
    return path


def prepare_files(root):
    require(platform.machine() == 'aarch64' and sys.version_info[:2] == (3, 10),
            'Jetson ARM64, Python 3.10 환경이 필요합니다.')
    cache = cache_directory(root)
    for spec in ASSETS:
        asset(cache, spec, fetch=True)
    return cache


def runtime(target, wheel):
    with zipfile.ZipFile(io.BytesIO(wheel)) as archive:
        for file in archive.infolist():
            name = file.filename
            if not name.startswith('onnxruntime/') or file.is_dir():
                continue
            require((target/name).resolve().is_relative_to(target.resolve()), '잘못된 라이브러리 경로')
            archive.extract(file, target)
    sys.path.insert(0, str(target))
    import onnxruntime
    require(Path(onnxruntime.__file__).resolve().is_relative_to(target.resolve())
            and onnxruntime.__version__ == '1.23.2', 'CPU 실행 환경 불일치')
    return onnxruntime


class Detector:
    def __init__(self, ort, model):
        import cv2
        import numpy as np
        from tools.sidevision.core import Tracker
        require(hashlib.sha256(model).hexdigest() == MODEL, 'YOLO26n 모델 불일치')
        cv2.setNumThreads(1)
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 4
        opt.inter_op_num_threads = 1
        for key in ('intra', 'inter'):
            opt.add_session_config_entry('session.' + key + '_op.allow_spinning', '0')
        self.engine = ort.InferenceSession(model, opt, providers=['CPUExecutionProvider'])
        inputs = self.engine.get_inputs()
        require(self.engine.get_providers() == ['CPUExecutionProvider']
                and self.engine.get_session_options().intra_op_num_threads == 4 and len(inputs) == 1
                and inputs[0].name == 'images' and inputs[0].shape == [1, 3, 320, 512]
                and inputs[0].type == 'tensor(float)', 'CPU 입력 또는 실행 장치 불일치')
        self.tensor = np.empty((1, 3, 320, 512), np.float32)
        self.cache = {}
        self.tracker = Tracker()

    def run(self, pixels, w, h):
        import cv2
        import numpy as np
        from tools.sidevision.native_trt import prepare, decode
        from tools.sidevision.profile import filter_detections
        require((w, h) in SIZES and len(pixels) == w*h*3//2, 'NV12 영상 크기 오류')
        yuv = np.frombuffer(pixels, np.uint8).reshape(h*3//2, w)
        bgr = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_NV12)
        x, transform = prepare(bgr, (320, 512), out=self.tensor, padding_cache=self.cache)
        start = time.monotonic()
        rows = self.engine.run(None, {'images':x})[0]
        elapsed = (time.monotonic()-start)*1000
        det = filter_detections(decode(rows, transform, META), RULES)
        self.tracker.update(det, time.monotonic())
        # Only aggregate counts leave the process. Never send detections to the track bridge.
        return {'engine_ms':elapsed, 'objects':len(det),
                'vehicles':sum(v['class_id'] in (2,3,5,7) for v in det)}


def serve(model, ort, source, sink):
    detector = Detector(ort, model)
    for _ in range(4):
        detector.run(bytes(642*402*3//2), 642, 402)
    sink.write(b'READY\n')
    sink.flush()
    while True:
        header = source.read(HEADER.size)
        if not header:
            return
        seq, w, h = HEADER.unpack(header)
        require((w, h) in SIZES, 'unsupported source')
        result = detector.run(source.read(w*h*3//2), w, h)
        sink.write(json.dumps(dict(result, seq=seq), allow_nan=False).encode() + b'\n')
        sink.flush()


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    cache, target = map(Path, sys.argv[1:])
    os.nice(8)
    ort = runtime(target, asset(cache, ASSETS[1]))
    serve(asset(cache, ASSETS[0]), ort, sys.stdin.buffer, sys.stdout.buffer)
