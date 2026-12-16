"""Default YOLO26n CPU backend for the Jetson native-road camera pipeline."""
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import stat
import logging
import sys
import tempfile
import time
import urllib.request
import zipfile

from .live_protocol import ControlCadence, LEGACY_FPS
from .resident_inference import ResidentDetector

MODEL = 'ba7d9c5ecd2762fd431c1bcb5cd3b024685b96a8b22248fc5979cc13f3eb07a5'
RUNTIME = '8f7d1fe034090a1e371b7f3ca9d3ccae2fabae8c1d8844fb7371d1ea38e8e8d2'
MODEL_URL = ('https://raw.githubusercontent.com/go1sk1/carrot-wip-yolo26s/jetson-updates/'
             'updates/models/' + MODEL + '.onnx')
WHEEL_URL = ('https://files.pythonhosted.org/packages/2e/4d/a382452b17cf70a2313153c520ea4c96ab670c996cb3a95cc5d5ac7bfdac/'
             'onnxruntime-1.23.2-cp310-cp310-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl')
ASSETS = ((MODEL, 9793771, MODEL_URL), (RUNTIME, 15219883, WHEEL_URL))
TARGET = 12
META = {'names': {'0':'person', '1':'bicycle', '2':'car', '3':'motorcycle', '5':'bus', '7':'truck'},
        'classes':[0, 1, 2, 3, 5, 7], 'conf':.25}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def asset(directory, spec, *, fetch=False):
    """Neither names nor origins can come from the UI. Recheck before using cached bytes."""
    digest, size, url = spec
    path = directory / digest
    if path.exists():
        mode = path.lstat()
        require(stat.S_ISREG(mode.st_mode) and mode.st_uid == os.getuid(), 'CPU 파일 경로를 확인하세요.')
        if mode.st_size == size:
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() == digest:
                return data
    require(fetch, 'CPU 파일 검증에 실패했습니다.')
    request = urllib.request.Request(url, headers={'Accept-Encoding':'identity'})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=8) as stream:
        require(stream.geturl() == url and stream.status == 200, 'CPU 파일 주소를 확인하세요.')
        data = stream.read(size + 1)
    require(len(data) == size and hashlib.sha256(data).hexdigest() == digest, 'CPU 파일 무결성 오류')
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
            'CPU 폴더 접근 권한을 확인하세요.')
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


class CpuEngine:
    """Supply the existing detector's host tensor interface without any CUDA context."""
    graph_exec = None

    def __init__(self, ort, model):
        import cv2
        import numpy as np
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
        self.tensor = np.zeros((1, 3, 320, 512), np.float32)
        from .native_trt import decode
        for _ in range(3):
            out = self.run()['detections']
            decode(out, (1., 0, 0, 512, 320), META)

    def host_input(self, name):
        require(name == 'images', 'Unexpected CPU input')
        return self.tensor

    def run(self):
        return {'detections':self.engine.run(None, {'images':self.tensor})[0]}


class CpuCadence(ControlCadence):
    """Pace inference independently of the GPU slot plan and keep the peer's ceiling."""
    cpu = True

    def __init__(self):
        super().__init__()
        self.limit = TARGET
        self.reason = 'cpu'

    def select(self, session, active, native_limit, worker_limit, *, plan=None):
        if self.key is None or self.key[0] != session:
            self.completed.clear()
        self.key = (session, active)
        self.limit = TARGET
        if active:
            peer = native_limit if type(native_limit) is int and native_limit > 0 else LEGACY_FPS
            self.limit = min(TARGET, peer, worker_limit)

    def status(self):
        return dict(super().status(), recording_fps=self.limit)


class CpuResidentDetector(ResidentDetector):
    """Receive ordinary camera frames locally. Keep the resident socket for signal and status."""
    cpu_yolo = True

    def __init__(self, args, engine, profile):
        from .live import Detector
        super().__init__(args)
        self.cadence = CpuCadence()
        self.local = Detector(args)
        self.local.meta = dict(META, imgsz=(320,512), end2end=True)
        self.local.profile = profile
        self.local.engine = engine
        self.local.cooperative_prepared = True
        self.metadata_hash = hashlib.sha256(json.dumps(self.local.meta,sort_keys=True).encode()).hexdigest()
        self.cpu_frames = 0
        self.last_ms = None
        self.failures = 0

    def _process(self, frame, session, timestamp, callback=None):
        # Keep the exact source exposure and geometry used by the viewer, tracker
        # and native model. Both raw USB and standby frames enter as decoded YUV.
        from .resident_inference import Pixels
        from .gpu_schedule import GpuDeferred
        import numpy as np
        start = time.monotonic()
        sample, self.frame_age_sample = self.frame_age_sample, None
        age = 0.
        if self.control_observations and sample and sample[:2] == (session, timestamp):
            age = sample[2]
            if type(age) not in (int,float) or not 0 <= age <= 500:
                raise GpuDeferred('Invalid camera age')
        deadline = timestamp + ((200.-age)/1000 if self.control_observations else .25)
        if not timestamp <= start < deadline:
            raise GpuDeferred('Expired camera frame before CPU inference')
        pixels = np.ascontiguousarray(self._pixels(frame))
        if (pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] != 3
                or not 16 <= pixels.shape[0] <= 1536 or not 16 <= pixels.shape[1] <= 2048):
            raise GpuDeferred('Unexpected camera dimensions')
        h,w = pixels.shape[:2]
        def ready(result):
            now = time.monotonic()
            if now >= deadline:
                return
            brief = {key:result[key] for key in ('width','height','detections','road_source')}
            brief['_input_timing'] = dict(worker_start_ms=(start-timestamp)*1000,
                                          worker_elapsed_ms=(now-start)*1000)
            callback(brief)
        # Inference, filtering, tracking, road identity and preview all share
        # the normal path. No helper JPEG or duplicate stream is requested.
        if time.monotonic() >= deadline:
            raise GpuDeferred('Expired camera frame after unpacking')
        try:
            result, jpeg = self.local.process(Pixels(pixels,w,h),session,timestamp,
                                              observation_ready=ready if callback else None)
        except Exception as error:
            self.failures += 1
            if self.failures >= 3:
                # End this session first. Never change the model behind a paired identity.
                mark_failed(self.args.installation_root)
                raise RuntimeError('CPU vehicle inference failed repeatedly') from error
            raise GpuDeferred('CPU vehicle frame unavailable') from error
        self.failures = 0
        now = time.monotonic()
        if now >= deadline:
            raise GpuDeferred('Expired CPU observation')
        self.cpu_frames += 1
        self.last_ms = round((now-start)*1000,1)
        result.update(vehicle_backend='cpu',vehicle_model='YOLO26n',vehicle_engine_sha256=MODEL)
        return result,jpeg

    def close(self):
        self.local.engine = None
        super().close()


def fault_token():
    # A subsequent reboot or application update gives the CPU path a clean retry.
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()+' '+str(Path(__file__).resolve())


def mark_failed(root):
    path = cache_directory(root)/'cpu-failed'
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as out:
        temp = Path(out.name)
        try:
            out.write(fault_token().encode())
            out.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def load_cpu(args):
    from .profile import load_profile
    root = args.installation_root
    cache = prepare_files(root)
    failed = cache/'cpu-failed'
    if failed.is_file() and failed.read_text()==fault_token():
        raise RuntimeError('CPU failed earlier this boot')
    profile = load_profile(args.profile)
    model = asset(cache, ASSETS[0])
    # Only this dedicated executor thread and its ORT workers are demoted.
    # The main event loop, original GPU worker and N16 are untouched.
    import threading
    if threading.current_thread() is not threading.main_thread():
        tid = threading.get_native_id()
        os.setpriority(os.PRIO_PROCESS,tid,max(8,os.getpriority(os.PRIO_PROCESS,tid)))
    with tempfile.TemporaryDirectory(dir=cache) as target:
        try:
            ort = runtime(Path(target),asset(cache,ASSETS[1]))
            detector = CpuResidentDetector(args,CpuEngine(ort,model),profile)
        finally:
            if str(target) in sys.path:
                sys.path.remove(str(target))
    # Bind existing recordings and the normal stationary pairing flow to the
    # exact ONNX bytes. Never send the backup TensorRT digest for CPU boxes.
    args.engine = cache/MODEL
    return detector


def make_detector(args,executor):
    if (getattr(args,'installation_root',None) and getattr(args,'native_road',False)
            and not getattr(args,'road_engine',None) and not getattr(args,'simulation',False)):
        try:
            return executor.submit(load_cpu,args).result()
        except Exception as exc:
            logging.exception('YOLO26n CPU unavailable. Using the verified GPU backup for this session')
            backup = ResidentDetector(args)
            backup.cpu_fallback = type(exc).__name__
            return backup
    return ResidentDetector(args)


def backend_status(detector):
    cpu = getattr(detector,'cpu_yolo',False) is True
    cadence = getattr(detector,'control_cadence',{})
    return dict(device='cpu' if cpu else 'gpu', model='YOLO26n' if cpu else 'YOLO26s',
                model_sha256=MODEL if cpu else getattr(detector,'worker_engine_sha256',None),
                input_size=[512,320] if cpu else None, threads=4 if cpu else None,
                limit_fps=cadence.get('limit_fps'), measured_fps=cadence.get('measured_fps'),
                frames=getattr(detector,'cpu_frames',None), last_ms=getattr(detector,'last_ms',None),
                fallback=getattr(detector,'cpu_fallback',None))
