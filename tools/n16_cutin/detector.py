"""YOLO26 end-to-end ONNX/TensorRT detector. No tracking, networking or actuation here."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .snapshot import wide_band
from .tracking import Box, CLASSES

SIZES = {(320, 192), (384, 256), (512, 320), (640, 192), (640, 256), (640, 448)}
ROAD_EXPORT_SHA256 = '7337ce64ab637f5ad50f437aaf477502f637580fcdc7337ad74482785d0e0cd6'
WIDE_EXPORT_SHA256 = '011af087c2cb7655cc2b4c0484292bbf8843a05aab80ca0667e489d0b38813a5'
WIDE_CROP_SHA256 = '757485a4f1ea099ce02365b8bb95ce2b59cb975a3f5bc4ec5ab5c4487f3ebf12'
WIDE_192_SHA256 = '1ea43ef863ee4a2f9e5eb56f22d015e7ba068dd4268a7f10a53b62ef9e364af7'

# Optional, device-local CPU export of ROAD_EXPORT_SHA256. The observer never
# imports the native module or runs this network. Only the viewer child does.
ROAD_CPU = Path('/run/carrot-data/n16-cutin/models/road-cpu-320-fp16-v1')
CPU_MODULE = 'ncnn/ncnn.cpython-310-aarch64-linux-gnu.so'
CPU_FILES = {
  CPU_MODULE: '3a859c90aa99afab8bdc2629176e5556565aaf5d0d766e87a4be4300d49d4c72',
  'ncnn.libs/libgomp-dcaa4144.so.1.0.0': '611ff644ca35d5ea3f8442f539fc1e85b396507e4cf04cf2e2518f4d1e207a43',
  'road.param': 'f64a39d8b9a39a740bf9e01d37f73c7c71e409a001b7d1ff291853a78333fc22',
  'road.bin': 'bc9b5940f168645c59812d0a6c1dd1e532d4e29991d9cdf4ca56dbcb3f75bc3f',
}


class RoadCPU:
  """YOLO26s on the CPU only, with the same global top 100 as the road export."""
  def __init__(self, root=ROAD_CPU):
    for name, digest in CPU_FILES.items():
      f = root / name
      if f.resolve(strict=True) != f or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
        raise ValueError('Unexpected road CPU package')
    spec = importlib.util.spec_from_file_location('ncnn', root / CPU_MODULE)
    self.module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(self.module)
    self.net = net = self.module.Net()
    net.opt.use_vulkan_compute = False
    net.opt.num_threads = 2
    net.opt.openmp_blocktime = 0
    net.opt.use_fp16_arithmetic = True
    if net.load_param(str(root / 'road.param')) or net.load_model(str(root / 'road.bin')):
      raise ValueError('Road CPU load failed')

  @staticmethod
  def decode(rows, transform):
    # The CPU export ends just before the ONNX Split/TopK sequence.
    # Choose across all classes before applying the normal vehicle filter.
    if rows.shape != (1260, 84) or not np.isfinite(rows).all():
      raise ValueError('Unexpected road CPU output')
    scores = rows[:, 4:].ravel()
    indices = np.argpartition(scores, -100)[-100:]
    indices = indices[np.argsort(scores[indices])[::-1]]
    prediction = np.column_stack((rows[indices // 80, :4], scores[indices], indices % 80))
    return decode(prediction[None], transform)

  def __call__(self, image):
    tensor, transform = prepare(image, (320, 192))
    with self.net.create_extractor() as extractor:
      if extractor.input('in0', self.module.Mat(tensor[0])):
        raise ValueError('Road CPU input failed')
      code, result = extractor.extract('out0')
      if code:
        raise ValueError('Road CPU inference failed')
      return self.decode(np.asarray(result), transform)


class CenterCPU:
  """A display-only 192x128 pass of the pinned YOLO26s graph."""
  SIZE = (192, 128)

  @staticmethod
  def graph(text):
    # Keep both attention blocks and all six trained heads. Stop before
    # the fixed 320x192 grid constants. Rebuild their grid at this scale.
    rows = text.splitlines()
    if (len(rows) != 345 or rows[:2] != ['7767517', '343 417'] or not rows[334].startswith('Slice')
        or rows[333].split()[7] != '403'):
      raise ValueError('Unexpected CPU graph')
    rows = rows[:334]
    rows[1] = '332 404'
    changes = {'0=10 1=6 2=256': '0=6 1=4 2=256', '0=960 ': '0=384 ', '0=240 ': '0=96 ', '0=60 ': '0=24 '}
    updated = 0
    for i, row in enumerate(rows):
      if row.startswith('Reshape'):
        for before, after in changes.items():
          if before in row:
            rows[i] = row.replace(before, after)
            updated += 1
            break
    if updated != 12:
      raise ValueError('Unexpected CPU head shapes')
    return '\n'.join(rows) + '\n'

  def __init__(self, cpu):
    # RoadCPU has already checked the NCNN extension. Verify the original
    # graph and weights again before constructing a separate in-memory net.
    text = (ROAD_CPU / 'road.param').read_bytes()
    weights = ROAD_CPU / 'road.bin'
    if (hashlib.sha256(text).hexdigest() != CPU_FILES['road.param'] or weights.resolve() != weights
        or hashlib.sha256(weights.read_bytes()).hexdigest() != CPU_FILES['road.bin']):
      raise ValueError('Unexpected CPU model')
    self.module = cpu.module
    self.net = net = self.module.Net()
    net.opt.use_vulkan_compute = False
    net.opt.num_threads = 2
    net.opt.openmp_blocktime = 0
    net.opt.use_fp16_arithmetic = True
    if net.load_param_mem(self.graph(text.decode('ascii'))) or net.load_model(str(weights)):
      raise ValueError('Center CPU load failed')
    self.grid, self.strides = self.anchors()

  @classmethod
  def anchors(cls):
    width, height = cls.SIZE
    meshes, strides = [], []
    for step in (8, 16, 32):
      xy = np.indices((height//step, width//step), dtype=np.float32)[::-1].reshape(2, -1) + .5
      meshes.append(xy)
      strides.append(np.full(xy.shape[1], step, dtype=np.float32))
    return np.concatenate(meshes, axis=1), np.concatenate(strides)

  def decode(self, offsets, logits, transform):
    # Same class-agnostic top 100 and the same confidence/geometry tests.
    if (offsets.shape != (4, 504) or logits.shape != (80, 504)
        or not np.isfinite(offsets).all() or not np.isfinite(logits).all()):
      raise ValueError('Unexpected CPU center output')
    boxes = np.vstack((self.grid - offsets[:2], self.grid + offsets[2:])) * self.strides
    scores = logits.T.ravel()
    ix = np.argpartition(scores, -100)[-100:]
    ix = ix[np.argsort(scores[ix])[::-1]]
    probability = 1. / (1. + np.exp(-np.clip(scores[ix], -80, 80)))
    return decode(np.column_stack((boxes.T[ix//80], probability, ix % 80))[None], transform)

  def __call__(self, image):
    tensor, transform = prepare(image, self.SIZE, center=True)
    with self.net.create_extractor() as extractor:
      if extractor.input('in0', self.module.Mat(tensor[0])):
        raise ValueError('Center CPU input failed')
      code, regression = extractor.extract('372')
      if code:
        raise ValueError('Center CPU regression failed')
      offsets = np.array(regression)
      code, classes = extractor.extract('403')
      if code:
        raise ValueError('Center CPU classification failed')
      return self.decode(offsets, np.asarray(classes), transform)


def wide_plan(base):
  """Optional device-local sibling. Never replace or resize the fallback engine."""
  return (sibling_plan(base, '640x192', WIDE_192_SHA256)
          or sibling_plan(base, '640x256', WIDE_CROP_SHA256)
          or sibling_plan(base, '640x448', WIDE_EXPORT_SHA256))


def road_plan(base):
  return sibling_plan(base, '320x192', ROAD_EXPORT_SHA256)


def sibling_plan(base, size, expected):
  if base.name != 'cutin-384x256.plan':
    return None
  plan = base.with_name(f'cutin-{size}.plan')
  meta = plan.with_suffix('.json')
  try:
    if plan.is_symlink() or meta.is_symlink() or not plan.is_file():
      return None
    info = json.loads(meta.read_bytes())
    if (info.get('source_sha256') == expected and info.get('size') == size
        and info.get('model') == 'yolo26s' and info.get('engine') == plan.name and info.get('precision') == 'fp16'
        and hashlib.sha256(plan.read_bytes()).hexdigest() == info.get('sha256')):
      return plan
  except (OSError, AttributeError, ValueError):
    pass
  return None


def prepare(image, size, out=None, *, center=False):
  width, height = size
  h, w = image.shape[:2]
  valid_size = size == CenterCPU.SIZE if center else size in SIZES
  if not valid_size or image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or not h or not w:
    raise ValueError('bad camera input')
  scale = min(width / w, height / h)
  nw, nh = round(w * scale), round(h * scale)
  dx, dy = (width - nw) // 2, (height - nh) // 2
  if min(nw, nh) < 2:
    raise ValueError('bad camera aspect ratio')
  resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR) if (w, h) != (nw, nh) else image
  x = np.empty((1, 3, height, width), dtype=np.float32) if out is None else out
  if (nw, nh) != size:
    x.fill(114)
  # The JPEG decoder supplies a BGR view of RGB pixels. Undo the channel
  # stride while writing directly into the fixed NCHW input.
  x[0, :, dy : dy + nh, dx : dx + nw] = resized[:, :, ::-1].transpose(2, 0, 1)
  x *= np.float32(1 / 255.0)
  return x, (nw, nh, dx, dy)


class Detections(list):
  """Only thresholded boxes are iterable. Keep lower scores out of all contact logic."""
  def __init__(self):
    super().__init__()
    self.secondary = []

  def consider(self, box, *, virtual_wide=False):
    if box.valid(virtual_wide=virtual_wide):
      self.append(box)
    elif (.12 <= box.score < .25 and not box.bottom_clipped and box.geometry()
          and .004 < box.x1 < box.x2 < .996 and .004 < box.y1 < box.y2 < .985
          and len(self.secondary) < 32):
      self.secondary.append(box)


def decode(prediction, transform):
  if prediction.shape != (1, 100, 6):
    raise ValueError('unexpected YOLO26 output')
  nw, nh, dx, dy = transform
  boxes = Detections()
  for x1, y1, x2, y2, score, cls in prediction[0].tolist():
    if not .12 <= score <= 1 or cls not in CLASSES or not all(map(math.isfinite, (x1, y1, x2, y2))):
      continue
    box = Box(max(0.0, (x1 - dx) / nw), max(0.0, (y1 - dy) / nh), min(1.0, (x2 - dx) / nw), min(1.0, (y2 - dy) / nh), score, int(cls))
    boxes.consider(box)
  return boxes


class Detector:
  def __init__(self, model, size):
    if size not in SIZES:
      raise ValueError('unsupported resolution')
    self.model, self.size = model, size
    self.wide = None
    self.road_small = None

  def __call__(self, image):
    if self.wide is not None and image.shape[:2] == (400, 640):
      return self.detect_wide(image)
    target = getattr(self.model, 'input_buffer', None)
    x, transform = prepare(image, self.size, target if isinstance(target, np.ndarray) else None)
    return decode(self.model(x), transform)

  def detect_wide(self, image):
    """Detect only the visible wide band. Lane projection uses full-sensor coordinates."""
    h, w = image.shape[:2]
    if (w, h) not in ((640, 400), (384, 240)):
      raise ValueError('unexpected wide frame')
    net = self.wide if w == 640 and self.wide is not None else self
    top, end = wide_band(h)
    rows = end - top
    boxes = Detections()
    band = net(image[top:end])
    for b in (*band, *getattr(band, 'secondary', ())):
      # The bottom edge can be a crop boundary, not a ground contact.
      box = Box(b.x1, (top + b.y1 * rows) / h, b.x2, (top + b.y2 * rows) / h, b.score, b.cls, bottom_clipped=b.y2 >= .985)
      boxes.consider(box, virtual_wide=w == 640)
    return boxes

  def close(self):
    if self.road_small is not None:
      self.road_small.model.close()
    if self.wide is not None:
      self.wide.model.close()
    self.model.close()


def onnx_detector(path, threads=3):
  import onnxruntime as ort

  opts = ort.SessionOptions()
  opts.intra_op_num_threads = threads
  opts.inter_op_num_threads = 1
  session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
  (inp,) = session.get_inputs()
  _, _, h, w = inp.shape
  return Detector(lambda x: session.run(None, {inp.name: x})[0], (w, h))


def road_recheck(model, image):
  """Retain the road horizon, omit the hood edge, and fill the compact input without letterbox bars."""
  if image.shape != (240, 384, 3):
    raise ValueError('unexpected road shape')
  region = image[:226, 4:380]
  boxes = []
  for b in model(region):
    if (not b.valid() or b.bottom_clipped or min(b.x1, b.y1, 1 - b.x2, 1 - b.y2) <= .015):
      continue
    mapped = Box((4 + b.x1 * 376) / 384, b.y1 * 226 / 240, (4 + b.x2 * 376) / 384,
                 b.y2 * 226 / 240, b.score, b.cls)
    if mapped.valid():
      boxes.append(mapped)
  return boxes


def center_detections(model, image):
  """Current, uncropped objects inside the wide sensor's native road window."""
  from .pipeline import CENTER_ORIGIN, CENTER_SIZE
  left, top = CENTER_ORIGIN
  w, h = CENTER_SIZE
  if image.shape != (h, w, 3):
    raise ValueError('unexpected center shape')
  boxes = []
  for b in model(image):
    # A side cut off at a tile boundary has no useful extent. Large objects
    # beyond this crop are still seen in the regular 640-wide band.
    if (not b.valid() or b.bottom_clipped or b.x1 * w <= 3 or (1 - b.x2) * w <= 3
        or b.y1 * h <= 3 or (1 - b.y2) * h <= 3):
      continue
    mapped = Box((left + b.x1 * w) / 1928, (top + b.y1 * h) / 1208,
                 (left + b.x2 * w) / 1928, (top + b.y2 * h) / 1208, b.score, b.cls)
    if mapped.valid(virtual_wide=True):
      boxes.append(mapped)
  return boxes


class Trt:
  """Local fixed-shape engine, one stream and preallocated device buffers."""

  def __init__(self, path: Path, *, before_load=None):
    import tensorrt as trt

    try:
      from cuda.bindings import runtime as cuda
    except ImportError:
      from cuda import cudart as cuda

    path = path.resolve(strict=True)
    body = json.loads(path.with_suffix('.json').read_text())
    data = path.read_bytes()
    if body['model'] != 'yolo26s' or body['engine'] != path.name or body['precision'] != 'fp16' or hashlib.sha256(data).hexdigest() != body['sha256']:
      raise ValueError('Engine identity mismatch')
    self.cuda = cuda
    self.logger = trt.Logger(trt.Logger.ERROR)
    self.runtime = trt.Runtime(self.logger)
    if before_load is not None:
      before_load()
    self.engine = self.runtime.deserialize_cuda_engine(data)
    if self.engine is None or self.engine.num_io_tensors != 2:
      raise ValueError('Invalid TensorRT engine')
    names = [self.engine.get_tensor_name(n) for n in range(2)]
    (inp,) = (n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
    (out,) = (n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
    self.shape = tuple(self.engine.get_tensor_shape(inp))
    self.size = self.shape[3], self.shape[2]
    if (
      self.size not in SIZES
      or self.shape[:2] != (1, 3)
      or tuple(self.engine.get_tensor_shape(out)) != (1, 100, 6)
      or body['size'] != f'{self.size[0]}x{self.size[1]}'
      or any(self.engine.get_tensor_dtype(n) != trt.float32 for n in names)
    ):
      raise ValueError('Incompatible engine bindings')
    self._allocate(inp, out)

  def new_context(self):
    # Share immutable weights only. Each worker owns its stream, bindings and results.
    peer = object.__new__(type(self))
    peer.logger, peer.runtime, peer.cuda = self.logger, self.runtime, self.cuda
    peer.engine, peer.shape, peer.size = self.engine, self.shape, self.size
    peer._allocate(*self.names)
    return peer

  def _allocate(self, inp, out):
    cuda = self.cuda
    self.names = inp, out
    self.context = self.engine.create_execution_context()
    if self.context is None:
      raise RuntimeError('Cannot allocate detector context')
    self.ptrs = []
    self.host = []
    self.input_buffer = self.graph = None
    self.capture_pending = False
    self.stream = None
    try:
      lowest, _ = self.check(cuda.cudaDeviceGetStreamPriorityRange())
      (self.stream,) = self.check(cuda.cudaStreamCreateWithPriority(1, lowest))
      if hasattr(cuda, 'cudaHostAlloc'):
        self.input_buffer = self._host(self.shape)
        self.result = self._host((1, 100, 6))
        self.capture_pending = True
      else:
        self.result = np.empty((1, 100, 6), dtype=np.float32)
      for name, nbytes in [(inp, math.prod(self.shape) * 4), (out, self.result.nbytes)]:
        (ptr,) = self.check(cuda.cudaMalloc(nbytes))
        self.ptrs.append(ptr)
        if not self.context.set_tensor_address(name, int(ptr)):
          raise RuntimeError('Unable to bind tensor')
    except Exception:
      self.close()
      raise

  def check(self, status):
    if status[0] != self.cuda.cudaError_t.cudaSuccess:
      raise RuntimeError('CUDA operation failed: ' + str(status[0]))
    return status[1:]

  def _host(self, shape):
    # One stable H2D/D2H pair per context, including the independent road worker.
    count = math.prod(shape)
    (ptr,) = self.check(self.cuda.cudaHostAlloc(count * 4, 0))
    self.host.append(ptr)
    return np.ctypeslib.as_array((ctypes.c_float * count).from_address(int(ptr))).reshape(shape)

  def _enqueue(self, x):
    cu = self.cuda
    self.check(cu.cudaMemcpyAsync(self.ptrs[0], x.ctypes.data, x.nbytes, cu.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
    if not self.context.execute_async_v3(stream_handle=int(self.stream)):
      raise RuntimeError('TensorRT execution failed')
    r = self.result
    self.check(cu.cudaMemcpyAsync(r.ctypes.data, self.ptrs[1], r.nbytes, cu.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))

  def _capture(self):
    # The first synchronous inference has already initialized TensorRT. Do not
    # capture a synchronization or share captured pointers with another engine.
    cu = self.cuda
    if not hasattr(cu, 'cudaGraphInstantiateWithFlags'):
      return
    mode = cu.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal
    start = cu.cudaStreamBeginCapture(self.stream, mode)
    if start[0] in (cu.cudaError_t.cudaErrorNotSupported, cu.cudaError_t.cudaErrorStreamCaptureUnsupported):
      cu.cudaGetLastError()
      return
    self.check(start)
    try:
      self._enqueue(self.input_buffer)
    except Exception:
      end = cu.cudaStreamEndCapture(self.stream)
      if end[0] == cu.cudaError_t.cudaSuccess and end[1]:
        cu.cudaGraphDestroy(end[1])
      raise
    (graph,) = self.check(cu.cudaStreamEndCapture(self.stream))
    try:
      (self.graph,) = self.check(cu.cudaGraphInstantiateWithFlags(graph, 0))
    finally:
      cu.cudaGraphDestroy(graph)

  def __call__(self, x):
    if x.shape != self.shape or x.dtype != np.float32 or not x.flags.c_contiguous:
      raise ValueError('Invalid tensor')
    if self.input_buffer is not None and x is not self.input_buffer:
      np.copyto(self.input_buffer, x)
      x = self.input_buffer
    if self.graph is None:
      self._enqueue(x)
    else:
      self.check(self.cuda.cudaGraphLaunch(self.graph, self.stream))
    self.check(self.cuda.cudaStreamSynchronize(self.stream))
    if self.capture_pending:
      self.capture_pending = False
      self._capture()
    # Do not expose a view of page-locked storage after close().
    return self.result.copy() if self.host else self.result

  def close(self):
    if self.stream is not None:
      self.cuda.cudaStreamSynchronize(self.stream)
      if self.graph is not None:
        self.cuda.cudaGraphExecDestroy(self.graph)
        self.graph = None
      self.cuda.cudaStreamDestroy(self.stream)
      self.stream = None
    self.input_buffer = self.result = None
    for p in self.host:
      self.cuda.cudaFreeHost(p)
    self.host.clear()
    for p in self.ptrs:
      self.cuda.cudaFree(p)
    self.ptrs.clear()
