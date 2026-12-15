"""
Copyright (c) 2026-, Zeph Leggett.

This file is part of jetlink and is licensed under the MIT License.
See the LICENSE file in the root directory for more details.

TensorRT execution.

Device buffers, pinned host buffers and the stream are all preallocated at load
time, so the steady state never allocates: the 50 ms frame budget is broken by
the tail, not the mean. Callers write into the pinned arrays `host_input()`
hands out, which saves a copy on the way to the GPU.
"""
from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass

import numpy as np
import tensorrt as trt

from . import trt_cuda as cudart

TRT_TO_NP = {
  trt.DataType.FLOAT: np.float32,
  trt.DataType.HALF: np.float16,
  trt.DataType.INT8: np.int8,
  trt.DataType.INT32: np.int32,
  trt.DataType.INT64: np.int64,
  trt.DataType.BOOL: np.bool_,
  trt.DataType.UINT8: np.uint8,
}


@dataclass
class Binding:
  name: str
  shape: tuple[int, ...]
  dtype: np.dtype
  nbytes: int
  device_ptr: int
  host_ptr: int
  host: np.ndarray
  is_input: bool


def _np_from_ptr(ptr: int, shape, dtype) -> np.ndarray:
  """Writable numpy view over pinned host memory, so writes need no further copy.

  Through a raw byte buffer, because np.ctypeslib.as_ctypes_type cannot
  represent float16, which is most of this model.
  """
  dtype = np.dtype(dtype)
  nbytes = int(np.prod(shape)) * dtype.itemsize
  buf = (ctypes.c_char * nbytes).from_address(ptr)
  return np.frombuffer(buf, dtype=dtype).reshape(shape)


class TrtEngine:
  def __init__(self, plan_path: str, log_severity=trt.Logger.WARNING, device: int | None = None):
    self.logger = trt.Logger(log_severity)
    # Absent on a TensorRT that dropped the V2 plugin family; the driving
    # models use no plugins either way.
    init_plugins = getattr(trt, 'init_libnvinfer_plugins', None)
    if init_plugins is not None:
      init_plugins(self.logger, '')
    if device is not None:
      cudart.set_device(device)
    self.runtime = trt.Runtime(self.logger)
    with open(plan_path, 'rb') as f:
      self.engine = self.runtime.deserialize_cuda_engine(f.read())
    if self.engine is None:
      raise RuntimeError(f"failed to deserialize engine {plan_path}")
    self.context = self.engine.create_execution_context()
    self.stream = cudart.stream_create()

    self.bindings: dict[str, Binding] = {}
    for i in range(self.engine.num_io_tensors):
      name = self.engine.get_tensor_name(i)
      is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
      shape = tuple(self.engine.get_tensor_shape(name))
      if any(d < 0 for d in shape):
        raise RuntimeError(f"tensor {name} has a dynamic shape {shape}; "
                           "jetlink builds fixed-shape engines")
      dtype = np.dtype(TRT_TO_NP[self.engine.get_tensor_dtype(name)])
      nbytes = int(np.prod(shape)) * dtype.itemsize
      dev = cudart.malloc(nbytes)
      host = cudart.host_alloc(nbytes)
      self.bindings[name] = Binding(name, shape, dtype, nbytes, int(dev), int(host),
                                    _np_from_ptr(int(host), shape, dtype), is_input)
      self.context.set_tensor_address(name, int(dev))

    self.inputs = {n: b for n, b in self.bindings.items() if b.is_input}
    self.outputs = {n: b for n, b in self.bindings.items() if not b.is_input}
    self.last_gpu_us = 0
    self.graph_exec = None
    self.slices = self.slice_context = None
    self.direct_road = self.direct_detector = False
    self._letterbox_graph = self._padding = None
    self._edges_valid = self.last_center_upload = False

  # -- introspection --------------------------------------------------------

  @property
  def input_shapes(self) -> dict[str, tuple[int, ...]]:
    return {n: b.shape for n, b in self.inputs.items()}

  @property
  def output_shapes(self) -> dict[str, tuple[int, ...]]:
    return {n: b.shape for n, b in self.outputs.items()}

  def host_input(self, name: str) -> np.ndarray:
    """Pinned array for an input. Write into it, then call run()."""
    return self.inputs[name].host

  # -- execution ------------------------------------------------------------

  def load_inputs(self, values: dict[str, np.ndarray]) -> None:
    if self._padding is not None:
      self._padding.clear()
    for name, value in values.items():
      expected = self.host_input(name)
      if value.shape != expected.shape or value.dtype != expected.dtype:
        raise ValueError(f'Invalid input shape/dtype: {name}')
      np.copyto(expected, value)

  def _enqueue(self, *, center=False) -> None:
    for b in self.inputs.values():
      if center:
        # Only the 640-square planar FP32 detector. Both road-camera
        # layouts fit in rows [112,528). Retain the constant outer rows.
        row = 640 * b.dtype.itemsize
        for channel in range(3):
          offset = (640 * channel + 112) * row
          cudart.memcpy_h2d_async(b.device_ptr+offset, b.host_ptr+offset, 416*row, self.stream)
      else:
        cudart.memcpy_h2d_async(b.device_ptr, b.host_ptr, b.nbytes, self.stream)
    if not self.context.execute_async_v3(self.stream):
      raise RuntimeError("execute_async_v3 failed")
    for b in self.outputs.values():
      cudart.memcpy_d2h_async(b.host_ptr, b.device_ptr, b.nbytes, self.stream)

  def capture_graph(self) -> bool:
    """Capture the per-frame sequence into a CUDA graph.

    A replay skips the per-launch CPU work, worth a couple of ms and most of the
    launch jitter. Valid only because no buffer ever moves. Call after at least
    one warm run.
    """
    if self.graph_exec is not None:
      return True
    try:
      cudart.stream_begin_capture(self.stream)
      self._enqueue()
      graph = cudart.stream_end_capture(self.stream)
      self.graph_exec = cudart.graph_instantiate(graph)
      cudart.graph_destroy(graph)
      return True
    except Exception:
      # Not fatal: fall back to enqueueing each frame.
      self.graph_exec = None
      return False

  def warm(self) -> str:
    """One plain run so lazy CUDA state is paid for, then the graph, then one
    replay so the steady state is never the first thing a frame does."""
    self.run()
    if self.capture_graph():
      self.run()
      return 'cuda graph captured'
    return 'cuda graph unavailable, enqueueing per frame'

  def prepare_letterbox(self, padding: dict) -> bool:
    """Boot-only comparison with the already warmed, full-copy graph."""
    if (self.graph_exec is None or self._letterbox_graph is not None
        or self.input_shapes != {'images': (1,3,640,640)}
        or self.inputs['images'].dtype != np.float32):
      return False
    binding = self.inputs['images']
    image = binding.host
    padding.clear()
    captured = candidate = None
    try:
      cudart.stream_begin_capture(self.stream)
      try:
        self._enqueue(center=True)
      finally:
        captured = cudart.stream_end_capture(self.stream)
      candidate = cudart.graph_instantiate(captured)
      def replay(graph):
        start = time.perf_counter_ns()
        cudart.graph_launch(graph, self.stream)
        cudart.stream_sync(self.stream)
        elapsed = time.perf_counter_ns() - start
        return elapsed, [b.host.tobytes() for b in self.outputs.values()]
      image.fill(np.float32(114)/np.float32(255))
      replay(self.graph_exec)  # establish known padding on device
      full, reduced = [], []
      for i in range(6):
        # Alternate order, change all three channels on every iteration,
        # and verify the actual device buffer as well as detector outputs.
        for channel in range(3):
          image[0,channel,112:528].fill(np.float32(1+i+channel*7)/np.float32(24))
        if i % 2:
          fast, actual = replay(candidate)
          # Check the new pattern before a full upload can conceal a
          # missing row in the candidate. Never authorize stale input.
          expected = image.copy()
          cudart.memcpy_d2h_async(binding.host_ptr, binding.device_ptr, binding.nbytes, self.stream)
          cudart.stream_sync(self.stream)
          if not np.array_equal(image, expected):
            return False
          normal, reference = replay(self.graph_exec)
        else:
          normal, reference = replay(self.graph_exec)
          fast, actual = replay(candidate)
        if actual != reference:
          return False
        if i:
          full.append(normal)
          reduced.append(fast)
      if (sorted(reduced)[2]+20000 >= sorted(full)[2] or
          max(reduced) > min(8000000,max(full))):
        return False
      self._letterbox_graph, self._padding = candidate, padding
      candidate = None
      return True
    except Exception:
      return False
    finally:
      if captured is not None:
        cudart.graph_destroy(captured)
      if candidate is not None:
        cudart.graph_exec_destroy(candidate)
      self._edges_valid = False
      image.fill(0)
      # Verify the original path still works before admitting frames.
      self.run()

  def prepare_camera_graphs(self, *, road=False):
    from . import perception_graphs
    if road:
      return perception_graphs.prepare_road(self, cudart)
    split = perception_graphs.prepare_slices(self, cudart)
    return perception_graphs.prepare_detector(self, cudart) or split

  def run_prefix(self):
    self.last_center_upload = self._edges_valid = False
    cudart.graph_launch(self.slices[0], self.stream)
    cudart.stream_sync(self.stream)

  def run_tail(self):
    cudart.graph_launch(self.slices[1], self.stream)
    cudart.stream_sync(self.stream)
    return {n: b.host for n, b in self.outputs.items()}

  def run(self) -> dict[str, np.ndarray]:
    """Run one frame. Returns views over pinned output memory, valid until the next run."""
    t0 = time.perf_counter()
    eligible = False
    if self._letterbox_graph is not None and self._padding.get('tensor') is self.inputs['images'].host:
      size, width, height, left, top = self._padding['layout']
      eligible = size == width == 640 and left == 0 and top >= 112 and top+height <= 528
    self.last_center_upload = eligible and self._edges_valid
    self._edges_valid = False
    if self.graph_exec is not None:
      graph = self._letterbox_graph if self.last_center_upload else self.graph_exec
      cudart.graph_launch(graph, self.stream)
    else:
      self._enqueue()
    cudart.stream_sync(self.stream)
    self._edges_valid = eligible
    self.last_gpu_us = int((time.perf_counter() - t0) * 1e6)
    return {n: b.host for n, b in self.outputs.items()}

  def infer(self, values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    self.load_inputs(values)
    return self.run()

  # No __del__: host_input() hands out views over cudaHostAlloc memory with no
  # reference back here, so a GC-driven close would free pages someone is still
  # writing into. Whoever swaps an engine out closes it.
  def close(self) -> None:
    for graph in self.slices or ():
      cudart.graph_exec_destroy(graph)
    self.slices = self.slice_context = None
    for b in self.bindings.values():
      try:
        cudart.free(b.device_ptr)
        cudart.host_free(b.host_ptr)
      except Exception:
        pass
    self.bindings.clear()
    if self._letterbox_graph is not None:
      cudart.graph_exec_destroy(self._letterbox_graph)
      self._letterbox_graph = self._padding = None
    if self.graph_exec is not None:
      cudart.graph_exec_destroy(self.graph_exec)
      self.graph_exec = None
    try:
      cudart.stream_destroy(self.stream)
    except Exception:
      pass
