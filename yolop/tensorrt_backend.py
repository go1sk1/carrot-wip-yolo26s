"""TensorRT 10.x, one fixed-shape context and one low-priority CUDA stream."""
from __future__ import annotations

import ctypes
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TensorRTBackend:
    def __init__(self, path):
        import tensorrt as trt
        try:
            from cuda.bindings import runtime as cuda
        except ImportError:
            from cuda import cudart as cuda
        self.cuda, self.trt = cuda, trt
        self.ptrs, self.host, self.pinned = {}, {}, {}
        self.stream = self.graph = None
        path = Path(path)
        meta = json.loads(path.with_suffix(".json").read_text())
        if meta.get("model") != "hustvl/YOLOP" or meta.get("engine_sha256") != digest(path):
            raise ValueError("engine manifest mismatch")
        if meta.get("tensorrt") != trt.__version__:
            raise ValueError("rebuild engine for this TensorRT version")
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise ValueError("TensorRT cannot load engine")
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        expected = {"images", "drive_area_seg", "lane_line_seg"}
        if set(names) not in (expected, expected | {"det_out"}):
            raise ValueError("expected YOLOP segmentation outputs")
        self.segmentation_only = set(names) == expected
        if meta.get("variant") == "wide-seg-v1" and not self.segmentation_only:
            raise ValueError("inconsistent wide engine")
        self.shape = tuple(self.engine.get_tensor_shape("images"))
        if len(self.shape) != 4 or self.shape[:2] != (1, 3) or any(d <= 0 for d in self.shape):
            raise ValueError("only fixed batch-1 YOLOP is supported")
        self.size = (self.shape[3], self.shape[2])
        for name in names:
            shape = tuple(self.engine.get_tensor_shape(name))
            if any(d <= 0 for d in shape) or self.engine.get_tensor_dtype(name) != trt.float32:
                raise ValueError("fixed FP32 I/O required (internal FP16 allowed)")
            is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            if is_input != (name == "images"):
                raise ValueError("incorrect tensor direction")
            if name in ("drive_area_seg", "lane_line_seg") and shape != (1, 2, self.shape[2], self.shape[3]):
                raise ValueError("invalid segmentation shape")
            if name == "det_out" and (len(shape) != 3 or shape[0] != 1 or shape[2] != 6):
                raise ValueError("invalid detection shape")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("cannot create TensorRT context")
        try:
            lowest, _ = self._check(cuda.cudaDeviceGetStreamPriorityRange())
            self.stream, = self._check(cuda.cudaStreamCreateWithPriority(1, lowest))
            for name in names:
                shape = tuple(self.engine.get_tensor_shape(name))
                count = int(np.prod(shape))
                nbytes = count * np.dtype(np.float32).itemsize
                address, = self._check(cuda.cudaMallocHost(nbytes))
                self.pinned[name] = address
                array = (ctypes.c_float * count).from_address(int(address))
                self.host[name] = np.ctypeslib.as_array(array).reshape(shape)
                pointer, = self._check(cuda.cudaMalloc(nbytes))
                self.ptrs[name] = pointer
                if not self.context.set_tensor_address(name, int(pointer)):
                    raise RuntimeError("failed to bind " + name)
            self._capture()
        except Exception:
            self.close()
            raise

    def _check(self, status):
        if status[0] != self.cuda.cudaError_t.cudaSuccess:
            raise RuntimeError("CUDA error: " + str(status[0]))
        return status[1:]

    def _enqueue(self):
        cu = self.cuda
        x = self.host["images"]
        self._check(cu.cudaMemcpyAsync(self.ptrs["images"], x.ctypes.data, x.nbytes,
                                     cu.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        if not self.context.execute_async_v3(stream_handle=int(self.stream)):
            raise RuntimeError("TensorRT execution failed")

    def _capture(self):
        # Fixed context, dimensions and pinned addresses for the entire graph
        # lifetime. Finish TensorRT's lazy setup before entering capture.
        cu = self.cuda
        self.host["images"].fill(0.)
        self._enqueue()
        self._check(cu.cudaStreamSynchronize(self.stream))
        self._check(cu.cudaStreamBeginCapture(self.stream, cu.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal))
        graph = None
        try:
            try:
                self._enqueue()
            finally:
                graph, = self._check(cu.cudaStreamEndCapture(self.stream))
            self.graph, = self._check(cu.cudaGraphInstantiate(graph, 0))
        finally:
            if graph is not None:
                self._check(cu.cudaGraphDestroy(graph))

    def _launch(self, tensor):
        if self.graph is None:
            raise RuntimeError("closed TensorRT backend")
        if tensor.shape != self.shape or tensor.dtype != np.float32 or not tensor.flags.c_contiguous:
            raise ValueError("invalid input tensor")
        np.copyto(self.host["images"], tensor)
        self._check(self.cuda.cudaGraphLaunch(self.graph, self.stream))

    def _read(self):
        cu = self.cuda
        for name, host in self.host.items():
            if name in ("drive_area_seg", "lane_line_seg"):
                self._check(cu.cudaMemcpyAsync(host.ctypes.data, self.ptrs[name], host.nbytes,
                                             cu.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        self._check(self.cuda.cudaStreamSynchronize(self.stream))
        return {name: host for name, host in self.host.items() if name in ("drive_area_seg", "lane_line_seg")}

    def infer_borrowed(self, tensor):
        """Single worker only. Consume the views before reading the next result or closing."""
        self._launch(tensor)
        return self._read()

    def __call__(self, tensor):
        return {name: output.copy() for name, output in self.infer_borrowed(tensor).items()}

    def close(self):
        if self.stream is not None:
            self.cuda.cudaStreamSynchronize(self.stream)
        if self.graph is not None:
            self.cuda.cudaGraphExecDestroy(self.graph)
            self.graph = None
        self.host.clear()
        for ptr in self.pinned.values():
            self.cuda.cudaFreeHost(ptr)
        self.pinned.clear()
        for ptr in self.ptrs.values():
            self.cuda.cudaFree(ptr)
        self.ptrs.clear()
        if self.stream is not None:
            self.cuda.cudaStreamDestroy(self.stream)
            self.stream = None


def build_engine(onnx_path, output, expected_sha256, workspace_mb=512):
    import tensorrt as trt

    onnx_path, output = Path(onnx_path), Path(output)
    if digest(onnx_path) != expected_sha256:
        raise ValueError("ONNX SHA-256 mismatch")
    if output.exists() or output.with_suffix(".json").exists():
        raise FileExistsError("choose a new engine filename")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        raise ValueError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    if network.num_inputs != 1 or network.num_outputs != 3:
        raise ValueError("a three-head YOLOP ONNX is required")
    outputs = {network.get_output(i).name: network.get_output(i) for i in range(network.num_outputs)}
    if set(outputs) != {"det_out", "drive_area_seg", "lane_line_seg"}:
        raise ValueError("unexpected YOLOP outputs")
    # Do not schedule the detection head or copy any bounding boxes.
    network.unmark_output(outputs["det_out"])
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * 1024 * 1024)
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 3
    engine = builder.build_serialized_network(network, config)
    if engine is None:
        raise RuntimeError("TensorRT build failed")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(bytes(engine))
    meta = {"model": "hustvl/YOLOP", "onnx_sha256": expected_sha256,
            "engine_sha256": digest(output), "tensorrt": trt.__version__,
            "precision": "fp16", "variant": "wide-seg-v1", "input_shape": list(network.get_input(0).shape)}
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    backend = TensorRTBackend(output)
    try:
        result = backend(np.zeros(backend.shape, np.float32))
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError("engine smoke inference produced non-finite output")
    finally:
        backend.close()
    return meta

def select_engine(path):
    """Prefer a separately built two-output engine for this exact ONNX/TRT pair."""
    path = Path(path)
    wide = path.with_name(path.stem + "-wide.engine")
    if not wide.is_file() or not wide.with_suffix(".json").is_file():
        return path
    meta = json.loads(path.with_suffix(".json").read_text())
    candidate = json.loads(wide.with_suffix(".json").read_text())
    if (candidate.get("variant") != "wide-seg-v1" or not meta.get("onnx_sha256") or
            any(meta.get(k) != candidate.get(k) for k in ("model", "onnx_sha256", "tensorrt", "precision")) or
            candidate.get("engine_sha256") != digest(wide)):
        return path
    return wide
