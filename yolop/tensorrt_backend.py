"""TensorRT 10.x, one fixed-shape context and one low-priority CUDA stream."""
from __future__ import annotations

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
        self.ptrs, self.host, self.stream = {}, {}, None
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
        expected = {"images", "det_out", "drive_area_seg", "lane_line_seg"}
        if set(names) != expected:
            raise ValueError("expected three-head official YOLOP engine")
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
            self.host[name] = np.empty(shape, np.float32)
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("cannot create TensorRT context")
        try:
            lowest, _ = self._check(cuda.cudaDeviceGetStreamPriorityRange())
            self.stream, = self._check(cuda.cudaStreamCreateWithPriority(1, lowest))
            for name in names:
                pointer, = self._check(cuda.cudaMalloc(self.host[name].nbytes))
                self.ptrs[name] = pointer
                if not self.context.set_tensor_address(name, int(pointer)):
                    raise RuntimeError("failed to bind " + name)
        except Exception:
            self.close()
            raise

    def _check(self, status):
        if status[0] != self.cuda.cudaError_t.cudaSuccess:
            raise RuntimeError("CUDA error: " + str(status[0]))
        return status[1:]

    def __call__(self, tensor):
        if tensor.shape != self.shape or tensor.dtype != np.float32 or not tensor.flags.c_contiguous:
            raise ValueError("invalid input tensor")
        cu = self.cuda
        np.copyto(self.host["images"], tensor)
        x = self.host["images"]
        self._check(cu.cudaMemcpyAsync(self.ptrs["images"], x.ctypes.data, x.nbytes,
                                     cu.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        if not self.context.execute_async_v3(stream_handle=int(self.stream)):
            raise RuntimeError("TensorRT execution failed")
        for name, host in self.host.items():
            if name != "images":
                self._check(cu.cudaMemcpyAsync(host.ctypes.data, self.ptrs[name], host.nbytes,
                                             cu.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        self._check(cu.cudaStreamSynchronize(self.stream))
        return {name: host.copy() for name, host in self.host.items() if name != "images"}

    def close(self):
        if self.stream is not None:
            self.cuda.cudaStreamSynchronize(self.stream)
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
            "precision": "fp16", "input_shape": list(network.get_input(0).shape)}
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    backend = TensorRTBackend(output)
    try:
        result = backend(np.zeros(backend.shape, np.float32))
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError("engine smoke inference produced non-finite output")
    finally:
        backend.close()
    return meta

