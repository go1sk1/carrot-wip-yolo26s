"""Viewer-only traffic light crop. Runs on demand in a reserved slot or the standalone viewer."""
import base64
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import sys

ENGINE = 'carrot-signal-v2-OrinNano-TRT10.3.engine'
ENGINE_SHA256 = '18129d11da81c5de771bd79b8af021fbcefced31d9655c3059be1a9ee9253307'
ENGINE_BYTES = 8673660
KINDS = ('red', 'green', 'yellow', 'left')
MAX_JPEG = 2 * 1024 * 1024


def engine_bytes(directory):
    # Never deserialize an unverified TensorRT plan. This auxiliary viewer
    # asset is provisioned locally, independently of the driving models.
    directory = Path(directory)
    if directory.is_symlink():
        raise ValueError('Invalid model directory')
    fd = os.open(directory / ENGINE, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != ENGINE_BYTES:
            raise ValueError('Invalid signal engine file')
        data = stream.read(ENGINE_BYTES + 1)
    if hashlib.sha256(data).hexdigest() != ENGINE_SHA256:
        raise ValueError('Unexpected signal engine digest')
    return data


def cuda(result):
    if int(result[0]):
        raise RuntimeError('Signal inference CUDA failure')
    if len(result) == 2:
        return result[1]


class Detector:
    """One fixed shape and one stream, owned by this process only."""
    def __init__(self, plan):
        import tensorrt as trt
        import numpy as np
        from cuda.bindings import runtime as cu

        self.log = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.log)
        self.engine = self.runtime.deserialize_cuda_engine(plan)
        if self.engine is None or self.engine.num_io_tensors != 2:
            raise ValueError('Incompatible signal engine')
        self.context = self.engine.create_execution_context()
        self.stream = cuda(cu.cudaStreamCreate())
        self.x = np.empty((1, 3, 640, 640), np.float32)
        self.y = np.empty((1, 8, 8400), np.float32)
        self.dx = cuda(cu.cudaMalloc(self.x.nbytes))
        self.dy = cuda(cu.cudaMalloc(self.y.nbytes))
        for i in range(2):
            name = self.engine.get_tensor_name(i)
            is_input = self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            tensor, addr = (self.x, self.dx) if is_input else (self.y, self.dy)
            if (tuple(self.engine.get_tensor_shape(name)) != tensor.shape or
                    self.engine.get_tensor_dtype(name) != trt.float32 or
                    not self.context.set_tensor_address(name, int(addr))):
                raise ValueError('Incompatible signal tensor')

    def __call__(self, tile):
        self.prepare(tile)
        return self.run()

    def prepare(self, tile):
        import numpy as np
        np.multiply(tile[:, :, ::-1].transpose(2, 0, 1), 1 / 255., out=self.x[0], dtype=np.float32)

    def run(self):
        from cuda.bindings import runtime as cu
        cuda(cu.cudaMemcpyAsync(self.dx, self.x.ctypes.data, self.x.nbytes,
                                cu.cudaMemcpyKind.cudaMemcpyHostToDevice, self.stream))
        if not self.context.execute_async_v3(stream_handle=self.stream):
            raise RuntimeError('Signal inference failed')
        cuda(cu.cudaMemcpyAsync(self.y.ctypes.data, self.dy, self.y.nbytes,
                                cu.cudaMemcpyKind.cudaMemcpyDeviceToHost, self.stream))
        cuda(cu.cudaStreamSynchronize(self.stream))
        return self.y[0]

    def close(self):
        from cuda.bindings import runtime as cu
        cu.cudaFree(self.dx)
        cu.cudaFree(self.dy)
        cu.cudaStreamDestroy(self.stream)


def recognize(jpeg, predict):
    """Select a high scoring upper-centre candidate, never a lane or a command."""
    import cv2
    import numpy as np
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return {'state': 'waiting'}
    height, width = image.shape[:2]
    side = min(height, round(width * 640 / 1392))
    if side < 64:
        return {'state': 'waiting'}
    origin = (width - side) // 2
    tile = cv2.resize(image[:side, origin:origin + side], (640, 640))
    pred = predict(tile)
    if pred.shape != (8, 8400) or not np.isfinite(pred).all():
        return {'state': 'uncertain'}
    x, y, w, h = pred[:4]
    scores = pred[4:].max(axis=0)
    valid = ((scores >= .45) & (scores <= 1) & (w >= 5) & (h >= 3) & (w <= 245) &
             (h <= 155) & (x >= w / 2) & (x < 640 - w / 2) & (y >= h / 2) &
             (y >= height * .04 * 640 / side) & (y < min(640, height * .46 * 640 / side)))
    indices = np.flatnonzero(valid)
    if not len(indices):
        return {'state': 'empty'}
    i = indices[scores[indices].argmax()]
    kind = int(pred[4:, i].argmax())
    conflict = any(np.any(pred[4 + j, indices] >= .45) for j in range(len(KINDS)) if j != kind)

    # Take pixels and the box from the same input, clipping the crop at edges.
    scale = side / 640
    cx, cy = origin + float(x[i]) * scale, float(y[i]) * scale
    bw, bh = float(w[i]) * scale, float(h[i]) * scale
    cw = min(width, int(height * 1.6), round(max(width * .16, bw * 2.8, bh * 4)))
    ch = round(cw / 1.6)
    left = min(width - cw, max(0, round(cx - cw / 2)))
    top = min(height - ch, max(0, round(cy - ch / 2)))
    crop = cv2.resize(image[top:top + ch, left:left + cw], (384, 240), interpolation=cv2.INTER_CUBIC)
    ok, data = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        return {'state': 'waiting'}
    box = [(cx - bw / 2 - left) / cw, (cy - bh / 2 - top) / ch, bw / cw, bh / ch]
    detail = {'box': [round(v, 6) for v in box], 'jpeg': base64.b64encode(data).decode('ascii')}
    # A visibly red emitter can be labelled yellow at night. Withhold colour
    # rather than infer a different phase or infer which lane the signal governs.
    roi = image[max(0, int(cy - bh/2)):int(cy + bh/2) + 1, max(0, int(cx - bw/2)):int(cx + bw/2) + 1]
    b, g, r = roi.astype(np.int16).transpose(2, 0, 1)
    red = (r > 110) & (r > 1.45 * g) & (r > 1.45 * b)
    if conflict or (kind != 0 and red.sum() >= max(3, red.size * .08)):
        return dict(detail, state='uncertain')
    return dict(detail, state='candidate', kind=KINDS[kind], score=round(float(scores[i]), 6))


def main(directory):
    os.nice(8)
    plan = engine_bytes(directory)
    import cv2
    cv2.setNumThreads(1)
    model = Detector(plan)
    try:
        print('ready', flush=True)
        while True:
            header = sys.stdin.buffer.read(4)
            if not header:
                return
            size, = struct.unpack('!I', header)
            if not 0 < size <= MAX_JPEG:
                return
            jpeg = sys.stdin.buffer.read(size)
            if len(jpeg) != size:
                return
            print(json.dumps(recognize(jpeg, model), allow_nan=False), flush=True)
    finally:
        model.close()


if __name__ == '__main__':
    main(sys.argv[1])
