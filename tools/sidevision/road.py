"""Offline YOLOP/YOLOPv2 segmentation. No vehicle or Jetlink publisher."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np

from .core import sha256, timing_summary
from .native_trt import normalize_planes, rgb_planes

_PIXELS = np.arange(256, dtype=np.float32) / np.float32(255)
_NORMALIZED_BGR = ((_PIXELS[:, None] - np.array([.485, .456, .406], np.float32))
                   / np.array([.229, .224, .225], np.float32))[:, ::-1].reshape(256, 1, 3).copy()
_NORMALIZED_RGB_PLANES = tuple(np.ascontiguousarray(_NORMALIZED_BGR[:, 0, channel])
                             for channel in (2, 1, 0))


@dataclass(frozen=True)
class Transform:
    width: int
    height: int
    resized_width: int
    resized_height: int
    left: int
    top: int
    input_width: int
    input_height: int


def prepare(frame, model, shape=(416, 640), out=None, resize_cache=None, *, resized_ready=None):
    """Normalize road input, optionally sharing resizes of this same source frame."""
    if model not in ('yolop', 'yolopv2'):
        raise ValueError('Only yolop/yolopv2 are supported')
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError('Expected uint8 BGR frame')
    h, w = frame.shape[:2]
    ih, iw = shape
    if min(h, w, ih, iw) <= 0 or ih % 32 or iw % 32:
        raise ValueError('Positive input dimensions must be multiples of 32')
    gain = min(iw / w, ih / h)
    rw, rh = round(w * gain), round(h * gain)
    left, top = (iw-rw)//2, (ih-rh)//2
    planes = rgb_planes(frame, rw, rh, resize_cache)
    if resized_ready is not None:
        resized_ready()
    tensor = np.empty((1, 3, ih, iw), np.float32) if out is None else out
    if tensor.shape != (1, 3, ih, iw) or tensor.dtype != np.float32 or not tensor.flags.c_contiguous or not tensor.flags.writeable:
        raise ValueError('Expected writable contiguous float32 road input')
    tables = _NORMALIZED_RGB_PLANES if model == 'yolop' else (_PIXELS,) * 3
    normalize_planes(planes, tables, tensor, left, top)
    return tensor, Transform(w, h, rw, rh, left, top, iw, ih)


def decode(road, lane, transform, model, workspace=None, *, lane_executor=None):
    """Restore probability maps before deciding classes; never stretch padding."""
    if model not in ('yolop', 'yolopv2'):
        raise ValueError('Unsupported model')
    t = transform
    expected = (1, 2, t.input_height, t.input_width)
    if tuple(road.shape) != expected:
        raise ValueError(f'Unexpected road output {road.shape}, expected {expected}')
    lane_channels = 2 if model == 'yolop' else 1
    if tuple(lane.shape) != (1, lane_channels, t.input_height, t.input_width):
        raise ValueError(f'Unexpected lane output {lane.shape}')
    shape = (t.height, t.width)
    # Each active head owns its float scratch. Only final bool masks escape.
    # Keep large, infrequent frames on the original two-plane path.
    parallel = (lane_executor is not None and model == 'yolop'
                and shape in ((604, 964), (546, 964)))
    if workspace is not None and workspace.get('shape') != shape:
        workspace.clear()
        workspace['shape'] = shape

    def scratch(key):
        if workspace is None:
            return None
        if key not in workspace:
            workspace[key] = [np.empty(shape, np.float32) for _ in range(2)]
        return workspace[key]

    masks = np.empty((2, *shape), dtype=np.bool_)
    def restore(index, value, planes):
        if not np.isfinite(value).all():
            raise ValueError('Non-finite segmentation output')
        crop = value[0, :, t.top:t.top+t.resized_height, t.left:t.left+t.resized_width]
        restored = [cv2.resize(c.astype(np.float32, copy=False), (t.width, t.height),
                              dst=None if planes is None else planes[channel],
                              interpolation=cv2.INTER_LINEAR) for channel, c in enumerate(crop)]
        # Two-class argmax is exactly a strict comparison (ties choose class 0).
        # Avoid stacking and the strided generic argmax over full-resolution maps.
        if len(restored) == 2:
            np.greater(restored[1], restored[0], out=masks[index])
        else:
            np.greater(restored[0], .5, out=masks[index])

    planes = scratch('planes')
    if parallel:
        future = lane_executor.submit(restore, 1, lane, scratch('lane_planes'))
        try:
            restore(0, road, planes)
        finally:
            # Even on malformed outputs, join before the next TRT enqueue
            # can overwrite either pinned output or reuse the scratch.
            future.result()
    else:
        restore(0, road, planes)
        restore(1, lane, planes)
    return masks


def pack(masks):
    if masks.ndim != 3 or masks.shape[0] != 2:
        raise ValueError('Expected two masks')
    return np.packbits(masks.reshape(2, -1), axis=1, bitorder='little')


def unpack(packed, width, height):
    return np.unpackbits(packed, axis=-1, count=width*height, bitorder='little').reshape(-1, 2, height, width).astype(bool)


def analyze(args):
    import resource
    from .trt_backend import TrtEngine
    from .native_trt import wait_start, pace
    args.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(str(args.source))
    engine = None
    metrics, packed_frames = [], []
    try:
        ok, first = cap.read()
        if not ok:
            raise ValueError('Cannot decode source video')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not 0 < fps <= 240:
            raise ValueError('Invalid source FPS')
        engine = TrtEngine(str(args.engine))
        if len(engine.inputs) != 1 or set(engine.outputs) != {'road', 'lane'}:
            raise ValueError('Expected segmentation-only engine')
        name = next(iter(engine.inputs))
        shape = engine.input_shapes[name]
        if shape[:2] != (1, 3):
            raise ValueError('Expected batch-one RGB engine')
        tensor, transform = prepare(first, args.model, shape[2:])
        engine.load_inputs({name: tensor.astype(engine.inputs[name].dtype)})
        graph = engine.warm()
        for _ in range(20):
            engine.run()
        decode(engine.run()['road'], engine.outputs['lane'].host, transform, args.model)
        meta = {'schema': 1, 'model': args.model, 'control_enabled': False,
                'source': str(args.source), 'source_sha256': sha256(args.source),
                'engine': str(args.engine), 'engine_sha256': sha256(args.engine),
                'transform': asdict(transform), 'fps': fps, 'cuda_graph': graph,
                'processing_includes': 'preprocess + H2D/inference/D2H + mask restoration; excludes video decode and file output',
                'accuracy_evaluated': False}
        (args.output/'meta.json').write_text(json.dumps(meta, indent=2))
        # Reopen TS instead of relying on codec seeking to frame zero.
        cap.release()
        cap = cv2.VideoCapture(str(args.source))
        start = wait_start(args)
        index = 0
        while True:
            if args.frames and index >= args.frames:
                break
            if args.seconds and time.monotonic()-start >= args.seconds:
                break
            if args.rate:
                pace(start, index, args.rate)
            if args.seconds and time.monotonic()-start >= args.seconds:
                break
            begin = time.perf_counter()
            ok, frame = cap.read()
            if not ok and args.seconds:
                cap.release()
                cap = cv2.VideoCapture(str(args.source))
                ok, frame = cap.read()
            if not ok:
                break
            decoded = time.perf_counter()
            tensor, transform = prepare(frame, args.model, shape[2:])
            engine.load_inputs({name: tensor.astype(engine.inputs[name].dtype, copy=False)})
            prepared = time.perf_counter()
            result = engine.run()
            inferred = time.perf_counter()
            masks = decode(result['road'], result['lane'], transform, args.model)
            done = time.perf_counter()
            metrics.append({'index': index, 'time_s': index/fps,
                            'processing_ms': (done-decoded)*1000,
                            'engine_ms': (inferred-prepared)*1000,
                            'decode_ms': (decoded-begin)*1000,
                            'finish_lag_ms': (time.monotonic()-(start+(index+1)/args.rate))*1000 if args.rate else None,
                            'road_fraction': float(masks[0].mean()), 'lane_fraction': float(masks[1].mean())})
            if not args.no_masks:
                packed_frames.append(pack(masks))
            index += 1
            if index % 300 == 0:
                print(json.dumps({'model': args.model, 'frames': index}), flush=True)
        elapsed = time.monotonic()-start
        if not metrics:
            raise ValueError('No processed frames')
        if packed_frames:
            np.savez_compressed(args.output/'masks.npz', masks=np.stack(packed_frames),
                                width=transform.width, height=transform.height)
        with (args.output/'frames.jsonl').open('w') as f:
            for item in metrics:
                f.write(json.dumps(item)+'\n')
        summary = {**meta, 'frames': len(metrics), 'elapsed_s': elapsed,
                   'process_max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   'processing': timing_summary([x['processing_ms'] for x in metrics]),
                   'engine': timing_summary([x['engine_ms'] for x in metrics]),
                   'rate_requested': args.rate,
                   'deadline_misses': sum(x['finish_lag_ms'] is not None and x['finish_lag_ms']>0 for x in metrics)}
        (args.output/'summary.json').write_text(json.dumps(summary, indent=2))
        print(json.dumps({'model': args.model, 'frames': len(metrics), 'processing': summary['processing']}), flush=True)
    finally:
        cap.release()
        if engine is not None:
            engine.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['yolop', 'yolopv2'], required=True)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, default=0)
    p.add_argument('--seconds', type=float, default=0)
    p.add_argument('--rate', type=float, default=0)
    p.add_argument('--no-masks', action='store_true')
    p.add_argument('--ready', type=Path)
    p.add_argument('--start', type=Path)
    args = p.parse_args()
    if min(args.frames, args.seconds, args.rate) < 0:
        p.error('Negative limits are invalid')
    analyze(args)


if __name__ == '__main__':
    main()
