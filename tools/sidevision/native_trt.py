"""Offline, fixed-shape YOLO26 TensorRT runner. Never connects to vehicle control.

Uses the same tracking/profile and report format as the PC review tool, without
requiring PyTorch on Jetson. Only raw TensorRT plans with metadata are accepted.
"""
import argparse
import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from .core import Tracker, sha256, timing_summary
from .profile import load_profile, filter_detections

_PIXELS = np.arange(256, dtype=np.float32) / np.float32(255)


def rgb_planes(frame, width, height, cache):
    # Only a single exposure owns the cache. Share the split, never padding
    # or normalization, which differ between the two engines.
    key = (width, height)
    planes = None if cache is None else cache.get(key)
    if planes is None:
        resized = cv2.resize(frame, key, interpolation=cv2.INTER_LINEAR)
        planes = cv2.split(resized)[::-1]
        if cache is not None:
            cache[key] = planes
    return planes


def normalize_planes(planes, tables, tensor, left, top, *, padding_ready=False):
    h, w = planes[0].shape
    for channel, table, destination in zip(planes, tables, tensor[0]):
        if not padding_ready:
            destination[:top].fill(table[114])
            destination[top+h:].fill(table[114])
            if w != destination.shape[1]:
                destination[top:top+h,:left].fill(table[114])
                destination[top:top+h,left+w:].fill(table[114])
        cv2.LUT(channel, table, dst=destination[top:top+h, left:left+w])


def detector_size(meta):
    """Old packages declare only the square size. Width remains the export size."""
    width = meta['imgsz']
    height = meta.get('input_height', width)
    if type(width) is not int or type(height) is not int or width < 32 or width % 32:
        raise ValueError('Invalid detector dimensions')
    if height == width:
        return width
    if (height, width) not in ((416, 640), (448, 640)):
        raise ValueError('Unsupported detector aspect ratio')
    return height, width


def input_shape(size):
    return (size, size) if type(size) is int else size


def prepare(frame, size, out=None, resize_cache=None, *, padding_cache=None):
    """Normalize detector input; an optional resize cache belongs to this frame only."""
    h, w = frame.shape[:2]
    ih, iw = input_shape(size)
    ratio = min(ih / h, iw / w)
    nw, nh = round(w * ratio), round(h * ratio)
    left, top = (iw - nw) // 2, (ih - nh) // 2
    planes = rgb_planes(frame, nw, nh, resize_cache)
    tensor = np.empty((1, 3, ih, iw), np.float32) if out is None else out
    if tensor.shape != (1, 3, ih, iw) or tensor.dtype != np.float32 or not tensor.flags.c_contiguous or not tensor.flags.writeable:
        raise ValueError('Expected writable contiguous float32 detector input')
    # Only the single-owner detector opts in. Interior pixels are always
    # rewritten. Invalidate before writing, so even a failed layout change
    # cannot leave another frame's content in a future letterbox.
    padding_ready = False
    if padding_cache is not None:
        layout = (size, nw, nh, left, top)
        padding_ready = padding_cache.get('tensor') is tensor and padding_cache.get('layout') == layout
        padding_cache.clear()
    normalize_planes(planes, (_PIXELS,)*3, tensor, left, top, padding_ready=padding_ready)
    if padding_cache is not None:
        padding_cache.update(tensor=tensor, layout=layout)
    return tensor, (ratio, left, top, w, h)


def decode(output, transform, meta):
    rows = np.asarray(output)
    if rows.ndim != 3 or rows.shape[0] != 1 or rows.shape[-1] != 6:
        raise ValueError(f'Expected end-to-end [1,N,6] YOLO output; got {rows.shape}')
    if not np.isfinite(rows).all():
        raise ValueError('Non-finite detector outputs')
    ratio, left, top, w, h = transform
    names = meta['names']
    result = []
    # Keep the full finite check above. Filter the fixed FP16/FP32 export's
    # 300 rows in one pass at the exact binary threshold used on the Jetson.
    # Custom thresholds retain NumPy's original scalar comparison semantics.
    candidates = rows[0]
    if meta['conf'] == .25:
        candidates = candidates[candidates[:, 4] >= .25]
    keep = [i for i, row in enumerate(candidates)
            if row[4] >= meta['conf'] and int(row[5]) in meta['classes']]
    if not keep:
        return result
    selected = candidates[keep]
    # Advanced indexing above owns the data. Never edit TRT output views
    # used again by the recorder. Restore each axis for every box at once.
    boxes = selected[:, :4].astype(np.float32, copy=False)
    for coords, offset, limit in ((boxes[:, ::2], left, w), (boxes[:, 1::2], top, h)):
        np.clip((coords - offset) / ratio, 0, limit, out=coords)
    for row, box in zip(selected, boxes):
        cls = int(row[5])
        # Detections wholly inside letterbox padding have no camera pixels.
        # A zero-area box must not invalidate the other objects in this frame.
        if box[0] >= box[2] or box[1] >= box[3]:
            continue
        label = names[str(cls)] if isinstance(names, dict) else names[cls]
        result.append({'box': [float(v) for v in box], 'confidence': float(row[4]),
                       'class_id': cls, 'label': label})
    return result


def wait_start(args):
    if args.ready:
        args.ready.write_text('ready\n')
    if args.start:
        until = time.monotonic() + 300
        while not args.start.exists():
            if time.monotonic() > until:
                raise TimeoutError('Benchmark start signal not received')
            time.sleep(.02)
    return time.monotonic()


def pace(start, index, rate):
    if rate:
        delay = start + index / rate - time.monotonic()
        if delay > 0:
            time.sleep(delay)


def analyze(args):
    from .trt_backend import TrtEngine
    import tensorrt
    cv2.setNumThreads(1)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    status = out/'status.json'
    status.write_text(json.dumps({'state': 'loading'}))
    model_meta = json.loads(args.metadata.read_text())
    if not model_meta.get('end2end'):
        raise ValueError('This runner requires an end-to-end YOLO export')
    profile = load_profile(args.profile)
    cap = cv2.VideoCapture(str(args.source))
    if not cap.isOpened():
        raise ValueError('Cannot open video')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid source FPS')
    engine = None
    monitor = None
    stats_stream = None
    records, processing, decode_times, totals, inference_times = [], [], [], [], []
    try:
        engine = TrtEngine(str(args.engine))
        size = detector_size(model_meta)
        ih, iw = input_shape(size)
        if engine.input_shapes != {'images': (1, 3, ih, iw)}:
            raise ValueError(f'Input shape mismatch: {engine.input_shapes}')
        if len(engine.outputs) != 1:
            raise ValueError('Expected one detector output')
        ok, first = cap.read()
        if not ok:
            raise ValueError('Empty video')
        tensor, _ = prepare(first, size)
        np.copyto(engine.host_input('images'), tensor, casting='same_kind')
        for _ in range(30):
            engine.run()
        captured = bool(args.graph and engine.capture_graph())
        for _ in range(5):
            engine.run()
        identities = [{'name':args.source.name,'sha256':sha256(args.source)}]
        identity = hashlib.sha256(json.dumps(identities,sort_keys=True).encode()).hexdigest()
        meta = {'type': 'meta', 'schema': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                'model': str(args.engine), 'model_sha256': sha256(args.engine),
                'source_name': args.source.name, 'source_path': str(args.source),
                'inputs': identities, 'source_identity':identity,
                'device':'Jetson CUDA', 'imgsz':size, 'conf':model_meta['conf'],
                'classes':model_meta['classes'], 'source_fps':fps, 'preview_fps':fps,
                'stride':1, 'width':first.shape[1], 'height':first.shape[0],
                'recognition_profile':profile, 'control_enabled':False, 'accuracy_measured':False,
                'cuda_graph':captured, 'tensorrt':tensorrt.__version__,
                'timing_scope':'processing includes resize/normalization, synchronized GPU inference and transfers, filtering/tracking; excludes decoding, JSON and preview',
                'total_timing_scope':'decode plus processing; excludes pacing, JSON and preview; not camera-to-control latency',
                'timestamp_scope':'recorded CFR frame index; not a sensor timestamp'}
        tracker = Tracker()
        index, cycle = 0, 0
        # Reopen instead of codec seek, keeping input frame zero deterministic.
        cap.release(); cap = cv2.VideoCapture(str(args.source))
        if args.telemetry:
            stats_stream = (out/'tegrastats.log').open('w')
            monitor = subprocess.Popen(['tegrastats','--interval','500'],stdout=stats_stream,stderr=subprocess.STDOUT)
        started = wait_start(args)
        status.write_text(json.dumps({'state':'running'}))
        with (out/'detections.jsonl').open('w') as stream:
            stream.write(json.dumps(meta)+'\n')
            while not args.frames or len(records) < args.frames:
                if args.seconds and time.monotonic()-started >= args.seconds:
                    break
                pace(started, len(records), args.rate)
                if args.seconds and time.monotonic()-started >= args.seconds:
                    break
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    if not args.seconds:
                        break
                    cap.release(); cap = cv2.VideoCapture(str(args.source))
                    index, cycle, tracker = 0, cycle+1, Tracker()
                    continue
                t1 = time.perf_counter()
                tensor, transform = prepare(frame, size)
                np.copyto(engine.host_input('images'), tensor, casting='same_kind')
                ti = time.perf_counter()
                output = next(iter(engine.run().values()))
                inferred = (time.perf_counter()-ti)*1000
                raw = decode(output, transform, model_meta)
                filtered = filter_detections(raw, profile['rules'])
                tracked = tracker.update(filtered, index/fps)
                t2 = time.perf_counter()
                record = {'type':'frame','index':index,'cycle':cycle,'source_time_s':index/fps,
                          'preview_time_s':index/fps,'width':frame.shape[1],'height':frame.shape[0],
                          'processing_ms':(t2-t1)*1000,'decode_ms':(t1-t0)*1000,
                          'pipeline_ms':(t2-t0)*1000,'inference_transfer_ms':inferred,
                          'detections':tracked,'raw_detections':raw,
                          'duplicate_boxes_removed':len(raw)-len(filtered)}
                stream.write(json.dumps(record)+'\n')
                records.append(record); processing.append(record['processing_ms'])
                decode_times.append(record['decode_ms']); totals.append(record['pipeline_ms'])
                inference_times.append(inferred); index += 1
        elapsed = time.monotonic()-started
        if monitor is not None:
            monitor.terminate(); monitor.wait(timeout=10)
            stats_stream.close()
        budget = 1000/(args.rate or fps)
        summary = {**meta,'type':'summary','frames':len(records),'elapsed_total_s':elapsed,
                   'achieved_fps':len(records)/elapsed,'requested_rate':args.rate,
                   'processing':timing_summary(processing),'decode':timing_summary(decode_times),
                   'pipeline':timing_summary(totals),'inference_transfer':timing_summary(inference_times),
                   'deadline_budget_ms':budget,'pipeline_budget_exceeded_frames':sum(v>budget for v in totals),
                   'processing_budget_exceeded_frames':sum(v>budget for v in processing),
                   'detections_total':sum(len(r['detections']) for r in records),
                   'empty_frames':sum(not r['detections'] for r in records)}
        (out/'summary.json').write_text(json.dumps(summary,indent=2))
        with (out/'detections.jsonl').open('a') as stream:
            stream.write(json.dumps(summary)+'\n')
        print(json.dumps({k:summary[k] for k in ('frames','achieved_fps','processing','pipeline','cuda_graph')}),flush=True)
        if args.preview:
            if cycle:
                raise ValueError('Looped benchmarks cannot have a single-source preview')
            # Encoding is after measurement and outside the timed workload.
            subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(args.source),'-an',
                            '-frames:v',str(len(records)),'-c:v','libx264','-preset','veryfast',
                            '-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'preview.mp4')],check=True)
            payload=json.dumps({'meta':meta,'frames':records,'summary':summary},ensure_ascii=False).replace('<','\\u003c')
            template=Path(__file__).with_name('viewer.html').read_text()
            (out/'report.html').write_text(template.replace('/*RESULT_DATA*/null',payload),encoding='utf-8')
        status.write_text(json.dumps({'state':'complete','frames':len(records)}))
    except BaseException as error:
        status.write_text(json.dumps({'state':'failed','error':str(error),'frames':len(records)}))
        raise
    finally:
        if monitor is not None and monitor.poll() is None:
            monitor.terminate(); monitor.wait(timeout=10)
        if stats_stream is not None:
            stats_stream.close()
        cap.release()
        if engine is not None:
            engine.close()


def driving(args):
    """Timing-only load of an existing driving plan. No server/transport/control."""
    from .trt_backend import TrtEngine
    args.output.mkdir(parents=True,exist_ok=False)
    engine=TrtEngine(str(args.engine))
    try:
        for name in engine.inputs:
            array=engine.host_input(name)
            array.fill(128 if 'img' in name else 0)
        if 'traffic_convention' in engine.inputs:
            engine.host_input('traffic_convention').flat[0]=1
        for _ in range(20):
            engine.run()
        captured=engine.capture_graph()
        engine.run()
        started=wait_start(args)
        records=[]; deadline_lateness=[]
        while time.monotonic()-started < args.seconds:
            pace(started,len(records),args.rate)
            if time.monotonic()-started >= args.seconds: break
            t0=time.perf_counter()
            outputs=engine.run()
            for name,value in outputs.items():
                if name.startswith('next_') and name[5:] in engine.inputs:
                    np.copyto(engine.host_input(name[5:]),value)
            elapsed=(time.perf_counter()-t0)*1000
            deadline_lateness.append(max(0.,(time.monotonic()-(started+(len(records)+1)/args.rate))*1000))
            records.append(elapsed)
        summary={'kind':'driving-engine-synthetic-input-timing-only','control_enabled':False,
                 'engine':str(args.engine),'cuda_graph':captured,'seconds':time.monotonic()-started,
                 'requested_rate':args.rate,'frames':len(records),'processing':timing_summary(records),
                 'deadline_ms':1000/args.rate,'over_budget':sum(v>1000/args.rate for v in records),
                 'scheduled_deadline_misses':sum(v>0 for v in deadline_lateness),
                 'deadline_lateness':timing_summary(deadline_lateness),
                 'samples_ms':records,'finite_output':all(np.isfinite(x).all() for x in outputs.values())}
        (args.output/'summary.json').write_text(json.dumps(summary,indent=2))
        print(json.dumps({k:v for k,v in summary.items() if k!='samples_ms'}),flush=True)
    finally:
        engine.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['analyze','driving'])
    parser.add_argument('--engine',type=Path,required=True)
    parser.add_argument('--source',type=Path)
    parser.add_argument('--metadata',type=Path)
    parser.add_argument('--profile',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--frames',type=int,default=1200)
    parser.add_argument('--seconds',type=float,default=0)
    parser.add_argument('--rate',type=float,default=0)
    parser.add_argument('--graph',action='store_true')
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--telemetry',action='store_true',help='Record Jetson tegrastats during measured processing')
    parser.add_argument('--ready',type=Path)
    parser.add_argument('--start',type=Path)
    args=parser.parse_args()
    if args.frames<0 or args.seconds<0 or args.rate<0:
        parser.error('Negative limits are not supported')
    if args.mode=='driving' and (args.seconds<=0 or args.rate<=0):
        parser.error('Driving timing requires positive seconds and rate')
    if args.mode=='analyze' and (not args.source or not args.metadata):
        parser.error('Video and model metadata are required')
    (analyze if args.mode=='analyze' else driving)(args)


if __name__=='__main__':
    main()
