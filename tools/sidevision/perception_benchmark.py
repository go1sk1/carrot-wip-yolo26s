"""Build and compare an observation detector on its target Jetson, while parked."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def measure(path):
    import numpy as np
    from .native_trt import detector_size, input_shape
    from .trt_backend import TrtEngine
    meta = json.loads((path.parent/'model-meta.json').read_text())
    shape = (1, 3, *input_shape(detector_size(meta)))
    if shape not in ((1, 3, 640, 640), (1, 3, 416, 640), (1, 3, 448, 640)):
        raise ValueError('Unsupported detector geometry')
    engine = TrtEngine(str(path))
    try:
        if engine.input_shapes != {'images':shape} or len(engine.outputs) != 1:
            raise ValueError('Detector tensor contract changed')
        generator = np.random.default_rng(12)
        engine.host_input('images')[:] = generator.uniform(0,1,shape).astype(np.float32)
        engine.warm()
        names = meta['names']
        for _ in range(20): engine.run()
        samples = []
        for _ in range(80):
            started = time.perf_counter(); result = next(iter(engine.run().values()))
            samples.append((time.perf_counter()-started)*1000)
            if result.shape != (1,300,6) or not np.isfinite(result).all():
                raise ValueError('Invalid detector output')
            if np.any(result[:,:,4] < 0) or np.any(result[:,:,4] > 1):
                raise ValueError('Invalid detector confidence')
            classes = result[:,:,5]
            if np.any(classes < 0) or np.any(classes >= len(names)) or np.any(classes != np.floor(classes)):
                raise ValueError('Invalid detector class index')
        return {'input_shape':shape, 'p50_ms':float(np.percentile(samples,50)), 'p95_ms':float(np.percentile(samples,95)),
                'max_ms':max(samples), 'samples':len(samples)}
    finally: engine.close()


def main():
    from .perception_updates import sha, durable
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    target = args.candidate/'yolo26s-fp16.plan'
    temporary = args.candidate/'yolo26s-fp16.plan.building'
    if temporary.exists(): raise FileExistsError(temporary)
    subprocess.run(['/usr/src/tensorrt/bin/trtexec', '--onnx='+str(args.candidate/'yolo26s.onnx'),
                    '--saveEngine='+str(temporary), '--fp16', '--skipInference'], check=True, timeout=1700)
    temporary.replace(target)
    baseline = measure(args.baseline/'yolo26s-fp16.plan')
    candidate = measure(target)
    # Compare like-for-like on this device, allowing ordinary timing jitter.
    passed = candidate['p95_ms'] <= baseline['p95_ms']*1.20+.25
    durable(args.report, {'passed':passed, 'baseline':baseline, 'candidate':candidate,
        'baseline_sha256':sha(args.baseline/'yolo26s-fp16.plan'), 'candidate_sha256':sha(target),
        'scope':'Shape, finite outputs and isolated target-device latency; accuracy is certified separately by the signed release.'})
    if not passed: raise RuntimeError('Candidate detector timing regressed')


if __name__ == '__main__': main()
