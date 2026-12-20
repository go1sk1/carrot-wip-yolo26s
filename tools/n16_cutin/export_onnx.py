"""Offline export on a development PC, using the pinned official YOLO26s weights."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

WEIGHTS = '646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b'
SIZES = ('320x192', '384x256', '512x320', '640x192', '640x256', '640x448')


def export(weights, size, destination):
  data = weights.read_bytes()
  if hashlib.sha256(data).hexdigest() != WEIGHTS or size not in SIZES:
    raise ValueError('Unexpected weights or resolution')
  target = destination / f'cutin-{size}.onnx'
  if target.exists():
    raise FileExistsError(target)
  import onnx
  from ultralytics import YOLO

  w, h = map(int, size.split('x'))
  with tempfile.TemporaryDirectory(dir=destination) as scratch:
    source = Path(scratch) / 'yolo26s.pt'
    source.write_bytes(data)
    filename = YOLO(str(source)).export(format='onnx', imgsz=(h, w), device='cpu', batch=1, dynamic=False, opset=17, simplify=False, nms=False, max_det=100)
    graph = onnx.load(filename)
    onnx.checker.check_model(graph)
    (inp,) = graph.graph.input
    (out,) = graph.graph.output

    def shape(tensor):
      return [d.dim_value for d in tensor.type.tensor_type.shape.dim]

    if shape(inp) != [1, 3, h, w] or shape(out) != [1, 100, 6]:
      raise ValueError('Export does not match the detector')
    body = Path(filename).read_bytes()
    with target.open('xb') as f:
      f.write(body)
  print(json.dumps({'path': str(target), 'sha256': hashlib.sha256(body).hexdigest()}))


if __name__ == '__main__':
  ap = argparse.ArgumentParser()
  ap.add_argument('weights', type=Path)
  ap.add_argument('size', choices=SIZES)
  ap.add_argument('destination', type=Path)
  args = ap.parse_args()
  export(args.weights, args.size, args.destination)
