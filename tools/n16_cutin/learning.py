"""PC-only, traceable candidate training from reviewed-event image archives.

Teacher labels remain pseudo labels. Neither a good teacher agreement score nor
training completion authorizes replacing the installed vehicle detector.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import zipfile

OFFICIAL = '646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b'


def sha(data):
  return hashlib.sha256(data).hexdigest()


def record(path, value):
  with path.open('x', encoding='utf-8', newline='\n') as f:
    json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
    f.write('\n')


def prepare(source, destination, teacher, train_routes, val_routes, excluded_segments=(), max_train=900, max_val=200):
  from PIL import Image
  from ultralytics import YOLO

  source, destination, teacher = source.resolve(strict=True), destination.absolute(), teacher.resolve(strict=True)
  train_routes, val_routes, excluded_segments = set(train_routes), set(val_routes), set(excluded_segments)
  if not train_routes or not val_routes or train_routes & val_routes:
    raise ValueError('Choose distinct training and validation routes before labelling')
  if sha(teacher.read_bytes()) != OFFICIAL or destination.exists() or source == destination:
    raise ValueError('Use the pinned teacher and a new dataset directory')
  candidates, errors = [], []
  for archive in sorted(source.glob('sidevision-event-*.zip')):
    try:
      if archive.is_symlink() or archive.stat().st_size > 256 * 1024 * 1024:
        continue
      with zipfile.ZipFile(archive) as z:
        event = json.loads(z.read('event.json'))
        route = event.get('route_id')
        split = 'train' if route in train_routes else 'val' if route in val_routes else None
        if split is None:
          continue
        for line in z.read('observations.jsonl').decode().splitlines():
          row = json.loads(line)
          image = row.get('image')
          frame, segment = row.get('source_frame_id'), row.get('source_segment_index')
          if not isinstance(image, str) or not image.startswith('images/') or not image.endswith('.jpg') or '..' in image:
            continue
          if type(frame) is not int or type(segment) is not int or row.get('route_id') != route:
            continue
          if (route, segment) in excluded_segments:
            continue
          info = z.getinfo(image)
          if info.file_size > 4 * 1024 * 1024:
            continue
          # Source-frame buckets deduplicate overlapping event windows.
          candidates.append(
            {'archive': str(archive), 'image': image, 'route': route, 'segment': segment, 'frame': frame, 'split': split, 'bucket': frame // 20}
          )
    except (OSError, ValueError, KeyError, zipfile.BadZipFile) as exc:
      errors.append({'archive': str(archive), 'error': type(exc).__name__})
  unique = {}
  for row in candidates:
    unique.setdefault((row['route'], row['bucket']), row)
  chosen = []
  for split, limit in (('train', max_train), ('val', max_val)):
    rows = [r for r in unique.values() if r['split'] == split]
    rows.sort(key=lambda r: sha(f"{r['route']}:{r['frame']}".encode()))
    chosen.extend(rows[:limit])
  if not chosen or not {r['split'] for r in chosen} == {'train', 'val'}:
    raise ValueError('Both independent route groups must contain source images')
  destination.mkdir(parents=True)
  model = YOLO(str(teacher))
  manifest, seen_images, archive_hashes = [], set(), {}
  for index, row in enumerate(chosen):
    with zipfile.ZipFile(row['archive']) as z:
      data = z.read(row['image'])
    digest = sha(data)
    if digest in seen_images:
      continue
    seen_images.add(digest)
    image_path = destination / 'images' / row['split'] / f'{digest}.jpg'
    label_path = destination / 'labels' / row['split'] / f'{digest}.txt'
    image_path.parent.mkdir(parents=True, exist_ok=True)
    label_path.parent.mkdir(parents=True, exist_ok=True)
    image_path.write_bytes(data)
    with Image.open(image_path) as im:
      if im.width * im.height > 8_000_000 or im.format != 'JPEG':
        raise ValueError('Unexpected source image')
    result = model.predict(str(image_path), imgsz=640, conf=0.30, iou=0.6, device=0, verbose=False, max_det=100)[0]
    boxes, labels = result.boxes, []
    for cls, xywh in zip(boxes.cls.tolist(), boxes.xywhn.tolist(), strict=True):
      labels.append(str(int(cls)) + ' ' + ' '.join(f'{x:.7f}' for x in xywh))
    label_path.write_text('\n'.join(labels) + ('\n' if labels else ''), encoding='utf-8')
    if row['archive'] not in archive_hashes:
      archive_hashes[row['archive']] = sha(Path(row['archive']).read_bytes())
    manifest.append(
      dict(**row, archive_sha256=archive_hashes[row['archive']], image_sha256=digest, label_sha256=sha(label_path.read_bytes()), boxes=len(labels))
    )
    if index % 100 == 0:
      print('teacher', index, 'of', len(chosen), flush=True)
  record(
    destination / 'manifest.json',
    {
      'schema': 'n16-cutin-pseudo-training-v1',
      'label_kind': 'official YOLO26s teacher, not human ground truth',
      'teacher_sha256': OFFICIAL,
      'inference_size': 640,
      'confidence': 0.30,
      'held_out_segments': sorted(excluded_segments),
      'train_routes': sorted(train_routes),
      'validation_routes': sorted(val_routes),
      'route_counts': dict(Counter(r['route'] for r in manifest)),
      'records': manifest,
      'errors': errors,
    },
  )
  with (destination / 'data.yaml').open('x', encoding='utf-8') as f:
    json.dump({'path': destination.as_posix(), 'train': 'images/train', 'val': 'images/val', 'names': model.names}, f)
  print('dataset', len(manifest), dict(Counter(r['split'] for r in manifest)), flush=True)


def train(dataset, teacher, output, epochs):
  from ultralytics import YOLO
  import torch

  dataset, teacher, output = dataset.resolve(strict=True), teacher.resolve(strict=True), output.absolute()
  manifest = json.loads((dataset / 'manifest.json').read_bytes())
  if sha(teacher.read_bytes()) != OFFICIAL or output.exists() or not torch.cuda.is_available():
    raise ValueError('Pinned teacher, CUDA and an unused output directory are required')
  for row in manifest['records']:
    if sha((dataset / 'images' / row['split'] / f"{row['image_sha256']}.jpg").read_bytes()) != row['image_sha256']:
      raise ValueError('Dataset image changed')
    if sha((dataset / 'labels' / row['split'] / f"{row['image_sha256']}.txt").read_bytes()) != row['label_sha256']:
      raise ValueError('Dataset label changed')
  model = YOLO(str(teacher))
  model.train(
    data=str(dataset / 'data.yaml'),
    project=str(output.parent),
    name=output.name,
    epochs=epochs,
    imgsz=384,
    batch=8,
    device=0,
    workers=2,
    rect=True,
    amp=False,
    cache=False,
    optimizer='AdamW',
    lr0=0.0005,
    lrf=0.1,
    freeze=10,
    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,
    degrees=0.0,
    translate=0.05,
    scale=0.15,
    fliplr=0.5,
    hsv_h=0.01,
    hsv_s=0.3,
    hsv_v=0.2,
    close_mosaic=0,
    seed=261216,
    deterministic=True,
    patience=6,
    plots=False,
    save=True,
    save_period=-1,
    val=True,
  )
  best = output / 'weights/best.pt'
  record(
    output / 'lineage.json',
    {
      'schema': 'n16-cutin-candidate-lineage-v1',
      'teacher_sha256': OFFICIAL,
      'dataset_manifest_sha256': sha((dataset / 'manifest.json').read_bytes()),
      'checkpoint_sha256': sha(best.read_bytes()),
      'gpu': torch.cuda.get_device_name(0),
      'vehicle_deployment': False,
      'note': 'Pseudo-label agreement is not independent accuracy.',
    },
  )


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('action', choices=('prepare', 'train'))
  parser.add_argument('--source', type=Path)
  parser.add_argument('--dataset', type=Path, required=True)
  parser.add_argument('--teacher', type=Path, required=True)
  parser.add_argument('--output', type=Path)
  parser.add_argument('--epochs', type=int, default=12)
  parser.add_argument('--train-route', action='append', default=[])
  parser.add_argument('--validation-route', action='append', default=[])
  parser.add_argument('--exclude-segment', action='append', default=[], metavar='ROUTE:SEGMENT')
  args = parser.parse_args()
  if Path('/TICI').exists() or Path('/etc/nv_tegra_release').exists():
    raise RuntimeError('Candidate learning runs on the PC, never on a driving device')
  os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
  if args.action == 'prepare':
    if args.source is None:
      parser.error('--source is required for preparation')
    excluded = [(route, int(segment)) for item in args.exclude_segment for route, segment in [item.rsplit(':', 1)]]
    prepare(args.source, args.dataset, args.teacher, args.train_route, args.validation_route, excluded)
  else:
    if args.output is None or not 1 <= args.epochs <= 100:
      parser.error('--output and 1..100 epochs are required')
    train(args.dataset, args.teacher, args.output, args.epochs)


if __name__ == '__main__':
  main()
