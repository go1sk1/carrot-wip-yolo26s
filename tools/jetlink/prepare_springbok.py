"""Build a self-contained Springbok cache on an idle Jetson, without activating it.

Run python -m tools.jetlink.prepare_springbok from the source checkout in the
Jetlink venv on the target Orin, with inference services stopped.
The output directory must be new. Only the normal signed host updater may
select a release. Never copy the test host's last-loaded or pending state.
"""
import argparse
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from tools.jetlink import update_host  # noqa: TID251  Standalone Jetson tools.

ROOT = Path(__file__).resolve().parents[2]
CATALOG = ROOT / 'openpilot/selfdrive/modeld/model_catalog'
MODEL = '833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432'
HOST = 'db046c12b59cd8311471adb6fa7a37c81b0b16e1'


def read_catalog(directory=CATALOG):
  manifest = json.loads((directory / 'springbock-release.json').read_bytes())
  spec = json.loads((directory / 'springbock.json').read_bytes())
  if update_host.selected_commit(manifest) != HOST or manifest['model']['sha256'] != MODEL:
    raise ValueError('Expected the signed Springbok host and model')
  if spec['sha256'] != MODEL or spec['nbytes'] != manifest['model']['size']:
    raise ValueError('Springbok specification and signed model do not match')
  return manifest, spec


def copy_verified(source, target, item):
  if source.stat().st_size != item['size']:
    raise ValueError(f'Unexpected size for {source.name}')
  shutil.copyfile(source, target)
  with source.open('rb') as stream:
    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
  if update_host.digest(target) != item['sha256']:
    raise ValueError(f'SHA-256 mismatch for {source.name}')


def build(cache_dir, spec, timing):
  # Exit this process before starting the signed release in its own interpreter.
  import ctypes
  # A native builder failure must not fill the protected image's small
  # writable overlay with a multi-GB core. This applies only to this child.
  if ctypes.CDLL(None).prctl(4, 0, 0, 0, 0) != 0:  # PR_SET_DUMPABLE
    raise OSError('Cannot disable converter core dumps')
  os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
  sys.path.insert(0, str(ROOT / 'third_party/jetlink'))
  from jetlink.server.backends.trt import TrtBackend
  from jetlink.server.backends.trt.build import build_engine
  from jetlink.server.cache import EngineCache
  from jetlink.spec import spec_from_onnx

  backend = TrtBackend()
  if backend.tag() != 'trt10.3.0.Orin-sm87':
    raise ValueError('Requires Orin sm87 with TensorRT 10.3.0')
  cache = EngineCache(cache_dir, backend)
  onnx = cache.model_path(MODEL)
  if spec_from_onnx(str(onnx), spec['frame_skip']).to_dict() != spec:
    raise ValueError('ONNX input, state or output layout mismatch')
  entry = cache.entry(MODEL)
  build_engine(onnx, entry.path, fp16=True, optimization_level=3, workspace=256 << 20,
               timing_cache=timing, meta_extra={'spec': spec, 'source_sha256': MODEL}, isolate_patch=True)


def prepare(onnx, bundle, output, timing_cache=None):
  from tools.jetlink.finalize_sd_image import extract_bundle  # noqa: TID251  Standalone Jetson tools.

  manifest, spec = read_catalog()
  if output.exists() or output.is_symlink():
    raise FileExistsError(output)
  if os.geteuid() == 0:
    raise PermissionError('Run as the unprivileged Jetlink user')
  update_host.check_runtime(manifest)
  for service in ('carrot-jetlink', 'n16-cutin-observer'):
    state = subprocess.check_output(['systemctl', 'show', service, '-p', 'MainPID', '--value'], text=True).strip()
    if state != '0':
      raise RuntimeError(f'{service} is running. Use an idle host for the build.')
  with tempfile.TemporaryDirectory(dir=output.parent, prefix='.springbok-') as folder:
    work = Path(folder).resolve()
    package = work / 'package'
    release = work / 'release'
    cache = work / 'cache'
    (package / 'updates').mkdir(parents=True)
    (cache / 'models').mkdir(parents=True)
    release.mkdir()
    archive = package / 'updates' / (HOST + '.tar.gz')
    copy_verified(bundle, archive, manifest['bundle'])
    copy_verified(onnx, cache / 'models' / (MODEL[:16] + '.onnx'), manifest['model'])
    extract_bundle(archive, release)
    update_host.check_bundle(release, manifest)
    if json.loads((release / 'openpilot/selfdrive/modeld/jetlink/jetson_model.json').read_bytes()) != spec:
      raise ValueError('Host and comma contracts differ')
    timing = None
    if timing_cache:
      timing = work / 'timing.cache'
      shutil.copyfile(timing_cache, timing)
    worker = multiprocessing.get_context('spawn').Process(target=build, args=(cache, spec, timing))
    worker.start()
    worker.join()
    if worker.exitcode:
      raise RuntimeError('TensorRT conversion failed')
    plan, = (cache / 'engines').glob('*.plan')
    plan_hash = update_host.digest(plan)
    probe = subprocess.run([sys.executable, '-B', str(release / 'tools/jetlink/probe_release.py'), str(cache)],
                           check=True, timeout=960, stdout=subprocess.PIPE, text=True, cwd=release)
    if 'CANDIDATE_PROBE_OK ' + MODEL not in probe.stdout.splitlines() or update_host.digest(plan) != plan_hash:
      raise ValueError('Signed host did not validate the original engine')
    (package / 'cache').mkdir()
    for name in ('engines', 'models'):
      (cache / name).rename(package / 'cache' / name)
    for name in ('springbock.json', 'springbock-release.json'):
      shutil.copyfile(CATALOG / name, package / name)
    sums = [f'{update_host.digest(p)}  {p.relative_to(package)}' for p in sorted(package.rglob('*')) if p.is_file()]
    (package / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    package.rename(output)
    print('CANDIDATE_PROBE_OK', MODEL, plan_hash)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--onnx', type=Path, required=True)
  parser.add_argument('--bundle', type=Path, required=True)
  parser.add_argument('--output', type=Path, required=True)
  parser.add_argument('--timing-cache', type=Path)
  args = parser.parse_args()
  prepare(args.onnx, args.bundle, args.output, args.timing_cache)
