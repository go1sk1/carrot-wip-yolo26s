"""Read-only capture identity for Sidevision review packages; no control inputs."""
import re
import asyncio
import hashlib
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=128)
def file_hash(path, size, modified):
  digest = hashlib.sha256()
  with Path(path).open('rb') as source:
    while chunk := source.read(1024*1024): digest.update(chunk)
  return digest.hexdigest()


def build_status(params, root=None):
  onroad = False
  route = None
  if params is not None:
    try:
      onroad = bool(params.get_bool("IsOnroad"))
      value = params.get("CurrentRoute")
      if isinstance(value, bytes):
        value = value.decode("utf-8", errors="strict")
      if onroad and isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,96}", value):
        route = value
    except (ValueError, UnicodeError, OSError, RuntimeError):
      route = None
  segments = []
  if route and root is not None:
    try:
      for path in Path(root).iterdir():
        if path.name.startswith(route + '--') and not path.is_symlink():
          suffix = path.name[len(route) + 2:]
          if suffix.isdigit() and path.is_dir(): segments.append(int(suffix))
    except OSError:
      pass
  return {"schema": "sidevision-review-status-v1", "mode": "observation-only",
          "control_input_supported": False, "is_onroad": onroad, "route_id": route,
          "active_segment": max(segments) if segments else None,
          "candidate_truth": "human-review-required"}


async def status(request):
  from aiohttp import web
  from ..config import DASHCAM_ROOT
  result = await asyncio.to_thread(build_status, request.app.get("params"), DASHCAM_ROOT)
  return web.json_response(result, headers={"Cache-Control": "no-store"})


def log_catalog(root, route, first, last):
  """Only finalized original rlogs. Bounded request, no decompression or writes."""
  if not re.fullmatch(r'[A-Za-z0-9_-]{1,96}', route) or not 0 <= first <= last <= 100000 or last-first > 4:
    raise ValueError('Invalid route/segment range')
  result = []
  for index in range(first, last+1):
    segment = f'{route}--{index}'; directory = Path(root)/segment
    item = {'segment': segment, 'index': index, 'exists': False, 'closed': False}
    if directory.is_dir() and not directory.is_symlink():
      item['exists'] = True
      children = list(directory.iterdir())
      if not any(p.name.endswith('.lock') for p in children):
        for name in ('rlog.zst', 'rlog.bz2', 'rlog'):
          path = directory/name
          if not path.is_file() or path.is_symlink(): continue
          before = path.stat()
          if not 0 < before.st_size <= 256*1024**2: continue
          digest = file_hash(str(path), before.st_size, before.st_mtime_ns)
          after = path.stat()
          if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            item.update(closed=True, name=name, bytes=after.st_size, sha256=digest)
          break
    result.append(item)
  return {'schema': 'sidevision-rlog-catalog-v1', 'route_id': route, 'segments': result}


async def logs(request):
  from aiohttp import web
  from ..config import DASHCAM_ROOT
  try:
    result = await asyncio.to_thread(log_catalog, DASHCAM_ROOT, request.query.get('route',''),
        int(request.query.get('first','-1')), int(request.query.get('last','-1')))
    return web.json_response(result, headers={'Cache-Control': 'no-store'})
  except (ValueError, OSError) as exc:
    return web.json_response({'error': str(exc)}, status=400)


def register(app):
  app.router.add_get("/api/sidevision/review_status", status)
  app.router.add_get("/api/sidevision/rlogs", logs)
