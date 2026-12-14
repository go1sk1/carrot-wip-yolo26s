from __future__ import annotations

from typing import Any

from aiohttp import web
from openpilot.common.jetlink_status import diagnostics as jetlink_diagnostics
from openpilot.common.egpu_recovery_status import read_status as read_egpu_recovery

from openpilot.selfdrive.modeld.big_model import active_manifest, active_model_compiled, model_cache_dir
from openpilot.selfdrive.modeld.big_model_status import read_big_model_status
from openpilot.selfdrive.modeld.egpu_worker_progress import current_failure, saved_failure
from openpilot.selfdrive.modeld.egpu_rejection import rejection_status

from ..services.params import HAS_PARAMS, Params


def _params_bool(params: Any, key: str) -> bool:
  try:
    return bool(params.get_bool(key))
  except Exception:
    return False


def build_status_payload(params: Any | None = None) -> dict[str, Any]:
  params = params if params is not None else (Params() if HAS_PARAMS and Params is not None else None)
  hardware_seen = _params_bool(params, "UsbGpuHardwareSeen") if params is not None else False
  if not hardware_seen:
    return {"ok": True, "available": False}

  from openpilot.common.big_model_catalog import selected
  if selected().get('jetson_only'):
    return {'ok': True, 'available': False, 'reason': 'selected_model_jetson_only'}

  status = read_big_model_status(model_cache_dir()) or {}
  manifest = active_manifest()
  # Status describes the model being updated; active_manifest can still refer
  # to the previous model until the new download passes verification.
  same_model = manifest is not None and (not status or status.get("sha256") == manifest.sha256)
  phase = status.get("state")
  updating = phase in {"checking", "downloading", "verifying", "compiling", "error", "waiting_for_network", "installing"}
  try:
    compiled = active_model_compiled() if same_model and not updating else False
  except Exception:
    compiled = False
  if updating:
    state = phase
  elif compiled:
    state = "installed" if phase == "installed" else "compiled"
  elif same_model:
    state = "waiting_for_ignition" if phase == "waiting_for_ignition" else "ready"
  else:
    state = "checking"
  fallback_size = manifest.size if same_model else 0
  downloaded = int(status.get("downloaded_bytes", fallback_size))
  total = int(status.get("total_bytes", fallback_size))
  progress = round(min(100.0, max(0.0, downloaded * 100.0 / total)), 1) if total > 0 else None
  engaged = _params_bool(params, "IsEngaged") if params is not None else False
  active = (_params_bool(params, "UsbGpuActive") and not _params_bool(params, "UsbGpuLoading")) if params is not None else False
  error_code, detail = status.get('error_code'), status.get('detail')
  blocked = manifest is not None and (model_cache_dir() / 'precompiled' / manifest.sha256 / 'rejected').exists()
  rejection = rejection_status(model_cache_dir() / 'precompiled' / manifest.sha256) if same_model else {'blocked': False}
  if params is not None and _params_bool(params, 'UsbGpuStartupFailed') and not active:
    failure = current_failure(model_cache_dir(), manifest.sha256) if manifest else {}
    state, error_code = 'error', failure.get('error_code', 'runtime')
    worker = failure.get('worker') or {}
    stage = worker.get('stage')
    detail = f'Last worker stage: {stage}' if isinstance(stage, str) else None

  recovery = read_egpu_recovery() if not active else {}
  if recovery and recovery['state'] in ('waiting', 'recovering', 'ready'):
    state = 'recovery_ready' if recovery['state'] == 'ready' else 'recovering'
    error_code, detail = None, None
  elif recovery.get('state') == 'stopped':
    state, error_code, detail = 'recovery_stopped', None, None

  if blocked and same_model and not active:
    compiled = False
    state, error_code = 'error', 'rejected'
    detail = rejection.get('error')
  rejection['can_request'] = bool(rejection.get('can_request') and same_model and not active and not engaged and
                                 params is not None and _params_bool(params, 'IsOffroad') and
                                 not _params_bool(params, 'IsOnroad') and not _params_bool(params, 'UsbGpuLoading') and
                                 phase not in {'checking', 'downloading', 'verifying', 'compiling', 'installing', 'waiting_for_network'} and
                                 recovery.get('state') not in {'waiting', 'recovering', 'ready'})

  from openpilot.common.big_model_catalog import catalog
  displayed_sha = status.get('sha256') if status else (manifest.sha256 if manifest is not None else None)
  entry = next((row for row in catalog().values() if row.get('egpu') and row['egpu']['sha256'] == displayed_sha), None)
  return {
    "ok": True,
    "available": True,
    "display_name": entry['name'] if entry else None,
    "state": state,
    "model_id": status.get("model_id") if status else (manifest.model_id if manifest is not None else None),
    "sha256": status.get("sha256") if status else (manifest.sha256 if manifest is not None else None),
    "downloaded_bytes": downloaded,
    "total_bytes": total,
    "progress": progress,
    "detail": detail,
    "error_code": error_code,
    "retry_count": status.get("retry_count", 0),
    "retry_in_seconds": status.get("retry_in_seconds", 0),
    "active": active,
    "recovery": recovery,
    "rejection": rejection,
    "started_at": status.get("started_at"),
    "updated_at": status.get("updated_at"),
    "compiled": compiled,
    "engaged": engaged,
    "can_restart": not blocked and error_code != 'rejected' and not recovery and same_model and not compiled and not engaged and state not in {
      "checking", "downloading", "verifying", "compiling", "waiting_for_network", "installing",
    },
  }


async def api_status(_request: web.Request) -> web.Response:
  from openpilot.common.sidevision_split import library
  return web.json_response({'ok': True, 'available': False, 'jetlink': jetlink_diagnostics(),
                            'library': library(editable=True)}, headers={'Cache-Control': 'no-store'})


async def api_diagnostics(_request: web.Request) -> web.Response:
  manifest = active_manifest()
  failure = saved_failure(model_cache_dir(), manifest.sha256) if manifest else {}
  if not failure:
    return web.json_response({'ok': False, 'error': 'No matching saved eGPU failure report.'}, status=404)
  return web.json_response({'model_id': manifest.model_id, 'sha256': manifest.sha256, 'failure': failure},
                           headers={'Cache-Control': 'no-store',
                                    'Content-Disposition': 'attachment; filename="egpu-diagnostics.json"'})


async def api_library(request: web.Request) -> web.Response:
  from openpilot.common.sidevision_split import library
  from openpilot.selfdrive.modeld.model_switch import ERRORS
  from .sidevision_model import select_guarded
  if request.content_type != 'application/json' or request.headers.get('Origin', f'{request.scheme}://{request.host}') != f'{request.scheme}://{request.host}':
    raise web.HTTPForbidden(text='Same-origin JSON required')
  try:
    body = await request.json()
    if not isinstance(body, dict) or set(body) != {'action', 'model'} or body['action'] != 'select':
      raise ValueError('unknown_model')
    await select_guarded(request, body['model'])
    return web.json_response({'ok': True, 'library': library(editable=True)}, headers={'Cache-Control': 'no-store'})
  except (ValueError, OSError) as exc:
    return web.json_response({'ok': False, 'error': ERRORS.get(str(exc), '주행 모델 선택을 저장하지 못했습니다.')}, status=409)


async def unavailable(_request: web.Request) -> web.Response:
  return web.json_response({'ok': False, 'error': 'eGPU 설치는 지원하지 않습니다.'}, status=409)


def register(app: web.Application) -> None:
  app.router.add_get("/api/egpu/model", api_status)
  app.router.add_post("/api/egpu/model/library", api_library)
  app.router.add_get("/api/egpu/model/diagnostics", api_diagnostics)
  app.router.add_post("/api/egpu/model/retry-verification", unavailable)
  app.router.add_post("/api/egpu/model/compile-restart", unavailable)
