"""Read-only, bounded viewer diagnostics. No GPU calls or service mutations."""
import math
import os
import re
import time
from pathlib import Path

SCHEMA = 'sidevision-viewer-diagnostics-v1'
MESSAGES = {
    'receiving': '객체인식 영상을 수신하고 있습니다.',
    'cooperative_not_configured': '젯슨 분산 처리 설정을 확인해야 합니다.',
    'preparation_failed': '객체인식 모델 초기 준비에 실패했습니다. 아래 진단 정보를 확인해 주세요.',
    'needs_initial_preparation': '객체인식 모델 초기 준비가 끝나지 않았습니다.',
    'resident_unavailable': '객체인식 모델 서비스에 연결하지 못했습니다. 서비스 진단을 확인해 주세요.',
    'resident_failed': '객체인식 모델 실행 오류가 발생했습니다. 진단 기록을 확인해 주세요.',
    'scheduler_unavailable': '콤마 USB 연결 상태를 읽을 수 없습니다.',
    'scheduler_stale': '콤마 USB 상태가 갱신되지 않아 인식을 기다립니다.',
    'usb_wait': '콤마 USB 연결을 기다립니다.',
    'vision_ready': '젯슨 YOLO에서 새 영상을 기다립니다.',
    'camera_waiting': '카메라 영상을 기다립니다. 콤마 Offroad 대기 화면에서는 영상이 나오지 않습니다.',
    'camera_update_needed': '콤마 영상이 들어오지 않습니다. 주차 후 콤마 업데이트와 재시작을 확인해 주세요.',
    'camera_recovery': 'USB 도로 카메라 영상을 요청하고 있습니다.',
    'camera_source_missing': '콤마 도로 카메라에서 새 원본 프레임을 받지 못했습니다.',
    'camera_usb_error': 'USB 도로 카메라 연결을 다시 시도하고 있습니다. WebRTC 예비 영상도 기다리고 있습니다.',
}


def runtime_revision(module_path=__file__):
    """Report the loaded immutable source, never the mutable active pointer."""
    source = Path(module_path).absolute().parents[2]
    if source.parent.name == 'releases' and source.parent.parent.name == 'app-updater':
        return source.name
    return 'development'


def finite(value):
    return value if type(value) in (float, int) and math.isfinite(value) else None


def resident_runtime(detector):
    expected = runtime_revision()
    running = getattr(detector, 'worker_revision', None)
    pid = getattr(detector, 'worker_pid', None)
    if not isinstance(running, str) or not running:
        running = None
        if type(pid) is int and pid > 0:
            try:
                # Older workers lack a version field. Read their loaded directory,
                # never the selected release pointer or a new module on disk.
                cwd = Path(os.readlink('/proc/'+str(pid)+'/cwd'))
                if cwd.parent.name == 'releases' and cwd.parent.parent.name == 'app-updater':
                    running = cwd.name
            except OSError:
                pass
    pending = bool(running and expected != 'development' and running != expected)
    return {'running_revision': running, 'expected_revision': expected,
            'restart_required': pending,
            'message': '인식 서비스 업데이트 적용 대기 · 정차·주행보조 해제 후 설정의 젯슨 재부팅을 실행하세요.' if pending else ''}


def snapshot(observer, clock=time.monotonic):
    now = clock()
    detector = observer.detector
    cooperative = bool(getattr(observer.args, 'cooperative_schedule', None))
    resident = bool(getattr(observer.args, 'resident_socket', None))
    prepared = getattr(detector, 'cooperative_prepared', False) is True
    error = str(observer.preparation_error)[:250] if observer.preparation_error else None
    state = observer.state
    scheduler = getattr(detector, 'scheduler', None)
    raw = {}
    if cooperative and scheduler is not None:
        try:
            # read_state does not reopen the CUDA worker's lock descriptor.
            value = scheduler.read_state()
            if isinstance(value, dict): raw = value
        except (OSError, ValueError, TypeError):
            pass
    updated = finite(raw.get('updated'))
    age = None if updated is None else finite(now - updated)
    host = raw.get('host_revision')
    if not isinstance(host,str) or not re.fullmatch(r'[0-9]{4}\.[0-9]{2}\.[0-9]{2}\.[0-9]{1,6}',host):
        host = None
    handoff = raw.get('handoff_status')
    if handoff not in ('verified','backend_mismatch','runtime_mismatch','helper_mismatch','selection_unavailable'):
        handoff = None
    schedule = {
        'host_revision': host, 'handoff_status': handoff,
        'present': bool(raw), 'age_ms': None if age is None else round(age * 1000),
        'enabled': raw.get('enabled') if type(raw.get('enabled')) is bool else None,
        'busy': raw.get('busy') if type(raw.get('busy')) is bool else None,
        **{key: finite(raw.get(key)) for key in ('frames', 'last_wait_ms', 'max_wait_ms', 'timeouts',
            'probe_frames', 'handoffs', 'stream_deferrals', 'handoff_errors', 'last_reply_overlap_ms')},
    }
    code = state
    video = getattr(observer, 'video_diagnostics', {})
    road = video.get('road') or {}
    if (state == 'camera_waiting' and video.get('connection') == 'connected' and road
            and getattr(observer, 'runtime_diagnostics', {}).get('is_onroad') in (True, 1)):
        if not road.get('usb_supported'): code = 'camera_update_needed'
        elif road.get('usb_error') == 'camera_timeout': code = 'camera_source_missing'
        elif road.get('usb_error'): code = 'camera_usb_error'
        elif road.get('usb_attempts'): code = 'camera_recovery'
    if state == 'vision_waiting':
        if not cooperative: code = 'cooperative_not_configured'
        elif error: code = 'preparation_failed'
        elif not prepared:
            code = ('resident_failed' if getattr(detector,'worker_error',None) else 'resident_unavailable') if resident else 'needs_initial_preparation'
        elif not raw: code = 'scheduler_unavailable'
        elif age is None or not 0 <= age < 2.5: code = 'scheduler_stale'
        elif raw.get('enabled') is False: code = 'usb_wait'
        else: code = 'vision_ready'
    from .core import timing_summary
    detections = getattr(observer,'detection_counts',None)
    recorder = getattr(getattr(observer,'recorder',None),'state',{})
    camera_session = getattr(observer,'session_id',None)
    from .cpu_detector import backend_status
    return {
        'vehicle_detector':backend_status(detector) if detector is not None else None,
        'pipeline':{'receive_to_result':timing_summary(getattr(observer,'local_latency',[])),
                    'perception_processing':timing_summary(getattr(observer,'processing',[])),
                    'camera_preview':dict(getattr(getattr(observer,'camera_preview',None),'metrics',{})),
                    'last_camera_age_ms':None if getattr(observer,'last_frame_at',None) is None else round((now-observer.last_frame_at)*1000),
                    'camera_to_receive_ms':None,'browser_delivery_ms':'reported in viewing browser'},
        'camera_detections':dict(detections) if camera_session and detections and detections['session']==camera_session else None,
        'recording':{k:recorder[k] for k in ('state','capture_mode','frames_accepted','frames_saved','frames_dropped',
                     'waiting_frames','required_bytes','free_bytes','reserve_bytes') if k in recorder},
        'last_connection_error':getattr(observer,'last_connection_error',None),
        'video_connection':dict(getattr(observer,'video_diagnostics',{})),
        'last_gpu_deferred':getattr(observer,'last_gpu_deferred',None),
        'recent_transitions':list(getattr(observer,'transition_history',[])),
        'schema': SCHEMA, 'read_only': True, 'viewer_revision': runtime_revision(),
        'state': state, 'wait_code': code,
        'message': MESSAGES.get(code, str(observer.reason)[:300]),
        'observer_pid': os.getpid(), 'uptime_s': round(max(0, now - observer.started), 1),
        'cooperative_enabled': cooperative, 'cooperative_prepared': prepared,
        'preparation_error': error, 'scheduler': schedule,
        'resident':{'enabled':resident,'worker_pid':getattr(detector,'worker_pid',None),
                    'engine_sha256':getattr(detector,'worker_engine_sha256',None),
                    'profile_sha256':getattr(detector,'worker_profile_sha256',None),
                    **resident_runtime(detector),
                    'error':getattr(detector,'worker_error',None),'control_max_fps':getattr(detector,'control_max_fps',None),
                    'control_cadence':getattr(detector,'control_cadence',{}),
                    'yuv_frames':getattr(detector,'yuv_frames',None),
                    'center_uploads':getattr(detector,'center_uploads',None),
                    'early_observation_supported':getattr(detector,'early_observation_supported',False),
                    'mode':raw.get('mode')},
        'prepare_attempts':getattr(observer,'prepare_attempts',None),
        'prepare_last_deferred':getattr(observer,'prepare_last_deferred',None),
        'comma':dict(getattr(observer,'runtime_diagnostics',{})),
        'trial_capture':observer.trial.status() if getattr(observer,'trial',None) else
                        {'enabled':False,'reason':getattr(observer,'trial_error',None)},
        'counts': {key: finite(observer.counts.get(key)) for key in
            ('received', 'processed', 'gpu_deferred', 'stale_dropped', 'control_queue_dropped', 'replaced_before_gpu',
             'stream_requests', 'reconnections', 'recording_errors','queue_dropped','output_waited','evidence_stale')},
    }
