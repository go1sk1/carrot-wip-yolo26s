"""Direct LAN preview of the existing observer's completed frames."""
import asyncio
import base64
import json
import logging
from pathlib import Path
import time

from aiohttp import web


class Preview:
    """A bounded latest frame, shared by all browsers on the observer event loop."""
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.frame = None
        self.video = None
        self.video_jpeg = b''
        self.last_requested = 0
        self.published_at = None
        self.changed = asyncio.Event()
        self.video_changed = asyncio.Event()
        self.result_changed = asyncio.Event()

    def publish(self, record, jpeg):
        now = self.clock()
        if len(jpeg) > 2 * 1024 * 1024:
            self.frame = None
            self.changed.set()
            self.changed = asyncio.Event()
            return
        self.frame = {
            'session': record['session'], 'index': record['index'],
            'width': record['width'], 'height': record['height'],
            'received': record['received_monotonic_s'],
            'detections': record['detections'][:300],
            'processing_ms': record['processing_ms'],
            'receive_to_result_ms': record['receive_to_result_ms'],
            'source_frame_id': record.get('source_frame_id'),
            'cutin_observation':record.get('cutin_observation'),
            'model_road':record.get('model_road'),
            'road_layers':record.get('road_layers'),
            'road_layers_error':record.get('road_layers_error'),
            'trial_capture': {k:v for k,v in record.get('trial_capture',{}).items() if k!='source_context'},
            'native_comparison': {k:v for k,v in record.get('native_comparison',{}).items() if k!='native_telemetry'},
            'control_application':record.get('control_application'),
            'shadow_decision': {k:v for k,v in record.get('shadow_decision',{}).items()
                                if k not in ('source_context','candidate_plan','baseline_plan','coefficients')},
            'jpeg': base64.b64encode(jpeg).decode('ascii'),
        }
        self.result_changed.set();self.result_changed=asyncio.Event()
        self.published_at = now
        # Keep exactly one completed, image/boxes-matched result. Slow clients
        # skip intermediate results instead of building a playback backlog.
        self.changed.set()
        self.changed = asyncio.Event()

    def publish_video(self, record, jpeg):
        if len(jpeg)>2*1024*1024:return
        self.video={**record,'jpeg':None}
        self.video_jpeg=jpeg
        self.video_changed.set();self.video_changed=asyncio.Event()
        self.changed.set();self.changed=asyncio.Event()

    async def next_snapshot(self, status, after, mode='live', seen=None, *, display=False):
        self.last_requested=time.monotonic()
        started=time.monotonic();changed=self.result_changed if mode=='overlays' else self.video_changed if mode=='video' else self.changed
        # Only the frame identity is needed before the wait. Avoid a second
        # base64 conversion of the video on every fallback HTTP request.
        value=self.snapshot(status(),mode,binary=True)
        frame=value['frame']
        if after and frame and after==str(frame['session'])+':'+str(frame['index']):
            try:await asyncio.wait_for(changed.wait(),.25)
            except asyncio.TimeoutError:pass
        waited=(time.monotonic()-started)*1000
        value=self.snapshot(status(),mode,display=display)
        value['server_wait_ms']=waited
        frame=value['frame']
        if frame and after==str(frame['session'])+':'+str(frame['index']):
            value['unchanged']=True;value['frame']=None
        recognition=value.get('recognition')
        if recognition and seen==str(recognition['session'])+':'+str(recognition['index']):
            value['recognition']={**recognition,'jpeg':None,'road_layers':None}
        return value

    def snapshot(self, state, mode='live', *, binary=False, display=False):
        now=self.clock()
        def fresh(frame):
            return (state['session'] is not None and frame is not None and frame['session']==state['session']
                    and 0<=now-frame['received']<=.75)
        recognition=self.frame if state['state']=='receiving' and fresh(self.frame) else None
        live=mode not in ('recognition','overlays') and (mode=='video' or self.video is not None)
        frame=self.video if live else recognition
        if mode=='overlays' and frame is not None:frame={**frame,'jpeg':None}
        allowed=state['state'] in ('receiving','vision_waiting','connecting','camera_waiting')
        valid=allowed and fresh(frame)
        if valid and live and not binary:
            frame={**frame,'jpeg':base64.b64encode(self.video_jpeg).decode('ascii')}
        if display and mode in ('video', 'overlays'):
            # Only the live viewer opts in. Full API results and recordings
            # retain the model context, telemetry and trial diagnostics.
            if valid and mode == 'overlays':
                fields = ('session', 'index', 'width', 'height', 'received', 'detections', 'road_layers',
                          'processing_ms', 'receive_to_result_ms', 'source_frame_id', 'cutin_observation')
                frame = {k: frame[k] for k in fields}
                native = recognition.get('native_comparison') or {}
                frame['native_comparison'] = {k: native[k] for k in
                    ('available', 'path_pixels', 'native_action', 'driving_model') if k in native}
            return {'state':state['state'], 'fresh':bool(valid), 'sampled_ms':now*1000,
                    'age_ms':round((now-frame['received'])*1000) if valid else None,
                    'frame':frame if valid else None, 'simulation':state.get('simulation',False)}
        return {'state':state['state'],'simulation':state.get('simulation',False),
                'trial_capture':state.get('trial_capture',{'enabled':False}),
                'reason':str(state.get('reason',''))[:300],'fresh':bool(valid),
                'age_ms':None if frame is None else round((now-frame['received'])*1000),
                'frame':frame if valid else None,'live_video':live,
                'recognition':recognition if live and mode!='video' else None,
                'recognition_age_ms':None if recognition is None else round((now-recognition['received'])*1000)}


def comma_display(sample, now):
    """Expose only display values, and never reuse a disconnected peer sample."""
    received = sample.get('received')
    if received is None or not 0 <= now - received <= 7:
        return {}
    row = sample['row']
    from .comma_performance import STATE, number
    result = {
        'age_ms': round((now - received) * 1000),
        'temperature_c': number(row.get('comma_max_temp_c'), 1, 160),
        'cpu_percent': number(row.get('comma_cpu_mean_percent'), 0, 100),
        'cpu_peak_percent': number(row.get('comma_cpu_peak_core_percent'), 0, 100),
        'gpu_percent': number(row.get('comma_gpu_percent'), 0, 100),
        'ram_percent': number(row.get('comma_memory_percent'), 0, 100),
    }
    if row.get('comma_thermal_state') in STATE:
        result['thermal_state'] = row['comma_thermal_state']
    for field in ('fan_target_percent', 'disk_free_percent'):
        value = number(row.get('comma_'+field), 0, 100)
        if value is not None:
            result[field] = value
    return result


def application(preview, status, installation_root=None, *, comma_endpoint=None, viewer_port=8787, diagnostics=None,
                diagnostic_details=None, track_bridge=None, cutin=None, display_status=None, cpu_trial=None):
    html = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')

    @web.middleware
    async def headers(request, handler):
        response = await handler(request)
        response.headers.update({
            'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
            'Referrer-Policy': 'no-referrer', 'X-Frame-Options': 'DENY',
            'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                      "style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; "
                                      "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        })
        return response

    async def page(request):
        return web.Response(text=html, content_type='text/html')

    hardware = {}
    comma_hardware = {}
    from .comma_performance import CoreHistory
    cores = getattr(getattr(track_bridge, 'comma_log', None), 'cores', None) or CoreHistory()
    capture_status = {'state':'waiting','interval_s':300}

    async def snapshot(request):
        after = request.query.get('after', '')[:160]
        mode = request.query.get('mode', 'live')
        display = request.query.get('view') == 'display' and mode in ('video', 'overlays')
        read_state = display_status if display and display_status else status
        args = (read_state, after, mode, request.query.get('seen','')[:160])
        if display:
            value = await preview.next_snapshot(*args, display=True)
            return web.json_response(value, dumps=lambda data: json.dumps(data, allow_nan=False, separators=(',', ':')))
        value = await preview.next_snapshot(*args)
        value['hardware'] = {**hardware,'age_ms':round((time.monotonic()-hardware['sampled_monotonic_s'])*1000)} if hardware else {}
        value['comma_hardware'] = comma_display(comma_hardware, time.monotonic())
        return web.json_response(value,
                                 dumps=lambda data: json.dumps(data, allow_nan=False))

    app = web.Application(middlewares=[headers], client_max_size=4096)
    app.router.add_get('/', page)
    app.router.add_get('/api/frame', snapshot)
    from .viewer_stream import add_routes as add_stream_routes
    add_stream_routes(app,preview,status,display_status=display_status)
    from .signal_preview import add_routes as add_signal_routes
    observer = getattr(track_bridge, 'observer', None)
    detector = getattr(observer, 'detector', None)
    signals = add_signal_routes(app, preview, display_status or status, installation_root,
                                detector if hasattr(detector, 'preview_signal') else None)

    async def preview_status(request):
        value=dict(status())
        value.pop('session',None)
        value['hardware']={**hardware,'age_ms':round((time.monotonic()-hardware['sampled_monotonic_s'])*1000)} if hardware else {}
        value['comma_hardware']=comma_display(comma_hardware,time.monotonic())
        return web.json_response(value)
    app.router.add_get('/api/preview-status',preview_status)
    if cutin is not None:
        from .app_update_ui import same_origin
        async def cutin_status(request):
            return web.json_response({'enabled':cutin.enabled, 'managed':True} if getattr(track_bridge,'cutin_managed',False) else {'enabled':cutin.enabled})
        async def cutin_setting(request):
            if not same_origin(request):
                raise web.HTTPForbidden()
            try:
                data=await request.json()
            except (ValueError,TypeError):
                raise web.HTTPBadRequest()
            if not isinstance(data,dict) or set(data)!={'enabled'} or type(data['enabled']) is not bool:
                raise web.HTTPBadRequest()
            if getattr(track_bridge,'cutin_managed',False):
                raise web.HTTPConflict()
            return web.json_response({'enabled':cutin.set_enabled(data['enabled'])})
        app.router.add_get('/api/cutin-observer',cutin_status)
        app.router.add_post('/api/cutin-observer',cutin_setting)
    async def trial_status(request):
        return web.json_response(status().get('trial_capture',{'enabled':False}),headers={'Cache-Control':'no-store'})
    app.router.add_get('/api/trial',trial_status)
    storage_cache={}
    if installation_root is not None:
        from .replay_ui import add_routes as add_replay_routes
        add_replay_routes(app,Path(installation_root)/'candidates')
        from .storage_policy import WRITE_HEADROOM, maintain, status as storage_status
        spool=Path(installation_root)/'candidates'
        async def storage_lifecycle(app):
            import os
            import threading
            from concurrent.futures import ThreadPoolExecutor
            def lower_priority():
                if hasattr(os,'setpriority') and hasattr(os,'PRIO_PROCESS') and os.path.isdir('/proc/self/task'):
                    try:os.setpriority(os.PRIO_PROCESS,threading.get_native_id(),19)
                    except OSError:pass
            worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix='record-rotation',initializer=lower_priority)
            async def monitor_storage():
                while True:
                    try:
                        value=await asyncio.get_running_loop().run_in_executor(
                            worker,lambda:maintain(spool,WRITE_HEADROOM,max_records=1))
                        storage_cache.clear();storage_cache.update(value)
                    except Exception as error:
                        storage_cache.update(error=str(error)[:180])
                    await asyncio.sleep(2)
            task=asyncio.create_task(monitor_storage())
            try:yield
            finally:
                task.cancel();await asyncio.gather(task,return_exceptions=True)
                await asyncio.to_thread(worker.shutdown)
        app.cleanup_ctx.append(storage_lifecycle)
        from .usb_activity import backup_active, manual_backup

        async def request_backup(request):
            from .app_update_ui import same_origin
            if not same_origin(request):
                raise web.HTTPForbidden()
            if request.content_length is None or request.content_length > 64:
                raise web.HTTPBadRequest()
            try:
                value = await request.json()
            except ValueError:
                raise web.HTTPBadRequest()
            if value != {'action':'start'}:
                raise web.HTTPBadRequest()
            result = await asyncio.to_thread(manual_backup, spool, start=True)
            code = 202 if result.get('started') else 409 if result.get('state')=='running' else 503
            return web.json_response(result, status=code, headers={'Cache-Control':'no-store'})

        app.router.add_post('/api/usb-backup', request_backup)

        async def storage_state(request):
            value=storage_cache or await asyncio.to_thread(storage_status,spool)
            active=await asyncio.to_thread(backup_active,spool)
            extra = {}
            if request.query.get('backup') == '1':
                extra['backup'] = await asyncio.to_thread(manual_backup, spool)
            return web.json_response({**value,**extra,'usb_backup_active':active},headers={'Cache-Control':'no-store'})
        app.router.add_get('/api/storage',storage_state)
        storage_setting_lock=asyncio.Lock()
        async def storage_setting(request):
            from .app_update_ui import same_origin
            if not same_origin(request):raise web.HTTPForbidden()
            if request.content_length is None or request.content_length>256:raise web.HTTPBadRequest()
            try:
                value=await request.json()
            except ValueError:
                raise web.HTTPBadRequest()
            # USB retention is independent of local recording rotation.
            if (not isinstance(value,dict) or set(value)!={'delete_after_usb'}
                    or any(type(v) is not bool for v in value.values())):raise web.HTTPBadRequest()
            from .storage_policy import configuration
            from .track_bridge import save_configuration
            async with storage_setting_lock:
                policy={**configuration(spool),**value}
                await asyncio.to_thread(save_configuration,Path(installation_root)/'sessions/recording-storage.json',policy)
                storage_cache.clear()
            return web.json_response(await asyncio.to_thread(storage_status,spool),headers={'Cache-Control':'no-store'})
        app.router.add_post('/api/storage',storage_setting)
    from .viewer_network import add_routes as add_network_routes
    add_network_routes(app, viewer_port)
    from .viewer_hotspot_test import add_routes as add_hotspot_test_routes
    add_hotspot_test_routes(app)
    details_task=None
    details_cache={}
    details_at=0
    async def collect_diagnostics():
        nonlocal details_task,details_cache,details_at
        value = diagnostics() if diagnostics else {'unavailable': True}
        if diagnostic_details is not None:
            if not details_at or time.monotonic()-details_at>=2:
                if details_task is None or details_task.done():
                    details_task=asyncio.create_task(asyncio.to_thread(diagnostic_details))
                details_cache=await asyncio.shield(details_task)
                details_at=time.monotonic()
            value={**value,**details_cache,'details_age_ms':round((time.monotonic()-details_at)*1000)}
        track = track_bridge.status() if track_bridge is not None else {'supported':False}
        if hasattr(track_bridge, 'strength_diagnostics'):
            strength = track.get('strength') or {}
            track['strength'] = {**track_bridge.strength_diagnostics(), 'confirmed':bool(strength),
                                 'saved':strength.get('saved'), 'session':strength.get('session')}
        if getattr(track_bridge, 'display_result', None):
            track['last_cutin_display'] = track_bridge.display_result
        if hasattr(track_bridge, 'input_diagnostics'):
            track['input_diagnostics'] = track_bridge.input_diagnostics()
            if isinstance(track['input_diagnostics'], dict):
                track['camera_cadence'] = track['input_diagnostics'].get('camera_cadence')
        if signals.resident is not None:
            value = dict(value, signal_cadence=dict(limit_fps=4, completed=signals.completed,
                                                   deferred=signals.deferred, ready=signals.resident.signal_ready))
        now = time.monotonic()
        comma = dict(value.get('comma') or {})
        comma['hardware'] = comma_display(comma_hardware, now)
        if hasattr(track_bridge, 'comma_log'):
            comma['status'] = track_bridge.comma_log.snapshot(now)
        comma['cpu_cores'] = cores.snapshot(now, comma.get('status') or {})
        value = {**value, 'comma':comma}
        if storage_cache:
            # Report space and lock pressure without paths or error text.
            value['recording_storage'] = dict(free_bytes=storage_cache.get('free_bytes'),
                low_space=storage_cache.get('low_space'), waiting=bool(storage_cache.get('waiting')),
                maintenance_error=bool(storage_cache.get('error')),
                last_action=(storage_cache.get('last_action') or {}).get('reason'))
        return {**value,'hardware':dict(hardware),'periodic_capture':dict(capture_status),'track':track}

    async def diagnostic_status(request):
        data = await collect_diagnostics()
        # The installed manager limits its health check to 64 KiB. Explicit
        # reports still collect the full history via collect_diagnostics.
        def encode():
            return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',',':')).encode()
        raw = encode()
        if len(raw) > 65536:
            track = data['track'] = dict(data['track'])
            track['recent_deliveries'] = track.get('recent_deliveries',[])[-3:]
            data['recent_service_events'] = data.get('recent_service_events',[])[-3:]
            data['history_trimmed'] = True
            raw = encode()
        if len(raw) > 65536:
            # Keep the current comma state and fault codes in the health API.
            # The explicit GitHub and SSD reports keep all bounded histories.
            track.pop('recent_deliveries',None)
            track.pop('input_diagnostics',None)
            data['recent_service_events'] = []
            raw = encode()
        if len(raw) > 65536:
            # Keep the newest CPU sample on the bounded health endpoint.
            # Explicit and periodic diagnostics retain the event windows.
            cpu = data['comma']['cpu_cores']
            cpu.update(recent=cpu['recent'][-1:], fault_windows=[], history_trimmed=True)
            raw = encode()
        return web.Response(body=raw, content_type='application/json')
    app.router.add_get('/api/diagnostics', diagnostic_status)
    if installation_root is not None:
        from .github_diagnostics import add_routes as add_report_routes
        add_report_routes(app, installation_root, collect_diagnostics)
    async def monitoring_lifecycle(app):
        from .viewer_monitor import HardwareSampler, periodic_snapshots
        sampler = HardwareSampler()
        async def sample_hardware():
            while True:
                try:
                    value = await asyncio.to_thread(sampler.sample)
                    hardware.clear()
                    hardware.update(value)
                except Exception:
                    hardware.clear()
                    logging.exception('Hardware sampling unavailable')
                await asyncio.sleep(2)
        tasks = [asyncio.create_task(sample_hardware())]
        if installation_root is not None and diagnostics is not None:
            async def comma_health():
                process = None
                try:
                    # Use the installed host capnp runtime; don't add a dependency
                    # to the vision venv or a service to the read-only OS.
                    process = await asyncio.create_subprocess_exec(
                        '/opt/carrot-jetlink/venv/bin/python', '-I', '-B',
                        str(Path(__file__).with_name('comma_performance.py')),
                        '--interval', '0.5',
                        stdin=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.PIPE, limit=4096)
                    last_log = -10.0
                    while line := await process.stdout.readline():
                        row = json.loads(line)
                        if not isinstance(row, dict) or row.get('sidevision_event') != 'comma_performance':
                            continue
                        now = time.monotonic()
                        comma_hardware.update(row=row, received=now)
                        cores.add(row, now)
                        if now - last_log >= 10:
                            print(json.dumps(row, allow_nan=False, separators=(',', ':')), flush=True)
                            last_log = now
                    if await process.wait():
                        logging.warning('Comma performance diagnostics unavailable')
                except (OSError, ValueError, TypeError):
                    logging.warning('Comma performance diagnostics runtime unavailable')
                finally:
                    comma_hardware.clear()
                    if process is not None and process.returncode is None:
                        try:
                            process.terminate()
                        except ProcessLookupError:
                            pass
                        await process.wait()
            tasks.append(asyncio.create_task(comma_health()))
        if installation_root is not None and diagnostics is not None:
            tasks.append(asyncio.create_task(periodic_snapshots(
                collect_diagnostics, Path(installation_root)/'diagnostics', capture_status)))
        try:
            yield
        finally:
            for task in tasks: task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
    app.cleanup_ctx.append(monitoring_lifecycle)

    if comma_endpoint is not None:
        from .viewer_discovery import announce_loop
        async def discovery_lifecycle(app):
            task = asyncio.create_task(announce_loop(comma_endpoint, viewer_port))
            yield
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        app.cleanup_ctx.append(discovery_lifecycle)
    if installation_root is not None:
        from .app_update_ui import add_routes
        from .mobile_setup_ui import add_routes as add_setup_routes
        from .comma_pull import add_routes as add_comma_pull_routes
        add_comma_pull_routes(app, installation_root)
        add_routes(app, installation_root, diagnostics=diagnostics)
        add_setup_routes(app, installation_root)
        from .model_ui import add_routes as add_model_routes
        add_model_routes(app, installation_root)
    if cpu_trial is not None:
        from .cpu_trial import add_routes as add_cpu_routes
        add_cpu_routes(app, cpu_trial)
    if track_bridge is not None:
        from .track_ui import add_routes as add_track_routes
        add_track_routes(app, track_bridge)
    return app


def configured_port(root):
    config = json.loads((Path(root) / 'wifi-view.json').read_text(encoding='utf-8'))
    if config.get('schema') != 1 or type(config.get('port')) is not int or not 1024 <= config['port'] <= 65535:
        raise ValueError('Invalid Wi-Fi viewer configuration')
    return config


def settings_root(args):
    return getattr(args, 'installation_root', None) or args.engine.parent.parent


def main():
    from .live import Observer, main as observer_main

    class WifiObserver(Observer):
        def __init__(self, args):
            self.wifi_preview = Preview()
            super().__init__(args)
            from .viewer_video import CameraPreview
            self.camera_preview = CameraPreview(self.wifi_preview,lambda:self.session_id)
            from .cutin_observer import Observer as CutInObserver
            self.cutin=CutInObserver(Path(settings_root(args))/'sessions'/'cutin-observations.jsonl')
            from .track_bridge import TrackBridge
            self.track_bridge = TrackBridge(settings_root(args), args)
            self.track_bridge.observer = self
            from .cpu_trial import CpuTrial
            self.cpu_trial = CpuTrial(self, settings_root(args))

        def offer_camera_preview(self,frame,received,session):
            self.camera_preview.offer(frame,received,session)

        def control_observations_active(self):
            return self.track_bridge.armed()

        async def offer_control_observation(self,record,masks):
            return await self.track_bridge.offer(record,masks,self.executor)

        async def prepare_preview(self,record,masks):
            from .research_frames import native_view
            executor = self.output_executor or self.executor
            track_status = self.track_bridge.status()
            # Keep the current result and full application once. Repeating the
            # entire receipt history on every image inflated event archives.
            summary = {k:v for k,v in track_status.items() if k not in ('application','recent_deliveries','last_failure')}
            if summary.get('strength'):
                summary['strength'] = {k:summary['strength'].get(k) for k in ('saved','session')}
            record={**record,'native_comparison':native_view(record),'track_session':summary,
                    'control_application':track_status['application']}
            native = record.get('road_source') == 'modelV2-v1'
            if native and (self.cutin.enabled or time.monotonic()-self.wifi_preview.last_requested <= 3):
                from .native_surface import frame_context, render
                try:
                    context = await frame_context(record, self.track_bridge.http)
                    masks, info = await asyncio.get_running_loop().run_in_executor(executor, render, record, context)
                    record = {**record, 'model_road':info}
                    if info['available'] and not record['native_comparison']['available']:
                        record['native_comparison'] = native_view(dict(record,native_context=context))
                except Exception:
                    masks = None
                    logging.exception('Model road preview unavailable')
                if masks is None or not record['model_road'].get('cutin_allowed'):
                    self.cutin.unavailable(record, (record.get('model_road') or {}).get('reason'))
            if self.cutin.enabled and masks is not None and (not native or record['model_road']['cutin_allowed']):
                try:
                    epoch=self.cutin.epoch
                    item=await asyncio.get_running_loop().run_in_executor(
                        executor,self.cutin.observe,record,masks,epoch)
                    if item is not None and self.cutin.enabled and epoch==self.cutin.epoch:
                        record={**record,'cutin_observation':item}
                        if item.get('stage') == 'approach' and item['frame'] == record['index']:
                            self.track_bridge.offer_cutin_display(item['observed_s'], record.get('source_frame_id'),
                                                                  record.get('source_timestamp_eof_ns'), approach=True)
                        elif item.get('confirmed_frame') == record.get('index') and item.get('session') == record.get('session'):
                            self.track_bridge.offer_cutin_display(item['confirmed_s'], record.get('source_frame_id'),
                                                                  record.get('source_timestamp_eof_ns'))
                except Exception:
                    self.cutin.set_enabled(False)
                    logging.exception('Lane entry observation disabled; existing viewer continues')
            if time.monotonic()-self.wifi_preview.last_requested>3:return record
            from .viewer_video import encode_masks
            try:
                layers=await asyncio.get_running_loop().run_in_executor(executor,encode_masks,masks)
                return {**record,'road_layers':layers}
            except Exception as error:
                return {**record,'road_layers_error':str(error)[:160]}

        def publish_preview(self, record, jpeg):
            self.wifi_preview.publish(record, jpeg)

        async def run(self):
            runner = None
            await self.track_bridge.start()
            camera_task = asyncio.create_task(self.camera_preview.run())
            try:
                config = configured_port(settings_root(self.args))
                from .viewer_diagnostics import snapshot as diagnostic_snapshot
                from .viewer_details import collect as diagnostic_collect
                diagnostics = lambda: diagnostic_snapshot(self)
                diagnostic_details = lambda: diagnostic_collect(self,settings_root(self.args),time.monotonic)
                # The full diagnostics sort the entire drive's latency history.
                # Video and overlay packets only need a live session and state.
                def display_status():
                    return {'state': self.state, 'session': self.session_id, 'simulation': self.args.simulation}
                status = lambda: {**display_status(), 'reason': diagnostics()['message'],
                                  'trial_capture': {**(self.trial.status() if self.trial else {'enabled':False,'reason':self.trial_error}),
                                    'recorder':{k:v for k,v in (self.recorder.state if self.recorder else {}).items() if k in
                                      ('state','saved','skipped','error','frames_saved','frames_accepted','frames_dropped','capture_mode')}}}
                runner = web.AppRunner(application(self.wifi_preview, status, settings_root(self.args),
                                       comma_endpoint=self.args.endpoint, viewer_port=config['port'], diagnostics=diagnostics,
                                       diagnostic_details=diagnostic_details, track_bridge=self.track_bridge, cutin=self.cutin,
                                       display_status=display_status, cpu_trial=self.cpu_trial),
                                       access_log=None, shutdown_timeout=2)
                await runner.setup()
                await web.TCPSite(runner, '0.0.0.0', config['port']).start()
                print(json.dumps({'wifi_view_port': config['port'], 'state': 'listening'}), flush=True)
            except (OSError, ValueError, KeyError):
                logging.exception('Wi-Fi preview unavailable')
                if runner:
                    await runner.cleanup()
                    runner = None
            try:
                await super().run()
            finally:
                await self.track_bridge.close()
                camera_task.cancel()
                await asyncio.gather(camera_task,return_exceptions=True)
                if runner:
                    await runner.cleanup()

    observer_main(observer_factory=WifiObserver)


if __name__ == '__main__':
    main()
