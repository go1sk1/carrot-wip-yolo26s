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
        self.published_at = None
        self.changed = asyncio.Event()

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
            'trial_capture': {k:v for k,v in record.get('trial_capture',{}).items() if k!='source_context'},
            'shadow_decision': {k:v for k,v in record.get('shadow_decision',{}).items()
                                if k not in ('source_context','candidate_plan','baseline_plan','coefficients')},
            'jpeg': base64.b64encode(jpeg).decode('ascii'),
        }
        self.published_at = now
        # Keep exactly one completed, image/boxes-matched result. Slow clients
        # skip intermediate results instead of building a playback backlog.
        self.changed.set()
        self.changed = asyncio.Event()

    async def next_snapshot(self, status, after):
        started = time.monotonic()
        changed = self.changed
        frame = self.frame
        if after and frame and after == str(frame['session']) + ':' + str(frame['index']):
            try:
                await asyncio.wait_for(changed.wait(), .25)
            except asyncio.TimeoutError:
                pass
        value = self.snapshot(status())
        value['server_wait_ms'] = (time.monotonic() - started) * 1000
        frame = value['frame']
        if frame and after == str(frame['session']) + ':' + str(frame['index']):
            # Do not repeatedly send a large JPEG or reset its age in the UI.
            value['unchanged'] = True
            value['frame'] = None
        return value

    def snapshot(self, state):
        frame = self.frame
        age = None if frame is None else self.clock() - frame['received']
        fresh = (state['state'] == 'receiving' and state['session'] is not None
                 and frame is not None and frame['session'] == state['session']
                 and age is not None and 0 <= age <= .75)
        return {
            'state': state['state'], 'simulation': state.get('simulation', False),
            'trial_capture': state.get('trial_capture',{'enabled':False}),
            'reason': str(state.get('reason', ''))[:300],
            'fresh': fresh, 'age_ms': None if age is None else round(age * 1000),
            'frame': frame if fresh else None,
        }


def application(preview, status, installation_root=None, *, comma_endpoint=None, viewer_port=8787, diagnostics=None, diagnostic_details=None):
    html = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')

    @web.middleware
    async def headers(request, handler):
        response = await handler(request)
        response.headers.update({
            'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
            'Referrer-Policy': 'no-referrer', 'X-Frame-Options': 'DENY',
            'Content-Security-Policy': "default-src 'self'; script-src 'self' 'unsafe-inline'; "
                                      "style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
                                      "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
        })
        return response

    async def page(request):
        return web.Response(text=html, content_type='text/html')

    hardware = {}
    capture_status = {'state':'waiting','interval_s':300}

    async def snapshot(request):
        after = request.query.get('after', '')[:160]
        value = await preview.next_snapshot(status, after)
        value['hardware'] = {**hardware,'age_ms':round((time.monotonic()-hardware['sampled_monotonic_s'])*1000)} if hardware else {}
        return web.json_response(value,
                                 dumps=lambda data: json.dumps(data, allow_nan=False))

    app = web.Application(middlewares=[headers], client_max_size=4096)
    app.router.add_get('/', page)
    app.router.add_get('/api/frame', snapshot)
    async def trial_status(request):
        return web.json_response(status().get('trial_capture',{'enabled':False}),headers={'Cache-Control':'no-store'})
    app.router.add_get('/api/trial',trial_status)
    from .viewer_network import add_routes as add_network_routes
    add_network_routes(app, viewer_port)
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
        return {**value,'hardware':dict(hardware),'periodic_capture':dict(capture_status)}

    async def diagnostic_status(request):
        return web.json_response(await collect_diagnostics(), dumps=lambda data: json.dumps(data, ensure_ascii=False, allow_nan=False))
    app.router.add_get('/api/diagnostics', diagnostic_status)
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
        add_routes(app, installation_root)
        add_setup_routes(app, installation_root)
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

        def publish_preview(self, record, jpeg):
            self.wifi_preview.publish(record, jpeg)

        async def run(self):
            runner = None
            try:
                config = configured_port(settings_root(self.args))
                from .viewer_diagnostics import snapshot as diagnostic_snapshot
                from .viewer_details import collect as diagnostic_collect
                diagnostics = lambda: diagnostic_snapshot(self)
                diagnostic_details = lambda: diagnostic_collect(self,settings_root(self.args),time.monotonic)
                status = lambda: {'state': self.state, 'session': self.session_id,
                                  'simulation': self.args.simulation, 'reason': diagnostics()['message'],
                                  'trial_capture': {**(self.trial.status() if self.trial else {'enabled':False,'reason':self.trial_error}),
                                    'recorder':{k:v for k,v in (self.recorder.state if self.recorder else {}).items() if k in ('state','saved','skipped','error')}}}
                runner = web.AppRunner(application(self.wifi_preview, status, settings_root(self.args),
                                       comma_endpoint=self.args.endpoint, viewer_port=config['port'], diagnostics=diagnostics,
                                       diagnostic_details=diagnostic_details),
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
                if runner:
                    await runner.cleanup()

    observer_main(observer_factory=WifiObserver)


if __name__ == '__main__':
    main()
