"""Opt-in parked comparison. The normal detector owns all live control observations."""
import asyncio
import json
import logging
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time

from aiohttp import web
from . import cpu_detector
from .driving_models import MODELS
from .viewer_monitor import HardwareSampler

WINDOW = Path('/run/carrot-jetlink/sidevision-window.json')
LOADED = Path('/opt/carrot-jetlink/cache/last-loaded.json')
RATE = 12
USB_MAX_GAP = .6
BASE_SECONDS, CPU_SECONDS = 10, 60


class Blocked(Exception):
    pass


def check_parked():
    from .mobile_manager import maintenance_sample, UpdateBlocked
    try:
        if maintenance_sample(True, park_only=True) != 'parked_gear':
            raise Blocked('콤마를 연결하고 P단 정차와 주행보조 해제를 확인하세요.')
    except UpdateBlocked as exc:
        raise Blocked(str(exc)) from exc
    model = json.loads(LOADED.read_bytes())
    if model.get('sha256') != MODELS['n16'][1] or model.get('backend') != 'trt':
        raise Blocked('젯슨에서 N16 Nav가 실행 중이어야 합니다.')


def average(values):
    numbers = [x for x in values if x is not None]
    return round(sum(numbers)/len(numbers), 2) if numbers else None


def p95(values):
    return round(sorted(values)[math.ceil(.95*len(values))-1], 2) if values else None


class Sampler:
    """Read-only. Pair host timestamps, ignoring intermediate GPU handoff notices."""
    def __init__(self):
        self.stop = threading.Event()
        self.worker = threading.Thread(target=self.collect, daemon=True, name='cpu-trial-metrics')
        self.board, self.frames, self.duration = [], [], []
        self.owner = self.pending = None
        self.fault = False

    def observe(self, row):
        identity = row['owner_pid'], row['generation']
        if self.owner is None:
            self.owner = identity
        if self.owner != identity:
            self.fault = True
            return
        now, n = float(row['updated']), int(row['frames'])
        if not math.isfinite(now) or (self.frames and now <= self.frames[-1][0]):
            return
        if self.frames and n < self.frames[-1][1]:
            self.fault = True
            return
        self.frames.append((now, n))
        if row['busy'] is True:
            self.pending = (now, n)
        elif self.pending and row['busy'] is False and not row.get('reply_pending'):
            start, count = self.pending
            self.pending = None
            if n == count+1:
                self.duration.append((start, now, (now-start)*1000))

    def collect(self):
        hardware = HardwareSampler()
        next_sample = 0
        while not self.stop.is_set():
            try:
                self.observe(json.loads(WINDOW.read_bytes()))
            except (OSError, ValueError, TypeError, KeyError):
                pass
            if time.monotonic() >= next_sample:
                row = hardware.sample()
                self.board.append(row)
                next_sample = time.monotonic()+.213
            self.stop.wait(.006)

    def check(self):
        if self.fault or not self.frames or not 0 <= time.monotonic()-self.frames[-1][0] < .45:
            raise Blocked('N16 처리 기록을 확인할 수 없거나 세션이 변경됐습니다.')
        if not self.board or time.monotonic()-self.board[-1]['sampled_monotonic_s'] > 1:
            raise Blocked('사용률 수집이 중단됐습니다.')
        if (self.board[-1]['temperature_c'] or 0) >= 78:
            raise Blocked('젯슨 온도가 높아 시험을 중단했습니다.')

    def summary(self, start, end):
        # The sampler only appends. Copy before reducing a completed phase.
        frames = [(t,n) for t,n in self.frames[:] if start <= t <= end]
        delay = [ms for a,b,ms in self.duration[:] if start <= a <= b <= end]
        board = [r for r in self.board[:] if start <= r['sampled_monotonic_s'] <= end]
        hz = None
        if len(frames) > 1:
            hz = round((frames[-1][1]-frames[0][1])/(frames[-1][0]-frames[0][0]), 2)
        return dict(n16_hz=hz, n16_mean_ms=average(delay), n16_p95_ms=p95(delay),
                    n16_samples=len(delay), n16_over_50ms=sum(x >= 50 for x in delay),
                    cpu_percent=average(r['cpu_percent'] for r in board),
                    gpu_percent=average(r['gpu_percent'] for r in board))


class CpuTrial:
    def __init__(self, observer, root):
        self.observer, self.root = observer, root
        self.task = None
        self.exclusive = False
        self.data = dict(phase='idle', message='정차 상태에서 비교할 수 있습니다.')

    def status(self):
        return dict(self.data, running=self.task is not None, gpu_paused=self.exclusive)

    def start(self):
        if self.task is not None:
            return False
        self.data = dict(phase='prepare', message='주차 조건과 CPU 시험 파일 확인 중')
        self.reason = None
        self.entered, self.available = asyncio.Event(), asyncio.Event()
        self.session = self.observer.session_id
        self.last_stamp, self.latest = 0, None
        self.task = asyncio.create_task(self.run())
        self.task.add_done_callback(self.finished)
        return True

    def finished(self, task):
        # Also release a task cancelled before its first event-loop turn.
        self.exclusive, self.task, self.latest = False, None, None
        if task.cancelled() or task.exception():
            self.data.update(phase='stopped', message=self.reason or '시험이 중단됐습니다.')

    def abort(self, message='시험을 중단했습니다.'):
        if self.task and not self.task.done() and not self.reason and self.data['phase'] != 'restore':
            self.reason, self.exclusive = message, False
            # A failed check in measure() exits through Blocked. Cancelling that
            # same task would interrupt its worker cleanup at the next await.
            if self.task is not asyncio.current_task():
                self.task.cancel()

    async def close(self, app):
        if self.task:
            self.abort()
            await asyncio.gather(self.task, return_exceptions=True)

    def check_session(self):
        obj = self.observer
        feed = getattr(obj, 'road_feed', None)
        if obj.stop.is_set() or obj.args.simulation or not obj.args.resident_socket:
            raise Blocked('젯슨의 실시간 차량 인식기를 확인하세요.')
        if self.session is None or self.session != obj.session_id or not feed or feed.session != self.session:
            raise Blocked('콤마 영상 세션이 바뀌었습니다. 영상이 안정되면 다시 시작하세요.')
        if not feed.key:
            raise Blocked('콤마 USB 원본 영상 연결이 필요합니다.')
        # A single WebRTC display frame can bridge a normal USB pacing gap.
        # Never count that frame as a USB arrival or pass it to the CPU worker.
        if feed.last_usb_at is None:
            raise Blocked('콤마 USB 첫 원본 프레임을 기다리고 있습니다. 잠시 후 다시 시작하세요.')
        if not 0 <= time.monotonic()-feed.last_usb_at <= USB_MAX_GAP:
            raise Blocked('콤마 USB 원본 영상이 0.6초 넘게 수신되지 않았습니다.')
        remote = obj.track_bridge.remote or {}
        if any(remote.get(k) for k in ('control_request','lateral_request','longitudinal_request')):
            raise Blocked('주행보조 요청을 확인했습니다. 시험을 중단합니다.')

    async def confirm(self):
        self.check_session()
        started = time.monotonic()
        await asyncio.to_thread(check_parked)
        self.check_session()
        self.guard_until = started + .9
        if time.monotonic() >= self.guard_until:
            raise Blocked('차량 상태 응답이 지연됐습니다.')

    async def guard(self):
        try:
            while True:
                await self.confirm()
                self.sampler.check()
                await asyncio.sleep(.30)
        except Blocked as error:
            self.abort(str(error))
        except Exception:
            self.abort('정차 상태를 확인할 수 없습니다.')

    def active(self, session):
        if not self.exclusive:
            return False
        try:
            self.check_session()
            if session != self.session or time.monotonic() >= min(self.guard_until, self.expires):
                raise Blocked('시험 시간 또는 정차 상태 확인 기한이 지났습니다.')
        except Blocked as error:
            self.abort(str(error))
        return self.exclusive

    def skip_gpu(self, session):
        if not self.active(session):
            return False
        # Only the existing single consumer may acknowledge the last GPU job draining.
        if not self.entered.is_set():
            self.observer.last_result_at = None
            self.observer.wifi_preview.frame = None
            self.entered.set()
        return True

    def offer(self, session, stamp, received, w, h, pixels):
        if self.active(session) and stamp > self.last_stamp:
            self.last_stamp = stamp
            self.latest = (received, w, h, pixels)
            self.available.set()

    async def open_worker(self, cache, target):
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        return await asyncio.create_subprocess_exec(
            sys.executable, '-I', '-B', '-u', str(Path(cpu_detector.__file__).resolve()),
            str(cache), str(target), env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, limit=4096)

    async def infer(self, seq, item):
        received, w, h, pixels = item
        proc = self.process
        proc.stdin.write(cpu_detector.HEADER.pack(seq, w, h))
        proc.stdin.write(pixels)
        await proc.stdin.drain()
        row = json.loads(await proc.stdout.readline())
        if (row['seq'] != seq or not 0 <= row['engine_ms'] <= 1000
                or not 0 <= row['vehicles'] <= row['objects']):
            raise Blocked('CPU 인식 응답이 올바르지 않습니다.')
        return row, (time.monotonic()-received)*1000

    def gpu_count(self):
        return self.observer.counts['processed']

    async def measure(self, cpu, seconds):
        stats = self.observer.road_feed.stats
        initial_usb, initial_fallback = stats['usb_frames'], stats['fallback_count']
        count, start = self.gpu_count(), time.monotonic()
        end = start + seconds
        bins = [0]*seconds
        engine, age, vehicles = [], [], 0
        self.data.update(phase='cpu' if cpu else 'gpu', seconds=seconds, elapsed=0,
                         message='CPU 4스레드로 측정 중' if cpu else '기존 GPU 인식 측정 중')
        for index in range(seconds*RATE if cpu else seconds):
            period = 1/RATE if cpu else 1
            due = start + index*period
            await asyncio.sleep(max(0, due-time.monotonic()))
            self.data['elapsed'] = int(time.monotonic()-start)
            if not cpu:
                continue
            if not self.active(self.session):
                raise Blocked(self.reason or 'CPU 시험을 종료했습니다.')
            remaining = due+period-time.monotonic()
            if remaining <= 0:
                continue
            try:
                await asyncio.wait_for(self.available.wait(), remaining)
            except asyncio.TimeoutError:
                continue
            item, self.latest = self.latest, None
            self.available.clear()
            if not item or time.monotonic()-item[0] > .15:
                continue
            row, elapsed_ms = await asyncio.wait_for(self.infer(index, item), .75)
            now = time.monotonic()
            if now < end:
                bins[int(now-start)] += 1
                engine.append(row['engine_ms'])
                age.append(elapsed_ms)
                vehicles += int(row['vehicles'] > 0)
                self.data['completed'] = len(engine)
        await asyncio.sleep(max(0, end-time.monotonic()))
        self.check_session()
        delta = self.gpu_count()-count
        finish = end if cpu else time.monotonic()
        self.sampler.check()
        result = self.sampler.summary(start, finish)
        result.update(seconds=round(finish-start, 3), gpu_completed=delta,
                      usb_fps=round((stats['usb_frames']-initial_usb)/(finish-start), 2),
                      fallbacks=stats['fallback_count']-initial_fallback,
                      yolo_fps=round((len(engine) if cpu else delta)/(finish-start), 2))
        if not result['n16_hz'] or not result['n16_samples']:
            raise Blocked('N16 처리율 또는 지연 표본이 부족합니다.')
        if cpu:
            result.update(completed=len(engine), engine_ms=average(engine), receipt_p95_ms=p95(age),
                          vehicle_frames=vehicles, per_second=bins, below_12=sum(n < RATE for n in bins))
            self.data['cpu'] = result
            if delta or not engine:
                raise Blocked('기존 GPU 인식이 겹쳤거나 CPU 처리 결과가 없습니다.')
        else:
            self.data['gpu'] = result
            if not delta:
                raise Blocked('기존 GPU 인식 완료 기록이 없습니다.')

    async def run(self):
        guard = sampler = proc = directory = None
        state, message = 'done', '비교를 완료했습니다.'
        try:
            await self.confirm()
            cache = await asyncio.to_thread(cpu_detector.prepare_files, self.root)
            await self.confirm()
            self.sampler = sampler = Sampler()
            sampler.worker.start()
            await asyncio.sleep(.25)
            sampler.check()
            guard = asyncio.create_task(self.guard())
            await self.measure(False, BASE_SECONDS)
            self.data.update(phase='warm', message='CPU 모델 예열 중')
            directory = tempfile.TemporaryDirectory(dir=cache)
            self.process = proc = await self.open_worker(cache, directory.name)
            if await asyncio.wait_for(proc.stdout.readline(), 25) != b'READY\n':
                raise Blocked('CPU 실행 환경 또는 모델 로드에 실패했습니다.')
            await self.confirm()
            sampler.check()
            self.expires = time.monotonic()+CPU_SECONDS+3
            self.exclusive = True
            await asyncio.wait_for(self.entered.wait(), 1.5)
            await self.measure(True, CPU_SECONDS)
        except asyncio.CancelledError:
            state, message = 'stopped', self.reason or '시험이 중단됐습니다.'
        except Blocked as exc:
            state, message = 'stopped', str(exc)
        except Exception:
            logging.exception('CPU comparison failed in %s', self.data['phase'])
            state = 'error'
            message = ('모델 파일과 인터넷 연결을 확인하세요.' if self.data['phase']=='prepare'
                       else 'CPU 시험 오류가 발생했습니다.')
        finally:
            self.exclusive, self.latest = False, None
            count = self.gpu_count()
            self.data.update(phase='restore', message='기존 GPU 인식 확인 중')
            if guard:
                guard.cancel()
            if sampler:
                sampler.stop.set()
            if proc and proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
                await proc.wait()
            if directory:
                await asyncio.to_thread(directory.cleanup)
            if guard:
                await asyncio.gather(guard, return_exceptions=True)
            if sampler:
                await asyncio.to_thread(sampler.worker.join, 1)
            if self.entered.is_set():
                for _ in range(30):
                    if self.gpu_count() > count or self.observer.stop.is_set():
                        break
                    await asyncio.sleep(.1)
                self.data['gpu_resumed'] = self.gpu_count() > count
            self.data.update(phase=state, message=message)


def add_routes(app, trial):
    from .app_update_ui import same_origin

    async def status(request):
        return web.json_response(trial.status(), headers={'Cache-Control':'no-store'})

    async def change(request):
        if not same_origin(request):
            raise web.HTTPForbidden()
        if not request.content_length or request.content_length > 256:
            raise web.HTTPBadRequest()
        try:
            action = await request.json()
        except ValueError:
            raise web.HTTPBadRequest()
        if action == {'action':'start'}:
            if not trial.start():
                raise web.HTTPConflict()
        elif action == {'action':'stop'}:
            trial.abort()
        else:
            raise web.HTTPBadRequest()
        return await status(request)

    app.router.add_get('/api/cpu-trial', status)
    app.router.add_post('/api/cpu-trial', change)
    app.on_cleanup.append(trial.close)
