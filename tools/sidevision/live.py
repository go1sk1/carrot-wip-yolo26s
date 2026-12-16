"""Independent comma camera observer. No cereal publishers, CAN or control outputs."""
import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import datetime, timezone
import json
import logging
import importlib.metadata
from pathlib import Path
import shutil
import signal
import time
from urllib.parse import urlsplit
import uuid

import aiohttp

from .core import sha256, timing_summary
from .live_protocol import LEGACY_FPS, ControlCadence, resident_fps, FrameSync, SERVICES, StateHistory, decode_compact, rtp_timestamp
from .gpu_admission import GpuAdmission
from .gpu_schedule import GpuDeferred, DedicatedVision, GPU_FIELDS


def atomic_json(path, value):
    temporary = path.with_suffix('.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


class VideoCleanupError(RuntimeError):
    pass


async def video_connection_snapshot(peer):
    """Counters only: no SDP, peer addresses, certificates or stream content."""
    result = {'connection': peer.connectionState, 'ice': peer.iceConnectionState,
              'checked_at': time.monotonic(), 'packets_received': 0, 'packets_lost': 0}
    try:
        reports = await asyncio.wait_for(peer.getStats(), timeout=.25)
        for report in reports.values():
            if report.type == 'inbound-rtp' and report.kind == 'video':
                result['packets_received'] += report.packetsReceived
                result['packets_lost'] += report.packetsLost
    except (OSError, ValueError, TimeoutError):
        result['stats_unavailable'] = True
    for receiver in getattr(peer, 'getReceivers', lambda:[])():
        buffer = getattr(receiver, '_RTCRtpReceiver__jitter_buffer', None)
        if hasattr(buffer, 'marker_frames'):
            result.update(frame_delivery='rtp_frame_end', marker_frames=buffer.marker_frames,
                          boundary_frames=buffer.boundary_frames)
    return result


async def bounded_video_cleanup(tasks, peer, report):
    """A dead peer must not retain the camera connection loop indefinitely."""
    report('video_cleanup_receivers')
    for task in tasks:
        task.cancel()
    pending = set()
    if tasks:
        done, pending = await asyncio.wait(tasks, timeout=2)
        for task in done:
            if not task.cancelled():
                task.exception()
    report('video_cleanup_peer')
    close = asyncio.create_task(peer.close())
    done, stuck = await asyncio.wait({close}, timeout=3)
    if stuck:
        close.cancel()
    elif not close.cancelled():
        close.result()
    if pending or stuck:
        raise VideoCleanupError('Video cleanup timed out; observer restart required')
    report('video_cleanup_complete')


class Detector:
    """One CUDA owner. Optional CPU helpers only work on the current frame."""
    def __init__(self, args):
        self.args, self.engine, self.session = args, None, None
        self.road_engine = None
        self.road_workspace = {}
        self.lane_helper = None
        self.detector_padding = {}
        self.image_helper = None
        self.brightness = None
        self.scheduler = None
        self.cooperative_prepared = False
        self.image_path_prepared = False

    def prepare(self):
        import cv2
        from .profile import load_profile
        from .native_trt import detector_size, input_shape
        from .trt_backend import TrtEngine
        if self.engine is None:
            cv2.setNumThreads(1)
            self.meta = json.loads(self.args.metadata.read_text())
            self.profile = load_profile(self.args.profile)
            if not self.meta.get('end2end'):
                raise ValueError('End-to-end YOLO export required')
            self.engine = TrtEngine(str(self.args.engine))
            self.meta['imgsz'] = detector_size(self.meta)
            shape = input_shape(self.meta['imgsz'])
            if self.engine.input_shapes != {'images': (1,3,*shape)} or len(self.engine.outputs) != 1:
                raise ValueError('Unexpected TensorRT bindings')
            self.engine.host_input('images').fill(0)
            for _ in range(20):
                self.engine.run()
            self.engine.warm()
            if getattr(self.args, 'cooperative_schedule', None):
                self.engine.prepare_letterbox(self.detector_padding)
        if getattr(self.args, 'road_engine', None) and self.road_engine is None:
            self.road_engine = TrtEngine(str(self.args.road_engine))
            if self.road_engine.input_shapes != {'images': (1,3,416,640)} or set(self.road_engine.outputs) != {'road','lane'}:
                raise ValueError('Expected YOLOP 640x416 segmentation engine')
            self.road_engine.host_input('images').fill(0)
            self.road_engine.warm()
            if getattr(self.args, 'resident_camera_graphs', False):
                self.road_engine.prepare_camera_graphs(road=True)
                self.engine.prepare_camera_graphs()
        if (getattr(self.args, 'native_road', False) and getattr(self.args, 'resident_camera_graphs', False)
                and not self.image_path_prepared):
            self.engine.prepare_camera_graphs()
        if not self.image_path_prepared:
            self._prepare_image_path()
            self.image_path_prepared = True

    def _prepare_image_path(self):
        """Pay first image allocations/imports before the camera's 200 ms lease."""
        from .resident_inference import Pixels
        from .track_bridge import compact_masks
        # This runs inside the existing offroad preparation guard,
        # just like the engine warmups above. No observation is published.
        session, brightness = self.session, self.brightness
        tracker = getattr(self, 'tracker', None)
        try:
            def check_masks(result):
                if '_compact_control_masks' not in result:
                    compact_masks(result['_masks'], result['width'], result['height'])
            self._process(Pixels(bytes(1928 * 1208 * 3), 1928, 1208),
                object(), time.monotonic(), lambda engine: engine.run(), check_masks)
        finally:
            self.session, self.brightness = session, brightness
            if tracker is None:
                self.__dict__.pop('tracker', None)
            else:
                self.tracker = tracker

    def prepare_cooperative(self):
        if self.scheduler is None:
            self.scheduler=DedicatedVision(self.args.cooperative_schedule,identity=self.args.cooperative_id)
        if not self.scheduler.available():
            raise GpuDeferred('Waiting for USB companion')
        self.prepare()
        self.cooperative_prepared=True

    def infer(self, engine):
        if self.scheduler is None:
            return engine.run()
        if isinstance(self.scheduler, DedicatedVision):
            result = self.scheduler.run(engine.run, budget=.010 if engine is self.road_engine else .008)
        else:
            result = self.scheduler.run(engine.run)
        self._record_gpu_time(engine)
        return result

    def _record_gpu_time(self, engine):
        records = getattr(self.scheduler, 'records', None)
        if records:
            name = 'road' if engine is self.road_engine else 'detector'
            if name == 'detector':
                self.frame_timing['detector_center_upload'] = int(getattr(engine,'last_center_upload',False))
            for field in GPU_FIELDS + ('prefix_ms','tail_wait_ms','recovered'):
                if field in records[-1]:
                    self.frame_timing[name+'_'+field] = records[-1][field]

    def _road_input(self, pixels, cache, resized_ready=None):
        from .road import prepare
        _, transform = prepare(pixels, 'yolop', out=self.road_engine.host_input('images'),
                               resize_cache=cache, resized_ready=resized_ready)
        return transform

    def _prepare_inputs(self, pixels, parallel):
        from .native_trt import prepare
        if self.image_helper is None:
            self.image_helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix='sidevision-image')
        prepared = None
        if self.lane_helper is None and getattr(self.args, 'resident_camera_graphs', False):
            # Separate pool: the image worker must never wait on its own queue.
            self.lane_helper = ThreadPoolExecutor(max_workers=1, thread_name_prefix='sidevision-lane')
        cache = {}
        def start_detector():
            nonlocal prepared
            prepared = self.image_helper.submit(prepare, pixels, self.meta['imgsz'],
                                                out=self.engine.host_input('images'), resize_cache=cache,
                                                padding_cache=self.detector_padding)
        try:
            transform = self._road_input(pixels, cache, start_detector if parallel else None)
            if prepared is None:
                start_detector()
            return transform, prepared
        except BaseException:
            if prepared is not None:
                prepared.result()
            raise

    def _overlap_images(self, pixels, infer, parallel_prepare=False):
        """Prepare on the CPU and run the two YOLO networks in order."""
        from .native_trt import decode
        from .profile import filter_detections
        from .road import decode as road_decode
        from .track_bridge import compact_masks
        start = time.monotonic()
        road_transform, prepared = self._prepare_inputs(pixels, parallel_prepare)
        if parallel_prepare:
            self.frame_timing['parallel_prepare_ms'] = (time.monotonic()-start)*1000
        detector_first = False
        try:
            schedule = getattr(self, 'scheduler', None)
            if parallel_prepare and hasattr(schedule, 'run_prepared'):
                start = time.monotonic()
                detector_first, outputs = schedule.run_prepared(
                    self.road_engine.run, self.engine.run,
                    lambda: prepared.done() and not prepared.cancelled() and prepared.exception() is None)
                self._record_gpu_time(self.engine if detector_first else self.road_engine)
                self.frame_timing['detector_first'] = int(detector_first)
                if detector_first:
                    output = next(iter(outputs.values()))
                    inference_ms = (time.monotonic()-start)*1000
                else:
                    road_outputs = outputs
            else:
                road_outputs = infer(self.road_engine)
        finally:
            _, transform = prepared.result()
        if detector_first:
            road_outputs = infer(self.road_engine)
        # The road stream has synchronized. Its pinned outputs belong to
        # this frame until the next road run. Keep both engines on the owner
        # thread and reuse the idle input helper for CPU-only restoration.
        def restore():
            began = time.monotonic()
            masks = road_decode(road_outputs['road'], road_outputs['lane'], road_transform, 'yolop',
                                workspace=self.road_workspace, lane_executor=self.lane_helper)
            compact = compact_masks(masks, pixels.shape[1], pixels.shape[0])
            return masks, compact, began, time.monotonic()

        restored = self.image_helper.submit(restore)
        try:
            start = time.monotonic()
            if not detector_first:
                if parallel_prepare and hasattr(schedule, 'run_detector'):
                    detected = schedule.run_detector(self.engine)
                    self._record_gpu_time(self.engine)
                else:
                    detected = infer(self.engine)
                output = next(iter(detected.values()))
                inference_ms = (time.monotonic()-start)*1000
            end = time.monotonic()
            raw = decode(output, transform, self.meta)
            filtered = filter_detections(raw, self.profile['rules'])
        except BaseException:
            # Even on expiry, never race a reused buffer or hide the cause.
            restored.cancel()
            with suppress(Exception):
                restored.result()
            raise
        masks, compact, began, done = restored.result()
        self.frame_timing['worker_overlap_ms'] = max(0., min(done, end)-max(began, start))*1000
        return output, road_outputs, inference_ms, raw, filtered, masks, compact

    def process(self, frame, session, timestamp, observation_ready=None, *, parallel_prepare=False):
        if getattr(self.args,'cooperative_schedule',None) and not self.cooperative_prepared:
            raise GpuDeferred('Offroad preparation is required before cooperative inference')
        if self.engine is None:self.prepare()
        return self._process(frame, session, timestamp, self.infer, observation_ready, parallel_prepare)

    def _process(self, frame, session, timestamp, infer, observation_ready=None, parallel_prepare=False):
        import cv2
        from .core import Tracker
        from .native_trt import prepare, decode
        from .profile import filter_detections
        if self.session != session:
            self.tracker, self.session = Tracker(), session
            self.brightness = None
        begin = time.monotonic()
        self.frame_timing = {}
        pixels = frame.to_ndarray(format='bgr24')
        masks = compact = None
        perception_features = None
        if observation_ready is not None and getattr(self.args, 'road_engine', None):
            output, road_outputs, inference_ms, raw, filtered, masks, compact = self._overlap_images(pixels, infer, parallel_prepare)
        else:
            resize_cache = {}
            _, transform = prepare(pixels, self.meta['imgsz'], out=self.engine.host_input('images'),
                                   resize_cache=resize_cache, padding_cache=self.detector_padding)
            before_infer = time.monotonic()
            output = next(iter(infer(self.engine).values()))
            inference_ms = (time.monotonic()-before_infer)*1000
            raw = decode(output, transform, self.meta)
            filtered = filter_detections(raw, self.profile['rules'])
            if getattr(self.args, 'road_engine', None):
                from .road import prepare as road_prepare, decode as road_decode
                _, road_transform = road_prepare(pixels, 'yolop', out=self.road_engine.host_input('images'),
                                                 resize_cache=resize_cache)
                road_outputs = infer(self.road_engine)
                masks = road_decode(road_outputs['road'],road_outputs['lane'],road_transform,'yolop',
                                    workspace=self.road_workspace)
        tracked = self.tracker.update(filtered, timestamp)
        brightness = float(pixels[::16,::16].mean()/255)
        jump = 1 if self.brightness is None else abs(brightness-self.brightness)
        self.brightness = brightness
        processing_ms = (time.monotonic()-begin)*1000
        h,w = pixels.shape[:2]
        result = {'width':w,'height':h, 'detections':tracked,'raw_detections':raw,
                'processing_ms':processing_ms,'inference_transfer_ms':inference_ms,
                'duplicate_boxes_removed':len(raw)-len(filtered),
                'brightness_jump':jump, '_masks':masks,
                'perception_features':perception_features,
                'dedicated_yolo':self.scheduler is not None,
                'cuda_graph': self.engine.graph_exec is not None}
        if getattr(self.args, 'native_road', False):
            from .track_bridge import NATIVE_ROAD
            result['road_source'] = NATIVE_ROAD
        observation_elapsed = 0.
        if observation_ready is not None:
            observation_started = time.monotonic()
            # The native-road path has no compact masks. Its timing still
            # belongs to the early result, never to a later JPEG or frame.
            early = {**result, '_input_timing':dict(self.frame_timing)}
            if compact is not None:
                early['_compact_control_masks'] = compact
            observation_ready(early)
            observation_elapsed = time.monotonic()-observation_started
        # Research features use the same original GPU outputs, but do not need
        # to delay the exact-frame control observation or own its time budget.
        if masks is not None and getattr(self.args,'review_spool',None):
            from .perception_summary import summarize, SCHEMA as FEATURE_SCHEMA
            try:
                result['perception_features'] = summarize(output,road_outputs['road'],road_outputs['lane'])
            except ValueError as error:
                result['perception_features'] = {'schema':FEATURE_SCHEMA,'available':False,'reason':str(error),
                                                'vehicle_control_enabled':False}
        result['processing_ms'] = (time.monotonic()-begin-observation_elapsed)*1000
        preview = pixels
        if w > 960 and not getattr(self.args, 'review_spool', None):
            preview = cv2.resize(pixels,(960,max(2,round(h*960/w))))
        ok,jpeg = cv2.imencode('.jpg',preview,[cv2.IMWRITE_JPEG_QUALITY,82])
        if not ok:
            raise RuntimeError('Preview encoding failed')
        return result, jpeg.tobytes()

    def close(self):
        if self.image_helper is not None:
            self.image_helper.shutdown(wait=True)
            self.image_helper = None
        if self.lane_helper is not None:
            self.lane_helper.shutdown(wait=True)
            self.lane_helper = None
        self.detector_padding.clear()
        if self.road_engine is not None:
            self.road_engine.close()
        if self.engine is not None:
            self.engine.close()
        if self.scheduler is not None:self.scheduler.close()


class Observer:
    def __init__(self, args):
        self.args = args
        args.output.mkdir(parents=True,exist_ok=False)
        self.started = time.monotonic()
        self.stop = asyncio.Event()
        self.state, self.reason = 'starting',''
        self.counts = {'received':0,'processed':0,'queue_dropped':0,'stale_dropped':0,
                       'reconnections':0,'exact_model_matches':0,'mapped_frames':0,
                       'metadata_errors':0,'stream_requests':0,'connected_sessions':0}
        self.frame_queue = asyncio.Queue(maxsize=1)
        self.gpu_admission = GpuAdmission()
        self.counts['gpu_deferred'] = 0
        self.executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix='sidevision-detector')
        if getattr(args,'resident_socket',None):
            from .cpu_detector import make_detector
            self.detector = make_detector(args, self.executor)
        else:
            self.detector = Detector(args)
        self.preparation_error = None
        self.offroad_since = None
        self.runtime_diagnostics = {}
        self.prepare_attempts = 0
        self.prepare_last_deferred = None
        self.offroad_observations = 0
        self.history, self.sync = StateHistory(), FrameSync()
        self.session_id = None
        self.route_id = None
        self.source_segment_index = None
        self.last_frame_at, self.last_result_at = None,None
        self.processing, self.local_latency = [],[]
        self.disk_bytes = 0
        self.state_counts = {}
        self.stream = (args.output/'observations.jsonl').open('w',encoding='utf-8')
        self.preview = (args.output/'frames.mjpeg').open('wb')
        self.meta = {'schema':'sidevision-live-v1','observation_only':True,
                     'simulation': args.simulation,'endpoint':args.endpoint,
                     'camera':'road','created_utc':datetime.now(timezone.utc).isoformat(),
                     'engine_sha256':sha256(args.engine),'metadata_sha256':sha256(args.metadata),
                     'profile_sha256':sha256(args.profile),'max_fps':args.max_fps,
                     'observer_source_sha256':sha256(Path(__file__)),
                     'gpu_policy':'dedicated-yolo' if getattr(args,'cooperative_schedule',None) else 'defer-while-jetson-driving-model-present',
                     'protocol_source_sha256':sha256(Path(__file__).with_name('live_protocol.py')),
                     'runtime_versions':{name:importlib.metadata.version(name)
                                         for name in ('aiortc','aiohttp','av','cryptography','pyopenssl')},
                     'timing_note':'receive-to-result is Jetson local time; not camera-to-result latency',
                     'state_note':'compact state omits cereal valid/alive/logMonoTime; display evidence only'}
        if getattr(self.detector,'cpu_yolo',False):
            self.meta.update(vehicle_backend='cpu', vehicle_model='YOLO26n', input_size=[512,320],
                             metadata_sha256=self.detector.metadata_hash, gpu_policy='cpu-vehicle-inference')
        atomic_json(args.output/'meta.json',self.meta)
        self.recorder = None
        if getattr(args, 'review_spool', None):
            from .learning_events import EventRecorder
            from .perception_summary import SCHEMA as FEATURE_SCHEMA
            self.meta['research_capture_schema'] = 'modelV2-v1' if getattr(args,'native_road',False) else FEATURE_SCHEMA
            self.meta['research_sampling'] = 'Normal reference every 5 minutes and driver-input context; not automatic error labels'
            self.meta['road_engine_sha256'] = sha256(args.road_engine) if args.road_engine else None
            self.meta['review_rules_sha256'] = sha256(Path(__file__).with_name('learning_events.py'))
            self.recorder = EventRecorder(args.review_spool, self.meta)
            atomic_json(args.output/'meta.json',self.meta)
        self.trial = None
        self.trial_error = None
        try:
            from .trial_capture import TrialCapture, configuration
            trial_config = configuration(getattr(args,'installation_root',None) or args.engine.parent.parent)
            if trial_config:
                self.trial = TrialCapture(trial_config,args.endpoint)
                self.meta['trial_capture'] = self.trial.status()
                self.meta['research_period_s'] = trial_config.get('normal_period_s',180)
                self.meta['research_sampling'] = 'Bounded normal reference and driver-input context; not automatic error labels'
                if self.recorder:
                    self.recorder.research.period = trial_config.get('normal_period_s',180)
                    self.recorder.record_all = trial_config.get('capture_all_frames') is True
                    if self.recorder.record_all:
                        self.meta['recording_mode']='continuous'
                        self.meta['research_sampling']='All produced inference frames, with original detections, masks and exact native context when available'
                        self.recorder.state['capture_mode']='continuous'
        except Exception as error:
            self.trial_error = str(error)[:200]
        self.shadow = None
        self.shadow_error = None
        self.shadow_log_at = 0
        self.shadow_log_reason = None
        if getattr(args, 'shadow_config', None) and self.trial is None:
            try:
                from .shadow_decision import ShadowDecision
                self.shadow = ShadowDecision(args.shadow_config,args)
                self.meta['shadow_decision'] = self.shadow.status()
            except Exception as error:
                self.shadow_error = str(error)[:250]
                self.write({'type':'shadow_start_failed','reason':self.shadow_error})
            atomic_json(args.output/'meta.json',self.meta)
        atomic_json(args.output/'meta.json',self.meta)
        self.transition('starting')

    def transition(self, state, reason=''):
        if self.stop.is_set() and self.state == 'storage_limit' and state != 'failed':
            return
        changed = state != self.state or reason != self.reason
        if changed:
            history=getattr(self,'transition_history',[])
            history.append({'elapsed_s':round(time.monotonic()-self.started,3),'state':state,'reason':str(reason)[:250]})
            self.transition_history=history[-12:]
            print(json.dumps({'state':state,'reason':reason},ensure_ascii=False),flush=True)
        self.state,self.reason = state,str(reason)[:300]
        self.state_counts[state] = self.state_counts.get(state,0)+1
        if changed:
            self.write({'type':'state','state':state,'reason':self.reason,
                        'elapsed_s':time.monotonic()-self.started})
        self.status()

    def status(self):
        now = time.monotonic()
        age = None if self.last_result_at is None else now-self.last_result_at
        valid = self.session_id is not None and self.state == 'receiving' and age is not None and age <= .5
        atomic_json(self.args.output/'status.json', {
            'state':self.state,'reason':self.reason,'observation_only':True,
            'cooperative_prepared':self.detector.cooperative_prepared,
            'cooperative_prepare_error':self.preparation_error,
            'simulation':self.args.simulation,'result_fresh':valid,
            'trial_capture':self.trial.status() if getattr(self,'trial',None) else {'enabled':False,'reason':getattr(self,'trial_error',None)},
            'shadow_decision':self.shadow.status() if self.shadow else {'enabled':False,'reason':self.shadow_error},
            'last_result_age_ms':None if age is None else age*1000,
            'elapsed_s':now-self.started,'session':self.session_id,'counts':self.counts,
            'written_bytes':self.disk_bytes})

    def limits_ok(self):
        free = shutil.disk_usage(self.args.output).free
        if free < self.args.reserve_mb*1024**2 or self.disk_bytes >= self.args.max_mb*1024**2:
            self.transition('storage_limit','Recording stopped; existing results retained')
            self.stop.set()
            return False
        return True

    def write(self, record):
        encoded = json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n'
        self.stream.write(encoded)
        self.stream.flush()
        self.disk_bytes += len(encoded.encode('utf-8'))

    def gpu_allowed(self):
        if not getattr(getattr(self,'args',None),'cooperative_schedule',None):
            return self.gpu_admission.can_run()
        return (self.detector.cooperative_prepared and self.detector.scheduler is not None
                and self.detector.scheduler.available())

    def gpu_reason(self):
        if getattr(self.args,'resident_socket',None):
            return self.detector.reason
        if getattr(getattr(self,'args',None),'cooperative_schedule',None):
            return self.preparation_error or '콤마 연결과 젯슨 인식 모델 준비를 기다립니다.'
        return self.gpu_admission.blocked_reason()

    async def consume(self):
        self.output_task = self.output_executor = None
        if getattr(self.args,'resident_socket',None) and self.recorder:
            self.output_executor = ThreadPoolExecutor(max_workers=1,thread_name_prefix='sidevision-evidence')
        try:
            await self._consume_frames()
        finally:
            try:
                await self._drain_output()
            finally:
                if self.output_executor is not None:
                    self.output_executor.shutdown(wait=True)

    async def _drain_output(self):
        if self.output_task is not None:
            task, self.output_task = self.output_task, None
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                # Finish a submitted record before closing its spool/executor.
                await task
                raise

    async def _publish_trial(self,record,jpeg,masks,evaluation):
        # This task owns at most one frame. The next control input can run
        # while we wait for this optional HTTP reply, but cannot overtake
        # this record in the archive. Never attach it to another session.
        record['trial_capture'] = await evaluation
        if time.monotonic()-record['received_monotonic_s'] > .5:
            self.counts['evidence_stale'] = self.counts.get('evidence_stale',0)+1
            return
        await self._publish_result(record,jpeg,masks)

    async def _publish_result(self,record,jpeg,masks):
        try:
            prepare_preview=getattr(self,'prepare_preview',None)
            if record['session'] == self.session_id:
                preview_record=await prepare_preview(record,masks) if prepare_preview else record
                if record['session'] == self.session_id:
                    self.publish_preview(preview_record, jpeg)
            else:
                preview_record = record
            record=preview_record
        except Exception:
            logging.exception('Preview publication failed')
        if self.recorder:
            try:
                record['review_reasons'] = await asyncio.get_running_loop().run_in_executor(
                    self.output_executor or self.executor,self.recorder.observe,record.copy(),jpeg,masks)
            except Exception as error:
                # Optional evidence storage must not terminate the viewer.
                self.recorder.state.update(state='write_failed',error=str(error)[:200],
                    skipped=self.recorder.state.get('skipped',0)+1)
                self.counts['recording_errors'] = self.counts.get('recording_errors',0)+1
                record['review_reasons'] = []
                if time.monotonic() >= getattr(self,'recording_log_at',0):
                    logging.exception('Review recording unavailable; preview continues')
                    self.recording_log_at = time.monotonic()+5
        else:
            record['jpeg_offset'],record['jpeg_length'] = self.preview.tell(),len(jpeg)
            self.preview.write(jpeg)
            self.preview.flush()
            self.disk_bytes += len(jpeg)
            self.write(record)

    async def _sample_load(self, cadence):
        # Do not alias the 50 ms camera period or block the preview on sysfs.
        delays = (.029, .037, .021, .033, .026)
        index = 0
        while not self.stop.is_set():
            if cadence.balanced:
                await asyncio.to_thread(cadence.load.sample, time.monotonic())
                await asyncio.sleep(delays[index % len(delays)])
                index += 1
            else:
                await asyncio.sleep(.25)

    async def _consume_frames(self):
        cadence = getattr(getattr(self, 'detector', None), 'cadence', None)
        sampler = (asyncio.create_task(self._sample_load(cadence))
                   if isinstance(cadence, ControlCadence) else None)
        try:
            await self._consume_scheduled()
        finally:
            if sampler:
                sampler.cancel()
                await asyncio.gather(sampler, return_exceptions=True)

    async def _consume_scheduled(self):
        next_at = 0
        observation_interval = 1/self.args.max_fps if self.args.max_fps > 0 else 0
        loop = asyncio.get_running_loop()
        while not self.stop.is_set():
            await asyncio.sleep(max(0,next_at-time.monotonic()))
            if self.stop.is_set():
                break
            queued = not self.frame_queue.empty()
            try:
                item = self.frame_queue.get_nowait() if queued else await asyncio.wait_for(self.frame_queue.get(),timeout=.25)
            except asyncio.TimeoutError:
                continue
            feed = getattr(self, 'road_feed', None)
            if feed is not None and type(item[3]) is int:
                item = await feed.prefer_latest_usb(item)
            frame,received,session,rtp = item
            if session != self.session_id or time.monotonic()-received > .25:
                self.counts['stale_dropped'] += 1
                continue
            control_active = self.control_observations_active()
            if not self.gpu_allowed():
                self.last_gpu_deferred={'reason':self.gpu_reason(),'elapsed_s':round(time.monotonic()-self.started,3),'stage':'admission'}
                self.counts['gpu_deferred'] += 1
                self.last_result_at = None
                self.transition('vision_waiting',self.gpu_reason())
                next_at = time.monotonic()+.2
                continue
            cadence = getattr(self.detector, 'cadence', None)
            if isinstance(cadence, ControlCadence):
                remote = getattr(getattr(self, 'track_bridge', None), 'remote', None) or {}
                cadence.select(session, control_active, remote.get('observation_max_fps'), self.detector.control_max_fps,
                               plan=getattr(self.detector, 'plan', None))
            else:
                cadence = None
            rate = resident_fps(self.detector, control_active)
            frame_interval = (1 / (rate or LEGACY_FPS) if control_active
                              else max(observation_interval, 1 / rate if rate else 0.))
            cycle_start = time.monotonic()
            if cadence and control_active:
                # The USB loop may wake before the worker's final reply.
                if cadence.balanced:
                    anchor = self.detector.pair_anchor(cycle_start)
                    frame_interval = cadence.next_start(cycle_start, anchor, 0.) - cycle_start
                cadence.ready_at = cycle_start + frame_interval
            self.detector.control_observations = control_active
            if control_active and getattr(self,'track_bridge',None) is not None:
                # The identity and both timestamps belong to the dequeued
                # frame, even if a newer image arrives during inference.
                age_floor = getattr(self.track_bridge,'frame_age_floor',None)
                if age_floor is not None:
                    stamp = self.sync.source_timestamp(rtp,cycle_start)
                    timing = self.sync.camera_timing(rtp,cycle_start)
                    age = age_floor(session,stamp,received,timing)
                    self.detector.frame_age_sample = (session,received,age)
            trial=getattr(self,'trial',None)
            if trial:
                trial.prefetch(session,lambda source=rtp:self.sync.frame_id(source,time.monotonic()),received+.20)
            early = {'future':None,'valid':True}
            def observation_ready(value, *, state=early, source_session=session, source_rtp=rtp,
                                  source_received=received, inference_start=cycle_start):
                if state['valid']:
                    future=asyncio.run_coroutine_threadsafe(self.offer_early_control_observation(
                        value,source_session,source_rtp,source_received,inference_start),loop)
                    state['future']=future
                    if not state['valid']:future.cancel()
            early_sent = False
            try:
                process_early=getattr(self.detector,'process_early',None) if control_active else None
                if process_early is not None:
                    result,jpeg = await loop.run_in_executor(self.executor,process_early,frame,session,received,observation_ready)
                else:
                    result,jpeg = await loop.run_in_executor(self.executor,self.detector.process,frame,session,received)
                if early['future'] is not None:
                    early_sent = bool(await asyncio.wrap_future(early['future']))
            except GpuDeferred as error:
                if trial:trial.cancel_prefetch()
                self.last_gpu_deferred={'reason':str(error)[:200],'elapsed_s':round(time.monotonic()-self.started,3)}
                self.counts['gpu_deferred']+=1
                if cadence and control_active:
                    cadence.observe(0, 0, deferred=True)
                    frame_interval = (cadence.next_start(cycle_start, anchor, self.detector.next_frame_at) - cycle_start
                                      if cadence.balanced else 1 / resident_fps(self.detector, True))
                next_at=max(cycle_start+frame_interval,getattr(self.detector,'next_frame_at',0))
                if cadence and control_active:
                    cadence.ready_at = next_at
                continue  # No partial result or empty object annotation is recorded.
            finally:
                early['valid']=False
                if early['future'] is not None and not early['future'].done():early['future'].cancel()
            masks = result.pop('_masks', None)
            inference_done = time.monotonic()
            # Frame-sync messages are sent with the NEXT frame. Never attach the
            # most recent model just because a mapping for this frame is missing.
            until = min(received+.20,time.monotonic()+.08)
            while time.monotonic() < until:
                fid = self.sync.frame_id(rtp,time.monotonic())
                source_stamp = getattr(self.sync,'source_timestamp',lambda *_:None)(rtp,time.monotonic())
                if fid is not None and (source_stamp is not None or self.history.associated(fid,time.monotonic())['model_frame_id_exact']):
                    break
                await asyncio.sleep(.005)
            now = time.monotonic()
            next_at = max(cycle_start+frame_interval,getattr(self.detector,'next_frame_at',0))
            if session != self.session_id or now-received > .5:
                if trial:trial.cancel_prefetch()
                self.counts['stale_dropped'] += 1
                continue
            if not self.limits_ok():
                if trial:trial.cancel_prefetch()
                return
            fid = self.sync.frame_id(rtp,now)
            context = self.history.associated(fid,now)
            source_stamp = getattr(self.sync,'source_timestamp',lambda *_:None)(rtp,now)
            record = {'type':'frame','index':self.counts['processed'],'session':session,
                      'route_id':self.route_id,
                      'source_segment_index':self.source_segment_index,
                      'received_monotonic_s':received,'received_elapsed_s':received-self.started,
                      'receive_to_result_ms':(now-received)*1000,
                      'source_frame_id':fid,'rtp_timestamp':rtp if type(rtp) is int else None,
                      'source_timestamp_eof_ns':source_stamp or context.get('roadCameraState',{}).get('value',{}).get('timestampEof'),
                      'camera_to_result_ms':None,'context':context,**result}
            record['observation_timing'] = {'frame_queue_ms':max(0.,(cycle_start-received)*1000),
                **getattr(self.sync, 'camera_timing', lambda *_:{})(rtp, now),
                'detector_round_trip_ms':(inference_done-cycle_start)*1000,
                'frame_sync_wait_ms':(now-inference_done)*1000}
            # The native ingress owns source/model/calibration validation. Its
            # input must not wait for display-state throttling, HTTP trial
            # capture, shadow comparison, preview rendering or recording.
            try:
                if not early_sent:await self.offer_control_observation(record,masks)
            except (OSError,ValueError,TypeError,KeyError):
                logging.exception('Track observation unavailable; native policy retained')
            # Camera-session counts remain available even when no ZIP can be
            # saved. Count detections, never infer tracking or control success.
            detected = record.get('detections') or ()
            stats = getattr(self,'detection_counts',None)
            if not stats or stats['session'] != session:
                self.detection_counts = stats = dict(session=session,frames=0,with_objects=0,objects=0,vehicles=0)
            stats['frames'] += 1
            stats['with_objects'] += bool(detected)
            stats['objects'] += len(detected)
            stats['vehicles'] += sum(d.get('class_id') in (2,3,5,7) for d in detected if isinstance(d,dict))
            stats['last_frame_id'] = fid
            # Enrich the separate evidence record without delaying the input.
            while not control_active and time.monotonic() < until and not context['model_frame_id_exact']:
                await asyncio.sleep(.005)
                context = self.history.associated(fid,time.monotonic())
            record['context'] = context
            record['receive_to_result_ms'] = (time.monotonic()-received)*1000
            record['observer_counters']=dict(self.counts)
            record['preview_time_s'] = (record['index']/self.args.max_fps if self.args.max_fps > 0 else max(0,received-self.started))
            if self.shadow:
                from .shadow_decision import compact_result
                record['shadow_decision'] = await self.shadow.evaluate(record,masks,self.executor)
                # The bounded durable diagnostics service also exports to USB.
                # Full frame context is retained in review clips, not journal spam.
                reason = record['shadow_decision']['reason']
                if time.monotonic() >= self.shadow_log_at or reason != self.shadow_log_reason:
                    from .diagnostics import emit
                    fields = compact_result(record['shadow_decision'])
                    # Successful comparisons already include source_frame_id.
                    # Merge once so diagnostic logging cannot pass it twice.
                    fields.update(route_id=self.route_id,session=session,source_frame_id=fid)
                    try:
                        emit('shadow_decision',**fields)
                    except Exception:
                        logging.exception('Shadow decision diagnostic publication failed')
                    self.shadow_log_at = time.monotonic()+1
                    self.shadow_log_reason = reason
                now = time.monotonic()
                record['receive_to_result_ms'] = (now-received)*1000
                if session != self.session_id or now-received > .5:
                    if trial:trial.cancel_prefetch()
                    self.counts['stale_dropped'] += 1
                    continue
            elif self.shadow_error:
                record['shadow_decision'] = {'available':False,'vehicle_control_enabled':False,
                                            'reason':self.shadow_error}
            background_trial = trial and control_active and self.output_executor is not None
            if trial and not background_trial:
                record['trial_capture'] = await trial.evaluate(record)
                now = time.monotonic()
                record['receive_to_result_ms'] = (now-received)*1000
                if session != self.session_id or now-received > .5:
                    self.counts['stale_dropped'] += 1
                    continue
            self.last_result_at = now
            self.transition('receiving')
            # The next control observation has already been submitted. Only
            # now wait for earlier evidence, keeping a single ordered output
            # in flight even when storage is slower than the camera.
            if self.output_task is not None:
                if not self.output_task.done():
                    self.counts['output_waited'] = self.counts.get('output_waited',0)+1
                await self._drain_output()
            if background_trial:
                evaluation = trial.evaluate(record)
                self.output_task = asyncio.create_task(self._publish_trial(record,jpeg,masks,evaluation))
            elif control_active and self.output_executor is not None:
                self.output_task = asyncio.create_task(self._publish_result(record,jpeg,masks))
            else:
                await self._publish_result(record,jpeg,masks)
            self.counts['processed'] += 1
            self.counts['mapped_frames'] += fid is not None
            self.counts['exact_model_matches'] += context['model_frame_id_exact']
            self.processing.append(result['processing_ms'])
            self.local_latency.append(record['receive_to_result_ms'])
            if cadence:
                finished = time.monotonic()
                cadence.observe(finished-cycle_start, finished-received, finished=finished,
                                wait_ms=getattr(self.detector, 'last_gpu_wait', None))
                if control_active:
                    if cadence.balanced:
                        next_at = max(cadence.next_start(cycle_start, anchor, self.detector.next_frame_at),
                                      self.detector.next_frame_at)
                    else:
                        next_at = max(cycle_start+1/resident_fps(self.detector, True), self.detector.next_frame_at)
                    cadence.ready_at = next_at

    def control_observations_active(self):
        return False

    async def offer_early_control_observation(self,result,session,rtp,received,cycle_start):
        """Resolve camera identity on the event loop; never guess a source frame."""
        now=time.monotonic()
        sync_started=now
        until=min(received+.20,now+.020)
        while True:
            now=time.monotonic()
            if (self.stop.is_set() or session != self.session_id or not 0 <= now-received <= .5
                    or not self.control_observations_active()):
                return False
            fid=self.sync.frame_id(rtp,now)
            stamp=getattr(self.sync,'source_timestamp',lambda *_:None)(rtp,now)
            if type(fid) is int and type(stamp) is int:
                break
            if type(fid) is int or now >= until:
                return False  # Legacy peers/missing mapping retain final-result validation.
            # CVF2 describes the previous video frame. Fast inference can beat
            # that mapping by a few ms; wait briefly without waiting for JPEG.
            await asyncio.sleep(.001)
        record={**result,'type':'frame','session':session,'received_monotonic_s':received,
                'source_frame_id':fid,'source_timestamp_eof_ns':stamp,'rtp_timestamp':rtp if type(rtp) is int else None,
                'route_id':self.route_id,'source_segment_index':self.source_segment_index,
                'receive_to_result_ms':(now-received)*1000,
                'observation_timing':{'frame_queue_ms':max(0.,(cycle_start-received)*1000),
                    **getattr(self.sync, 'camera_timing', lambda *_:{})(rtp, now),
                    **result.get('_input_timing', {}),
                    'detector_round_trip_ms':(sync_started-cycle_start)*1000,
                    'frame_sync_wait_ms':(now-sync_started)*1000}}
        try:
            return bool(await self.offer_control_observation(record,None))
        except (OSError,ValueError,TypeError,KeyError):
            logging.exception('Early observation unavailable; retain final-result validation')
            return False

    async def offer_control_observation(self,record,masks):
        """Optional early consumer, before any display/evidence work."""
        return False

    def offer_camera_preview(self,frame,received,session):
        """Optional CPU-only live preview; no camera or GPU ownership changes."""

    def publish_preview(self, record, jpeg):
        """Optional latest-frame consumer, called before optional evidence storage."""

    async def runtime(self, http):
        async with http.get(self.args.endpoint+'/api/vision_test/status',
                            timeout=aiohttp.ClientTimeout(total=4)) as response:
            response.raise_for_status()
            data = await response.json()
        device = data.get('device',{})
        self.runtime_diagnostics = {'checked_at':time.monotonic(),
            **{k:device.get(k) if type(device.get(k)) in (bool,int) and device.get(k) in (0,1) else None
               for k in ('is_onroad','is_offroad','carrot_vision_enabled','carrot_vision_active')},
            'webrtcd_port_open': data.get('webrtcd_port_open'),
            'vipc_streams': data.get('vipc_streams')}
        # Never set CarrotVisionEnabled here. The device owner's switch wins.
        self.gpu_admission.update(None)
        model=None
        if device.get('carrot_vision_enabled') in (True,1):
            try:
                async with http.get(self.args.endpoint+'/api/egpu/model',timeout=aiohttp.ClientTimeout(total=1)) as response:
                    if response.status == 200:
                        model=await response.json()
                        self.gpu_admission.update(model)
            except (aiohttp.ClientError,asyncio.TimeoutError,ValueError):
                pass
        if getattr(self,'trial',None):
            self.trial.update_selection(model)
        resident=bool(getattr(self.args,'resident_socket',None))
        if resident:
            # Optional inference/status shares a serial worker with recording.
            # A slow recorder must not block the camera watchdog or reconnection.
            future=getattr(self,'_resident_refresh_future',None)
            if future is None or future.done():
                future=asyncio.get_running_loop().run_in_executor(self.executor,self.detector.refresh)
                self._resident_refresh_future=future
            try:
                await asyncio.wait_for(asyncio.shield(future),timeout=2)
            except asyncio.TimeoutError:
                self.counts['resident_status_timeouts']=self.counts.get('resident_status_timeouts',0)+1
                # Keep one pending request, not an unbounded executor queue.
                # Resident availability expires independently; video stays alive.
        offroad=device.get('is_offroad') in (True,1) and device.get('is_onroad') in (False,0)
        self.offroad_since=(self.offroad_since or time.monotonic()) if offroad else None
        self.offroad_observations += int(offroad)
        diagnostic_link = model.get('jetlink',{}) if isinstance(model,dict) else {}
        if not isinstance(diagnostic_link,dict):diagnostic_link={}
        library = model.get('library', {}) if isinstance(model, dict) else {}
        self.runtime_diagnostics['driving_model'] = {key: library.get(key) for key in ('selected', 'effective')} if isinstance(library, dict) else {}
        update_error = diagnostic_link.get('update_error')
        self.runtime_diagnostics['model_update_error'] = (update_error if diagnostic_link.get('state') == 'updating'
            and diagnostic_link.get('fresh') is True and update_error in (
                'release_identity', 'selection_rejected', 'engine_probe', 'checksum', 'storage_full', 'local_identity', 'unknown') else None)
        self.runtime_diagnostics.update(model_ok=model.get('ok') if isinstance(model,dict) and type(model.get('ok')) is bool else None,
            link_state=str(diagnostic_link.get('state'))[:40],
            link_fresh=diagnostic_link.get('fresh') if type(diagnostic_link.get('fresh')) is bool else None,
            link_active=diagnostic_link.get('active') if type(diagnostic_link.get('active')) is bool else None,
            offroad_observations=self.offroad_observations,
            offroad_for_s=None if self.offroad_since is None else time.monotonic()-self.offroad_since)
        if (not resident and getattr(self.args,'cooperative_schedule',None) and offroad and model
                and time.monotonic()-self.offroad_since>=2
                and not self.detector.cooperative_prepared and not self.preparation_error):
            link=model.get('jetlink',{})
            if model.get('ok') is True and link.get('fresh') is True and link.get('state')=='ready' and not link.get('active'):
                try:
                    self.prepare_attempts += 1
                    self.prepare_last_deferred = None
                    await asyncio.get_running_loop().run_in_executor(self.executor,self.detector.prepare_cooperative)
                    self.write({'type':'cooperative_prepared','elapsed_s':time.monotonic()-self.started})
                except (GpuDeferred,FileNotFoundError) as error:
                    self.prepare_last_deferred = {'kind':type(error).__name__,'reason':str(error)[:250]}
                except Exception as error:
                    self.preparation_error=str(error)[:250]
                    self.write({'type':'cooperative_prepare_failed','error':self.preparation_error})
        route_id = None
        source_segment_index = None
        try:
            async with http.get(self.args.endpoint+'/api/sidevision/review_status', timeout=aiohttp.ClientTimeout(total=1)) as response:
                if response.status == 200:
                    review = await response.json()
                    if review.get('schema')=='sidevision-review-status-v1' and review.get('is_onroad'):
                        route_id = review.get('route_id')
                        source_segment_index = review.get('active_segment')
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError):
            pass  # Older Carrot remains usable; unknown routes cannot be split for training.
        # Publish both values together after the request completes. Clearing
        # them before awaiting HTTP creates false missing-route frames on every
        # refresh. A failed/offroad response still clears stale identity.
        self.route_id,self.source_segment_index=route_id,source_segment_index
        return device.get('is_onroad') in (True,1), device.get('carrot_vision_enabled') in (True,1)

    async def metadata(self, http, session):
        while session == self.session_id and not self.stop.is_set():
            try:
                url = self.args.endpoint.replace('http://','ws://').replace('https://','wss://')
                async with http.ws_connect(url+'/ws/compact_state',
                                           params={'services':','.join(SERVICES)},
                                           heartbeat=10,max_msg_size=1024*1024) as ws:
                    self.history = StateHistory()
                    hello = False
                    async for message in ws:
                        if session != self.session_id or self.stop.is_set():
                            return
                        if message.type == aiohttp.WSMsgType.TEXT:
                            hello_data = json.loads(message.data)
                            if hello_data.get('mode') != 'carrot-state-v1':
                                raise ValueError('Unsupported compact-state hello')
                            hello = True
                        elif message.type == aiohttp.WSMsgType.BINARY and hello:
                            for name,sequence,value in decode_compact(message.data):
                                self.history.update(name,sequence,value,time.monotonic())
                        elif message.type in (aiohttp.WSMsgType.ERROR,aiohttp.WSMsgType.CLOSE):
                            break
            except asyncio.CancelledError:
                raise
            except Exception as error:
                self.counts['metadata_errors'] += 1
                self.write({'type':'metadata_error','error':str(error)[:250]})
            self.history = StateHistory()
            await asyncio.sleep(1)

    async def connection(self, http):
        from . import road_usb
        import aiortc
        from aiortc import RTCPeerConnection, RTCConfiguration, RTCSessionDescription, RTCBundlePolicy
        if aiortc.__version__ != '1.15.0':
            raise RuntimeError('Frame timestamp adapter requires tested aiortc 1.15.0')
        from .webrtc_rate_guard import install_rate_guard
        install_rate_guard()
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[],bundlePolicy=RTCBundlePolicy.MAX_BUNDLE))
        self.video_diagnostics = {'connection': 'new', 'ice': 'new', 'packets_received': 0, 'packets_lost': 0}
        session = uuid.uuid4().hex
        self.session_id = session
        self.history,self.sync = StateHistory(),FrameSync()
        self.last_frame_at,self.last_result_at = None,None
        tasks = []
        transceiver = pc.addTransceiver('video',direction='recvonly')
        from .webrtc_latency import install_frame_end_receiver
        frame_buffer = install_frame_end_receiver(transceiver.receiver)
        channel = pc.createDataChannel('data',ordered=False,maxRetransmits=0)
        feed = None
        @channel.on('message')
        def sync_message(packet):
            if self.session_id == session and self.sync.add(packet,time.monotonic()) and feed is not None:
                feed.resolve_pending()
        codecs = [c for c in transceiver.receiver.getCapabilities('video').codecs if c.mimeType.lower() == 'video/h264']
        transceiver.setCodecPreferences(codecs)

        async def drain(track):
            while session == self.session_id and not self.stop.is_set():
                frame = await track.recv()
                if session != self.session_id:return
                key = rtp_timestamp(transceiver.receiver,frame)
                self.sync.note_decode(key,frame_buffer.completed.pop(key,None),time.monotonic())
                feed.rtp(frame,key)

        @pc.on('track')
        def on_track(track):
            if track.kind == 'video':
                tasks.append(asyncio.create_task(drain(track)))

        try:
            self.transition('connecting')
            offer = await pc.createOffer()
            await asyncio.wait_for(pc.setLocalDescription(offer),timeout=8)
            body = {'sdp':pc.localDescription.sdp,'cameras':['road'],
                    'bridge_services_in':[],'bridge_services_out':[],
                    'client_id':'sidevision-observer','device_id':'sidevision-jetson',
                    'tab_id':'observer','attempt_id':session,'takeover':False,'carrot_state':True}
            if self.args.endpoint == road_usb.ORIGIN:
                body['road_usb'] = 'nv12-v1'
            self.counts['stream_requests'] += 1
            async with http.post(self.args.endpoint+'/stream',json=body,
                                 timeout=aiohttp.ClientTimeout(total=15)) as response:
                if response.status == 409:
                    self.transition('stream_busy','Another Carrot Vision viewer owns the stream')
                    return
                response.raise_for_status()
                answer = await response.json()
            feed = road_usb.RoadFeed(self,session,answer.get('road_usb'))
            self.road_feed = feed
            self.video_diagnostics['road'] = feed.stats
            await pc.setRemoteDescription(RTCSessionDescription(sdp=answer['sdp'],type=answer.get('type','answer')))
            tasks.append(asyncio.create_task(self.metadata(http,session)))
            if feed.key:
                tasks.append(asyncio.create_task(feed.recover(http,pc)))
            self.transition('camera_waiting')
            connected_at = time.monotonic()
            runtime_at = connected_at+2
            counted = False
            while not self.stop.is_set():
                await asyncio.sleep(.1)
                if self.stop.is_set():
                    return
                now = time.monotonic()
                if pc.connectionState == 'connected' and not counted:
                    counted = True
                    self.counts['connected_sessions'] += 1
                    self.counts['reconnections'] = max(0,self.counts['connected_sessions']-1)
                if pc.connectionState in ('failed','closed'):
                    raise ConnectionError('Video peer disconnected')
                for task in tasks:
                    if task.done():
                        task.result()
                        raise ConnectionError('Video or metadata receiver stopped')
                if self.last_frame_at is None and now-connected_at > 8:
                    raise TimeoutError('No camera frames after negotiation')
                if self.last_frame_at is not None and now-self.last_frame_at > .5:
                    self.transition('camera_waiting','Video is stale; previous detections invalidated')
                    if now-self.last_frame_at > 3:
                        self.write({'type':'camera_stalled','age_s':now-self.last_frame_at,'elapsed_s':now-self.started})
                        raise TimeoutError('Camera stalled')
                if now >= runtime_at:
                    self.video_diagnostics = {**await video_connection_snapshot(pc), 'road':feed.stats}
                    onroad,enabled = await asyncio.wait_for(self.runtime(http),timeout=8)
                    runtime_at = now+2
                    if not onroad or not enabled:
                        self.transition('camera_waiting','Comma offroad or Carrot Vision disabled')
                        return
                    # Keep camera and metadata
                    # connected while the resident worker starts.
        finally:
            self.road_feed = None
            self.session_id = None
            self.last_result_at = None
            for task in tasks:
                task.cancel()
            await bounded_video_cleanup(tasks,pc,lambda stage:self.write({'type':stage,'elapsed_s':time.monotonic()-self.started}))
            while not self.frame_queue.empty():
                self.frame_queue.get_nowait()
            self.history,self.sync = StateHistory(),FrameSync()
            self.status()

    async def connect_loop(self):
        async with aiohttp.ClientSession() as http:
            while not self.stop.is_set():
                try:
                    onroad,enabled = await asyncio.wait_for(self.runtime(http),timeout=8)
                    if not enabled:
                        self.transition('vision_disabled','Carrot Vision is disabled')
                    elif not onroad:
                        self.transition('camera_waiting','Comma is offroad; no stream requested')
                    else:
                        await self.connection(http)
                except (asyncio.CancelledError,VideoCleanupError):
                    raise
                except Exception as error:
                    self.last_connection_error={'type':type(error).__name__,'reason':str(error)[:250],'elapsed_s':round(time.monotonic()-self.started,3)}
                    self.transition('connection_waiting',str(error))
                try:
                    await asyncio.wait_for(self.stop.wait(),timeout=3)
                except asyncio.TimeoutError:
                    pass

    async def run(self):
        loop = asyncio.get_running_loop()
        if self.trial:
            await self.trial.start()
        if self.shadow:
            await self.shadow.start()
        for name in (signal.SIGINT,signal.SIGTERM):
            with suppress(NotImplementedError):
                loop.add_signal_handler(name,self.stop.set)
        tasks = [asyncio.create_task(self.consume()),asyncio.create_task(self.connect_loop())]
        failed = None
        try:
            while not self.stop.is_set() and time.monotonic()-self.started < self.args.duration:
                await asyncio.sleep(.25)
                if self.stop.is_set():
                    break
                for task in tasks:
                    if task.done():
                        task.result()
                        raise RuntimeError('Observer task stopped unexpectedly')
                if not self.limits_ok():
                    break
                self.status()
        except Exception as error:
            failed = str(error)
            self.transition('failed',failed)
        finally:
            self.stop.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks,return_exceptions=True)
            if self.trial:
                await self.trial.close()
            if self.shadow:
                await self.shadow.close()
            # Wait for any in-flight CUDA work before closing its buffers.
            await loop.run_in_executor(self.executor,self.detector.close)
            self.executor.shutdown(wait=True)
            if self.recorder:
                self.recorder.close()
            previous = self.state
            if not failed and previous != 'storage_limit':
                self.transition('stopped')
            self.stream.close()
            self.preview.close()
            summary = {**self.meta,'counts':self.counts,'state_counts':self.state_counts,
                       'last_active_state':previous,'error':failed,
                       'elapsed_s':time.monotonic()-self.started,
                       'processing':timing_summary(self.processing),
                       'receive_to_result':timing_summary(self.local_latency)}
            atomic_json(self.args.output/'summary.json',summary)
            self.status()
            print(json.dumps(summary,ensure_ascii=False),flush=True)
        if failed:
            raise RuntimeError(failed)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--endpoint',default='http://192.168.60.1:7000')
    p.add_argument('--engine',type=Path,required=True)
    p.add_argument('--installation-root',type=Path,help='Stable settings directory, independent of model version')
    p.add_argument('--shadow-config',type=Path,help='Opt-in CPU parallel decision research; never vehicle control')
    p.add_argument('--metadata',type=Path,required=True)
    p.add_argument('--profile',type=Path,required=True)
    road = p.add_mutually_exclusive_group()
    road.add_argument('--native-road', action='store_true', help='Use the frame-matched driving model on comma')
    road.add_argument('--road-engine',type=Path,help='Optional verified legacy segmentation engine')
    p.add_argument('--review-spool',type=Path,help='Save bounded candidate clips instead of full-session JPEGs')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--duration',type=float,default=1800,help='Total session wall time including waiting')
    p.add_argument('--max-fps',type=float,default=0,help='0: no fixed rate cap; GPU admission remains mandatory')
    p.add_argument('--max-mb',type=int,default=512)
    p.add_argument('--reserve-mb',type=int,default=2048)
    p.add_argument('--simulation',action='store_true',help='Label fixture tests; never enables a real camera')
    p.add_argument('--rtc-debug',action='store_true',help='Record WebRTC diagnostics; may include LAN addresses')
    p.add_argument('--cooperative-schedule',type=Path,help='Verified USB companion status directory')
    p.add_argument('--cooperative-id',help='Verified runtime and engine identity')
    p.add_argument('--resident-socket',type=Path,help='Prepared model worker; never initializes CUDA in the viewer')
    return p


def main(observer_factory=Observer):
    args = parser().parse_args()
    if args.rtc_debug:
        logging.basicConfig(level=logging.DEBUG)
    args.endpoint = args.endpoint.rstrip('/')
    u = urlsplit(args.endpoint)
    if u.scheme not in ('http','https') or not u.hostname or u.username or u.path:
        raise ValueError('Endpoint must be an HTTP(S) origin without credentials or a path')
    if bool(args.cooperative_schedule)!=bool(args.cooperative_id):raise ValueError('Cooperative directory and identity are both required')
    if not (args.max_fps == 0 or 1 <= args.max_fps <= 20) or not 1 <= args.duration <= (86400 if args.cooperative_schedule else 3600):
        raise ValueError('Invalid frame rate or session duration')
    if not 1 <= args.max_mb <= 2048 or args.reserve_mb < 1024:
        raise ValueError('Recording limit 1..2048 MiB; keep at least 1024 MiB free')
    asyncio.run(observer_factory(args).run())


if __name__ == '__main__':
    main()
