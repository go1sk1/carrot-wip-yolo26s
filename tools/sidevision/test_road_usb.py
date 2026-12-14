"""USB primary ownership, WebRTC standby and exact frame ordering."""
import asyncio
import json
import struct
from types import SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestServer
import numpy as np

from . import road_usb
from .live_protocol import FrameSync, StateHistory


def raw(w=672, h=380, stamp=9876543210):
    return struct.pack('>4sIQHH', b'CVN1', 1520, stamp, w, h)+bytes([92])*(w*h)+bytes([128])*(w*h//2)


def observer():
    return SimpleNamespace(session_id='viewer', stop=asyncio.Event(), sync=FrameSync(),
        args=SimpleNamespace(endpoint=road_usb.ORIGIN), offer_camera_preview=Mock(),
        frame_queue=asyncio.Queue(1), counts={'received':0,'queue_dropped':0})


class RoadTransportTests(unittest.TestCase):
    def test_only_bursts_or_overruns_slow_optional_pulls_before_capture(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj, 'viewer', 'a'*32)
        self.assertEqual(feed.pull_delay(10.,10.045),0)
        obj.history = StateHistory()
        for seq, seconds in enumerate([.022,.040,float('nan')]):
            obj.history.update('modelV2',seq,dict(modelExecutionTime=seconds),9.9+seq*.05)
        self.assertEqual(feed.pull_delay(10.,10.045),0)
        obj.history.update('modelV2',3,dict(modelExecutionTime=.042),10.02)
        self.assertAlmostEqual(feed.pull_delay(10.,10.045),.055)
        self.assertEqual(feed.pull_delay(10.,10.11),0)
        self.assertEqual(feed.pull_delay(10.55,10.6),0)
        obj.history.update('modelV2',4,dict(modelExecutionTime=.051),10.61)
        self.assertAlmostEqual(feed.pull_delay(10.6,10.65),.05)
        self.assertEqual(feed.pull_delay(11.1,11.12),0)
        self.assertEqual(obj.counts['received'],0)

    def test_camera_follows_fixed_worker_period_with_no_catchup_and_keeps_priority(self):
        obj = observer()
        obj.detector = SimpleNamespace(control_max_fps=10)
        obj.control_observations_active = lambda:True
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        self.assertAlmostEqual(feed.pull_delay(10.,10.04),.06)
        self.assertEqual(feed.pull_delay(10.,10.102),0.)
        self.assertAlmostEqual(feed.pull_delay(10.5,10.54),.06)
        obj.detector.control_cadence = dict(limit_fps=12,recovery_frames=0)
        self.assertAlmostEqual(feed.pull_delay(10.,10.04),.06)
        obj.control_observations_active = lambda:False
        self.assertAlmostEqual(feed.pull_delay(10.,10.04),.16)
        obj.control_observations_active = lambda:True
        obj.history = StateHistory()
        obj.history.update('modelV2',1,dict(frameAge=1),10.)
        self.assertAlmostEqual(feed.pull_delay(10.,10.04),.16)

    def test_one_exposure_wait_cannot_renew_itself_or_hold_back_an_outage(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.offer_usb('frame',10,500,10.,None)
        first = feed.usb_until
        feed.reserve_exposure(10.12)
        self.assertAlmostEqual(feed.usb_until,10.17)
        feed.reserve_exposure(10.15)
        self.assertAlmostEqual(feed.usb_until,10.17)
        feed.offer_usb('frame2',11,550,11.,None)
        feed.reserve_exposure(11.18)
        self.assertAlmostEqual(feed.usb_until,11.+(first-10.))
        feed.stats['source'] = 'webrtc'
        feed.reserve_exposure(11.12)
        self.assertAlmostEqual(feed.usb_until,11.+(first-10.))

    def test_scheduled_gap_cannot_hide_a_failed_pull_or_renew_standby(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.offer_usb('frame',10,500,10.,None)
        obj.frame_queue.get_nowait()
        feed.reserve_exposure(10.,.140)
        self.assertAlmostEqual(feed.usb_until,10.190)
        feed.offer_usb('repeated',10,500,10.15,None)
        feed.reserve_exposure(10.16,.140)
        self.assertAlmostEqual(feed.usb_until,10.190)
        obj.sync.add(struct.pack('>4sIIQ',b'CVF2',11,2,550),10.2)
        with patch.object(road_usb.time,'monotonic',return_value=10.2):
            feed.rtp('standby',2)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'standby')

    def test_primary_pressure_precedes_frame_loss_and_fault_age_is_not_renewed(self):
        from .track_bridge import CommaLog
        obj = observer()
        log = CommaLog()
        obj.track_bridge = SimpleNamespace(comma_log=log)
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        log.cores.add(dict(device_mono_ns=200, comma_cpu_per_core_percent=[100,98,100,100,83,44,88,47]),10.)
        self.assertAlmostEqual(feed.pull_delay(10.,10.04),.16)
        self.assertEqual(feed.stats['priority_reason'],'comma_cpu')
        self.assertEqual(feed.pull_delay(12.,12.04),0.)
        for field, row in [('recent_pose_faults',dict(source='odometry',valid=False,frame_id=52811)),
                           ('recent_can_faults',dict(source='radarState',radar_can_error=True)),
                           ('recent_events',dict(codes=['canError/immediateDisable']))]:
            log.update(dict(comma_status={field:[dict(row,age_ms=34000)]}),20.)
            self.assertAlmostEqual(feed.pull_delay(20.,20.04),.16)
            self.assertEqual(feed.stats['priority_reason'],field)
            self.assertEqual(feed.pull_delay(21.,21.04),0.)
        log.update(dict(comma_status=dict(recent_events=[dict(age_ms=30,codes=['buttonCancel/userDisable'])])),24.)
        self.assertEqual(feed.pull_delay(24.,24.04),0.)
        self.assertFalse(obj.counts['received'])

    def test_only_confirmed_live_atc_changes_pace_optional_capture(self):
        from .track_bridge import CommaLog
        obj = observer()
        log = CommaLog()
        obj.track_bridge = SimpleNamespace(comma_log=log)
        feed = road_usb.RoadFeed(obj, 'viewer', 'a'*32)
        def update(now, **changes):
            row = dict(start_ns=200,mono_ns=240,age_ms=30,phase='laneChangeStarting',direction='right',atc=True)
            row.update(changes)
            log.update({'comma_status':{'recent_lane_changes':[row]}},now)
        for change in (dict(atc=False), dict(atc=1), dict(phase='preLaneChange'), dict(direction='none'),
                       dict(phase='off'), dict(start_ns=241), dict(age_ms=-1), dict(phase='unknown')):
            update(10.,**change)
            self.assertEqual(feed.pull_delay(10.,10.04),0.)
        update(11.)
        self.assertAlmostEqual(feed.pull_delay(11.,11.04),.16)
        self.assertEqual(feed.stats['priority_reason'],'atc_lane_change')
        # Stale, disconnected and replaced states never extend the pacing.
        self.assertEqual(feed.pull_delay(11.7,11.73),0.)
        update(12.)
        log.update({},12.01,TimeoutError())
        self.assertEqual(feed.pull_delay(12.,12.04),0.)
        update(13.,direction='left',phase='laneChangeFinishing')
        log.cores.add(dict(device_mono_ns=700,comma_cpu_per_core_percent=[98,100,100,100,85,52,89,42]),13.)
        self.assertAlmostEqual(feed.pull_delay(13.,13.04),.26)
        self.assertEqual(feed.stats['priority_reason'],'atc_lane_pressure')
        feed.publish('a',13.05,1)
        feed.publish('b',13.26,2)
        self.assertEqual(obj.frame_queue.get_nowait(),('a',13.05,'viewer',1))
        self.assertEqual(obj.offer_camera_preview.call_count,2)
        update(13.27,phase='off',atc=False,direction='none')
        self.assertAlmostEqual(feed.pull_delay(13.27,13.31),.16)
        self.assertEqual(feed.stats['priority_reason'],'comma_cpu')
        self.assertEqual(feed.pull_delay(15.,15.04),0.)

    def test_js63_non_atc_transition_only_under_live_pressure(self):
        from .track_bridge import CommaLog
        obj = observer()
        log = CommaLog()
        obj.track_bridge = SimpleNamespace(comma_log=log)
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        def update(now, **changes):
            row = dict(start_ns=586093828916,mono_ns=587317000000,age_ms=40,
                       phase='laneChangeStarting', direction='right',atc=False)
            row.update(changes)
            log.update({'comma_status':{'recent_lane_changes':[row]}},now)
        update(10.)
        self.assertEqual(feed.pull_delay(10.,10.04),0.)
        # JS-63, 355 ms before the first location warning. Only three
        # cores saturated, so the general four-core condition is false.
        cpu = [100,98,100,92,93,89,82,62]
        log.cores.add(dict(device_mono_ns=587106102000,comma_cpu_per_core_percent=cpu),10.)
        self.assertFalse(log.cores.overloaded(10.04))
        self.assertAlmostEqual(feed.pull_delay(10.,10.04),.26)
        self.assertEqual(feed.stats['priority_reason'],'lane_pressure')
        feed.publish('first',10.05,1)
        feed.publish('preview',10.26,2)
        self.assertEqual(obj.offer_camera_preview.call_count,2)
        self.assertEqual(obj.frame_queue.get_nowait(),('first',10.05,'viewer',1))
        for change in (dict(phase='preLaneChange'),dict(direction='none'),dict(phase='off'),
                       dict(atc=1),dict(age_ms=720),dict(phase='unknown')):
            update(10.3,**change)
            self.assertEqual(feed.pull_delay(10.3,10.34),0.)
        update(10.4,direction='left',phase='laneChangeFinishing')
        self.assertAlmostEqual(feed.pull_delay(10.4,10.44),.26)
        log.update({},10.45,TimeoutError())
        self.assertEqual(feed.pull_delay(10.45,10.48),0.)
        update(10.5)
        self.assertEqual(feed.pull_delay(11.2,11.23),0.)
        update(12.)
        self.assertEqual(feed.pull_delay(12.,12.04),0.)

    def test_lane_pressure_ignores_missing_cores_bad_values_and_duplicate_samples(self):
        from .comma_performance import CoreHistory
        log = CoreHistory()
        for stamp, cpu in enumerate(([100,100,100], [94,100,100,90,90,90,90,89],
                                     [100,100,100,90,90,90,90,None], [100,100,100,50,50,50,50,50]),1):
            log.add(dict(device_mono_ns=stamp,comma_cpu_per_core_percent=cpu),10.)
            self.assertFalse(log.lane_pressure(10.01))
        high = dict(device_mono_ns=50,comma_cpu_per_core_percent=[100,98,100,92,93,89,82,62])
        log.add(high,10.)
        self.assertTrue(log.lane_pressure(10.04))
        self.assertFalse(log.lane_pressure(9.9))
        log.add(high,11.)
        self.assertFalse(log.lane_pressure(11.51))

    def test_model_stress_and_standby_do_not_reuse_frames(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        for field, value in [('frameAge',1),('frameDropPerc',.495)]:
            obj.history = StateHistory()
            obj.history.update('modelV2',1,{field:value},10.)
            self.assertAlmostEqual(feed.pull_delay(10.,10.06),.14)
            self.assertEqual(feed.pull_delay(10.5,10.56),0.)
        obj.history = StateHistory()
        obj.history.update('modelV2',1,dict(modelExecutionTime=.051),10.)
        obj.history.update('modelV2',2,dict(modelExecutionTime=.056),10.1)
        self.assertAlmostEqual(feed.pull_delay(10.1,10.16),.14)
        self.assertEqual(feed.stats['priority_reason'],'model_overruns')
        feed.publish('a',10.11,111)
        feed.publish('b',10.16,112)
        self.assertEqual(obj.frame_queue.get_nowait(),('a',10.11,'viewer',111))
        feed.publish('c',10.31,115)
        self.assertEqual(obj.frame_queue.get_nowait(),('c',10.31,'viewer',115))
        self.assertEqual(obj.offer_camera_preview.call_count,3)
        self.assertEqual(feed.stats['priority_preview_only'],1)

    def test_server_time_is_negotiated_and_the_camera_identity_is_unchanged(self):
        legacy = raw()
        packet = b'CVN3' + legacy[4:] + struct.pack('>III', 57000, 62000, 45000)
        info = {}
        frame, fid, stamp = road_usb.unpack_road(packet, 0, timing=info, service_time=True)
        self.assertEqual(info, dict(camera_pickup_ms=57., camera_dispatch_ms=62., usb_service_ms=45.))
        self.assertEqual((fid, stamp), (1520, 9876543210))
        np.testing.assert_array_equal(road_usb.unpack_road(legacy, 0)[0].to_ndarray(), frame.to_ndarray())
        for data, negotiated in [(packet, False), (legacy, True), (packet[:-4], True),
                                 (packet[:-4]+struct.pack('>I', 1500001), True)]:
            with self.assertRaises(ValueError):
                road_usb.unpack_road(data, 0, timing={}, service_time=negotiated)

    def test_usb_budget_charges_server_work_once_and_still_rejects_slow_wire(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj, 'viewer', 'a'*32)
        metrics = dict(camera_dispatch_ms=62., usb_pull_ms=88., usb_unpack_ms=1.)
        feed.offer_usb('old peer', 20, 991, 1., metrics)
        feed.offer_usb('invalid', 21, 992, 1.01, {**metrics, 'usb_service_ms':89.})
        feed.offer_usb('late', 22, 993, 1.02, {**metrics, 'usb_service_ms':15.9})
        self.assertEqual(feed.stats['usb_slow'], 2)
        self.assertEqual(feed.stats['usb_invalid_timing'], 1)
        self.assertTrue(obj.frame_queue.empty())
        feed.offer_usb('fresh', 23, 994, 1.03, {**metrics, 'usb_service_ms':45.})
        feed.offer_usb('replay', 23, 994, 1.04, {**metrics, 'usb_service_ms':45.})
        frame, received, _, key = obj.frame_queue.get_nowait()
        self.assertEqual((frame, received, obj.sync.source_timestamp(key, 1.05)), ('fresh', 1.03, 994))
        self.assertEqual(feed.stats['usb_budget_recovered'], 1)

    def test_only_negotiated_usb_timing_stays_bound_to_its_own_source(self):
        legacy=raw()
        current=b'CVN2'+legacy[4:]+struct.pack('>II',45000,46810)
        metrics={}
        actual,fid,stamp=road_usb.unpack_road(current,0,timing=metrics)
        self.assertEqual(metrics,{'camera_pickup_ms':45.,'camera_dispatch_ms':46.81})
        np.testing.assert_array_equal(actual.to_ndarray(),road_usb.unpack_road(legacy,0)[0].to_ndarray())
        for packet in (legacy,current[:-1],current[:-8]+struct.pack('>II',300,299),
                       current[:-8]+struct.pack('>II',1,100001)):
            with self.assertRaises(ValueError):road_usb.unpack_road(packet,0,timing={})
        with self.assertRaises(ValueError):road_usb.unpack_road(current,0)
        sync=FrameSync()
        key=sync.add_usb(fid,stamp,1.,metrics)
        self.assertEqual(sync.camera_timing(key,1.5),metrics)
        self.assertFalse(sync.camera_timing(key,3.1))
        self.assertFalse(sync.camera_timing(stamp,1.5))

    def test_private_scalers_preserve_chroma_and_do_not_change_an_older_frame(self):
        from av.video.reformatter import VideoReformatter
        from .resident_inference import ResidentDetector
        converter = VideoReformatter()
        detector = ResidentDetector(SimpleNamespace())
        rng = np.random.default_rng(28)
        previous = None
        for i, (w,h) in enumerate([(642,402),(642,402),(672,380),(672,380),(642,402)], 1):
            packet = struct.pack('>4sIQHH', b'CVN1', i, 1000+i, w, h) + rng.bytes(w*h*3//2)
            expected, _, _ = road_usb.unpack_road(packet, 0)
            actual, fid, stamp = road_usb.unpack_road(packet, 0, converter)
            self.assertEqual((fid,stamp),(i,1000+i))
            np.testing.assert_array_equal(actual.to_ndarray(),expected.to_ndarray())
            rgb = detector._pixels(actual)
            np.testing.assert_array_equal(rgb,expected.to_ndarray(format='bgr24'))
            if previous is not None:
                old, saved, colors = previous
                np.testing.assert_array_equal(old.to_ndarray(),saved)
                np.testing.assert_array_equal(old.to_ndarray(format='bgr24'),colors)
            previous = actual,actual.to_ndarray().copy(),rgb
        self.assertIsNot(converter,detector.converter)

    def test_nv12_full_frame_dimensions_and_identity(self):
        for w, h, height in ((642,402,604),(672,380,546)):
            frame, fid, stamp = road_usb.unpack_road(raw(w,h), 0)
            self.assertEqual((fid,stamp), (1520,9876543210))
            image = frame.to_ndarray(format='bgr24')
            self.assertEqual(image.shape, (height,964,3))
            self.assertLess(abs(float(np.mean(image))-88.), 4.)

    def test_rejects_repeat_truncation_and_invalid_header(self):
        packet = raw()
        for data in [b'',packet[:15],packet[:-1],packet+b'x',b'CVF2'+packet[4:],raw(640,480),raw(stamp=0)]:
            with self.assertRaises(ValueError):
                road_usb.unpack_road(data, 0)
        with self.assertRaises(ValueError):
            road_usb.unpack_road(packet, 9876543210)

    def test_usb_frame_key_cannot_collide_with_late_rtp_mapping(self):
        sync = FrameSync()
        key = sync.add_usb(456, 123, 10.)
        sync.add(struct.pack('>4sIIQ',b'CVF2',789,123,456), 10.1)
        self.assertEqual(sync.frame_id(123,10.2),789)
        self.assertEqual(sync.frame_id(key,10.2),456)
        self.assertEqual(sync.source_timestamp(key,10.2),123)
        self.assertIsNone(sync.frame_id(key,12.01))

    def test_no_recovery_off_usb_or_without_negotiated_key(self):
        obj=observer()
        for key in [None,'','q'*32,'a'*31,True]:
            self.assertIsNone(road_usb.RoadFeed(obj,'viewer',key).key)
        obj.args.endpoint='http://example.org:7000'
        self.assertIsNone(road_usb.RoadFeed(obj,'viewer','a'*32).key)

    def test_no_key_keeps_webrtc_preview_and_rejects_usb(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer',None)
        feed.rtp('legacy',None)
        feed.offer_usb('invalid',1,50,time.monotonic(),None)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'legacy')
        self.assertEqual(feed.stats['primary'],'webrtc')
        self.assertEqual(feed.stats['fallback_count'],0)
        self.assertEqual(feed.stats['usb_frames'],0)

    def test_paced_usb_gets_full_rate_preview_without_extra_inference_or_usb_pulls(self):
        # Same 20 Hz camera on both paths. Model pressure intentionally
        # admits USB at 10 or 5 Hz. Neither policy should freeze the display.
        for stride in (2, 4):
            obj = observer()
            feed = road_usb.RoadFeed(obj, 'viewer', 'a'*32)
            queued = []
            for n in range(40):
                at = 10. + .05*n
                if n % stride == 0:
                    feed.offer_usb(('usb', n), n, 100+n, at, None)
                    feed.usb_until = at + stride*.05 + .02
                obj.sync.add(struct.pack('>4sIIQ', b'CVF2', n, n, 100+n), at)
                with patch.object(road_usb.time, 'monotonic', return_value=at+.005):
                    feed.rtp(('rtp', n), n)
                if not obj.frame_queue.empty():
                    queued.append(obj.frame_queue.get_nowait()[0])
            self.assertEqual([c.args[0][1] for c in obj.offer_camera_preview.call_args_list], list(range(40)))
            self.assertEqual(queued, [('usb', i) for i in range(0, 40, stride)])
            self.assertEqual(obj.counts, dict(received=len(queued), queue_dropped=0))
            self.assertEqual(feed.stats['rtp_preview_only'], 40-len(queued))
            self.assertEqual(feed.stats['fallback_count'], 0)

    def test_preview_cannot_steal_an_exposure_or_promote_late_metadata(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj, 'viewer', 'a'*32)
        feed.offer_usb('first', 10, 500, 10., None)
        obj.frame_queue.get_nowait()
        with patch.object(road_usb.time, 'monotonic', return_value=10.10):
            feed.rtp('warm', 77)
        self.assertEqual(obj.offer_camera_preview.call_count, 1)
        obj.sync.add(struct.pack('>4sIIQ', b'CVF2', 12, 77, 600), 10.14)
        with patch.object(road_usb.time, 'monotonic', return_value=10.14):
            feed.resolve_pending()
        obj.offer_camera_preview.assert_called_with('warm', 10.10, 'viewer')
        self.assertTrue(obj.frame_queue.empty())
        self.assertEqual(feed.last_identity, (10, 500))
        self.assertEqual(obj.last_frame_at, 10.)
        self.assertEqual(feed.stats['source'], 'usb_road')
        for fid, stamp in ((11, 550), (12, 600), (13, 650)):
            feed.offer_usb(fid, fid, stamp, 10.15, None)
            self.assertEqual(obj.frame_queue.get_nowait()[0], fid)
        self.assertEqual([c.args[0] for c in obj.offer_camera_preview.call_args_list], ['first', 'warm', 13])

    def test_normal_100ms_usb_interval_does_not_cause_an_80ms_standby_switch(self):
        obj = observer()
        obj.detector = SimpleNamespace(control_max_fps=10)
        obj.control_observations_active = lambda:True
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.offer_usb('first',10,500,10.,None)
        obj.frame_queue.get_nowait()
        for key,fid,stamp in [(1,10,500),(2,11,550),(3,12,600)]:
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',fid,key,stamp),10.)
        with patch.object(road_usb.time,'monotonic',return_value=10.100):
            feed.rtp('still-preview',2)
        self.assertTrue(obj.frame_queue.empty())
        with patch.object(road_usb.time,'monotonic',return_value=10.125):
            feed.rtp('same',1)
            self.assertTrue(obj.frame_queue.empty())
            feed.rtp('next',2)
        self.assertEqual(feed.stats['fallback_count'],1)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'next')
        feed.offer_usb('duplicate',11,550,10.13,None)
        self.assertTrue(obj.frame_queue.empty())
        feed.offer_usb('recovered',12,600,10.14,None)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'recovered')
        self.assertEqual(feed.stats['usb_returns'],1)

    def test_usb_primary_exact_deadline_in_both_directions(self):
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.offer_usb('first',10,500,10.,None)
        for key,fid,stamp in [(1,11,550),(2,12,600),(3,13,650)]:
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',fid,key,stamp),10.)
        with patch.object(road_usb.time,'monotonic',return_value=10.124):
            for _ in range(8):
                feed.rtp('warm',1)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'first')
        with patch.object(road_usb.time,'monotonic',return_value=10.125):
            feed.rtp('standby',2)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'standby')
        self.assertEqual(feed.stats['fallback_count'],1)
        for fid,stamp in [(11,650),(13,550),(12,600)]:
            feed.offer_usb('behind',fid,stamp,10.13,None)
        self.assertTrue(obj.frame_queue.empty())
        # The tie itself is never published. A consistently earlier RTP
        # arrival cannot starve a recovered USB connection indefinitely.
        with patch.object(road_usb.time,'monotonic',return_value=10.17):
            feed.rtp('early',3)
        feed.offer_usb('recovered',13,650,10.18,None)
        self.assertEqual(obj.frame_queue.get_nowait()[0],'recovered')
        self.assertEqual(feed.stats['usb_frames'],2)
        self.assertEqual(feed.stats['usb_returns'],1)
        self.assertEqual(feed.stats['usb_behind'],3)
        self.assertEqual(feed.stats['source'],'usb_road')
        self.assertEqual(obj.counts['received'],3)

    def test_late_mapping_charges_original_arrival_and_never_reorders(self):
        obj=observer()
        feed=road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.offer_usb('usb',1035,500,10.,None)
        obj.frame_queue.get_nowait()
        with patch.object(road_usb.time,'monotonic',return_value=10.15):
            for key,fid,stamp in [(1,1033,400),(2,1036,450),(3,1035,600),(4,1035,500)]:
                obj.sync.add(struct.pack('>4sIIQ',b'CVF2',fid,key,stamp),10.14)
                feed.rtp('old',key)
            feed.rtp('new',5)
        self.assertEqual(feed.stats['rtp_behind'],4)
        self.assertTrue(obj.frame_queue.empty())
        with patch.object(road_usb.time,'monotonic',return_value=10.18):
            obj.sync.add(struct.pack('>4sIIQ',b'CVF2',1036,5,550),10.18)
            feed.resolve_pending()
            feed.resolve_pending()
        self.assertEqual(obj.frame_queue.get_nowait(),('new',10.15,'viewer',5))
        self.assertEqual(obj.counts['received'],2)

    def test_expired_unmapped_and_previous_session_cannot_publish(self):
        obj=observer()
        feed=road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.usb_until=10.
        with patch.object(road_usb.time,'monotonic',return_value=10.1):
            feed.rtp('unsynced',42)
        obj.sync.add(struct.pack('>4sIIQ',b'CVF2',42,42,500),10.24)
        with patch.object(road_usb.time,'monotonic',return_value=10.24):
            feed.resolve_pending()
        self.assertIsNone(feed.pending_rtp)
        obj.session_id='new'
        feed.rtp('old',42)
        feed.offer_usb('old',43,550,10.25,None)
        self.assertTrue(obj.frame_queue.empty())
        obj.offer_camera_preview.assert_not_called()

    def test_usb_clears_pending_rtp_and_ignores_late_or_slow_response(self):
        obj=observer()
        feed=road_usb.RoadFeed(obj,'viewer','a'*32)
        feed.usb_until=10.
        with patch.object(road_usb.time,'monotonic',return_value=10.1):
            feed.rtp('web',1)
        timing=dict(camera_dispatch_ms=50,usb_pull_ms=85,usb_unpack_ms=2)
        feed.offer_usb('late',12,600,10.11,timing)
        self.assertEqual(feed.stats['usb_slow'],1)
        self.assertIsNone(feed.last_identity)
        self.assertNotIn(('usb',600),obj.sync.rows)
        feed.offer_usb('recovered',13,650,10.12,None)
        self.assertIsNone(feed.pending_rtp)
        obj.sync.add(struct.pack('>4sIIQ',b'CVF2',12,1,600),10.13)
        feed.resolve_pending()
        self.assertEqual(obj.frame_queue.get_nowait()[0],'recovered')
        self.assertEqual(obj.counts['received'],1)


class ReceiverTests(unittest.IsolatedAsyncioTestCase):
    async def test_off_usb_never_requests_a_frame(self):
        obj=observer()
        obj.args.endpoint='http://example.org:7000'
        feed=road_usb.RoadFeed(obj,'viewer','a'*32)
        http=Mock()
        await feed.receive_usb(http)
        await feed.recover(http,SimpleNamespace(connectionState='connected'))
        http.ws_connect.assert_not_called()

    async def test_session_change_during_usb_receive_cannot_publish(self):
        obj=observer()
        feed=road_usb.RoadFeed(obj,'viewer','c'*32)
        requests=[]
        class Camera:
            def ws_connect(self,*args,**kwargs):return self
            async def __aenter__(self):return self
            async def __aexit__(self,*args):pass
            async def receive_json(self,**kwargs):return {}
            async def send_bytes(self,value):requests.append(value)
            async def receive(self,**kwargs):
                obj.session_id='different'
                return SimpleNamespace(type=aiohttp.WSMsgType.BINARY,data=raw())
        await feed.receive_usb(Camera())
        self.assertEqual(requests,[b'next'])
        self.assertEqual(feed.stats['usb_frames'],0)
        self.assertTrue(obj.frame_queue.empty())



    async def test_only_one_pull_and_preview_does_not_require_inference(self):
        key = 'c'*32
        obj = observer()
        feed = road_usb.RoadFeed(obj,'viewer',key)
        requests = []
        async def handler(request):
            if request.headers.get('X-Road-Session') != key:
                raise web.HTTPForbidden()
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_json({'rtp_sent':0,'encoded_frames':0,'private':key,'error_stage':'packet','error_type':'TypeError'})
            requests.append(await ws.receive_bytes())
            await ws.send_bytes(raw())
            await ws.close()
            return ws
        app = web.Application()
        app.router.add_get('/road-usb',handler)
        async with TestServer(app) as server, aiohttp.ClientSession() as http:
            with patch.object(road_usb,'ROAD_URL',str(server.make_url('/road-usb')).replace('http:','ws:')):
                await asyncio.wait_for(feed.receive_usb(http), 2)
        self.assertEqual(requests,[b'next'])
        self.assertEqual(feed.stats['source'],'usb_road')
        self.assertEqual(feed.stats['sender_at_connect'],dict(rtp_sent=0, encoded_frames=0, error_stage='packet', error_type='TypeError'))
        self.assertNotIn(key,json.dumps(feed.stats))
        obj.offer_camera_preview.assert_called_once()
        frame, now, session, identity = obj.frame_queue.get_nowait()
        self.assertEqual((session, frame.width, obj.sync.frame_id(identity,now)),('viewer',964,1520))
        self.assertEqual(obj.sync.source_timestamp(identity,now),9876543210)


class PacedFreshPullTests(unittest.IsolatedAsyncioTestCase):
    async def exchange(self, *, active=True, busy=True, support=True, service=True, missed=False, fps=10, late=False, latest=False, count=4, pressure=False, interval=None):
        obj = observer()
        obj.detector = SimpleNamespace(control_max_fps=fps)
        obj.control_observations_active = lambda: active
        feed = road_usb.RoadFeed(obj, 'viewer', 'c'*32)
        sent = []
        starts = []
        frames = []
        t = [100.]
        class Camera:
            def ws_connect(self, *args, **kwargs):
                self.headers = kwargs['headers']
                return self

            async def __aenter__(self): return self
            async def __aexit__(self, *args): pass

            async def receive_json(self, **kwargs):
                info = {'timing':'usb-age-v1'}
                if support: info['fresh_pull'] = 'one-v1'
                if service: info['service_time'] = 'us-v1'
                if latest: info['latest_pull'] = 'one-v2'
                return info

            async def send_bytes(self, value):
                sent.append(value)
                starts.append(t[0])

            async def receive(self, **kwargs):
                if len(sent) == count:
                    obj.stop.set()
                    return None
                t[0] += .060
                if missed and len(sent) == 2:
                    return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data='fresh_miss')
                fid = 1300 + len(sent)*2
                frames.append(fid)
                buf = raw()[road_usb.HEADER.size:]
                pick = 42000 if late else 26000
                trailer = struct.pack('>III', pick, pick + 2000, 20000) if service else struct.pack('>II', 26000, 28000)
                data = road_usb.HEADER.pack(b'CVN3' if service else b'CVN2', fid, fid*50000000, 672, 380) + buf + trailer
                return SimpleNamespace(type=aiohttp.WSMsgType.BINARY, data=data)

        async def sleep(seconds):
            t[0] += seconds

        camera = Camera()
        pacing = (patch.object(feed,'pull_delay', wraps=feed.pull_delay) if interval else
                  patch.object(feed,'pull_delay',return_value=.040 if busy else 0.))
        with patch.object(road_usb, 'time', SimpleNamespace(monotonic=lambda:t[0])), \
                patch.object(road_usb.asyncio, 'sleep', sleep), \
                patch.object(feed,'priority_reason',return_value='comma_cpu' if pressure else None), \
                pacing:
            await feed.receive_usb(camera)
        if interval:
            self.assertEqual(len(starts),count)
            for previous, current in zip(starts, starts[1:]):
                self.assertAlmostEqual(current-previous,interval)
        self.assertEqual(camera.headers['X-Road-Fresh'], 'one-v1')
        if latest:
            self.assertEqual(camera.headers.get('X-Road-Latest'), 'one-v2')
        self.assertEqual(obj.counts['received'], len(frames))
        self.assertEqual(feed.last_identity, (frames[-1], frames[-1]*50000000))
        self.assertEqual(obj.offer_camera_preview.call_count,len(frames))
        return sent, feed.stats

    async def test_real_request_spacing_precedes_capture_and_obeys_primary_pressure(self):
        for active, pressure, interval in ((True,False,.100),(False,False,.200),(True,True,.200)):
            sent, stats = await self.exchange(active=active,pressure=pressure,latest=True,interval=interval,count=10)
            self.assertEqual(sent,[b'next']+[b'latest' if active else b'next']*9)
            self.assertEqual(stats['priority_pulls' if pressure else 'paced_pulls'],9)

    async def test_latest_recovers_after_normal_late_pulls_without_extra_requests(self):
        sent,stats = await self.exchange(latest=True, missed=True, late=True, count=8)
        self.assertEqual(len(sent),8)
        self.assertEqual(sent[:4],[b'next',b'latest',b'next',b'next'])
        self.assertEqual(sent[-1],b'latest')
        self.assertEqual(stats['usb_latest_recovered'],1)
        for changes in (dict(pressure=True), dict(late=False), dict(latest=False)):
            opts = dict(latest=True,missed=True,late=True,count=8)
            sent,stats = await self.exchange(**{**opts,**changes})
            self.assertEqual(sent[2:],[b'next']*6)
            self.assertEqual(stats['usb_latest_recovered'],0)

    async def test_latest_replaces_the_first_old_picture_even_on_unpaced_active_pulls(self):
        for busy in (False, True):
            sent, stats = await self.exchange(latest=True, busy=busy)
            self.assertEqual(sent, [b'next'] + [b'latest']*3)
            self.assertEqual(stats['usb_latest_pulls'], 3)
            self.assertEqual(stats['paced_pulls'], 3 if busy else 0)
            self.assertEqual(stats['usb_frames'], 3)
        for options in (dict(active=False),dict(support=False),dict(service=False),dict(fps=5)):
            sent, _ = await self.exchange(latest=True, **options)
            self.assertEqual(sent, [b'next']*4)

    async def test_unpaced_v1_uses_existing_fresh_protocol_only_after_measured_delay(self):
        sent, stats = await self.exchange(busy=False, late=True)
        self.assertEqual(sent, [b'next'] + [b'fresh']*3)
        self.assertEqual(stats['usb_latest_pulls'], 0)
        sent, _ = await self.exchange(busy=False, late=True, support=False)
        self.assertEqual(sent, [b'next']*4)

    async def test_latest_miss_yields_without_reusing_an_old_frame_or_closing_the_link(self):
        sent, stats = await self.exchange(latest=True, missed=True, busy=False)
        self.assertEqual(sent, [b'next',b'latest',b'next',b'next'])
        self.assertEqual(stats['usb_fresh_misses'], 1)
        self.assertEqual(stats['usb_frames'], 2)
        self.assertEqual(stats['usb_attempts'], 1)

    async def test_only_negotiated_paced_active_pulls_can_request_a_new_exposure(self):
        for options in (dict(active=False),dict(busy=False),dict(support=False),dict(service=False),dict(fps=5)):
            sent, stats = await self.exchange(**options)
            self.assertEqual(sent, [b'next']*4)
            self.assertEqual(stats['usb_fresh_pulls'], 0)
        sent, stats = await self.exchange()
        self.assertEqual(sent, [b'next', b'fresh', b'fresh', b'fresh'])
        self.assertEqual(stats['usb_fresh_pulls'], 3)
        self.assertEqual(stats['paced_pulls'], 3)

    async def test_legacy_late_phase_only_delays_upcoming_paced_pulls(self):
        for support, busy, expected in [(False,True,3), (True,True,0), (False,False,0)]:
            sent, stats = await self.exchange(support=support, busy=busy, late=True)
            self.assertEqual(stats['usb_phase_adjustments'],expected)
            self.assertEqual(stats['model_yield_ms'],0)
            if not support:
                self.assertEqual(sent, [b'next']*4)

    async def test_missing_replacement_cools_down_without_replay_or_reconnect(self):
        sent, stats = await self.exchange(missed=True)
        self.assertEqual(sent, [b'next', b'fresh', b'next', b'next'])
        self.assertEqual(stats['usb_fresh_misses'], 1)
        self.assertEqual(stats['usb_frames'], 2)
        self.assertEqual(stats['usb_attempts'], 1)
