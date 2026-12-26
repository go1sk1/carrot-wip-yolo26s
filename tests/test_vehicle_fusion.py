"""Same-vehicle time association, comparison math and isolation from actuation."""
import tempfile
import time
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from tests.helpers import candidate, pair, turn_model
from tests.test_c3x import signals
from tests.test_turn_records import DAY
from tools.review_turn_records import review
from yolop.comma_source import CommaSource
from yolop.config import Config
from yolop.consumer import validate_result
from yolop.fusion import calculate, ComparisonWorker, guide_points
from yolop.protocol import encode
from yolop.relay import Relay
from yolop.turn_records import TurnRecorder, RecordStore
from yolop.vehicle import AngleModel, SignalWindow, vehicle_hold, vehicle_snapshot
from yolop.viewer import ViewerState


T = 1_040_000_000


def services():
    sm = signals()
    cs = sm["carState"]
    cs.steeringTorque = cs.steeringTorqueEps = .1
    cs.steeringAngleDeg, cs.steeringRateDeg, cs.yawRate = 60., 13., .12
    cs.wheelSpeeds = NS(fl=5.8, fr=6.2, rl=5.9, rr=6.1)
    cs.vehicleGps = NS(latitude=18., longitude=149.)
    cs.vin = "never transferred"
    sm["livePose"].angularVelocityDevice.z = -.12
    sm["livePose"].timestamp = T
    sm["modelV2"].action = NS(desiredCurvature=-.02, desiredAcceleration=.7)
    sm["modelV2"].leadsV3 = [NS(x=[12.77],y=[-2.],v=[3.],prob=.8)]
    sm["carControl"].actuators = NS(curvature=-.016, torque=-.2, accel=.4)
    sm.put("controlsState",curvature=-.02,desiredCurvature=-.019,forceDecel=False,
           lateralPlanMonoTime=T,longitudinalPlanMonoTime=T+10_000_000)
    sm.put("carOutput",actuatorsOutput=NS(torque=-.18,accel=.39))
    sm["wideRoadCameraState"] = NS(sensor="ox03c10",measuredGreyFraction=.40,gain=2.,integLines=50,frameId=11)
    sm.put("liveDelay",lateralDelay=.37,status="estimated")
    sm.put("liveParameters",valid=True,roll=0.,stiffnessFactor=1.,steerRatio=13.,
           posenetValid=True,sensorValid=True,angleOffsetValid=True,steerRatioValid=True,angleOffsetDeg=0.)
    sm.put("radarState",mdMonoTime=T,leadOne=NS(status=True,radar=True,fcw=False,radarTrackId=12,
           vRel=-3.,vLead=3.,dRel=11.25,dPath=0.,yRel=2.0))
    sm.put("lateralPlan",modelMonoTime=T,mpcSolutionValid=True,useLaneLines=True,laneWidth=3.4,curvatures=[-.02])
    sm.put("longitudinalPlan",modelMonoTime=T,longitudinalPlanSource="lead0",planningTrigger="model",
           hasLead=True,fastLeadMask=0,desiredDistance=6.75,accels=[-.1,-.5,-1.5],aTarget=-.1,
           deprecated=NS(radarStateMonoTime=T+10_000_000))
    sm.updated = dict.fromkeys(sm,True)
    sm.logMonoTime = dict.fromkeys(sm,T)
    for key in ("controlsState","radarState","lateralPlan","longitudinalPlan"):
        sm.logMonoTime[key] += 10_000_000
    return sm


def base_sample(m):
    data = {key:getattr(m,key) for key in ("session","model_frame_id","wide_frame_id","model_id","timestamp_ns")}
    return dict(data, published_ns=T, car_ns=T-5_000_000, control_ns=T-5_000_000,
                valid=True,gear="drive",authority="active",long_active=True,wheel=60.,rate=13.,
                speed=6.,motion=list(m.camera_motion),yaw=.12,model_curvature=-.02)


def fixture():
    m = turn_model()
    sm = services()
    s = base_sample(m)
    window = SignalWindow()
    window.update(sm,T+10_000_000,s)
    sample, = window.update(sm,T+110_000_000)
    sample["vehicle"]["angle_model"] = dict(zero_deg=0.,deg_per_inv_m=3000.)
    x = np.arange(5.,24.)
    g = NS(x=x,center=np.interp(x,m.path_x,m.path_y)+.2,clearance=np.full(19,1.65))
    frame = dict(model=vars(m),result=candidate(m,sequence=1),guide=guide_points(g))
    return m,sample,frame,g


class TestSignals(unittest.TestCase):
    def test_millimetre_path_without_an_image_does_not_create_a_guide(self):
        sm=services()
        sm.put("navInstruction",maneuverType="turn",maneuverModifier="right",maneuverDistance=31.)
        snap=vehicle_snapshot(sm,T+10_000_000)
        self.assertEqual(snap["path_mm"][1][0],-400)
        self.assertEqual(snap["navigation"]["turn"],"right")
        _,s,_,_=fixture()
        s["vehicle"]["path_mm"]=[list(range(0,22000,1000)),[2000]*22]
        z=calculate(s)
        self.assertTrue(z["native_path"])
        self.assertFalse(z["frame_observed"])
        self.assertEqual(z["lead"]["state"],"on_path")
        self.assertEqual(z["guide"],"model")
        sm["modelV2"].position.x[5]=-1.
        self.assertNotIn("path_mm",vehicle_snapshot(sm,T+10_000_000))

    def test_saturation_and_invalid_lag_can_only_veto(self):
        sm=services()
        sm["controlsState"].lateralControlState=NS(which=lambda:"torqueState",torqueState=NS(saturated=True))
        self.assertEqual(vehicle_hold(sm,T+10_000_000),"vehicle_intervention")
        sm["controlsState"].lateralControlState.torqueState.saturated=False
        sm["liveDelay"].status="invalid"
        self.assertEqual(vehicle_hold(sm,T+10_000_000),"vehicle_inconsistent")

    def test_clock_matching_defer_and_prefer_controller_referenced_plan(self):
        sm = services()
        w, s = SignalWindow(), base_sample(turn_model())
        self.assertFalse(w.update(sm,T+10_000_000,s))
        sm.logMonoTime["longitudinalPlan"] = T+20_000_000
        sm["longitudinalPlan"].aTarget = 2.
        self.assertFalse(w.update(sm,T+99_999_999))
        sample, = w.update(sm,T+100_000_000)
        linked = sample["vehicle"]["matched"]
        self.assertEqual(set(linked),{"radarState","lateralPlan","controlsState","longitudinalPlan"})
        self.assertEqual(linked["longitudinalPlan"]["aTarget"],-.1)
        self.assertFalse(w.pending or w.plans or w.errors)
        self.assertNotIn(b"never transferred",encode(sample))
        self.assertNotIn(b"latitude",encode(sample))

    def test_old_future_invalid_and_unrelated_clocks_never_match(self):
        sm = services()
        sm["radarState"].mdMonoTime -= 1
        sm.logMonoTime["controlsState"] = T-1
        sm.logMonoTime["lateralPlan"] = T+100_000_001
        sm.valid["longitudinalPlan"] = False
        w = SignalWindow()
        w.update(sm,T+10_000_000,base_sample(turn_model()))
        s, = w.update(sm,T+100_000_001)
        self.assertNotIn("matched",s["vehicle"])
        self.assertEqual(w.errors,0)

    def test_clock_reset_and_different_model_clear_prior_window(self):
        for field,value in (("session","restart"), ("model_id","b"*64), ("published_ns",T-1)):
            sm = services()
            w, a = SignalWindow(), base_sample(turn_model())
            w.update(sm,T+10_000_000,a)
            b = base_sample(turn_model())
            b[field]=value
            sm.updated.clear()
            w.update(sm,T+15_000_000,b)
            s, = w.update(sm,T+125_000_000)
            self.assertIs(s,b)
            self.assertNotIn("matched",s["vehicle"])

    def test_driver_inputs_recorded_without_opening_camera(self):
        with tempfile.TemporaryDirectory() as d:
            relay = Relay(Config(),Path(d)/"no-command.json")
            src = CommaSource(relay,"local")
            sm = services()
            sm["carState"].steeringPressed = True
            sm["carState"].stockAeb = True
            relay.trace_enabled = True
            src.trace_motion(sm,T+10_000_000,True)
            self.assertFalse(relay.motion)
            sm.updated["modelV2"] = False
            src.trace_motion(sm,T+110_000_000,False)
            self.assertEqual(relay.motion_errors,0)
            sample, = relay.motion
            self.assertTrue(sample["pressed"])
            self.assertEqual(sample["vehicle_hold"],"vehicle_intervention")
            self.assertEqual(sample["vehicle"]["carOutput"]["accel"],.39)
            self.assertFalse(src.wide_requested.is_set())
            self.assertFalse(relay.path.exists())

    def test_angle_conversion_uses_vehicle_parameters_without_fallback(self):
        a = AngleModel()
        lp = services()["liveParameters"]
        self.assertIsNone(a.coefficients(lp,6.))
        a.model = NS(update_geometry=lambda ratio:None,update_params=lambda stiffness,sr:None,
                     get_steer_from_curvature=lambda k,v,roll:np.deg2rad(k*3000.+1.))
        a.params = (lambda ratio,rate,custom:ratio*rate/100.,87.,0.)
        lp.angleOffsetDeg=.2
        self.assertEqual(a.coefficients(lp,6.),dict(zero_deg=1.2,deg_per_inv_m=3000.,steer_ratio=11.31))
        lp.sensorValid=False
        self.assertIsNone(a.coefficients(lp,6.))
        self.assertIsNone(a.coefficients(lp,0.))

    def test_missing_current_carparams_clears_angle_and_delay(self):
        a=AngleModel()
        a.identity=b"earlier"
        a.model=object()
        a.params=object()
        a.front_delay=.1
        a.actuator_s,a.plan_horizon_s=.5,.25
        a.update(NS(get=lambda *args,**kwargs:None),T)
        self.assertTrue(all(v is None for v in (a.identity,a.model,a.params,a.front_delay,a.actuator_s,a.plan_horizon_s)))

    def test_disagreement_observed_and_radar_warning_requires_matching_model(self):
        sm = services()
        t = T+15_000_000
        self.assertIsNone(vehicle_hold(sm,t))
        sm["radarState"].leadOne.fcw=True
        self.assertEqual(vehicle_hold(sm,t),"vehicle_intervention")
        sm["radarState"].mdMonoTime -= 1
        self.assertIsNone(vehicle_hold(sm,t))
        sm["livePose"].angularVelocityDevice.z=.2
        self.assertEqual(vehicle_hold(sm,t),"vehicle_inconsistent")
        sm["carState"].steeringTorqueEps=float("nan")
        self.assertNotIn("steeringTorqueEps",vehicle_snapshot(sm,t)["car"])

    def test_observer_snapshot_does_not_follow_later_submaster_writes(self):
        from yolop.vehicle import SignalSampler
        from yolop.protocol import source_clock_ns
        import threading
        sm = services()
        old = sm["modelV2"]
        seen = []
        source = NS(stop=threading.Event(), relay=NS(trace_enabled=True, motion_errors=0),
                    trace_motion=lambda saved, *a:seen.append(saved))
        sampler=SignalSampler(source)
        sampler.post(sm,source_clock_ns(),True)
        sm["modelV2"]=None
        sm.logMonoTime["modelV2"] = T+1
        sm.updated["modelV2"]=False
        sampler.thread.start()
        try:
            sampler.queue.join()
        finally:
            source.stop.set()
            sampler.thread.join(timeout=1.)
        self.assertFalse(sampler.thread.is_alive())
        self.assertEqual(source.relay.motion_errors,0)
        self.assertIs(seen[0]["modelV2"],old)
        self.assertEqual(seen[0].logMonoTime["modelV2"],T)
        self.assertTrue(seen[0].updated["modelV2"])

    def test_full_sampler_queue_drops_only_diagnostics(self):
        from yolop.vehicle import SignalSampler
        source=NS(relay=NS(trace_enabled=True,motion_errors=0))
        sampler=SignalSampler(source)
        sm = services()
        for _ in range(16):
            sampler.post(sm,T,True)
        self.assertEqual(sampler.queue.qsize(),8)
        self.assertEqual(source.relay.motion_errors,8)
        source.relay.trace_enabled=False
        sampler.post(sm,T,True)
        self.assertEqual(sampler.generation,1)


class TestComparison(unittest.TestCase):
    def test_model_guide_motion_lead_and_plan_in_physical_units(self):
        m,s,f,_ = fixture()
        z = calculate(s,f)
        self.assertEqual(z["speed_kph"],21.6)
        self.assertEqual(z["wheel_speed_mps"],6.)
        self.assertEqual(z["sensed_k"],.02)
        self.assertEqual(z["native_deg"],60.)
        self.assertEqual(z["control_deg"],57.)
        self.assertGreater(z["comparison_deg"],60.)
        self.assertLessEqual(z["comparison_k"]-.02,.004)
        self.assertEqual(z["guide"],"both")
        self.assertEqual(z["lead"]["state"],"on_path")
        self.assertTrue(z["lead"]["wide_supported"])
        self.assertEqual(z["lead"]["vision_range_difference_m"],0.)
        self.assertEqual(z["longitudinal"]["comparison_mps2"],-1.)
        self.assertTrue(z["longitudinal"]["seen_by_controller"])
        self.assertEqual(z["longitudinal"]["basis"],"lead")
        self.assertEqual(z["kind"],"comparison")
        for packet in (z,dict(f["result"],comparison=z),dict(f["result"],accel=-1.)):
            with self.assertRaises(ValueError):
                validate_result(packet,m,Config(),T)

    def test_left_right_symmetry_for_both_one_and_virtual_guides(self):
        for mode in ("left","right","both","virtual"):
            m,s,f,_ = fixture()
            f["result"]["guide"]["mode"]=mode
            z=calculate(s,f)
            self.assertEqual(z["guide"],mode)
            self.assertGreater(z["comparison_deg"],60.)
            right=turn_model("right")
            s.update(wheel=-60.,rate=-13.,yaw=-.12,motion=list(right.camera_motion),model_curvature=.02)
            f["model"]=vars(right)
            f["result"]=candidate(right,mode)
            f["guide"]["y"]=[-y for y in f["guide"]["y"]]
            self.assertAlmostEqual(calculate(s,f)["comparison_deg"],-z["comparison_deg"])

    def test_wheel_trend_uses_sensor_time_and_measured_lag_only(self):
        _,s,f,_ = fixture()
        z=calculate(s,f)
        self.assertEqual(z["trend_deg"],64.875)
        self.assertEqual(z["trend_support"],"supported")
        z=calculate(dict(s,rate=-13.),f)
        self.assertEqual(z["trend_support"],"unsupported")
        self.assertGreater(z["observed_deg"],z["native_deg"])
        self.assertEqual(z["comparison_deg"],z["native_deg"])
        for state in ("unestimated","invalid"):
            s["vehicle"]["liveDelay"]["state"]=state
            z=calculate(s,f)
            self.assertIsNone(z["trend_deg"])
            self.assertEqual(z["trend_support"],"unavailable")
            self.assertEqual(z["guide"],"model")

    def test_late_or_missing_frame_never_acquires_another_guide(self):
        m,s,f,_ = fixture()
        self.assertEqual(calculate(s)["guide"],"model")
        for k in ("model_id","session","model_frame_id","wide_frame_id","timestamp_ns"):
            bad = dict(s)
            bad[k] = "unrelated" if isinstance(s[k],str) else s[k]-1
            with self.assertRaises(ValueError):
                calculate(bad,f)
        with self.assertRaises(ValueError):
            calculate(dict(s,authority="always_lateral"),f)
        f["result"]["alignment"]["ready"]=False
        z=calculate(s,f)
        self.assertEqual(z["native_deg"],z["comparison_deg"])
        self.assertIsNone(z["guide_width_m"])
        self.assertEqual(calculate(s,dict(f,result=dict(hold="gpu_budget")))["guide"],"model")

    def test_mismatched_plan_or_track_never_drives_gap_comparison(self):
        for attr,v in (("dPath",3.), ("yRel",6.), ("radar",False), ("vRel",-9.)):
            m,s,f,_ = fixture()
            radar=s["vehicle"]["matched"]["radarState"]
            radar["lead"][attr]=v
            z=calculate(s,f)
            self.assertNotEqual(z["lead"]["state"],"on_path")
            self.assertNotIn("constant_lead_mps2",z["longitudinal"])
        for bad in (dict(model_ns=T+1),dict(ns=T-1),dict(ns=T+100_000_001)):
            m,s,f,_=fixture()
            s["vehicle"]["matched"]["longitudinalPlan"].update(bad)
            z=calculate(s,f)
            self.assertIsNone(z["longitudinal"]["comparison_mps2"])
            self.assertNotIn("longitudinalPlan",z["links"])
        m,s,f,_=fixture()
        plan = s["vehicle"]["matched"]["longitudinalPlan"]
        plan.update(fastLeadMask=1,fastLeadTrackId=23)
        self.assertEqual(calculate(s,f)["lead"]["state"],"unverified")
        plan.update(fastLeadTrackId=12)
        self.assertEqual(calculate(s,f)["lead"]["state"],"on_path")
        s["vehicle"]["car"]["stockSccLeadFrozen"]=True
        self.assertEqual(calculate(s,f)["lead"]["state"],"unverified")


    def test_front_refresh_uses_the_exact_observation_and_plan(self):
        def snapshot(duplicate=False,fault=False,measured=True,offset=0):
            sm = services()
            sm["longitudinalPlan"].fastLeadMask=1
            sm["longitudinalPlan"].fastLeadTrackId=12
            sm["longitudinalPlan"].liveTracksMonoTime=T+10_000_000
            point=NS(trackId=12,dRel=11.,vRel=-2.,aLead=-1.,jLead=0.,measured=measured,radarSource="frontRadar")
            sm.put("liveTracks",errors=NS(canError=fault),points=[point]* (2 if duplicate else 1))
            sm.logMonoTime["liveTracks"]=T+10_000_000+offset
            sm.updated["liveTracks"]=True
            w=SignalWindow()
            a=NS(front_delay=0.,coefficients=lambda *args:None)
            w.update(sm,T+10_000_000,base_sample(turn_model()),a)
            s,=w.update(sm,T+120_000_000,None,a)
            self.assertEqual(w.errors,0)
            return s["vehicle"]["matched"]["longitudinalPlan"]
        plan=snapshot()
        self.assertEqual(plan["front_measurement"]["track_id"],12)
        for opts in (dict(duplicate=True),dict(fault=True),dict(measured=False),dict(offset=-1)):
            self.assertNotIn("front_measurement",snapshot(**opts))

    def test_one_second_forecast_is_separate_from_acceleration(self):
        _,s,f,_=fixture()
        p=s["vehicle"]["matched"]["longitudinalPlan"]
        t=p["ns"]
        p.update(speeds=[6.]*17,fastLeadMask=1,fastLeadTrackId=12,tracks_ns=t)
        before=calculate(s,f)
        self.assertEqual(before["lead"]["front"]["basis"],"selection_only")
        self.assertNotIn("estimated_gap_1s_m",before["longitudinal"])
        p["front_measurement"]=dict(ns=t,track_id=12,dRel=11.,vRel=-2.,aLead=-1.,delay_s=0.)
        z=calculate(s,f)
        self.assertEqual(z["lead"]["front"]["basis"],"front_track")
        a=z["longitudinal"]
        self.assertEqual(a["ego_plan_1s_m"],6.)
        self.assertEqual(a["relative_speed_gap_1s_m"],9.)
        self.assertEqual(a["constant_accel_gap_1s_m"],8.5)
        self.assertEqual(a["estimated_gap_1s_m"],8.75)
        self.assertEqual(a["gap_spread_1s_m"],.5)
        self.assertLessEqual(a["comparison_mps2"],a["native_mps2"])
        p["front_measurement"]["aLead"]=-8.
        self.assertEqual(calculate(s,f)["longitudinal"]["constant_accel_gap_1s_m"],6.)
        for key,bad in (("track_id",8),("ns",t-1),("dRel",40.),("vRel",18.),("aLead",float("nan"))):
            broken=deepcopy(s)
            broken["vehicle"]["matched"]["longitudinalPlan"]["front_measurement"][key]=bad
            self.assertEqual(calculate(broken,f)["lead"]["state"],"unverified")
        p["speeds"]=[6.]*16
        self.assertNotIn("estimated_gap_1s_m",calculate(s,f)["longitudinal"])
        p["radar_ns"]+=1
        self.assertEqual(calculate(s,f)["lead"]["state"],"unverified")

    def test_clipping_stop_absent_margin_and_permission_independent_of_calculation(self):
        m,s,f,_=fixture()
        plan=s["vehicle"]["matched"]["longitudinalPlan"]
        plan["accels"]=[-.4]
        self.assertEqual(calculate(s,f)["longitudinal"]["comparison_mps2"],-.4)
        plan.update(shouldStop=True)
        self.assertEqual(calculate(s,f)["longitudinal"]["comparison_mps2"],-.1)
        plan.update(shouldStop=False,desiredDistance=13.)
        self.assertIsNone(calculate(s,f)["longitudinal"]["comparison_mps2"])
        plan.update(aTarget=.7,hasLead=False)
        f["model"]=dict(f["model"],active=False,always_lateral=True)
        f["result"]["always_lateral"]=True
        s.update(long_active=False,authority="always_lateral")
        z=calculate(s,f)
        self.assertFalse(z["long_active"])
        self.assertEqual(z["longitudinal"]["basis"],"curve")
        self.assertEqual(z["longitudinal"]["comparison_mps2"],0.)
        self.assertNotIn("path_correction",z)

    def test_missing_calibration_override_clock_and_priority(self):
        m,s,f,_=fixture()
        self.assertIsNone(calculate(dict(s,valid=False),f))
        self.assertIsNone(calculate(dict(s,gear="reverse"),f))
        self.assertIsNone(calculate(dict(s,published_ns=T+240_000_000),f))
        for bad in (dict(priority="drive_priority"),dict(vehicle_hold="vehicle_intervention"),
                    dict(yaw=-.2),dict(car_ns=T-50_000_001),dict(control_ns=T+50_000_001)):
            self.assertEqual(calculate(dict(s,**bad),f)["guide"],"model")
        self.assertIsNone(calculate(dict(s,vehicle_hold="vehicle_intervention"),f)["longitudinal"]["comparison_mps2"])
        self.assertTrue(calculate(dict(s,pressed=True),f)["driver"])
        s["vehicle"].pop("angle_model")
        z=calculate(s,f)
        self.assertIsNone(z["native_deg"])
        self.assertIsNone(z["comparison_deg"])


class TestWorker(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path=Path(d.name)/"archive"
        self.path.mkdir(mode=0o700)
        self.viewer=ViewerState(Config(),Path(d.name)/"no-calibration")
        self.viewer.update(connected=True,heartbeat=time.monotonic(),current_relay="c")
        self.rec=TurnRecorder(self.path)
        self.worker=ComparisonWorker(self.viewer,self.rec)

    def test_quota_does_not_disable_calculation_and_stale_data_clears(self):
        m,s,f,g=fixture()
        self.rec.status="quota"
        self.worker.start()
        try:
            self.worker.put("frame","c",vars(m),f["result"],g)
            self.worker.put("samples","c",[{},s,s],T+110_000_000)
            self.worker.queue.join()
        finally:
            self.worker.close()
        self.assertEqual(self.worker.report(),dict(done=1,dropped=0,errors=1))
        self.assertTrue(self.rec.queue.empty())
        snapshot=self.viewer.snapshot()
        self.assertEqual(snapshot["comparison"]["guide"],"both")
        self.assertNotIn("current_relay",snapshot)
        self.assertNotIn("comparison_relay",snapshot)
        self.assertIsNone(snapshot["application"])
        self.assertFalse(snapshot["control_requested"])
        self.viewer.update(current_relay="restart")
        self.assertNotIn("comparison",self.viewer.snapshot())
        self.viewer.update(current_relay="c",comparison_at=time.monotonic()-.51)
        self.assertNotIn("comparison",self.viewer.snapshot())
        self.viewer.update(connected=False)
        self.assertNotIn("comparison",self.viewer.snapshot())

    def test_lagged_measurement_needs_continuity_and_separates_intervention(self):
        from tools.review_turn_records import _future_wheel, identity
        _,s,f,_=fixture()
        d=calculate(s,f)
        key=identity("c",s)
        future=[dict(s,model_frame_id=s["model_frame_id"]+i,timestamp_ns=s["timestamp_ns"]+i*50_000_000,
                     car_ns=s["car_ns"]+i*50_000_000,wheel=60.+i*.25) for i in range(10)]
        def result():
            return _future_wheel({key:d},{identity("c",v):v for v in future})
        self.assertEqual(result()["no_driver_input"]["n"],1)
        self.assertAlmostEqual(result()["no_driver_input"]["model_mae_deg"],1.875)
        future[2]["brake"]=True
        self.assertEqual(result()["driver_input"]["n"],1)
        future[2]["authority"]="always_lateral"
        self.assertEqual(result(),{})
        del future[2]
        self.assertEqual(result(),{})

    def test_accel_settings_and_continuity_use_the_selected_plan_clock(self):
        from tools.review_turn_records import _accel_sample, _compact, _future_accel, identity
        sm=services()
        timing=vehicle_snapshot(sm,T+10_000_000,NS(actuator_s=.5,plan_horizon_s=.25))["accel_timing"]
        self.assertEqual(timing,dict(actuator_s=.5,plan_horizon_s=.25))
        _,s,f,_=fixture()
        s.update(brake=False,gas=False)
        s["vehicle"]["accel_timing"]=timing
        _,data=_compact(dict(comparison=calculate(s,f),wide_frame_id=s["wide_frame_id"]))
        key=identity("c",s)
        stamp=s["vehicle"]["matched"]["longitudinalPlan"]["ns"]
        samples={}
        for i in range(13):
            q=deepcopy(s)
            for k in ("timestamp_ns","car_ns","control_ns","published_ns"):
                q[k]+=i*50_000_000
            q["model_frame_id"]+=i
            q["vehicle"]["car"]["aEgo"]=(q["car_ns"]-stamp)*1.e-9
            samples[identity("c",q)]={"accel_sample":_accel_sample(q)}
        def run():
            return _future_accel({key:data},samples)
        made=run()
        self.assertEqual(made["plan_horizon_s"]["native_mae_mps2"],.35)
        self.assertEqual(made["actuator_s"]["native_mae_mps2"],.60)
        self.assertEqual(made["actuator_s"]["comparison_mae_mps2"],1.50)
        self.assertEqual(made["actuator_s"]["changed"],1)
        data["comparison_mps2"]=None
        self.assertEqual(run()["plan_horizon_s"]["paired"],0)
        samples[list(samples)[7]]["accel_sample"]=None
        self.assertEqual(run()["plan_horizon_s"]["n"],1)
        self.assertEqual(run()["actuator_s"]["n"],0)
        data["native_mps2"]=1.
        self.assertEqual(run()["plan_horizon_s"]["excluded"]["unmatched_or_inactive"],1)

    def test_accel_observations_require_valid_measurement_and_permission(self):
        from tools.review_turn_records import _accel_sample
        _,s,_,_=fixture()
        s.update(brake=False,gas=False)
        s["vehicle"]["car"]["aEgo"]=.4
        self.assertIsNone(_accel_sample(s))
        s["vehicle"]["accel_timing"]=dict(actuator_s=.5,plan_horizon_s=None)
        self.assertIsNotNone(_accel_sample(s))
        for change in (dict(gas=True),dict(brake=True),dict(long_active=False),
                       dict(vehicle_hold="vehicle_intervention"),dict(car_ns=T-55_000_000)):
            self.assertIsNone(_accel_sample(dict(s,**change)))
        s["vehicle"]["matched"]["controlsState"]["longitudinal_ns"]+=1
        self.assertIsNone(_accel_sample(s)[4])
        for v in (None,True,float("nan"),float("inf"),-30.):
            s["vehicle"]["car"]["aEgo"]=v
            self.assertIsNone(_accel_sample(s))

    def test_recheck_gap_uses_continuous_real_measurements(self):
        from tools.review_turn_records import _compact, _front_sample, _future_gap, identity
        _,s,f,_=fixture()
        plan=s["vehicle"]["matched"]["longitudinalPlan"]
        now=plan["ns"]
        plan.update(speeds=[6.]*17,fastLeadMask=1,fastLeadTrackId=12,tracks_ns=now,
                    front_measurement=dict(ns=now,track_id=12,dRel=11.,vRel=-2.,aLead=-1.,delay_s=0.))
        _,data=_compact(dict(comparison=calculate(s,f),wide_frame_id=s["wide_frame_id"]))
        self.assertEqual(_front_sample(s),(now,12,11.))
        plan["tracks_ns"]+=1
        self.assertIsNone(_front_sample(s))
        key=identity("c",s)
        future={(*key[:3],key[3]+i,key[4]+i*50_000_000):
                dict(front_sample=(now+i*50_000_000,12,11.-.11*i)) for i in range(21)}
        def check():
            return _future_gap({key:data},future)
        self.assertEqual(check(),dict(n=1,excluded={},relative_speed_mae_m=.2,planned_speed_and_lead_accel_mae_m=.3,
                                      combined_mae_m=.05,combined_p95_m=.05))
        k=list(future)[10]
        for point in [None,(now+500_000_000,13,9.9),(now+900_000_000,12,9.9)]:
            future[k]["front_sample"]=point
            self.assertEqual(check()["excluded"]["selection_or_gap"],1)
            self.assertEqual(check()["n"],0)
        del future[k]
        self.assertEqual(check()["n"],0)
        data["front_ns"]+=1
        self.assertEqual(check()["excluded"]["no_raw_pair"],1)

    def test_nonblocking_queue_and_history_limits(self):
        for i in range(100):
            self.worker.put("frame","c",{},None,None)
        self.assertEqual(self.worker.dropped,68)
        for i in range(40):
            self.worker._consume(time.monotonic(),"frame","c",(vars(turn_model(i=i)),{},None))
        self.assertEqual(len(self.worker.frames),24)
        self.worker._consume(time.monotonic(),"samples","b",([],T))
        self.assertFalse(self.worker.frames)

    def test_record_verification_and_publication_are_independent(self):
        m,s,f,g=fixture()
        self.worker._consume(time.monotonic(),"frame","c",(vars(m),f["result"],g))
        self.worker._consume(time.monotonic(),"samples","c",([s],T+120_000_000))
        _,kind,relay,args=self.rec.queue.get_nowait()
        row=self.rec._build(DAY,kind,relay,args)
        trace=self.rec._build(DAY,"trace","c",[dict(samples=[s])])
        frame=self.rec._build(DAY,"frame","c",[pair(m),f["result"],None])
        def run(folder,values):
            path=self.path/folder
            storage=RecordStore(path,reserve=0)
            try:
                for item in values:
                    self.assertIsNone(storage.write(item))
            finally:
                storage.close()
            return review(path)
        data=run("complete",[trace,frame,row])
        self.assertFalse(data["issues"])
        self.assertEqual(data["comparisons"]["counts"]["samples"],1)
        self.assertEqual(data["comparisons"]["links"]["longitudinalPlan"],1)
        self.assertEqual(data["comparisons"]["lead"],{"on_path":1})
        self.assertEqual(data["published"],0)
        self.assertEqual(data["publication_samples"],1)
        self.assertEqual(data["publication_p95_ms"],round((T-m.timestamp_ns)*1.e-6,3))
        self.assertEqual(data["publication_over_50_ms"],int(T-m.timestamp_ns>=50_000_000))
        self.assertEqual(run("orphan",[row])["issues"]["comparison_unmatched"],1)
        self.assertEqual(run("dropped",[trace,row])["issues"]["comparison_missing_frame"],1)
        for i,change in enumerate((dict(model_ns=T+1),dict(model_frame_id=0),dict(authority="always_lateral"))):
            bad=deepcopy(row)
            bad["data"]["comparison"].update(change)
            self.assertEqual(run("mismatch"+str(i),[frame,trace,bad])["issues"]["comparison_mismatch"],1)
        bad=deepcopy(row)
        bad["data"]["comparison"]["longitudinal"]=None
        self.assertEqual(run("invalid",[trace,frame,bad])["issues"]["comparison_invalid"],1)
