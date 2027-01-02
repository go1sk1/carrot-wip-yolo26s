"""Same-exposure timing, path-only evidence and laneless steering regressions."""
from copy import deepcopy
import math
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from openpilot.common.internal_identity import CD210
from openpilot.selfdrive.turnlab import assist_contract as c, diagnostics, inference, observations as obs
from openpilot.selfdrive.turnlab import runtime, turn_observer as check
from openpilot.selfdrive.turnlab.assist_response import curvature_response
import test_assist as fixtures
import test_assist_control as control
import test_assist_response as solver
import test_observation as camera

MS = 1_000_000


class Exposure(unittest.TestCase):
    def test_next_exposure_does_not_evict_pending_frame_before_its_model(self):
        sm=camera.Messages.make(CD210,1)
        client=camera.Camera()
        t=sm.tick(4,lag=30)
        reader=obs.ReadOnly(camera.CFG,None,lambda:now,assist=True,period_ns=45*MS)
        reader.owner='cd210'
        reader.last_model=t-50*MS
        for i in range(-80,6):
            reader.history.add(obs.sensor_row(sm['carState'],t+i*10*MS))
        reader.road.append((104,t))
        reader.wide.append((904,t))
        frame=np.ones((96,320),np.float32)
        reader.images.append((904,t,frame))
        with patch.object(inference,'prepare',side_effect=['first','second']) as prepare, \
             patch.object(inference,'finish',side_effect=lambda net,f,pair,p:(pair,pair,None)) as finish:
            reader.prepare_wide(t+10*MS)
            reader.images.append((905,t+50*MS,frame*2))
            reader.prepare_wide(t+53*MS)
            self.assertEqual(prepare.call_count,1)
            self.assertEqual(reader.voter.count,0)
            now=t+56*MS
            sm.updated=dict.fromkeys(obs.TOPICS,False)
            sm.updated['modelV2']=True
            sm.logMonoTime['carState']=t+50*MS
            result=reader.collect(sm,client)
            self.assertTrue(result['wide_prepared'])
            self.assertEqual((result['wide'],finish.call_args.args[-1]),(904,'first'))
            self.assertIsNone(reader.prepared)
            self.assertIsNone(reader.road_at(t))
            self.assertEqual(reader.pending_road[:2],(t+30*MS,t))
            reader.prepare_wide(now)
            self.assertIsNone(reader.pending_road)
            self.assertEqual(reader.prepared[0],(905,t+50*MS))
            self.assertEqual(reader.prepared[3],'second')
            self.assertIs(reader.prepared[1],reader.history.roads[-1])
            self.assertEqual(prepare.call_count,2)

    def test_missing_expired_or_superseded_frame_cannot_hold_new_work(self):
        t=camera.START
        latest=t+obs.MAX_CAMERA_SKEW+obs.MAX_PUBLICATION+c.MAX_SOLVE_START_NS
        for case in ('pending','expired','removed','superseded','reset'):
            with self.subTest(case=case):
                reader=obs.ReadOnly(camera.CFG,None,assist=True,period_ns=45*MS)
                reader.images.append((101,t,None))
                reader.images.append((102,t+50*MS,None))
                reader.history.last=t+50*MS
                reader.prepared=((101,t),None,{},'old')
                if case=='removed':
                    reader.images.popleft()
                elif case=='superseded':
                    reader.last_model=t-obs.MAX_CAMERA_SKEW
                elif case=='reset':
                    reader.reset('history')
                with patch.object(reader.history,'sample',return_value={}), \
                     patch.object(inference,'prepare',return_value='new') as prepare:
                    reader.prepare_wide(latest if case=='expired' else latest-1)
                    self.assertEqual(prepare.call_count,int(case!='pending'))
                    self.assertEqual(reader.prepared[3],'old' if case=='pending' else 'new')

    def test_queue_uses_start_budget_and_counts_only_timely_requests(self):
        cfg,r,_,_=fixtures.fixture()
        t=r['published_ns']
        self.assertTrue(c.request(r,'boot',cfg,now=t+38*MS-1))
        for now in (r['decision_ns']-1,t+38*MS,t+44*MS,t+45*MS):
            self.assertFalse(c.request(r,'boot',cfg,now=now))
        for delay in (38,40,45):
            late=dict(r,decision_ns=t+delay*MS)
            self.assertFalse(c.request(late,'boot',cfg))
            with patch.object(c,'read_private',side_effect=FileNotFoundError):
                view=diagnostics.comparison({'record':late},{'proposal':1},'boot',t+46*MS)
            self.assertEqual(view['request_status'],'decision_expired')

    def test_prepare_requires_complete_history_and_exact_wide_frame(self):
        for change in ('none','history','road','id','time','driver','owner'):
            with self.subTest(change=change):
                sm=camera.Messages.make(CD210,1)
                client=camera.Camera()
                reader=obs.ReadOnly(camera.CFG,None,lambda:now,assist=True,period_ns=45*MS)
                reader.owner='cd210'
                t=sm.tick(4)
                sm.updated['modelV2']=False
                sm.logMonoTime['modelV2']=t-22*MS
                client.set(sm['wideRoadCameraState'])
                for i in range(-80,-1):
                    reader.history.add(obs.sensor_row(sm['carState'],t+i*10*MS))
                now=t+6*MS
                sm.logMonoTime.update({k:now-MS for k in obs.TOPICS if k!='modelV2'})
                sm.logMonoTime['carState']=t-MS
                def paths(net,f,pair,*args,**kwargs):
                    return pair,pair,None
                with patch.object(inference,'prepare',side_effect=['wide','fresh']) as prepare, \
                     patch.object(inference,'finish',side_effect=paths) as finish, \
                     patch.object(inference,'predict',side_effect=paths):
                    self.assertIsNone(reader.collect(sm,client))
                    prepare.assert_not_called()
                    now=t+13*MS
                    sm.logMonoTime['carState']=t+9*MS
                    sm.updated.update(roadCameraState=False,wideRoadCameraState=False)
                    self.assertIsNone(reader.collect(sm,client))
                    prepare.assert_called_once()
                    self.assertEqual(reader.voter.count,0)
                    if change=='history':
                        reader.reset('history',clear=True)
                    elif change=='road':
                        reader.history.roads.append((t-1,t-50*MS,(.02,.02,.9,1)))
                    elif change=='id':
                        sm['modelV2'].frameIdExtra+=1
                    elif change=='time':
                        reader.wide[-1]=(client.frame_id,t+MS)
                    elif change=='driver':
                        sm['carState'].brakePressed=True
                    elif change=='owner':
                        sm['modelV2'].meta.cutinModelSha256='e'*64
                    now=t+31*MS
                    sm.updated.update(modelV2=True,carState=False)
                    sm.logMonoTime['modelV2']=t+30*MS
                    result=reader.collect(sm,client)
                    paired = change in ('none','road','driver')
                    self.assertEqual(finish.call_count,int(paired))
                    self.assertEqual(prepare.call_count,1+int(change in ('road','driver')))
                    if paired:
                        expected='wide' if change=='none' else 'fresh'
                        self.assertEqual(finish.call_args.args[-1],expected)
                        self.assertEqual(reader.readout,expected)
                    else:
                        self.assertIsNone(reader.readout)
                    if change=='none':
                        self.assertTrue(result['wide_prepared'])
                        self.assertEqual(result['capture_ns'],t)
                    elif change in ('history','id','time','owner'):
                        self.assertIsNone(result)
                    else:
                        self.assertFalse(result['wide_prepared'])
                        self.assertFalse(result['vote']['proposal'])


def curves(side,mode):
    cfg,r,md,_=fixtures.fixture(side,mode)
    t=c.TIMES
    def path(k):
        return np.column_stack((np.sin(5.*t*k)/k,side*(1.-np.cos(5.*t*k))/k))
    def six(k):
        return np.column_stack([np.interp(.5*np.arange(1,7),t,z) for z in path(k).T])
    md.position.x,md.position.y=path(.045).T.tolist()
    md.position.yStd=np.linspace(.01,.28,33).tolist()
    md.action=NS(desiredCurvature=side*.045)
    a,b,n=six(.045+mode*.015),six(.045+mode*.012),six(.045)
    yaw=side*(.25 if mode==1 else .08)
    r.update(guide=0,path_only=True,yaw_rate=yaw,model_curvature=side*.045,
             native=n.tolist(),independent=a.tolist(),paired=b.tolist())
    v=r['vote']
    v.update(independent_m=check.offset(n,a,8.5,side),joint_m=check.offset(n,b,8.5,side))
    r['shadow'],r['peak_m']=check.shadow_path(n,v,side)
    r['shadow']=r['shadow'].tolist()
    return cfg,r,md,np.column_stack((path(.045),np.zeros(33)))


class PathEvidence(unittest.TestCase):
    def test_six_point_scan_matches_the_original_full_grid_and_rejects_bad_tails(self):
        rng=np.random.default_rng(29)
        for side in (-1,1):
            for _ in range(100):
                path=np.cumsum(rng.uniform([.3,-3.],[7.,3.],size=(6,2)),axis=0)
                path[:,1]*=side
                q=np.vstack(([0.,0.],path))
                grid=np.r_[0.,np.linalg.norm(np.diff(q,axis=0),axis=1).cumsum()]
                for d in (grid[1],min(grid[-1],8.5),min(grid[-1],12.),rng.uniform(.01,12.)):
                    result=check.point(path,d)
                    if d<=grid[-1]:
                        expected=[np.interp(d,grid,v) for v in q.T]
                        np.testing.assert_allclose(result,expected,rtol=0.,atol=1.e-12)
                    else:
                        self.assertIsNone(result)
                path[-1]=path[-2]
                self.assertIsNone(check.point(path,.1))

    def test_no_guide_is_not_a_blanket_permission_and_cannot_span_an_override(self):
        for side in (-1,1):
            for mode in (-1,1):
                for assist in (True,False):
                    cfg,r,md,_=curves(side,mode)
                    sm=camera.Messages.make(CD210,side)
                    sm['modelV2'].position=md.position
                    sm['modelV2'].action=md.action
                    sm['modelV2'].laneLines=[]
                    sm['modelV2'].roadEdges=[]
                    sm['modelV2'].roadEdgeStds=[]
                    cs=sm['carState']
                    cs.yawRate=-r['yaw_rate']
                    cs.steeringAngleDeg=r['measured_deg']
                    reader=obs.ReadOnly(cfg,None,lambda:now,period_ns=45*MS,assist=assist,
                                        min_evidence_ns=c.MIN_EVIDENCE_NS)
                    client=camera.Camera()
                    pair=tuple(np.asarray(r[k])[None] for k in ('independent','paired'))+(None,)
                    proposals=[]
                    with patch.object(inference,'predict',return_value=pair), \
                         patch.object(inference,'prepare',return_value='wide'), \
                         patch.object(inference,'finish',return_value=pair):
                        for i in range(43):
                            timestamp=sm.tick(i)
                            client.set(sm['wideRoadCameraState'])
                            now=timestamp+24*MS
                            cs.brakePressed=i==22
                            rec=reader.collect(sm,client)
                            if rec and rec['vote']['proposal']:
                                proposals.append(i)
                                self.assertTrue(rec['path_only'])
                                self.assertEqual(rec['guide'],0)
                                self.assertEqual(rec['vote']['proposal'],mode)
                                self.assertGreaterEqual(rec['evidence_ns'],c.MIN_EVIDENCE_NS)
                                self.assertTrue(c.request(rec,'boot',cfg,now=now))
                    if assist:
                        self.assertTrue(any(j<22 for j in proposals))
                        self.assertTrue(any(j>=35 for j in proposals))
                        self.assertFalse(any(22<=j<35 for j in proposals))
                    else:
                        self.assertFalse(proposals)

    def test_both_directions_still_require_a_real_turn_and_consistent_paths(self):
        for side in (-1,1):
            for mode in (-1,1):
                cfg,r,md,path=curves(side,mode)
                for guide in (0,4):
                    r['guide']=guide
                    value=c.request(r,'boot',cfg)
                    self.assertTrue(value)
                    def validate():
                        return c.checked_request(value,cfg,'boot',md,r['published_ns'],r['decision_ns']+MS)
                    self.assertIs(validate(),r)
                    changed,amount=c.candidate_path(path,c.TIMES,r)
                    self.assertGreater(mode*amount,0.)
                    self.assertLessEqual(np.linalg.norm(changed-path,axis=1).max(),.15+1.e-9)
                    self.assertFalse(c.request(dict(r,path_only=False),'boot',cfg))
                    self.assertFalse(c.request(dict(r,guide=2),'boot',cfg))
                    for key,invalid in (('yaw_rate',0.),('yaw_rate',-r['yaw_rate']),
                                        ('measured_deg',side*35.),('independent',r['native']),
                                        ('paired',r['native']),('model_curvature',-side*.045)):
                        with patch.dict(r,{key:invalid}),self.assertRaises(ValueError):
                            validate()
                    for std in ([],[float('nan')]*33,[0.]*33,[.16]*33):
                        with patch.object(md.position,'yStd',std),self.assertRaises(ValueError):
                            validate()


class Limited(solver.Helpers):
    DT_MDL=.05
    MAX_LATERAL_JERK=5.

    @classmethod
    def get_lag_adjusted_curvature(cls,vehicle,speed,yaw,curve,delay,distance):
        raw=super().get_lag_adjusted_curvature(vehicle,speed,yaw,curve,delay,distance)
        step=cls.MAX_LATERAL_JERK*cls.DT_MDL/speed**2
        return np.clip(raw,curve[0]-step,curve[0]+step)


def saturated(side,delta):
    d=5.*c.TIMES[:17]
    return dict(psis=(side*(.04+.078+delta)*.5*d).tolist(),distances=d.tolist(),
                curvatures=[side*.04]+[side*(.06+delta)]*16)


class Laneless(unittest.TestCase):
    def test_only_confirmed_model_reduction_can_use_common_turn_side_limit(self):
        for side in (-1,1):
            a,b=saturated(side,0.),saturated(side,-.003)
            def response(proposed,release=None,sign=-side):
                return curvature_response(a,proposed,None,5.,0.,.13,.35,sign,Limited,release=release)
            ref=(side*.046,side*.043,side)
            delta,used=response(b,ref)
            self.assertTrue(used)
            self.assertAlmostEqual(delta,-side*.003)
            for proposed,bad_ref,sign in ((b,None,-side),(a,ref,-side),(b,ref,side),
                    (saturated(side,.003),ref,side),(saturated(side,-.014),ref,-side),
                    (b,(side*.065,side*.043,side),-side),(b,(side*.002,side*.004,side),-side)):
                with self.assertRaises(ValueError):
                    response(proposed,bad_ref,sign)
            for field in ('psis','curvatures'):
                bad=deepcopy(b)
                bad[field][7]=a[field][7]*1.1
                with self.assertRaises(ValueError):
                    response(bad,ref)

    def test_controller_must_confirm_its_native_selector_plan_and_filter(self):
        for side in (-1,1):
            for change in ('none','lane','stale','invalid','wrong_plan','reversed','filter','brake'):
                h=control.Control(); h.make(side,-1,18)
                h.h.helpers=Limited
                t=h.payload['model_mono_ns']
                plan=NS(modelMonoTime=t,useLaneLines=False,mpcSolutionValid=True)
                h.sm['lateralPlan']=plan
                h.sm.valid['lateralPlan']=h.sm.alive['lateralPlan']=True
                h.sm.logMonoTime['lateralPlan']=t+12*MS
                h.sm['modelV2'].action.desiredCurvature=side*.046
                h.payload.update(native=saturated(side,0.),proposed=saturated(side,-.003),model_release=True)
                previous=side*.043
                tau=.1
                base=previous+(side*.046-previous)*(1.-math.exp(-.01/tau))
                if change=='lane':plan.useLaneLines=True
                if change=='stale':h.sm.logMonoTime['lateralPlan']-=150*MS
                if change=='invalid':plan.mpcSolutionValid=False
                if change=='wrong_plan':plan.modelMonoTime-=1
                if change=='reversed':h.payload['proposed']=saturated(side,.003)
                if change=='filter':tau=.12
                if change=='brake':h.sm['carState'].brakePressed=True
                with patch.object(c,'read_private',return_value=h.payload),patch.object(runtime,'replace'):
                    actual=h.h.refine(h.sm,h.cc,base,previous,0.,tau)
                if change=='none':
                    self.assertLess(side*(actual-base),0.,h.h.reason)
                    self.assertGreater(side*actual,0.)
                    self.assertEqual(h.h.reason,'control_target')
                else:
                    self.assertEqual(actual,base,change)
                    self.assertIsNone(h.h.trace)
