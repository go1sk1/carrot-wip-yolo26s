"""Reproducible checks for temporal alignment, PC shadow copies and optical challenges."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np

import camera_replay as calibration
import course_drive as drive
import course_evidence
import course_report
import course_run
import course_sensor as sensor
import course_suite as suite
import course_aligned as aligned
import turn_progress
import guide_inference
import guide_vision as vision
import turn_consistency as consistency
import turn_replay as replay
import turn_return


def sample(n=6,side=1,step=200_000_000,more=True):
    x=np.zeros((n,408))
    x[:,:12]=np.tile([5.,side*.18,side*45.,side],3)
    ns=2_000_000_000+step*np.arange(n,dtype=np.int64)
    g=np.zeros((n,8))
    g[:,5:]=[.4,1.,.05]
    t=np.zeros((n,5))
    t[:,1:3]=[2.,-side*45.]
    def arc(rate):
        a=np.arange(1,7)*.5*rate
        p=np.stack((np.sin(a),side*(1.-np.cos(a))),axis=1)*5./rate
        return np.repeat(p[None],n,axis=0)
    src,dst=(.16,.26) if more else (.26,.16)
    return dict(stamp_ns=ns,model_ns=ns.copy(),published_ns=ns+30_000_000,x=x,scene=g,
                turn_context=t,side=np.full(n,side),id=np.ones(n,int),route=np.ones(n,int),
                hybrid=np.ones(n,bool),comma=arc(src),motion=arc(dst),joint=arc(dst),
                y=arc(dst),raw=arc(dst),mixed=arc(dst))


class ReplayTests(unittest.TestCase):
    def test_fixed_observers_and_asset(self):
        for mod,digest in [(replay.installed,replay.VOTER),(replay.historical,
                              '600036775c8f8ec8ceeed0de246e71ccc23fccc26ec8648990d08a57402683cb')]:
            text=Path(mod.__file__).read_text(encoding='utf-8')
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),digest)
        self.assertIs(course_run.observer,replay.historical)
        self.assertIs(consistency.reference,replay.installed)
        self.assertEqual(hashlib.sha256(guide_inference.asset().read_bytes()).hexdigest(),
                         guide_inference.SHA256)

    def test_mirrors_and_both_discrepancies(self):
        for side in [1,-1]:
            for more in [True,False]:
                with self.subTest(side=side,more=more):
                    d=sample(side=side,more=more)
                    saved=d['comma'].copy()
                    copies,events=replay.evaluate(d,d)
                    np.testing.assert_array_equal(saved,d['comma'])
                    self.assertEqual(set(copies),set(replay.VERSIONS))
                    for key,p in copies.items():
                        self.assertFalse(np.shares_memory(p,d['comma']))
                        self.assertLessEqual(abs(np.linalg.norm(p-saved,axis=2)).max(),.150001)
                        self.assertEqual(sum(bool(e[key]['shift']) for e in events),4)
                        self.assertEqual(events[2][key]['shift']>0,more)
                    q=replay.counts(events,d['id'])
                    self.assertEqual((q['union'],q['turns'],q['refined']['better']),(4,1,4))
                    self.assertLess(q['refined']['fixed_m'],q['original'])

    def test_no_future_targets(self):
        d=sample()
        a,e=replay.votes(d,d)
        b=deepcopy(d)
        del b['y']
        b['x'][4:]=np.nan
        b['scene'][4:]=np.inf
        c,w=replay.votes(b,b)
        self.assertEqual(e[:4],w[:4])
        for k in replay.VERSIONS:
            np.testing.assert_array_equal(a[k][:4],c[k][:4])
        before=turn_return.predict(d,d['raw'],d['mixed'])
        after=turn_return.predict({k:v[:4] for k,v in b.items()},b['raw'][:4],b['mixed'][:4])
        for full,prefix in zip(before,after):
            np.testing.assert_array_equal(full[:4],prefix)

    def test_input_and_clock_resets(self):
        for field,value in [('scene',[0,0,0,0,0,.4,4.,0.]),('scene',[0,0,0,0,0,.4,0.,0.]),
                            ('scene',[0,0,0,0,0,.4,3.,.201]),('scene',[0,0,0,0,0,0.,1.,0.]),
                            ('scene',np.nan),('model_ns',2_408_000_001),('model_ns',0),
                            ('published_ns',2_450_000_000),('published_ns',2_399_999_999),
                            ('hybrid',False),('motion',np.nan),('turn_context',np.nan),('x',np.nan)]:
            with self.subTest(field=field,value=value):
                r=sample()
                r[field][2]=value
                p,e=replay.votes(r,r)
                for k,v in p.items():
                    np.testing.assert_array_equal(v[:5],r['comma'][:5])
                    self.assertNotEqual(e[5][k]['shift'],0.)

    def test_two_boundaries_or_supported_lane(self):
        for source in (1.,2.,3.):
            r=sample()
            r['scene'][:,6]=source
            self.assertNotEqual(replay.votes(r,r)[1][2]['vehicle']['shift'],0.)
        for idx,invalid in [(11,0.),(11,-1.),(9,0.),(10,0.),(8,41/3.6),(8,1.)]:
            r=sample()
            r['x'][:,idx]=invalid
            self.assertFalse(any(e['refined']['shift'] for e in replay.votes(r,r)[1]))
        self.assertFalse(replay.installed.eligible(61./3.6,-1))
        self.assertTrue(replay.installed.eligible(60./3.6,-1))
        self.assertTrue(replay.installed.eligible(40./3.6,1))

    def test_time_gap_or_repeated_capture(self):
        for t in (0,260_000_001):
            d=sample()
            for key in ('stamp_ns','model_ns','published_ns'):
                d[key][2:]+=t-200_000_000
            c,e=replay.votes(d,d)
            self.assertEqual(e[2]['refined']['shift'],0.)
            self.assertEqual(e[3]['refined']['shift'],0.)
            self.assertNotEqual(e[5]['refined']['shift'],0.)
        d=sample()
        d['id'][3:]=2
        self.assertEqual([bool(e['vehicle']['shift']) for e in replay.votes(d,d)[1]],
                         [False,False,True,False,False,True])

    def test_wrong_release_reapplication_in_both_directions(self):
        for side in (-1,1):
            d=sample(more=False,side=side)
            d['x'][:,[2,6,10]]=np.array([42.,37.5,44.2])*side
            e=replay.votes(d,d)[1][-1]
            self.assertEqual(e['vehicle']['reason'],'winding')
            self.assertLess(e['prior']['shift'],0.)
            self.assertEqual(e['refined']['shift'],0.)
            d['x'][:,[2,6,10]]=np.array([18.,28.,41.])*side
            e=replay.votes(d,d)[1][-1]
            self.assertEqual(e['vehicle']['reason'],'winding')
            self.assertEqual(e['refined']['shift'],0.)

    def test_dense_short_contradiction(self):
        d=sample(9,step=50_000_000)
        d['x'][:,9]=.09
        d['turn_context'][:,2]=-46.
        e=replay.votes(d,d)[1]
        self.assertGreater(e[2]['vehicle']['shift'],0.)
        self.assertEqual(e[2]['refined']['reason'],'short')
        self.assertEqual(e[6]['refined']['shift'],0.)
        self.assertGreater(e[7]['refined']['shift'],0.)
        q=replay.evaluate(d,d)[1]
        counts=replay.counts(q,d['id'])
        self.assertEqual(counts['comparable'],7)
        self.assertEqual(counts['refined']['active'],2)
        self.assertGreater(counts['refined']['fixed_m'],counts['vehicle']['fixed_m'])

    def test_no_extrapolation_or_truncating_truth(self):
        d=sample()
        d['y'][2:]*=.2
        _,e=replay.evaluate(d,d)
        a=replay.counts(e,d['id'])
        self.assertEqual((a['union'],a['comparable']),(4,0))
        self.assertIsNone(a['vehicle']['fixed_m'])
        self.assertIsNone(replay.installed.point(d['y'][2],9.))
        self.assertIsNone(replay.installed.geometry(np.ones((6,2)),6.))

    def test_time_sorted_and_route_isolated(self):
        d=sample()
        d['x'][:,10]=[98.,94.,86.,62.,30.,8.]
        d['turn_context'][:,0]=-1.
        d['x'][-2:,11]=0.
        d['x'][-2:,9]=.05
        def result(data):
            return turn_return.predict(data,data['raw'],data['mixed'])
        p,a=result(d)
        self.assertGreater(a[-1,1],0.)
        perm=[0,5,3,2,4,1]
        v,w=result({k:z[perm] for k,z in d.items()})
        np.testing.assert_array_equal(p[perm],v)
        np.testing.assert_array_equal(a[perm],w)
        for key in ('route','stamp_ns'):
            gap=deepcopy(d)
            gap[key][-1]+=2_000_000_000
            self.assertEqual(result(gap)[1][-1,1],0.)
        d['stamp_ns'][-1]=d['stamp_ns'][-2]
        np.testing.assert_array_equal(result(d)[1][-1],np.zeros(2))

    def test_fixed_path_common_support(self):
        d=sample()
        d['comma'][-1]=np.nan
        d['hybrid'][-1]=False
        a=course_evidence.analyze(d)
        self.assertEqual(a['all']['matched'],5)
        for key in ('vehicle','refined','release','progress','mixed','old','adjusted'):
            self.assertEqual(a['all']['forecast'][key]['count'],5)
        self.assertEqual(a['shadow']['comparable'],3)


class OpticalTests(unittest.TestCase):
    def test_actual_pose_is_causal_and_fresh(self):
        c=calibration.Calibration()
        def add(t,ok=1,height=1.20):
            p=SimpleNamespace(status=ok,rpy=[0,0,0],wide=[0,0,0],height=[height])
            c.add(SimpleNamespace(logMonoTime=t,liveCalibration=p))
        t=1_200_000_000
        self.assertIsNone(c.at(t,t))
        add(t)
        self.assertEqual(c.at(t,t+8_000_000)[-1],1.2)
        self.assertIsNone(c.at(t,t-1))
        self.assertIsNone(c.at(t,t+8_000_001))
        self.assertIsNone(c.at(t+1_000_000_001,t+1_000_000_001))
        add(t+500_000_000,0)
        self.assertIsNone(c.at(t+500_000_000,t+500_000_000))
        add(t+600_000_000,height=np.nan)
        self.assertIsNone(c.at(t+600_000_000,t+600_000_000))
        with self.assertRaises(ValueError):
            add(t)

    def test_camera_lookup_and_paired_input(self):
        a=np.zeros((400,640,3),np.uint8)
        b=a.copy()
        a[:,:,1]=199
        b[:,:,1]=76
        pose=(0,0,0,0,0,0,1.20)
        img=calibration.project(a,b,pose)
        self.assertEqual(img.shape,(2,80,80))
        self.assertTrue({76,199}<=set(np.unique(img)))
        for bad in [(0,)*7,(*pose[:-1],4.),(.27,*pose[1:])]:
            with self.assertRaises(ValueError):
                calibration.project(a,b,bad)
        with self.assertRaises(ValueError):
            calibration.project(a[:299],b,pose)
        self.assertFalse(np.array_equal(img,calibration.project(a,b,(*pose[:-1],1.75))))
        self.assertFalse(np.array_equal(vision.project(a,b,.5,1.2),vision.project(a,b,.5,1.75)))

    def test_new_roads_do_not_overlap(self):
        self.assertEqual(len(suite.expanded()),360)
        self.assertEqual(len(suite.plan()),264)
        old=course_run.courses('train')+course_run.courses('tune')+[c for _,c,p in suite.plan()]
        self.assertFalse({c.radius for c in sensor.roads()}&{c.radius for c in old})
        for a,b in zip(sensor.roads()[::2],sensor.roads()[1::2]):
            self.assertEqual((a.sign,b.sign),(1,-1))
            self.assertEqual((a.radius,a.angle,a.shape),(b.radius,b.angle,b.shape))
        self.assertEqual(len(set(sensor.SCENES)),4)

    def test_camera_effects(self):
        c=sensor.roads()[0]
        road=course_run.Route(c)
        p=np.array([-1.,0.])
        a=course_run.Cameras(road)
        original=sensor.Scene(road,'clear').frame(p,0.,93)
        for j,w in enumerate((False,True)):
            np.testing.assert_array_equal(original[j],a.view(p,0.,w))
        for mode in ('faint','van','both'):
            view=sensor.Scene(road,mode).frame(p,0.,93)
            self.assertFalse(np.array_equal(view[1],original[1]),mode)
        with self.assertRaises(ValueError):
            sensor.Scene(road,'unknown')

    def test_optical_fallback_never_uses_map(self):
        path=sample()['comma'][0]
        expected=course_run.sim_world.follow(path)
        self.assertEqual(sensor.mixture(path,None,5.)[0],expected)
        picture=dict(points=np.column_stack((vision.STATIONS,np.zeros_like(vision.STATIONS))),
                     visible=np.ones(14),seen=1,risk=np.ones(14))
        self.assertEqual(sensor.mixture(path,picture,5.),(expected,'uncertain'))
        picture['risk'][:]=.10
        pred,reason=sensor.mixture(path,picture,5.)
        self.assertEqual(reason,'combined')
        self.assertLess(abs(pred),abs(expected))

    def test_strict_custom_options(self):
        data=dict(sign=-1,kph=18,angle=73,radius=15,visibility=True)
        c,t=course_report.options(json.dumps(data))
        self.assertTrue(t)
        self.assertEqual(c.angle,73)
        for key in ('yes',1,{},None):
            with self.assertRaises(ValueError):
                course_report.options(dict(data,visibility=key))


class ResumeTests(unittest.TestCase):
    def test_scenario_cache_separates_visibility_and_rejects_tampering(self):
        c=sensor.roads()[0]
        d=dict(vision=guide_inference.SHA256,protocol='test',sensor=sensor.EDITION,
               alignment=aligned.REV,refinement=turn_progress.REV,
               candidate='1'*64,motion='2'*64)
        def make(mode):
            track=[[i,0.,0.,0.,5.,0.,i,0.,0.,0] for i in (3,4,5)]
            stats={k:dict(drive._result(track,'시간 초과',c.width,{}),start=3,
                         camera_model=d['vision'],sensor=d['sensor'],alignment=aligned.REV,
                         predictor=turn_progress.REV) for k in (*sensor.CHALLENGE,*aligned.NAMES)}
            return dict(case=c.info(),loop=drive.LOOP,model=d['motion'],candidate=d['candidate'],
                        part=mode,mode=mode,sensor=d['sensor'],first=3,handoff=drive.STARTS[0],
                        valid=True,reference=dict(valid=True),route=[[0.,0.],[1.,1.]],
                        partial=False,scores=stats)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for m in ('clear','van'):
                first=suite.cache(root,d,m,c,False,lambda:make(m))
                later=suite.cache(root,d,m,c,False,lambda:self.fail('recomputed'))
                self.assertEqual(first,later)
                with self.assertRaises(ValueError):
                    suite.cache(root,dict(d,motion='9'*64),m,c,False,lambda:make(m))
            self.assertEqual(len(list(root.glob('*.gz'))),2)
            file=next(root.glob('*clear*'))
            item=json.loads(gzip.decompress(file.read_bytes()))
            item['row']['valid']=False
            file.write_bytes(gzip.compress(json.dumps(item).encode()))
            with self.assertRaises(ValueError):
                suite.cache(root,d,'clear',c,False,lambda:make('clear'))
            for key,value in [('active',123),('success',True),('start',7)]:
                doc=make('van')
                doc['scores']['vehicle'][key]=value
                with self.assertRaises(ValueError):
                    suite.verify(doc,c,'van',False,d)

    def test_offline_studies_are_bound_to_the_model(self):
        with tempfile.TemporaryDirectory() as temp:
            d=dict(candidate='1',motion='2',observer='3',release='4',consistency='5',refinement='6')
            p=dict(test=dict(candidate='1',model='2',observer='3',phase='4',consistency='5',refinement='6'))
            suite.retain_studies(Path(temp),d,p)
            self.assertEqual(suite.retain_studies(Path(temp),d),p)
            with self.assertRaises(ValueError):
                suite.retain_studies(Path(temp),dict(d,candidate='0'))
            with self.assertRaises(ValueError):
                suite.retain_studies(Path(temp),d,dict(test=dict(p['test'],observer='9')))


class EarlyConflictTests(unittest.TestCase):
    def frame(self,side=1):
        x=np.zeros(408)
        x[:12]=np.tile([9.,side*.075,side*21.,side],3)
        g=np.zeros(8);g[5:]=[.45,3.,.05]
        ctx=np.array([-.03*side,.4,-side*21.,0.,0.])
        a=np.arange(1,7)*.5*.16
        path=np.column_stack([np.sin(a),side*(1.-np.cos(a))])*9./.16
        tag=dict(proposal=1,station=12.,reason='shadow',raw=1,confirmed=1,
                 count=4,independent_m=.62,joint_m=.29,sustained_m=.27)
        return tag,x,ctx,g,path

    def decision(self,rule,frame,t=0,start=1_000_000_000):
        v,x,ctx,scene,path=frame
        return rule.assess(v,start,1_300_000_000+int(t),x,ctx,scene,path)

    def test_same_sign_and_explicit_three_observation_recovery(self):
        for side in (-1,1):
            check=consistency.EntryCheck()
            frame=self.frame(side)
            v,x,ctx,g,p=frame
            copy=deepcopy(frame)
            hold=self.decision(check,frame)
            self.assertEqual((hold['reason'],hold['proposal']),('entry_conflict',0))
            self.assertEqual(v,copy[0])
            for item,orig in zip(frame[1:],copy[1:]):
                np.testing.assert_array_equal(item,orig)
            ctx[1]=.8
            for i,lane in enumerate([2,3,1,1,2],1):
                g[6]=lane
                q=self.decision(check,frame,i*50_000_000)
                self.assertEqual(q['proposal'],int(i==5))
            self.assertFalse(check.hold)
            self.assertIs(self.decision(check,frame,350_000_000),v)

    def test_reacquisition_requires_elapsed_time_and_valid_observations(self):
        screen=consistency.EntryCheck()
        f=self.frame()
        self.assertFalse(self.decision(screen,f)['proposal'])
        f[3][6]=1.
        for ms in (25,50,75,100):
            self.assertFalse(self.decision(screen,f,ms*1_000_000)['proposal'])
        f[3][7]=.23
        self.assertFalse(self.decision(screen,f,125_000_000)['proposal'])
        f[3][7]=0.
        for ms in (150,200):
            self.assertFalse(self.decision(screen,f,ms*1_000_000)['proposal'])
        self.assertTrue(self.decision(screen,f,250_000_000)['proposal'])

    def test_no_new_votes_or_extensions_to_out_of_scope_frames(self):
        for name in ('wait','release','less','station','time','lines','arc','speed'):
            rule=consistency.EntryCheck()
            f=self.frame()
            vote,x,ctx,scene,base=f
            if name in ('wait','release'):vote.update(proposal=0,reason=name)
            if name=='less':vote.update(proposal=-1,raw=-1,confirmed=-1)
            if name=='station':vote['station']=11.9
            if name=='time':ctx[1]=.5
            if name=='lines':scene[6]=2.
            if name=='arc':x[9]=.31
            if name=='speed':x[8]=30.
            self.assertIs(self.decision(rule,f),vote)
            self.assertFalse(rule.hold)

    def test_unrelated_turn_gap_and_motion_alignment_end_hold(self):
        for name in ('side','gap','clock','start','agreement','reset'):
            rule=consistency.EntryCheck()
            f=self.frame()
            self.assertFalse(self.decision(rule,f)['proposal'])
            ms=50
            start=1_000_000_000
            if name=='side':f=self.frame(-1)
            if name=='gap':ms=261
            if name=='clock':ms=0
            if name=='start':start+=100
            if name=='agreement':f[1][9]=.32
            if name=='reset':rule.reset()
            f[2][1]=1.
            self.assertIs(self.decision(rule,f,ms*1_000_000,start),f[0])
            self.assertFalse(rule.hold)

    def test_window_rejects_missing_ages_and_keeps_exact_boundary(self):
        v=self.frame()[0]
        start=1_000_000_000
        end=start+330_000_000
        self.assertIs(consistency.elapsed(v,start,end,end),v)
        for a,b,c in ((0,end,end),(start,end-1,end-1),(start,end-1,end),(start,end,start-1)):
            q=consistency.elapsed(v,a,b,c)
            self.assertEqual(q['proposal'],0)
            self.assertEqual(q['reason'],'short')
        self.assertEqual(v['proposal'],1)
        held=dict(v,reason='not_matched',proposal=0)
        self.assertIs(consistency.elapsed(held,start,end,end),held)

    def test_no_leakage_between_turns_or_from_future_camera(self):
        d=sample(n=13,step=50_000_000)
        _,x,ctx,scene,base=self.frame()
        d['x'][:]=x;d['turn_context'][:]=ctx;d['scene'][:]=scene
        d['comma'][:]=base
        for k in ('motion','joint'):
            d[k][:]=base;d[k][:,:,1]+=.7
        d['turn_context'][3:,1]=.9
        d['id'][7:]=2
        copies,events=replay.votes(d,d)
        self.assertGreater(events[2]['vehicle']['shift'],0)
        self.assertEqual(events[2]['refined']['reason'],'entry_conflict')
        self.assertGreater(events[10]['refined']['shift'],0)
        d['scene'][4:,6]=1.
        d['y'][:]=np.nan
        after,tag=replay.votes(d,d)
        np.testing.assert_array_equal(copies['refined'][:6],after['refined'][:6])
        self.assertGreater(tag[6]['refined']['shift'],0)
        np.testing.assert_array_equal(copies['vehicle'],after['vehicle'])

    def test_paired_labels_are_available_to_custom_and_full_tests(self):
        labels=course_report.labels()
        self.assertTrue(set(sensor.LIMITED)<=set(sensor.CHALLENGE))
        self.assertTrue(set(sensor.LIMITED)<=set(suite.OBSERVED))
        for key in sensor.LIMITED:
            self.assertIn(key,labels)
        self.assertNotEqual(labels['refined'],labels['prior_pc'])
        self.assertIn('330ms',labels['checked'])
        self.assertIn('330ms',labels['timed'])
        self.assertIn('v5 이동량',labels['bounded'])

class MatchedMagnitudeTests(unittest.TestCase):
    @staticmethod
    def simulate(side,delay):
        from unittest.mock import patch
        frames=sample(n=16,side=side,step=50_000_000,more=True)
        class Model:
            def step(self,tick,*args):
                return {k:frames[k][tick] for k in ('x','scene','turn_context','comma','motion','joint')}
        trial=sensor.Trial.__new__(sensor.Trial)
        trial.model=Model()
        trial.observer=sensor.extension.Comparison()
        trial.entry=consistency.EntryCheck()
        trial.kinds={'vehicle','timed','checked','bounded'}
        # Inject a vote that is eligible but has different v5 and PC tapers.
        vote={'reason':'shadow','raw':1,'proposal':1,'confirmed':1,'count':4,'station':6.,'independent_m':.22,
              'joint_m':.22,'sustained_m':.22}
        tick=12
        stamp=(tick+1)*50_000_000
        trial.observer.voter.start=stamp-delay
        trial.observer.voter.last=stamp
        with patch.object(trial.observer.voter,'observe',return_value=vote):
            return trial.step(tick,(None,None),5.,.18*side,45.*side,side)

    def test_bounded_trial_retains_reference_amount_after_confirmation(self):
        for side in (-1,1):
            values=self.simulate(side,330_000_000)
            self.assertGreater(values['timed'][1],0.)
            self.assertEqual(values['bounded'],values['timed'])
            self.assertGreater(values['checked'][1],values['bounded'][1])
            self.assertLessEqual(values['checked'][1],.15)

    def test_both_tapers_require_the_complete_confirmation_interval(self):
        values=self.simulate(-1,329_999_999)
        self.assertGreater(values['vehicle'][1],0.)
        for name in ('timed','checked','bounded'):
            self.assertEqual(values[name][1],0.)

    def test_bounded_trial_cannot_restore_a_held_vote(self):
        from unittest.mock import patch
        with patch.object(consistency.EntryCheck,'assess',return_value=dict(reason='entry_conflict',proposal=0)):
            values=self.simulate(1,400_000_000)
        self.assertGreater(values['timed'][1],0.)
        self.assertEqual(values['checked'][1],0.)
        self.assertEqual(values['bounded'][1],0.)


class SharedApproachTests(unittest.TestCase):
    """A shared camera approach must equal independent drives after any fork."""

    def exercise(self, side, partial, invalid=False):
        from unittest.mock import patch

        class Memory:
            digest = 'fixture'

            def reset(self):
                self.vote = []
                self.ai = SimpleNamespace(motion=[], frames=[])
                self.comma = SimpleNamespace(images=[], features=[], desires=[])

        course = course_run.Course('pair', side, 29., 89., 24.)
        road, states = course_run.reference(course)
        first = next(i for i, r in enumerate(states)
                     if (r[2] * side >= np.deg2rad(20.) if partial else r[6] >= -2.))
        labels = ('vehicle', 'prior_pc', 'refined', 'timed', 'checked')
        calls = []

        def script(trial, tick, pair, speed, yaw, hand, lamp):
            # This is a deterministic fixture for compare(), not an accuracy test.
            # Check that each fork inherits history exactly once and at the right time.
            for history in (trial.model.vote, trial.model.ai.frames, trial.model.ai.motion,
                            trial.model.comma.images, trial.model.comma.features,
                            trial.model.comma.desires):
                self.assertEqual(len(history), tick)
                history.append(tick)
            self.assertEqual(trial.entry.line_count, tick)
            trial.entry.line_count += 1
            self.assertEqual(trial.observer.voter.last, tick)
            trial.observer.voter.last = tick + 1
            n = tick - first
            calls.append(n)
            targets = {}
            for name in trial.kinds:
                change = 0.
                if 3 <= n < 9 and name in ('refined', 'checked'):
                    change = .3
                if 6 <= n < 13 and name in ('prior_pc', 'checked'):
                    change -= .5
                amount = .03 * change
                if invalid and name == 'timed' and n == 2:
                    amount = float('nan')
                targets[name] = (float(states[tick, 8] + side * change), amount, 'test')
            return targets

        with (patch.object(sensor.run, 'reference', return_value=(road, states)),
              patch.object(sensor.Scene, 'frame', return_value=(None, None)),
              patch.object(sensor.Trial, 'step', script)):
            whole = sensor.compare(course, Memory(), None, partial=partial, kinds=labels)
            self.assertEqual(whole['first'], first)
            self.assertEqual(calls.count(0), 1)
            self.assertEqual(calls.count(4), 2)
            self.assertGreaterEqual(calls.count(7), 4)
            self.assertEqual(tuple(whole['scores']), labels)
            for name in labels:
                trial = sensor.compare(course, Memory(), None, partial=partial, kinds=(name,))
                self.assertEqual(trial['scores'][name], whole['scores'][name], name)
                failed = trial['scores'][name]['result'] == '예측 형식 오류'
                self.assertEqual(failed, invalid and name == 'timed')
            whole['scores']['vehicle']['track'][0][8] = 1.
            self.assertEqual(whole['scores']['checked']['track'][0][8], 0.)

    def test_split_twice_and_return_to_a_shared_target(self):
        self.exercise(1, False)

    def test_invalid_branch_does_not_end_the_other_drives(self):
        self.exercise(-1, True, invalid=True)


if __name__=='__main__':
    unittest.main()
