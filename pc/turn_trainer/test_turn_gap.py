"""Independent checks on station estimates and their isolation from any path."""
from copy import deepcopy
import unittest

import numpy as np

import turn_gap as gap
import turn_station as station
import turn_replay as replay
from test_turn_replay import sample


class PositionTests(unittest.TestCase):
    def setup_row(self,side=1,more=True):
        d=sample(side=side,more=more)
        d['release']=d['mixed'].copy()
        copies,events=replay.evaluate(d,d)
        e=events[-1]
        return dict(x=d['x'][-1],context=d['turn_context'][-1],native=d['comma'][-1],
                    forecasts={k:d[k][-1] for k in gap.SOURCES},copy=copies['refined'][-1],
                    distance=e['station'],side=side,peak=e['refined']['shift'])

    def test_single_point_is_not_a_path_edit(self):
        for sign in (-1,1):
            for more in (True,False):
                args=self.setup_row(sign,more)
                saved=deepcopy(args)
                q=gap.estimate(**args)
                self.assertEqual(q['reason'],'estimate')
                self.assertEqual(q['estimate_m']>0.,more)
                self.assertGreater(abs(q['estimate_m']),abs(q['limited_m']))
                for key in ('x','native','context','copy'):
                    np.testing.assert_array_equal(saved[key],args[key])
                self.assertLessEqual(np.linalg.norm(args['copy']-args['native'],axis=1).max(),.150001)
                self.assertEqual(set(q),{'estimate_m','limited_m','reason'})

    def test_disagreement_short_path_and_malformed_input(self):
        for key in gap.SOURCES:
            for missing in (False,True):
                args=self.setup_row()
                if missing:
                    del args['forecasts'][key]
                else:
                    args['forecasts'][key]=args['native']
                q=gap.estimate(**args)
                self.assertEqual(q['estimate_m'],q['limited_m'])
        for field,value in (('context',np.full(5,np.nan)),('peak',0.),('peak',.151),
                            ('peak',float('nan')),('distance',13.),('distance',None),
                            ('side',0),('x',np.zeros(2)),('native',np.zeros((6,2)))):
            args=self.setup_row()
            args[field]=value
            self.assertIsNone(gap.estimate(**args))
        args=self.setup_row()
        args['forecasts']['joint']*=.1
        self.assertEqual(gap.estimate(**args)['reason'],'range')

    def test_hold_reduction_during_wind_up(self):
        for sign in (-1,1):
            args=self.setup_row(sign,False)
            args['x'][10]+=sign*.1
            self.assertEqual(gap.estimate(**args)['reason'],'winding')
            args['x'][10]-=sign*.2
            args['context'][1]=.8
            self.assertEqual(gap.estimate(**args)['reason'],'winding')

    def test_no_truth_and_no_future(self):
        data=sample()
        data['release']=data['joint'].copy()
        copies,events=replay.votes(data,data)
        def read():
            return gap.predict(data['x'],data['turn_context'],data,copies['refined'],events)
        result=read()
        del data['y']
        for e in events:
            e.pop('wanted')
        self.assertEqual(result,read())
        for key in ('x','turn_context',*gap.SOURCES):
            data[key][4:]=np.nan
        self.assertEqual(result[:4],read()[:4])
        self.assertEqual(result[:2],[None,None])

    def test_regressions_and_fallback_are_counted(self):
        d=sample()
        d['release']=d['mixed'].copy()
        copies,events=replay.evaluate(d,d)
        d['joint'][-1]=d['comma'][-1]
        p=gap.predict(d['x'],d['turn_context'],d,copies['refined'],events)
        events[3]['wanted']=0.
        q=gap.score(d['id'],events,p)
        self.assertEqual((q['active'],q['matched'],q['revised'],q['better'],q['worse']),(4,4,3,2,1))
        self.assertEqual(q['worse_than_native'],1)
        events[3]['wanted']=None
        self.assertEqual(gap.score(d['id'],events,p)['matched'],3)
        with self.assertRaises(ValueError):
            gap.score(d['id'],events,p[:-1])
        events[2]['refined']['actual']+=.1
        with self.assertRaises(ValueError):
            gap.score(d['id'],events,p)

    def test_current_forecast_requires_six_at_one_distance(self):
        for sign in [-1,1]:
            for more in (True,False):
                d=sample(side=sign,more=more)
                d['trace']=d['release']=d['mixed'].copy()
                copies,events=replay.evaluate(d,d)
                freeze=deepcopy(copies)
                # Emulate a farther independent forecast. The other five
                # forecasts, not the largest one, set the upper estimate.
                d['raw']=d['comma']+1.7*(d['raw']-d['comma'])
                first=gap.predict(d['x'],d['turn_context'],d,copies['refined'],events)
                before=deepcopy(first)
                new=station.extend(first,d,events)
                self.assertEqual(new[:2],[None,None])
                self.assertTrue(new[-1]['extended'])
                self.assertGreater(abs(new[-1]['estimate_m']),abs(first[-1]['estimate_m']))
                self.assertEqual(new[-1]['estimate_m']>0.,more)
                self.assertEqual(new[-1]['first_m'],first[-1]['estimate_m'])
                self.assertEqual(first,before)
                for k in copies:np.testing.assert_array_equal(copies[k],freeze[k])
                g=gap.score(d['id'],events,new)
                self.assertEqual(g['matched'],4)

    def test_extension_rejects_an_incomplete_or_opposite_forecast(self):
        d=sample()
        d['release']=d['mixed'].copy()
        d['raw']=d['comma']+1.7*(d['raw']-d['comma'])
        copies,events=replay.evaluate(d,d)
        first=gap.predict(d['x'],d['turn_context'],d,copies['refined'],events)
        for kind in ['missing','short','nan','neutral','reverse','hold','absent']:
            with self.subTest(kind=kind):
                views={k:d[k] for k in ('comma',*gap.SOURCES)}
                points=deepcopy(first)
                metadata=[dict(station=e['station'],side=e['side']) for e in events]
                if kind=='short':views['trace']=.05*d['mixed']
                if kind=='nan':views['trace']=np.full_like(d['mixed'],np.nan)
                if kind=='neutral':views['trace']=d['comma']
                if kind=='reverse':views['trace']=2.*d['comma']-d['mixed']
                if kind=='hold':
                    views['trace']=d['release']
                    points[-1]['reason']='winding'
                if kind=='absent':
                    views['trace']=d['release']
                    metadata[-1]['station']=None
                result=station.extend(points,views,metadata)
                self.assertFalse(result[-1]['extended'])
                self.assertEqual(result[-1]['estimate_m'],first[-1]['estimate_m'])
        with self.assertRaises(ValueError):station.extend(first,d,events[:-1])

    def test_station_readout_is_independent_of_driver_targets(self):
        d=sample()
        d['trace']=d['release']=d['mixed'].copy()
        copies,events=replay.evaluate(d,d)
        first=gap.predict(d['x'],d['turn_context'],d,copies['refined'],events)
        got=station.extend(first,d,events)
        del d['y']
        for event in events:
            event.pop('wanted',None)
        self.assertEqual(got,station.extend(first,d,events))


if __name__=='__main__':
    unittest.main()
