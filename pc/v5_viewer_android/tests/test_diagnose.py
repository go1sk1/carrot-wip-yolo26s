"""Offline regression tests. No device or server is contacted."""
import base64
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import diagnose as pc


class Review(unittest.TestCase):
    def samples(self):
        states=[[k*10_000_000,5.,0.,-65.,0.,-.04,0.,.1,False,False,False,False,False,True,True,False,False]
                for k in range(1,302)]
        return states

    def test_path_matches_vehicle_centre_and_never_interpolates_dropouts(self):
        states=self.samples()
        def path():return pc.movement(([r[0] for r in states],states),10_000_000)
        self.assertEqual(len(path()),6)
        self.assertAlmostEqual(path()[-1][0],125.*math.sin(.12)+1.71*(math.cos(.12)-1.),places=4)
        self.assertAlmostEqual(path()[-1][1],125.*(1.-math.cos(.12))+1.71*math.sin(.12),places=4)
        states[54][14]=False
        self.assertEqual(len(path()),1)
        del states[54:70]
        self.assertEqual(len(path()),1)

    def snapshot(self):
        data=dict(model_ns=20_000_000,capture_ns=10_000_000,frame=2,weight='a'*64,proposal=1,
                  peak_m=.075,side=1,indicator=0,direction_inferred=True,reason='shadow')
        trace=[30_000_000,.0081,.008,True,'control_target',2,20_000_000,.008,.0001,.075,1,1,0,True,'a'*64]
        inputs={k:dict(type='<f4',shape=shape,bytes=base64.b64encode(bytes(math.prod(shape)*4)).decode())
                for k,shape in [('x',[1,408]),('origin',[1,6,2]),('scene',[1,8]),('turn_context',[1,5])]}
        return dict(protocol='carrot-turnlab-view-v1',boot='day',state='applied',data=data,
                    comparison=dict(inputs=inputs),events=dict(carState=self.samples(),controlsState=[trace]))

    def test_only_the_same_direction_clock_model_and_frame_match(self):
        for change in ('ok','mode','weight','time','side','frame','direction','bad_features'):
            with self.subTest(change=change),TemporaryDirectory() as tmp:
                s=self.snapshot()
                r=s['events']['controlsState'][0]
                if change=='mode':r[10]=-1
                if change=='weight':r[14]='b'*64
                if change=='time':r[6]+=1
                if change=='side':r[11]=-1
                if change=='frame':r[5]+=1
                if change=='direction':r[13]=False
                if change=='bad_features':s['comparison']['inputs']['x']['bytes']=''
                raw=(json.dumps({'snapshot':s})+'\n').encode()
                folder=Path(tmp)/'analysis'
                count=pc.analyze([('0000000000000001.jsonl',raw)],folder)
                self.assertEqual(count['matched_target_frames'],int(change in ('ok','bad_features')))
                self.assertEqual(count['review_for_training'],int(change!='bad_features'))
                self.assertEqual(list(pc.local(folder/'logs.zip'))[0][1],raw)

    def test_repeated_screen_synthetic_and_invalid_sample(self):
        with TemporaryDirectory() as tmp:
            s=self.snapshot()
            s['fixture']=True
            s['events']['controlsState'][0][8]=None
            raw=(json.dumps({'snapshot':s})+'\n').encode()
            count=pc.analyze([('0000000000000001.jsonl',raw*2+b'{')],Path(tmp)/'test')
            self.assertEqual(count['frames'],1)
            self.assertEqual(count['quality']['invalid_record'],1)
            self.assertEqual(count['review_for_training'],0)
            self.assertEqual(count['matched_target_frames'],0)


if __name__=='__main__':
    unittest.main()
