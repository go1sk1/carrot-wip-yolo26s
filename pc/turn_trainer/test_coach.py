"""End-to-end offline queue and retraining checks. No account or live network."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np

import auto_import as auto
import coach
import analysis_api
import experiments as exp
import local_key
import pipeline
from test_auto import A,B,Device,movie,nothing,recording

SAMPLE=dict(analysis='가설 <script>bad()</script>',mlp_reason='작게',gru_reason='단순화',
            mlp_width=16,mlp_steps=60,mlp_vision_thousandths=5,gru_epochs=12,
            gru_rate_thousandths=4,gru_vision_percent=25)


class CoachTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=recording(movie())

    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.output=self.root/'학습결과'
        auto.write_json(self.root/coach.CONFIG,{'enabled':True})
        no_key=patch.object(local_key,'read',return_value='')
        self.key=no_key.start()
        self.addCleanup(no_key.stop)

    def queue(self,n):
        ch=Device({name:self.source for name in [A,B,'12345680--0123456789--0'][:n]})
        auto.sync(ch,self.root,nothing,nothing)
        with patch.object(analysis_api,'ask') as mock:
            auto.train(self.root,[],nothing,nothing,self.root)
            mock.assert_not_called()
        folder,job=coach.latest(self.output)
        self.assertEqual(job['state'],'key')
        return folder

    def test_no_key_blocks_network(self):
        with patch('http.client.HTTPSConnection') as client:
            with self.assertRaises(analysis_api.NoKey):
                analysis_api.ask({},nothing)
            client.assert_not_called()
        with self.assertRaises(ValueError):
            local_key.store('bad')

    def test_https_only_no_shell_or_fallback(self):
        self.key.return_value='dummy-unit-test'
        with patch('subprocess.Popen') as proc,patch('http.client.HTTPSConnection') as client:
            conn=client.return_value
            response=conn.getresponse.return_value
            response.status=200
            response.read.return_value=json.dumps(dict(status='completed',usage=dict(input_tokens=44,output_tokens=18),
                output=[dict(type='message',content=[dict(type='output_text',text=json.dumps(SAMPLE))])])).encode()
            proposal,receipt=analysis_api.ask({'counts':[1,2]},nothing)
            self.assertEqual(proposal,SAMPLE)
            self.assertEqual(receipt['input_tokens'],44)
            self.assertEqual(client.call_args.args,('api.openai.com',))
            self.assertEqual(conn.request.call_args.args,('POST','/v1/responses'))
            kw=conn.request.call_args.kwargs
            self.assertEqual(kw['headers']['Authorization'],'Bearer dummy-unit-test')
            payload=json.loads(kw['body'])
            self.assertFalse(payload['store'])
            self.assertFalse(payload['tools'])
            self.assertTrue(payload['text']['format']['strict'])
            self.assertNotIn('dummy-unit-test',str(payload))
            self.assertEqual(json.loads(payload['input']),{'counts':[1,2]})
            conn.close.assert_called_once()
            proc.assert_not_called()

    def test_no_redirect_and_no_raw_error_leaks(self):
        self.key.return_value='dummy-unit-test'
        for status,code,retry in [(302,'redirect',False),(401,'invalid_api_key',False),
                                  (403,'forbidden',False),(429,'credit_balance_exhausted',False),
                                  (429,'rate_limit_exceeded',True),(503,'busy',True)]:
            with patch('http.client.HTTPSConnection') as client:
                response=client.return_value.getresponse.return_value
                response.status=status
                response.read.return_value=json.dumps({'error':{'code':code,'message':'dummy-unit-test'}}).encode()
                with self.assertRaises(analysis_api.ApiFailure) as cm:
                    analysis_api.ask({},nothing)
                self.assertEqual(cm.exception.retryable,retry)
                self.assertNotIn('dummy-unit-test',str(cm.exception))
                client.return_value.request.assert_called_once()

    def test_three_drives_reserve_distinct_and_preserve_baseline(self):
        folder=self.queue(3)
        snapshot={f.name:exp.digest(f) for f in folder.iterdir() if f.is_file() and f.name!=coach.JOB}
        self.key.return_value='test'
        with patch.object(analysis_api,'ask',return_value=(SAMPLE,{'input_tokens':1,'output_tokens':2})) as ask:
            coach.resume(self.root,[self.output])
            coach.process(self.root,folder,force=True)
            ask.assert_called_once()
            stats=ask.call_args.args[0]
            self.assertEqual(stats['metrics']['MLP']['drives'],2)
            self.assertEqual(stats['metrics']['결합']['drives'],2)
            self.assertEqual(len(stats['metrics']['결합']['all']['wheel_mae_deg']),3)
            self.assertEqual(set(stats['metrics']),set(exp.MODELS))
            self.assertNotIn('holdout',json.dumps(stats))
            for sensitive in [A,B,str(self.root),'images','items','route','<script>']:
                self.assertNotIn(sensitive,json.dumps(stats))
        self.assertTrue(coach.completed(folder))
        result=auto.read_json(folder/coach.RESULT/'analysis.json')
        self.assertEqual(result['holdout']['base']['drives'],1)
        self.assertEqual(set(result['weights']),set(exp.MODELS))
        self.assertEqual(set(result['holdout_models']['tuned']),set(exp.MODELS))
        self.assertTrue(result['weights']['결합']['wheel'])
        self.assertEqual(result['weights']['결합']['inner_folds'],3)
        self.assertFalse(result['deployment'])
        self.assertNotIn('<script>',(folder/coach.RESULT/coach.REPORT).read_text(encoding='utf-8'))
        self.assertTrue((folder/coach.RESULT/'개선비교.csv').is_file())
        for m in result['weights'].values():
            self.assertEqual(exp.digest(folder/coach.RESULT/m['file']),m['sha256'])
        for file,sha in snapshot.items():
            self.assertEqual(exp.digest(folder/file),sha)
        self.assertNotIn('dummy-unit-test',json.dumps(result))

    def test_failure_and_single_drive_preview(self):
        folder=self.queue(1)
        self.key.return_value='test'
        with patch.object(analysis_api,'ask',side_effect=TimeoutError('offline')) as ask:
            coach.resume(self.root,[self.output])
            coach.resume(self.root,[self.output])
            ask.assert_called_once()
        self.assertEqual(auto.read_json(folder/coach.JOB)['state'],'retry')
        self.assertFalse(coach.completed(folder))
        self.assertTrue((folder/'turn_model.npz').is_file())
        with patch.object(analysis_api,'ask',return_value=(SAMPLE,{'input_tokens':1,'output_tokens':2})) as ask:
            with patch.object(exp,'run',side_effect=RuntimeError('interruption')):
                coach.process(self.root,folder,force=True)
            self.assertFalse(coach.completed(folder))
            coach.process(self.root,folder,force=True)
            ask.assert_called_once()
        result=auto.read_json(folder/coach.RESULT/'analysis.json')
        self.assertEqual(result['status'],'검증 대기')
        self.assertIsNone(result['candidate'])
        self.assertEqual(result['holdout'],{})

    def test_reject_invalid_output(self):
        for args in [dict(mlp_steps=900000),dict(gru_epochs=True),dict(command='exit'),
                     dict(analysis=''),dict(gru_rate_thousandths=-1)]:
            with self.assertRaises(ValueError):
                analysis_api.validate(dict(SAMPLE,**args))

    def test_reserve_and_folds(self):
        for count in range(1,16):
            data=dict(route=np.repeat(np.arange(count),4))
            train,hold=exp.partition(data)
            self.assertEqual(hold.any(),count>=3)
            self.assertFalse(set(data['route'][train]) & set(data['route'][hold]))
            for a,b in exp.folds(data,train):
                self.assertFalse(hold[a].any() or hold[b].any())
                self.assertFalse(set(data['route'][a]) & set(data['route'][b]))

    def test_no_regressions(self):
        base={k:dict(turns=1,errors_m=[.5,1,2]) for k in ('left','right','all')}
        good={k:dict(turns=1,errors_m=[.5,.9,1.8]) for k in base}
        self.assertTrue(exp.improves(base,good))
        self.assertFalse(exp.improves(base,base))
        good['right']['errors_m'][-1]=2.1
        self.assertFalse(exp.improves(base,good))


if __name__=='__main__':
    unittest.main()
