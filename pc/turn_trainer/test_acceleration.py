"""Offline CPU fallback and OpenCL parity. No driving logs or credentials required."""
import os
import unittest
from unittest.mock import patch
import numpy as np

import archive
import cnn_gru as seq
import turn_compute as pc
from gpu_conv import Convolutions


class AccelerationTests(unittest.TestCase):
    def setUp(self):
        enable=patch.dict(os.environ,{'K5_TURN_DEVICE':'auto'})
        enable.start()
        self.addCleanup(enable.stop)

    def examples(self,n=95):
        rng=np.random.default_rng(12)
        return (rng.integers(0,256,(n,4,24,48),dtype=np.uint8),
                rng.normal(size=(n,4,24)).astype(np.float32),np.zeros((n,6,2)),
                rng.normal(size=(n,6,2)),np.arange(n)%4)

    def test_state_only_matches_zero_vision_model(self):
        import trajectory as mlp
        _,_,org,target,ids=self.examples()
        x=np.random.default_rng(999).standard_normal((len(ids),408)).astype(np.float32)
        baseline=mlp.train(x,org,target,ids,vision=0.)
        actual=mlp.train(x,org,target,ids,state_only=True)
        np.testing.assert_allclose(mlp.run_net(baseline,x,org),mlp.run_net(actual,x,org),
                                   rtol=1.e-5,atol=1.e-5)

    def test_preprocessing_matches_reference(self):
        imgs=self.examples(141)[0]
        stats=seq._stats(imgs,lambda:None)
        v=(imgs.astype(np.float32)-stats[:,:,0,None,None])/stats[:,:,1,None,None]
        np.testing.assert_array_equal(v,seq._pixels(imgs))

    def test_session_lifetime_and_override(self):
        @pc.session
        def nested():
            return pc.current()
        @pc.session
        def job():
            self.assertIs(pc.current(),nested())
            self.assertFalse(pc.current().allow)
            raise archive.Stop()
        with patch.dict(os.environ,{'K5_TURN_DEVICE':'cpu'}):
            with self.assertRaises(archive.Stop):
                job()
        self.assertIsNone(pc.current())
        self.assertIsNot(nested(),nested())
        self.assertFalse(pc.faster(10,9))
        self.assertTrue(pc.faster(10,8))

    def test_video_does_not_duplicate_after_partial_failure(self):
        job=pc.Job()
        job.video=True
        calls=[]
        def read(hardware):
            calls.append(hardware)
            for i in range(10):
                if i==3 and hardware:
                    raise OSError()
                yield i,np.array([i])
        self.assertEqual([i for i,_ in job.decode(read,range(10),archive.Stop)],list(range(10)))
        self.assertEqual(calls,[True,False])
        self.assertFalse(job.video)
        self.assertEqual(job.events['video_gpu'],0)

    def test_video_cancellation_and_bad_pixels(self):
        job=pc.Job()
        def read(hardware):
            return [(i,np.array([i+hardware])) for i in range(12)]
        self.assertEqual(job.decode(read,range(12),archive.Stop)[0][1][0],0)
        self.assertFalse(job.video)
        job.video=True
        def abort(hardware):
            self.assertTrue(hardware)
            raise archive.Stop()
        with self.assertRaises(archive.Stop):
            job.decode(abort,range(12),archive.Stop)

    def test_missing_device_and_cpu_only(self):
        arrays=self.examples()
        @pc.session
        def run():
            seq.train(*arrays,epochs=1)
            return pc.current().report()
        with patch('gpu_conv.Convolutions',side_effect=ImportError) as init:
            with patch.dict(os.environ,{'K5_TURN_DEVICE':'cpu'}):
                self.assertEqual(run()['cnn_cpu'],1)
            init.assert_not_called()
            result=run()
            init.assert_called_once()
            self.assertEqual(result['cnn_fallback'],'ImportError')
            self.assertEqual(result['cnn_cpu'],1)

    def test_guard_rejects_incorrect_forward(self):
        class Bad:
            name='test'
            def dataset(self,*args):
                return ()
            def forward(self,*args):
                return np.full((128*72,4),np.nan)
            def backward(self,*args):
                return {}
        @pc.session
        def run():
            with patch('gpu_conv.Convolutions',Bad):
                seq.train(*self.examples(),epochs=1)
                return pc.current().report()
        info=run()
        self.assertEqual(info['cnn_fallback'],'numeric_check')
        self.assertEqual(info['cnn_gpu'],0)

    def test_partial_gpu_fit_restarts_with_same_seed(self):
        arrays=self.examples()
        expected=seq.train(*arrays,epochs=3)
        class Failing:
            updates=0
            def forward(self,data,idx,net):
                if self.updates:
                    raise RuntimeError('lost device')
                return np.zeros((len(idx)*72,4),np.float32)
            def backward(self,data,dg):
                self.updates+=1
                return {k:np.zeros(seq.SHAPES[k],np.float32) for k in ('w1','w2','b1','b2')}
        gpu=Failing()
        @pc.session
        def run():
            job=pc.current()
            job.prepare=lambda *args:(gpu,()) if job.enabled is not False else None
            result=seq.train(*arrays,epochs=3)
            self.assertEqual(job.events['cnn_cpu'],1)
            self.assertEqual(job.events['cnn_gpu'],0)
            self.assertFalse(job.enabled)
            return result
        actual=run()
        self.assertEqual(gpu.updates,1)
        for k in expected:
            np.testing.assert_array_equal(expected[k],actual[k])

    def test_tiny_set_stays_on_cpu(self):
        @pc.session
        def run():
            seq.train(*self.examples(12),epochs=2)
            return pc.current().report()
        with patch('gpu_conv.Convolutions') as init:
            self.assertEqual(run()['cnn_cpu'],1)
            init.assert_not_called()

    def test_opencl_odd_batch_gradients_and_fit(self):
        try:
            gpu=Convolutions()
        except Exception as exc:
            if os.environ.get('K5_TEST_GPU')=='1':
                raise
            self.skipTest(str(exc))
        images,states,org,target,ids=self.examples()
        net=seq._init(np.random.default_rng(101))
        data=gpu.dataset(images,seq._stats(images,lambda:None))
        for n in (1,37,128):
            idx=np.random.default_rng(n).permutation(2*len(images))[:n]
            v=seq._pixels(images[idx%len(images)])
            flip=idx>=len(images)
            v[flip]=v[flip,:,:,::-1]
            expected,cache=seq._conv(v,net)
            actual=gpu.forward(data,idx,net)
            np.testing.assert_allclose(actual,expected,atol=1e-5,rtol=1e-5)
            dg=np.random.default_rng(n).normal(0,.01,expected.shape).astype(np.float32)
            grads=gpu.backward(data,dg)
            for k,g in seq._conv_grad(net,cache,dg).items():
                np.testing.assert_allclose(grads[k],g,atol=5e-5,rtol=1e-4)
        args=images,states,org,target,ids
        baseline=seq.train(*args,epochs=8,vision=.75)
        job=pc.Job()
        job.enabled=True
        job.engine=gpu
        with patch('turn_compute.current',return_value=job):
            model=seq.train(*args,epochs=8,vision=.75)
        self.assertEqual(job.events['cnn_gpu'],1)
        np.testing.assert_allclose(seq.run_net(model,images,states,org),
                                   seq.run_net(baseline,images,states,org),rtol=1e-4,atol=1e-4)

    def test_turn_cli_offline_does_not_queue_coaching(self):
        import turnlab
        with (patch('sys.argv',['K5TurnLab','--train','--offline']),
              patch.object(turnlab,'run',return_value=('result',{})) as run,
              patch.object(turnlab.auto,'launch') as launch,
              patch('builtins.print')):
            self.assertEqual(turnlab.main(),0)
        self.assertIsNone(run.call_args.kwargs['coach_home'])
        launch.assert_not_called()

    def test_cpu_reference_and_gpu_both_reject_interrupted_job(self):
        @pc.session
        def execute():
            def cancel():
                raise archive.Stop()
            seq.train(*self.examples(),check=cancel)
        with patch('gpu_conv.Convolutions') as init:
            with self.assertRaises(archive.Stop):
                execute()
            init.assert_not_called()

    def test_no_context_reuse_between_threads(self):
        from concurrent.futures import ThreadPoolExecutor
        @pc.session
        def nested():
            return pc.current()
        @pc.session
        def execute():
            job=pc.current()
            with ThreadPoolExecutor(max_workers=1) as pool:
                other=pool.submit(nested).result()
            self.assertIsNot(other,job)
            self.assertIs(job,pc.current())
        execute()
