from dataclasses import replace
from types import SimpleNamespace
import unittest

from tests.helpers import model
from yolop.comma_source import native_lead
from yolop.model_range import ModelRange
from yolop.tracking import Track


def sample(i, observed=21.5, distance=20., **kwargs):
    m = model(mount=(0.,)*6 + (1.2,), sensor="ox03c10", timestamp_ns=1_000_000_000 + i*50_000_000,
              native_lead=(observed, .1, .95, 1.5, .22), radar=((3, distance, .2),))
    return replace(m, **kwargs)


class ModelRangeTests(unittest.TestCase):
    def setUp(self):
        self.check = ModelRange()

    def ready(self):
        for i in range(25):
            self.check.observe(sample(i))
        self.assertAlmostEqual(self.check.current[1],20.)
        self.assertLess(self.check.after,self.check.before)
        self.assertEqual(self.check.report()["model_id"], "a"*64)

    def test_ignore_future_lead_and_flip_native_right_positive(self):
        lead = SimpleNamespace(x=[21.5],y=[-.1],prob=.95,xStd=[1.5],yStd=[.22], t=[0.],probTime=0.)
        md = SimpleNamespace(leadsV3=[lead])
        self.assertEqual(native_lead(md),sample(0).native_lead)
        lead.probTime = 2.
        self.assertFalse(native_lead(md))
        lead.probTime = 0.
        lead.x[0] = float("nan")
        self.assertFalse(native_lead(md))
        self.assertFalse(native_lead(SimpleNamespace(leadsV3=[])))

    def test_a_b_a_requires_new_measurements_at_every_switch(self):
        self.ready()
        self.check.observe(sample(25, observed=19., model_id="b"*64))
        self.assertIsNone(self.check.current)
        self.assertEqual(self.check.factor,1.)
        self.assertEqual(len(self.check.samples),1)
        for i in range(26,50):
            self.check.observe(sample(i,observed=19.,model_id="b"*64))
        self.assertGreater(self.check.factor,1.)
        self.assertAlmostEqual(self.check.current[1],20.)
        self.check.observe(sample(50))
        self.assertEqual(self.check.factor,1.)
        self.assertFalse(self.check.report()["ready"])

    def test_reject_uncertain_and_ambiguous_samples(self):
        for i in range(50):
            self.check.observe(sample(i,radar=((3,20.,0.),(4,21.,.2))))
        self.assertFalse(self.check.samples)
        for i in range(50,80):
            self.check.observe(sample(i,native_lead=(21.,0.,.7,1.,.2)))
        self.assertFalse(self.check.samples)
        for i in range(81,110):
            self.check.observe(sample(i, observed=24.))
        self.assertFalse(self.check.report()["ready"])

    def test_holdout_and_age(self):
        for i in range(21):
            self.check.observe(sample(i,observed=21.5 if i<14 else 20.))
        self.assertIsNone(self.check.current)
        self.assertEqual(self.check.issue,"model_range_disagreement")
        self.check.clear()
        self.ready()
        for i in range(25,133):
            self.check.observe(sample(i,radar=()))
        self.assertFalse(self.check.report()["ready"])

    def test_drift_invalidates_prior_correction(self):
        self.ready()
        for i in range(25,28):
            self.check.observe(sample(i, observed=20.))
        self.assertEqual(self.check.issue, "model_range_drift")
        self.assertIsNone(self.check.current)

    def test_never_extrapolate_to_another_distance_or_replace_radar(self):
        self.ready()
        self.check.observe(sample(25,observed=42.,distance=39.))
        self.assertIsNone(self.check.current)
        self.assertEqual(self.check.factor,1.)
        self.check.observe(sample(26,radar=()))
        self.assertIsNone(self.check.current)

    def test_range_refinement_is_unique_and_does_not_modify_tracker(self):
        self.ready()
        t = Track(11,21.6,.25,6.,.1,self.check.last,7,.9)
        new, = self.check.adjust_tracks([t])
        self.assertEqual(new.id, t.id)
        self.assertAlmostEqual(new.x,21.2)
        self.assertEqual(t.x,21.6)
        self.assertEqual(new.vx,t.vx)
        self.assertEqual(new.y,t.y)
        ambiguous = [t,replace(t,id=12)]
        self.assertIs(self.check.adjust_tracks(ambiguous),ambiguous)
        self.check.observe(sample(25))
        self.assertEqual(self.check.adjust_tracks([t]),[t])
        self.assertIsNone(self.check.fused_id)
