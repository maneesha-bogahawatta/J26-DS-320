import unittest
import numpy as np
import torch
from src.raw_forest_trial import describe,tree,score,audit,paired_rank


class ForestAudit(unittest.TestCase):
    def test_prefix(self):
        x=torch.arange(360,dtype=torch.float32).reshape(12,5,6)
        np.testing.assert_array_equal(describe(x[:6]),describe(x)[:6])

    def test_fit_repeats(self):
        values=np.random.default_rng(4).normal(size=(160,30))
        labels=(values[:,0]>0).astype(int)
        def fit():
            return tree(values,labels,np.arange(len(values)),np.random.default_rng(33))
        self.assertEqual(fit(),fit())
        result=score([fit()],values)
        self.assertTrue(np.all((result>=0)&(result<=1)))

    def test_rank_ties(self):
        source=([dict(video_id='a',records=[dict(t_s=0.),dict(t_s=3.)])],
                {'a':dict(contact_s=5.)})
        self.assertEqual(paired_rank(source,[[1.,1.]])['mean'],.5)

    def test_zero_hits(self):
        report=audit([dict(timely=0,false_alarms=0)])
        self.assertIsNone(report['fewest_alarms_at_any_hit'])
