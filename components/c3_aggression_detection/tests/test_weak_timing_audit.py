import unittest
import numpy as np
import torch
from src.weak_timing_audit import rotate,compare,check_recordings
from src.clock_sensitivity import aligned


class TimingTests(unittest.TestCase):
    def test_counts_exclusions_and_immutability(self):
        targets={'one':torch.tensor([0,0,0,-1,1,1]),'two':torch.tensor([0,0])}
        saved={k:v.clone() for k,v in targets.items()}
        result=rotate(targets,np.random.default_rng(3))
        for k,t in saved.items():
            self.assertTrue(torch.equal(t,targets[k]))
            self.assertEqual(sorted(t.tolist()),sorted(result[k].tolist()))
            self.assertTrue(torch.equal(t<0,result[k]<0))

    def test_ties(self):
        self.assertEqual(compare(1,[0,1,1])['upper_tail'],.75)
        ctx=[dict(video_id='sample',records=[dict(t_s=t) for t in (0.,2.,4.)])]
        summary=check_recordings((ctx,{'sample':{'contact_s':6.}}),[[1.,1.,1.]],100)
        self.assertEqual(summary['observed'],.5)
        self.assertEqual(summary['upper_tail'],1.)

    def test_boundary(self):
        self.assertTrue(aligned(32.))
        for v in (None,0.,15.99,32.01):
            self.assertFalse(aligned(v))
