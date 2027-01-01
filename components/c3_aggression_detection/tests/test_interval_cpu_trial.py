import unittest
import numpy as np
from src.interval_cpu_trial import blocks


class IntervalChecks(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(51).normal(size=(12,17)).astype('float32')

    def extract(self,x,reset=100):
        records = [dict(t_s=i*.4,segment_id=int(i>=reset)) for i in range(len(x))]
        return blocks(dict(records=records),np.arange(len(x)),x)

    def test_prefix(self):
        for a,b in zip(self.extract(self.x[:7]),self.extract(self.x),strict=True):
            np.testing.assert_allclose(a,b[:7],atol=1e-5)

    def test_reset(self):
        for a,b in zip(self.extract(self.x[6:]),self.extract(self.x,6),strict=True):
            np.testing.assert_allclose(a,b[6:],atol=1e-5)

    def test_gap(self):
        records = [dict(t_s=i*.4+int(i>=6)*5,segment_id=0) for i in range(12)]
        result = blocks(dict(records=records),np.arange(12),self.x)
        for a,b in zip(self.extract(self.x[6:]),result,strict=True):
            np.testing.assert_allclose(a,b[6:],atol=1e-5)

    def test_bad_order(self):
        with self.assertRaises(ValueError):
            blocks(dict(records=[dict(t_s=1.,segment_id=0)]*12),np.arange(12),self.x)
