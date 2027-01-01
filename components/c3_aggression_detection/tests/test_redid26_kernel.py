import unittest
import torch
from src.redid26_kernel_cv import kernel, fit, predict, diagnosis


class TestKernelCV(unittest.TestCase):
    def test_overlap(self):
        with self.assertRaises(ValueError):
            predict({},['same'],{'keys':['same']})

    def test_missing_class(self):
        with self.assertRaises(ValueError):
            fit({},[])

    def test_kernel(self):
        x=torch.randn(10,8,dtype=torch.float64)
        g=kernel(x,x)
        torch.testing.assert_close(g,g.T)
        torch.testing.assert_close(g.diag(),torch.ones(10,dtype=g.dtype))
        self.assertGreater(float(torch.linalg.eigvalsh(g).min()),-1e-7)

    def test_distinct_endpoints(self):
        rows=[dict(contact_s=9.,covered=1,warnings=t) for t in ([1.,7.],[6.],[8.],[])]
        self.assertEqual(diagnosis(rows),dict(any_hit=3,first=2,later_only=1,uncovered=0))
