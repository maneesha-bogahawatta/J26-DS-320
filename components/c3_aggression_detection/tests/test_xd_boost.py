import unittest
import torch
import numpy as np
from src.xd_boost_study import training, design, predict


class TestBoost(unittest.TestCase):
    def setUp(self):
        self.data = ([],{},dict(a=torch.rand(5,25,6),b=torch.rand(3,25,6)),
                      dict(a=torch.tensor([0,0,1,1,-1]), b=torch.tensor([0,0,0])))

    def test_weights(self):
        x,y,w=training(self.data)
        self.assertEqual(len(x),7)
        self.assertAlmostEqual(w[y==0].sum(),w[y==1].sum())
        self.assertAlmostEqual(w[:2].sum(),w[4:].sum())

    def test_keys(self):
        with self.assertRaises(ValueError):
            training((*self.data[:3],dict(reversed(list(self.data[3].items())))))

    def test_prefix(self):
        a=design(self.data)
        self.data[2]['a'][-1]=100
        b=design(self.data)
        np.testing.assert_array_equal(a[:4],b[:4])
        np.testing.assert_array_equal(a[5:],b[5:])

    def test_invalid(self):
        class Invalid:
            def predict(self,x,**kwargs):
                return np.full(len(x),np.nan)
        with self.assertRaises(ValueError):
            predict([Invalid()],design(self.data),self.data)
