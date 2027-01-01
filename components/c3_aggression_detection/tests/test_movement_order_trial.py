import unittest
import torch
from src import movement_order_trial as m


class MovementOrderTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tiles = torch.randn(7,9,12,12,generator=torch.Generator().manual_seed(7))
        self.a = m.describe(self.tiles)

    def test_reflection(self):
        b = self.tiles.flip(3)
        b[:,::3] *= -1
        torch.testing.assert_close(m.describe(b),self.a)

    def test_shuffle_preserves_static(self):
        static = m.representation(self.a,None)
        self.assertEqual(len(m.ORDERS),6)
        self.assertFalse(static[:,16:].any())
        for order in m.ORDERS.values():
            torch.testing.assert_close(m.representation(self.a,order)[:,:16],static[:,:16])

    def test_reversal(self):
        a = m.representation(self.a,(0,1,2))
        b = m.representation(self.a,(2,1,0))
        torch.testing.assert_close(a[:,16:24],-b[:,16:24])
        torch.testing.assert_close(a[:,24:32],b[:,24:32])
        torch.testing.assert_close(a[:,32:],-b[:,32:])

    def test_prefix(self):
        v = torch.randn(12,18,32,2,generator=torch.Generator().manual_seed(5))
        def run(v):
            t = torch.arange(len(v))*.4
            ids,x,_ = m.trial.rec.m.regions(v,t>=0,t>2,t)
            return ids,m.describe(x)
        ids,x = run(v)
        j,y = run(v[:9])
        self.assertEqual(j.tolist(),[2,3,4,5,8])
        torch.testing.assert_close(x[ids<9],y)

    def test_empty(self):
        self.assertEqual(m.describe(self.tiles[:0]).shape,(0,3,8))
