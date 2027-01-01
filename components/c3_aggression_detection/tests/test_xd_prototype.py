import unittest
import torch
from src.xd_prototype_study import PrototypeNet,transform


class TestPrototype(unittest.TestCase):
    def test_prefix_and_isolation(self):
        x=torch.rand(18,25,6)
        a=transform(([],{},dict(x=x),{}))[2]['x']
        b=transform(([],{},dict(y=torch.zeros_like(x),x=x[:9]),{}))[2]['x']
        torch.testing.assert_close(a[:9],b)

    def test_finite(self):
        x=transform(([],{},dict(x=torch.zeros(3,25,6)),{}))[2]['x']
        m=PrototypeNet(50,4)
        m(x).sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_replay(self):
        a,b=PrototypeNet(50,12).eval(),PrototypeNet(50,12).eval()
        b.load_state_dict(a.state_dict())
        x=torch.rand(8,50,6)
        torch.testing.assert_close(a(x),b(x))

    def test_order(self):
        net=PrototypeNet(50,1).eval()
        x=torch.rand(4,50,6)
        torch.testing.assert_close(net(x),net(x.flip(0)).flip(0))
