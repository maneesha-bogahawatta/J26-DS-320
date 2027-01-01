import unittest
import torch
from src.cpu_reservoir_study import Reservoir


class TestReservoir(unittest.TestCase):
    def test_separate_inputs(self):
        torch.manual_seed(10)
        x = torch.randn(4, 5, 6)
        net = Reservoir(5)
        torch.testing.assert_close(net(x), torch.cat([net(a) for a in x.split(1)]))

    def test_replay(self):
        x = torch.randn(4, 5, 6)
        net = Reservoir(5)
        clone = Reservoir(5)
        clone.load_state_dict(net.state_dict())
        torch.testing.assert_close(net(x), clone(x))

    def test_gradient(self):
        net = Reservoir(5)
        net(torch.randn(4, 5, 6)).sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
        self.assertEqual(set(dict(net.named_parameters())), {"readout.weight", "readout.bias"})
