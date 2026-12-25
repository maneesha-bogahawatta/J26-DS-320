import unittest
import torch
import numpy as np
from src.xd_style_study import StyleNet, matched
from src.xd_control_shift import domain_auc


class TestStyle(unittest.TestCase):
    def test_domain(self):
        z=np.zeros((25,4))
        self.assertEqual(domain_auc(z,z),.5)
        self.assertEqual(domain_auc(z,z+1),1.)

    def test_inference(self):
        model=StyleNet(5).eval()
        x=torch.rand(3,5,6)
        torch.testing.assert_close(model(x),torch.cat([model(item) for item in x.split(1)]))

    def test_backward(self):
        model=StyleNet(5)
        model(torch.ones(8,5,6)).sum().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_matching(self):
        rows=[dict(end_s=20,proxy_time_s=None,warnings=[2,16,18]),
              dict(end_s=12,proxy_time_s=None,warnings=[1]),
              dict(end_s=30,proxy_time_s=30,warnings=[3])]
        self.assertEqual(matched(rows),dict(clips=1,affected=1,alarms=1,per_hour=225.))
