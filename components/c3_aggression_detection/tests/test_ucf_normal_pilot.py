import unittest
import torch
from src.ucf_normal_pilot import fit, network, predict


class NormalPilotTests(unittest.TestCase):
    def test_reject_event(self):
        with self.assertRaises(ValueError):
            fit(([],{'x':dict(contact_s=3,kind='ucf_normal')},{},{}))

    def test_reject_old_dataset(self):
        with self.assertRaises(ValueError):
            fit(([],{'x':dict(contact_s=None,kind='weak_ubi')},{},{}))

    def test_independence(self):
        x=torch.rand(8,25,6)
        w=network(150).state_dict()
        model=dict(states=[w],center=torch.zeros(150),scale=torch.ones(150))
        a=predict(model,([],{},dict(x=x),{}))
        b=predict(model,([],{},dict(x=x,y=x),{}))
        torch.testing.assert_close(torch.tensor(a[0]),torch.tensor(b[0]))
        self.assertEqual(len(b),2)
