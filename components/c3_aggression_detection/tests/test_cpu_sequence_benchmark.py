import unittest
from unittest.mock import patch
import torch
from src import cpu_sequence_benchmark as trial


class SequenceTests(unittest.TestCase):
    def test_roundtrip(self):
        x = torch.randn(4,25,6)
        for family in ('pool','gru','attention'):
            model = trial.SequenceClassifier(25,family).eval()
            other = trial.SequenceClassifier(25,family).eval()
            other.load_state_dict(model.state_dict())
            y = model(x)
            self.assertEqual(y.shape,(4,))
            self.assertTrue(torch.isfinite(y).all())
            torch.testing.assert_close(y,other(x))

    @patch.object(trial.raw,'sha256',return_value='x')
    def test_split_guard(self,_):
        a = dict(role='fit',key='a',digest='1',group='1')
        b = dict(role='dev',key='b',digest='2',group='2')
        plan = dict(locked='x',reference='x',rows=[a,b])
        trial.guard(plan)
        for key in ('digest','group','key'):
            with self.assertRaises(ValueError):
                trial.guard(dict(plan,rows=[a,dict(b,**{key:a[key]})]))

    @patch.object(trial.raw,'read',return_value={'V1':{'UBI':{'records':[]}}})
    def test_unpaired(self,_):
        with self.assertRaises(ValueError):
            trial.compare([dict(source='a',start_s=0,end_s=1,proxy_time_s=None)])
