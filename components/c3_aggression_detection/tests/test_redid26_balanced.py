import unittest
from src.redid26_balanced_cv import train_fold, fit, base


class BalancedTests(unittest.TestCase):
    def test_reject_extra_overlap(self):
        for mode in (True,False):
            with self.assertRaises(ValueError):
                train_fold({},['tr'],['dev'],['held'],['control'],
                           {'fit':['held'],'dev':[]},None,mode)

    def test_missing_training_groups(self):
        with self.assertRaises(ValueError):
            fit({},[],.001)

    def test_saved_results(self):
        import pathlib
        paths=[base.ROOT/k for k in ('balanced_cv','kernel_extra_cv')]
        if not all((p/'comparison.json').exists() for p in paths):
            self.skipTest('Local experiment artifacts unavailable')
        roster,splits=base.split_plan()
        for folder in paths:
            r=base.raw.read(folder/'comparison.json')
            verified=base.recount(r['records'],splits,roster)
            for k,v in verified.items():
                self.assertAlmostEqual(v,r['summary']['Balanced']['stats'][k])
            plan=base.raw.read(folder/'protocol.json')
            for i,fold in enumerate(plan['folds']):
                import torch
                state=torch.load(folder/f'fold{i}.pt',weights_only=True,map_location='cpu')
                self.assertEqual(state['model']['keys'],fold[0]+plan['extra']['fit'])
                self.assertEqual(state['dev'],fold[1]+plan['extra']['dev'])
                self.assertFalse(set(state['model']['keys']+state['dev']) & set(fold[2]+fold[3]))
