import unittest
import numpy as np
from src.crossfit_cpu import crossfit, ROOT, read, data


class CrossfitTests(unittest.TestCase):
    def test_fold_excludes_own_labels(self):
        x = np.random.default_rng(89).normal(size=(40,6))
        y = [0,1]*20
        g = [str(i//4) for i in range(40)]
        a,folds = crossfit(x,y,g)
        self.assertEqual(len(set(folds)),5)
        for group in set(g):
            self.assertEqual(len({f for k,f in zip(g,folds) if k==group}),1)
        mod = [1-v if f==0 else v for f,v in zip(folds,y)]
        b,_ = crossfit(x,mod,g)
        idx = np.array(folds)==0
        np.testing.assert_allclose(np.array(a)[idx],np.array(b)[idx])

    def test_missing_class(self):
        with self.assertRaises(ValueError):
            crossfit(np.zeros((10,5)),[1]*10,list('abcdefghij'))

    @unittest.skipUnless((ROOT/'provisional.json').exists(),'optional local experiment')
    def test_local_record(self):
        report = read(ROOT/'provisional.json')
        self.assertFalse(report['human_verified'])
        self.assertFalse(read(ROOT/'fit.json')['full_replays_executed'])
        folds = {}
        for r in report['rows']:
            self.assertEqual(folds.setdefault(r['group'],r['fold']),r['fold'])
            self.assertIn(r['provisional'],(None,r['weak']))
        self.assertTrue(set(report['source_ids']).isdisjoint(read(data.V1/'results.json')['dev_ids']))
