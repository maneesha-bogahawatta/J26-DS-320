import unittest
import torch
from src.redid26_matched_cv import Head,base,verify,DEFAULT,raw


class TestMatched(unittest.TestCase):
    def test_reject_different_data(self):
        orig=dict(fit_ids=['pos_a','n_1'],dev_ids=['pos_b'],source_manifest_sha256='a',
                  embedding_receipt_sha256='b',label_status='provisional')
        fold=[['pos_a'],['pos_b'],['pos_c']]
        verify(fold,orig,orig)
        with self.assertRaises(ValueError):
            verify(fold,orig,dict(orig,fit_ids=['pos_a','n_2']))

    def test_serialization(self):
        z=torch.randn(6,9,dtype=torch.float64)
        state=dict(x=base.features(z),a=torch.randn(6,dtype=torch.float64),bias=torch.tensor(.1))
        net=Head(state)
        torch.testing.assert_close(net(z),Head(net.state_dict())(z))

    def test_fold_recount(self):
        if not (DEFAULT/'comparison.json').exists():
            self.skipTest('Experiment output absent')
        run=raw.read(DEFAULT/'comparison.json')
        roster,splits=base.split_plan()
        for k,v in base.recount(run['records'],splits,roster).items():
            self.assertAlmostEqual(v,run['summary']['Matched'][k])
        for i in range(5):
            self.assertEqual(raw.read(DEFAULT/str(i)/'provisional.json'),
                             raw.read(base.DEFAULT/str(i)/'v1/provisional.json'))
