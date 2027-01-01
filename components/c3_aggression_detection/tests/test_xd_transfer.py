import unittest
import torch
from src.xd_transfer_study import enrich, Subspace
from src.xd_external_inputs import roster
from src.xd_neighbor_control import Neighbor


class TransferTests(unittest.TestCase):
    def test_unique_online(self):
        def row(key, domain='online_source', status='candidate'):
            return dict(clip=key,domain=domain,status=status,source=key[0])
        rows=[row('b2'),row('b1'),row('a1'),row('c','other'),row('d',status='conflict')]
        self.assertEqual([r['clip'] for r in roster(rows)],['a1','b1'])

    def test_prefix(self):
        x=torch.rand(18,25,6)
        a=enrich(([],{},dict(x=x),{}))[2]['x']
        b=enrich(([],{},dict(x=x[:10]),{}))[2]['x']
        torch.testing.assert_close(a[:10],b)

    def test_recording_boundary(self):
        x=torch.rand(4,25,6)
        a=enrich(([],{},dict(y=torch.ones_like(x),x=x),{}))[2]['x']
        b=enrich(([],{},dict(x=x),{}))[2]['x']
        torch.testing.assert_close(a,b)

    def test_no_ignored_training_examples(self):
        x=torch.rand(7,4,6)
        y=torch.tensor([1,0,1,-1,-1,0,0])
        a=Neighbor(4).fit(([],{},dict(x=x),dict(x=y)))
        x[y==-1]=300
        b=Neighbor(4).fit(([],{},dict(x=x),dict(x=y)))
        torch.testing.assert_close(a.bank,b.bank)
        self.assertEqual(len(a.bank),5)

    def test_state(self):
        x=torch.rand(6,50,6)
        a,b=Subspace(50).eval(),Subspace(50).eval()
        b.load_state_dict(a.state_dict())
        torch.testing.assert_close(a(x),b(x))
