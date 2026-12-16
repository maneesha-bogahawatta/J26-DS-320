import unittest
import torch
from src.redid26_study import ResidualNet, partitions, raw


def fixture():
    rows=[]
    for group,n in [('replay',6),('development',4),('fit',16),('dance',4),('avenue',16)]:
        for i in range(n):
            k=f'dancing_{i+1:03d}_small' if group=='dance' else group+str(i)
            rows.append(dict(key=k,group=group))
    return rows


class TestReDID(unittest.TestCase):
    def test_independent_folds(self):
        rows=fixture()
        held=[]
        for fit,dev,test,controls in partitions(rows):
            self.assertEqual(len(fit+dev+test+controls),46)
            self.assertEqual(len(set(fit+dev+test+controls)),46)
            held.extend(test)
        self.assertEqual(len(held),26)
        self.assertEqual(len(set(held)),26)

    def test_role(self):
        train,dev,test,_=next(partitions(fixture()))
        self.assertTrue(all(x.startswith('replay') for x in test))
        self.assertEqual(len(train),17)
        self.assertEqual(len(dev),5)

    def test_duplicate(self):
        rows=fixture()
        rows[0]['key']=rows[1]['key']
        with self.assertRaises(ValueError):
            list(partitions(rows))

    def test_first_only(self):
        rows=[dict(contact_s=10.,warnings=[1.,8.]),dict(contact_s=None,warnings=[4.],start_s=0.,end_s=120.)]
        stats=raw.summarize(rows)
        self.assertEqual(stats['timely'],0)
        self.assertEqual(stats['per_hour'],30.)

    def test_replay(self):
        a,b=ResidualNet(25).eval(),ResidualNet(25).eval()
        b.load_state_dict(a.state_dict())
        x=torch.randn(6,25,6)
        torch.testing.assert_close(a(x[:2]),b(x)[:2])
