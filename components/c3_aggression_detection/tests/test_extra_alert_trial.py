import unittest
from src import extra_alert_trial as t


def item(role, value):
    return dict(t=3.,roles={'0':role},local=[value]*4,away=[0.]*4)


class FilterTests(unittest.TestCase):
    def setUp(self):
        self.bank = {'a':[item('target',1.),item('earlier',-.1)],
                     'b':[item('normal',-1.)],'c':[item('proposal',10.)]}

    def test_fitting_excludes_held(self):
        model = t.fit(self.bank,['a','b'],0)
        self.bank['c'][0]['local'] = [-5.]*4
        self.assertEqual(t.fit(self.bank,['a','b'],0),model)
        with self.assertRaises(ValueError):
            t.fit(self.bank,['a','b','c'],0)

    def test_filter(self):
        model = t.fit(self.bank,['a','b'],0)
        self.assertTrue(t.decide(item('proposal',1.),model)['ridge'])
        self.assertFalse(t.decide(item('proposal',-1.),model)['ridge'])

    def test_background(self):
        p = item('proposal',1.)
        p['away'] = [2.,2.,0.,0.]
        self.assertFalse(t.decide(p,t.fit(self.bank,['a','b'],0))['spatial'])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            t.vector(item('target',float('nan')))

    def test_cooldown(self):
        self.assertEqual(t.merge([3.,8.],[]),[3.,8.])
        self.assertEqual(t.merge([3.,8.],[1.,2.,9.]),[1.,8.])

    def test_missing_proposal(self):
        row = dict(key='c',fold=0,alarms={'bag':[]})
        with self.assertRaises(ValueError):
            t.evaluate([row],[t.fit(self.bank,['a','b'],0)],self.bank)
