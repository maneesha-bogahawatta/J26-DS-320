import unittest
from src.phase6_metrics import event, ranking, windows
from src.phase6_ceiling import interval, overlap


class EvaluationTest(unittest.TestCase):
    def test_half_open(self):
        self.assertEqual(overlap([(1,3),(3,5),(2,4)]),2)
        self.assertEqual(overlap([]),0)

    def test_ceiling(self):
        r = dict(contact=6,times=[1,2,3,4,5,5.5],scores={'a':[0,1,1,None,1,5]})
        self.assertIsNone(interval(r,'a'))
        r['scores']['a'][3]=2
        self.assertEqual(interval(r,'a'),(1,2))
        r['scores']['a'][:2]=[None,None]
        self.assertEqual(interval(r,'a'),(float('-inf'),2))

    def test_ties(self):
        result = ranking([1,0,0],[1,1,1])
        self.assertEqual(result['auroc'],.5)
        self.assertAlmostEqual(result['ap'],1/3)

    def test_order(self):
        self.assertEqual(ranking([0,1],[1,2])['ap'],1)
        self.assertEqual(ranking([0,1],[2,1])['auroc'],0)
        self.assertRaises(ValueError,ranking,[1],[.5])

    def test_first_only(self):
        rows = [dict(key=str(i),contact=10,alarms={'a':a}) for i,a in
                enumerate([[3,8],[7],[9],[9.1],[]])]
        rows.append(dict(contact=None,seconds=1800,alarms={'a':[1,6]}))
        e = event(rows,'a')
        self.assertEqual(e['precision'],2/6)
        self.assertEqual(e['recall'],2/5)
        self.assertEqual(e['rate'],4)
        self.assertEqual(e['placebo']['earlier'],1)
        self.assertEqual(e['silent'],1)

    def test_abstentions(self):
        w = windows([dict(contact=5,times=[0,1,2,3,4,4.5],
                          scores={'a':[None,1,None,2,3,5]})],'a')
        self.assertEqual((w['excluded_positive'],w['positive'],w['negative']),(1,2,1))
        self.assertEqual(w['auroc'],1)
