import unittest
from src.ubi_label_reconciliation import check,index,summarize


class Reconcile(unittest.TestCase):
    def setUp(self):
        self.r=dict(source='a',proxy_time_s=4,start_s=0,end_s=5,warnings=[0,2])
        self.p=dict(label='weak_fight_intervals',publisher_onset_s='4',
                    independently_verified_contact_s='')

    def test_first_only(self):
        fact=check(self.r,'00001',1,5,self.p)
        out=summarize(index([self.r]),{'a':fact})
        self.assertEqual(out['timely'],0)
        self.assertIsNone(out['verified_first_contact_recall'])
        self.assertIsNone(out['all_controls']['per_hour'])

    def test_shift(self):
        with self.assertRaises(ValueError):
            check(self.r,'00011',1,5,self.p)

    def test_truncated(self):
        with self.assertRaises(ValueError):
            check(self.r,'0000',1,5,self.p)

    def test_separate_endpoint(self):
        with self.assertRaises(ValueError):
            check(self.r,'00001',1,5,dict(self.p,independently_verified_contact_s='4'))

    def test_duplicates(self):
        with self.assertRaises(ValueError):
            index([self.r,self.r])

    def test_duration_weighting(self):
        rows=index([dict(self.r,proxy_time_s=None,warnings=[2]),
                    dict(self.r,source='b',proxy_time_s=None,start_s=2,warnings=[])])
        out=summarize(rows,{k:dict(full=k=='a',weak_start_s=None) for k in rows})
        self.assertEqual(out['all_controls']['per_hour'],450)
        self.assertEqual(out['complete_controls']['seconds'],5)
        self.assertEqual(out['excerpt_controls']['seconds'],3)
        self.assertIsNone(out['weak_recall'])
