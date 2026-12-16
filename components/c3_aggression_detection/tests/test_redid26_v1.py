import unittest
from src.redid26_v1_cv import verify_ids
from src.redid26_v1_compare import assign, aggregate, validate
from src.redid26_v1_inputs import timeline


class TestV1CV(unittest.TestCase):
    def test_unique_exposure(self):
        names=[str(i) for i in range(18)]
        folded=assign(names)
        self.assertEqual(sorted(sum(folded,[])),sorted(names))
        self.assertEqual(assign(list(reversed(names))),folded)

    def test_repeated_control_rejected(self):
        with self.assertRaises(ValueError):
            assign(['a']*18)

    def test_overlap_rejected(self):
        split=[['pos_1'],['pos_2'],['pos_3']]
        state=dict(fit_ids=['pos_1'],dev_ids=['pos_2'])
        verify_ids(state,split)
        state['dev_ids'].append('pos_3')
        with self.assertRaises(ValueError):
            verify_ids(state,split)

    def test_prefix(self):
        self.assertEqual(timeline(29,2),[0,12,24,37,49])
        self.assertEqual(timeline(30,1.2),[0,12,24])

    def test_first_and_duration(self):
        rows=[dict(source='pos',contact_s=10.,frame_interval_s=1/25,start_s=0.,end_s=10.,warnings=[1.,8.]),
              dict(source='avenue_1',contact_s=None,start_s=0.,end_s=30.,warnings=[2.]),
              dict(source='dancing_1',contact_s=None,start_s=0.,end_s=90.,warnings=[])]
        result=aggregate(rows)
        self.assertEqual(result['per_hour'],30.)
        self.assertEqual(result['timely'],0)
        self.assertEqual(result['safe_first'],0)
        with self.assertRaises(ValueError):
            validate(rows,{},['pos'])
