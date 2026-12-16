import unittest
from src.avenue_control_study import aggregate


class TestAvenue(unittest.TestCase):
    def setUp(self):
        self.files={'a':dict(frames=250,fps=25),'b':dict(frames=900,fps=30)}
        self.rows=[dict(source=k,start_s=0,end_s=t,covered=1,decisions=2,
                        contact_s=None,warnings=w) for k,t,w in [('a',10,[1,5]),('b',30,[])]]

    def test_rate(self):
        s=aggregate(self.rows,self.files)
        self.assertEqual((s['seconds'],s['per_hour'],s['clips_with_alarms']),(40,180,1))
        self.assertIsNone(s['recall'])

    def test_empty(self):
        self.rows[0]['warnings']=[]
        self.assertEqual(aggregate(self.rows,self.files)['per_hour'],0)

    def test_incomplete(self):
        for change in [dict(covered=0),dict(end_s=9),dict(warnings=[11]),dict(contact_s=2)]:
            with self.assertRaises(ValueError):
                aggregate([dict(self.rows[0],**change),self.rows[1]],self.files)

    def test_unpaired(self):
        with self.assertRaises(ValueError):
            aggregate(self.rows[:1],self.files)
