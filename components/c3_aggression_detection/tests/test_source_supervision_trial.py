import unittest
import torch
from src.source_supervision_trial import curate


class SupervisionTests(unittest.TestCase):
    def setUp(self):
        self.keys=['a','b','c']
        contexts=[dict(video_id=k,records=[dict(t_s=.4*i) for i in range(16)]) for k in self.keys]
        labels={k:dict(contact_s=6.0 if k=='a' else None) for k in self.keys}
        values={k:torch.zeros((16,25,6)) for k in self.keys}
        targets={k:torch.zeros(16,dtype=torch.long) for k in self.keys}
        targets['a'][7:]=-1
        targets['a'][8:13]=1
        self.source=contexts,labels,values,targets
        self.groups={'a':'a','b':'same','c':'same'}

    def test_single_group_and_spacing(self):
        _,audit=curate(self.source,self.groups,'grouped')
        self.assertEqual(sum(0 in audit[k] for k in ('b','c')),1)
        self.assertEqual(audit['a'].count(1),1)
        for targets in audit.values():
            kept=[i for i,v in enumerate(targets) if v!=-1]
            self.assertTrue(all(b-a>=4 for a,b in zip(kept,kept[1:])))

    def test_abstention_only(self):
        for arm in ('grouped','stable','combined'):
            _,audit=curate(self.source,self.groups,arm)
            for k,labels in audit.items():
                for i,label in enumerate(labels):
                    self.assertIn(label,[-1,int(self.source[3][k][i])])
        self.assertEqual(self.source[3]['a'].tolist().count(1),5)

    def test_uncertain_times(self):
        _,audit=curate(self.source,self.groups,'stable')
        self.assertEqual([i for i,v in enumerate(audit['a']) if v==1],[9,10,11])
