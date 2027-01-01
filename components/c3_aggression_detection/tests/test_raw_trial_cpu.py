import unittest
import numpy as np
from src.raw_trial_cpu import image_windows,windows,summarize
from src.raw_trial_inputs import roster


class RawStudy(unittest.TestCase):
    def test_prefix(self):
        pixels=np.random.default_rng(78).integers(0,256,(30,48,80),dtype=np.uint8)
        for func in (windows,image_windows):
            short=func(pixels[:19])
            np.testing.assert_allclose(short,func(pixels)[:len(short)],atol=1e-6)

    def test_source_roles(self):
        roles={}
        for row in roster():
            self.assertEqual(roles.setdefault(row['group'],row['role']),row['role'])
        self.assertEqual(set(roles.values()),{'fit','dev','eval'})

    def test_first_only(self):
        r=summarize([dict(contact_s=9.,warnings=[3.,7.]),dict(contact_s=9.,warnings=[]),
                     dict(contact_s=9.,warnings=[7.]),dict(contact_s=None,start_s=10.,end_s=1810.,warnings=[12.])])
        self.assertEqual((r['timely'],r['premature'],r['silent'],r['per_hour']),(1,1,1,2.))
