import unittest

from src.paired_data_cpu import matched


class TestMatchedData(unittest.TestCase):
    def test_missing_input_excluded(self):
        self.assertEqual(matched([dict(lead=2,rgb=.9,v1=.8),
                                  dict(lead=4,rgb=None,v1=None)]), {})

    def test_ambiguous_time_excluded(self):
        self.assertEqual(matched([dict(lead=1.2,rgb=.9,v1=.9),
                                  dict(lead=4,rgb=.1,v1=.1)]), {})

    def test_disagreement_excluded(self):
        self.assertEqual(matched([dict(lead=2,rgb=.9,v1=.6),
                                  dict(lead=4,rgb=.1,v1=.8)]), {})

    def test_single_class_excluded(self):
        self.assertEqual(matched([dict(lead=2,rgb=.9,v1=.8)]), {})

    def test_one_pair_per_source(self):
        self.assertEqual(matched([dict(lead=2,rgb=.9,v1=.8),
                                  dict(lead=4,rgb=.1,v1=.2),
                                  dict(lead=5,rgb=.4,v1=.5)]), {0:1,1:0})
