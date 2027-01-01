import unittest
import numpy as np
from src.recording_evidence import timeline, overlap


class RecordingEvidence(unittest.TestCase):
    def test_one_recording_multiple_intervals(self):
        row = timeline([6, .8, 12], 20)
        self.assertEqual(row['intervals'], 3)
        self.assertFalse(row['at_least_one_second'])

    def test_partial(self):
        self.assertTrue(timeline([1],5)['at_least_one_second'])
        self.assertFalse(timeline([2.86],5)['full_history'])
        self.assertTrue(timeline([3],5)['full_history'])

    def test_invalid(self):
        for values in [[],[-1],[5],[float('nan')]]:
            self.assertRaises(ValueError,timeline,values,5)

    def test_shifted_copy(self):
        x = np.random.default_rng(2).normal(120,30,(12,576))
        self.assertTrue(overlap(x,x[3:8]))
        self.assertFalse(overlap(x,x[3:7]))
        self.assertFalse(overlap(x,np.zeros_like(x)))
