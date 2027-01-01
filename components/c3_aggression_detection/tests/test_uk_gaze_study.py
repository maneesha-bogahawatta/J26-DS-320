import unittest
import numpy as np
from src.uk_gaze_study import clip_check


class ClipStudyTests(unittest.TestCase):
    def test_repeated_records_are_not_clips(self):
        with self.assertRaises(ValueError):
            clip_check(np.zeros((756,2,2)))

    def test_invalid_features(self):
        with self.assertRaises(ValueError):
            clip_check(np.full((36,3,2),np.nan))

    def test_counts_once(self):
        x=np.random.default_rng(135).normal(size=(36,10,4))
        r=clip_check(x)
        self.assertEqual(r['tp']+r['fn'],9)
        self.assertEqual(r['fp']+r['tn'],27)
        self.assertIsNone(r['first_warning_recall'])
        self.assertIsNone(r['false_alarms_per_hour'])
        self.assertEqual(r,clip_check(x))

    def test_no_variation(self):
        r=clip_check(np.zeros((36,10,4)))
        self.assertEqual(r['balanced_accuracy'],.5)
