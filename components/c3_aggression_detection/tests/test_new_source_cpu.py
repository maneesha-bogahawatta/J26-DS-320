import unittest

from src.new_source_cpu import provisional, partition


class SourceTrialTests(unittest.TestCase):
    def test_unscored(self):
        for score in (None, float('nan'),float('inf')):
            self.assertIsNone(provisional('Fight',score,.9))

    def test_disagreement(self):
        for label in ('Fight','NonFight'):
            self.assertIsNone(provisional(label,.2,.8))

    def test_no_opposite_class(self):
        self.assertIsNone(provisional('Fight',.1,.1))
        self.assertIsNone(provisional('NonFight',.9,.9))

    def test_unknown_class(self):
        self.assertIsNone(provisional('unknown',.1,.1))

    def test_duplicate_group(self):
        rows = [dict(group='same',video_id=i,content_sha256=i) for i in range(2)]
        with self.assertRaisesRegex(ValueError,'Duplicate group'):
            partition(rows,[])

    def test_held_out_source(self):
        rows = [dict(group='a',video_id='x',content_sha256='abc',role='evaluation')]
        with self.assertRaises(KeyError):
            partition(rows,[dict(video_id='x',split='test')])
