import unittest
from unittest.mock import patch
import numpy as np
from src import paired_data_study as s


class PairedData(unittest.TestCase):
    def test_clock(self):
        t = np.arange(1.2, 9., .4)
        idx = s.pair(t, 8.)
        np.testing.assert_allclose(t[idx], [3.6, 6])
        self.assertIsNone(s.pair(t, 4))
        self.assertRaises(ValueError, s.pair, [1, 1], 6)

    def test_null_ties(self):
        y = np.array([True, False]*3)
        self.assertEqual(s.study(np.zeros((6,6)), y, 99)['p'], 1)

    def test_ref_only_scaling(self):
        x = np.arange(12.).reshape(6,2)
        np.testing.assert_allclose(s.kernel(x,x), s.kernel(x,np.vstack([x,x*200]))[:6,:6])

    def test_disjoint(self):
        plan = dict(locked='ok', rows=[dict(role=r, group='g') for r in ('fit','dev')])
        with patch.object(s.raw,'read',return_value=plan), patch.object(s.raw,'sha256',return_value='ok'):
            self.assertRaisesRegex(ValueError, 'Source overlap', s.run)

    def test_constant_change_cancels(self):
        x = np.arange(12.).reshape(6,2)
        k = s.kernel(x, np.vstack([x,x]))
        np.testing.assert_allclose(k[:6,:6]+k[6:,6:]-k[:6,6:]-k[6:,:6], 0, atol=1e-12)
