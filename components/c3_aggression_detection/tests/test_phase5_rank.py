import unittest
import numpy as np
import torch
from src import phase5_rank as rank, phase5_trial as trial
from src import phase5_relative as rel


class TimingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        g = torch.Generator().manual_seed(2)
        self.axes = torch.randn(10, 12, generator=g)
        self.x = torch.randn(24, 12, generator=g)
        self.t = np.arange(24)*.4

    def make(self, x):
        return rank.features(x, self.t, np.zeros(24), self.axes)

    def test_prefix(self):
        x = self.x.clone()
        x[10:] *= -1
        for a,b in zip(self.make(x),self.make(self.x)):
            torch.testing.assert_close(a[:10], b[:10])

    def test_reset(self):
        _,_,ok = rank.features(self.x,self.t,np.arange(24)>=10,self.axes)
        self.assertEqual(ok[10:14].tolist(), [False,False,False,True])

    def test_time_gap(self):
        t = self.t.copy()
        t[8:] += .7
        _,_,ok = rank.features(self.x,t,np.zeros(24),self.axes)
        self.assertFalse(ok[8:11].any())

    def test_matching(self):
        _,cov,good = self.make(self.x)
        matches = rank.matches(self.t,good,cov,9.5,True)
        self.assertTrue(matches)
        for j, ids in matches:
            self.assertTrue(1 <= 9.5-self.t[j] <= 3)
            self.assertTrue(all(i<=j-4 and 9.5-self.t[i]>3 for i in ids))
            self.assertLessEqual(len(ids),3)

    def test_bad_clock(self):
        with self.assertRaises(ValueError):
            rank.features(self.x, self.t[::-1], np.zeros(24), self.axes)

    def test_overlap(self):
        with self.assertRaises(ValueError):
            trial.check_split(['a'],['b'],[dict(key='b',contact=5)],['b'])

    def test_no_history(self):
        _,cov,good = self.make(self.x)
        self.assertEqual(rank.matches(self.t,good,cov,3,True),[])

    def test_relative_reset(self):
        item = rank.features(self.x,self.t,np.arange(24)>=10,self.axes)
        x = rel.relative((*item,self.t))[0]
        self.assertEqual(float(x[13,:10].abs().max()),0.)
        torch.testing.assert_close(x[14,:10], item[0][14,:10]-item[0][13,:10])

    def test_relative_prefix(self):
        x = self.x.clone()
        x[12:] = 0.
        torch.testing.assert_close(rel.relative((*self.make(x),self.t))[0][:12],
                                   rel.relative((*self.make(self.x),self.t))[0][:12])

    def test_diagnostic_ignores_late_ticks(self):
        d = rel.diagnostic((np.arange(6),),np.array([0.,1.,1.,2.,2.,9.]),5.)
        self.assertEqual(d['peak'],2.)
        self.assertEqual(d['gap'],1.)
        self.assertAlmostEqual(d['win'],5.5/6)

    def test_fit_isolated(self):
        bank = {k:(*self.make(self.x.roll(i,0)),self.t) for i,k in enumerate('abcd')}
        labels = dict(a=9.5,b=8.,c=None,d=7.)
        model = rank.fit(bank,labels,list('abc'),'matched')
        del bank['d']
        again = rank.fit(bank,labels,list('abc'),'matched')
        torch.testing.assert_close(model['w'],again['w'])
        self.assertTrue(torch.isneginf(rank.scores(model,bank['a'])[:3]).all())
