import numpy as np
import torch
from src.consensus_trial import sample


def test_training_ticks_and_causal_crop():
    t=np.arange(0.,12.,.4)
    x=torch.randn(len(t),8,dtype=torch.double)
    row=dict(caption=10,onset=9)
    a=sample(x,t,np.zeros(len(t)),row)
    assert a['times'] and all(7<=s<=8 for s in a['times'])
    x[t>8]=torch.nan
    b=sample(x,t,np.zeros(len(t)),row)
    for k in ('uniform','context','earlier'):
        torch.testing.assert_close(a[k],b[k])


def test_disagreement_and_cut():
    t=np.arange(0.,12.,.4)
    x=torch.randn(len(t),8,dtype=torch.double)
    assert sample(x,t,np.zeros(len(t)),dict(caption=10,onset=7)) is None
    assert sample(x,t,np.arange(len(t)),dict(caption=10,onset=9)) is None
