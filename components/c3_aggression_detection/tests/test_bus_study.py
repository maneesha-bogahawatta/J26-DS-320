import numpy as np
import torch
from src.bus_study import proposal,support,fit
from src.bus_prefix import prefix


def test_no_history():
    p=np.zeros(2)
    event=(.3,1.,1.,p,p,20.)
    assert proposal([[event]])[0] is None
    assert proposal([[],[event]])[0] is None
    assert proposal([[(1.,1.,1.,p,p,20.)],[event]])==(4,'provisional_2d_proxy')


def test_short_v1():
    assert support(48,30,.7)==(1,None)
    assert support(48,25,.7)==(2,None)
    assert support(150,30,.7)[1] is not None


def test_start_causality():
    p=np.zeros((4,2,17,3))
    a=prefix(p)
    p[1:]=np.random.default_rng(1).random(p[1:].shape)
    np.testing.assert_array_equal(a,prefix(p))


def test_fit_constant_column():
    state=fit(torch.tensor([[1.,1.],[2.,1.]]),torch.tensor([0.,1.]))
    assert torch.isfinite(state['w']).all()
