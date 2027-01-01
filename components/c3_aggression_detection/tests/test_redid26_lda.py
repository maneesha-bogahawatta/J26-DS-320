import pytest
import torch
from src.redid26_lda_cv import fit_chunks, Experiment
from src.redid26_rank_audit import auc


def test_rank():
    assert auc([1,2,2,3], [0,0,1,1]) == .875
    assert auc([1,2], [-1,1]) is None
    with pytest.raises(ValueError):
        auc([1,float('nan')],[0,1])


def test_balancing_and_restoration():
    a = torch.tensor([[1.,2.,1.,2.,0.],[1.,3.,1.,1.,0.]])
    b = a.flip(0).neg()
    m = fit_chunks([(0,a),(1,b)])
    n = fit_chunks([(0,a.repeat(2,1)),(1,b)])
    torch.testing.assert_close(m(a), n(a))
    torch.testing.assert_close(m(a), Experiment.restore(m.state_dict())(a))
    assert m(b).mean() > m(a).mean()
    with pytest.raises(ValueError):
        fit_chunks([(1,b)])
