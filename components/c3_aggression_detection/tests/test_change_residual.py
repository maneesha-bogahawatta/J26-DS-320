import pytest
import torch
from src import change_residual as cr


def sample(seed):
    return torch.randn(14,5,generator=torch.Generator().manual_seed(seed))


def seq(x):
    return cr.series(x,[0]*len(x),torch.arange(len(x))*.4)


def test_forecast_prefix():
    x=sample(1)
    w=cr.forecast([[seq(sample(i))] for i in (2,3)])
    rank=torch.arange(10,dtype=torch.double)
    def run(v):
        return cr.score(cr.encode(seq(v),w),rank)
    assert torch.allclose(run(x)[:9],run(x[:9]))
    assert torch.isneginf(run(x)[:5]).all()


@pytest.mark.parametrize('cut',[True,False])
def test_reset(cut):
    x=sample(2)
    t=torch.arange(14)*.4
    if not cut:
        t[7:]+=1
    scene=[0]*7+[int(cut)]*7
    a=cr.series(x,scene,t)
    z=cr.score(cr.encode(a,None),torch.ones(10,dtype=torch.double))
    assert torch.isneginf(z[7:12]).all()
    assert torch.isfinite(z[12:]).all()


def test_smooth_rank():
    p=torch.tensor([[1.,0.]],dtype=torch.double)
    n=torch.cat([p,-p,-p])
    w=cr.learn([(p,-p)]*3,[n,n])
    assert (p@w)>0
    assert torch.allclose(w,cr.learn([(p,-p)]*3,[n.flip(0),n]))


def test_invalid():
    with pytest.raises(ValueError):
        cr.series(sample(3),[0]*14,[0]*14)
    with pytest.raises(ValueError):
        cr.forecast([[seq(sample(2))]])
    with pytest.raises(ValueError):
        cr.learn([],[])
