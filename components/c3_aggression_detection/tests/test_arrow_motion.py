import torch
from src import arrow_motion as a


def test_repeat_has_zero_margin():
    q=a.order.repeat(torch.randn(5,9,12,12))
    assert torch.allclose(a.margin(a.m.network(),q),torch.zeros(5),atol=1e-6)


def test_reversed_pair_cannot_both_pass():
    x=torch.randn(10,9,12,12)
    n=a.m.network()
    assert not ((a.margin(n,x)>0)&(a.margin(n,a.order.reverse(x))>0)).any()


def test_prefix_prediction():
    x=torch.randn(6,9,12,12)
    n=[a.m.network().eval()]
    assert torch.allclose(a.predict(n,x)[:2],a.predict(n,x[:2]),atol=1e-6)


def test_positive_must_agree_at_same_instant():
    same=torch.tensor([[[1.,1.],[0.,0.]],[[0.,0.],[0.,0.]]])
    offset=torch.tensor([[[1.,0.],[0.,1.]],[[0.,0.],[0.,0.]]])
    assert a.objective(same,1,[])<a.objective(offset,1,[])


def test_hard_negative_in_either_schedule():
    z=torch.zeros(2,2,2)
    base=a.objective(z,1,[(0,0)])
    z[1,1,0]=1
    assert a.objective(z,1,[(0,0)])>base


def test_same_source_penalty():
    z=torch.zeros(3,2,2)
    z[2]=1
    assert a.objective(z,1,[(0,1)])>a.objective(z,1,[(0,0)])
