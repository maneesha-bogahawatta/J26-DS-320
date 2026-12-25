import torch
import pytest
from src import normal_contrast as n


def test_no_section_leakage():
    for a,b,d in ((4,12,16),(1300,1308,2608),(20,28,48)):
        s=n.ns.sections(a,b,d)
        assert 0<len(s)<=8
        assert all(0<=u<v<=d and (v<=a or b<=u) for u,v in s)
        assert all(y<=z for (_,y),(z,_) in zip(s,s[1:]))


def test_hard_normal_contrast():
    pos=torch.tensor([[1.,0.],[1.,.2]])
    neg=[torch.tensor([[0.,0.],[-1.,0.]]) for _ in range(3)]
    w,b=n.train(pos,neg)
    assert (pos@w>b).all()
    assert (neg[0]@w<b).all()
    with pytest.raises(ValueError):
        n.train(pos,neg[:2])


def test_one_source_cannot_vote_twice():
    p=torch.eye(4)
    m=[-p,-2*p,-3*p]
    a,b=n.train(p,m)
    m[0]=m[0].repeat(3,1)
    c,d=n.train(p,m)
    torch.testing.assert_close(a,c)
    torch.testing.assert_close(b,d)


def test_past_only():
    v=torch.randn(20,32)
    times=[i*.4 for i in range(20)]
    scenes=[0]*10+[1]*10
    before=n.query(v,times,scenes,times[16])
    v[17:]=1.
    v[:10]=42.
    torch.testing.assert_close(n.query(v,times,scenes,times[16]),before)
