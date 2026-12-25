import pytest
import torch
from src import transition_agreement as a

t=a.tr


def make(x,scenes=None):
    return t.features(x,scenes or [0]*len(x),[j*.4 for j in range(len(x))])


def test_future_independence():
    x=torch.randn(20,10)
    w=torch.randn(30,dtype=torch.double)
    assert torch.allclose(t.scores(make(x),w)[:12],t.scores(make(x[:12]),w))


def test_cut_resets_history():
    x=torch.randn(20,10)
    w=torch.ones(30,dtype=torch.double)
    y=t.scores(make(x,[0]*10+[1]*10),w)
    assert torch.isneginf(y[10:15]).all()
    assert torch.allclose(y[10:],t.scores(make(x[10:]),w))


def test_bad_time():
    with pytest.raises(ValueError):
        t.features(torch.ones(2,4),[0,0],[1,1])


def test_duplicate_alarms():
    assert a.merge([1,6],[1.1,5.99,11])==[1,6,11]
    assert t.alarms([1,2],[1,2],1)==[2]


def test_peak_counts():
    with pytest.raises(ValueError):
        a.limit([0]*9)
    assert a.limit([0]*10+[1])==0


def test_negative_direction():
    w=t.train([(torch.ones(3,dtype=torch.double),torch.empty(0,3))],
              [-torch.ones(2,3,dtype=torch.double)]*3)
    assert (w>0).all()
