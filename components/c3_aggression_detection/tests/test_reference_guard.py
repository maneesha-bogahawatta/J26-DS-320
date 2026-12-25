import pytest
import torch
from src import reference_guard as g
from src.sampling_phase import due


def test_bound_is_exact():
    rng=torch.Generator().manual_seed(123)
    q,a,b=[torch.randn((n,12),generator=rng) for n in (10,9,7)]
    raw,bound=g.margins(q,a,b)
    deleted=[]
    for rows in (a,b):
        for j in range(len(rows)):
            rem=torch.cat((rows[:j],rows[j+1:]))
            deleted.append(g.margins(q,rem,b)[0] if rows is a else g.margins(q,a,rem)[0])
    torch.testing.assert_close(bound,torch.stack(deleted).amin(0))
    assert (bound<=raw+1e-6).all()


def test_deferral_expires(monkeypatch):
    guard=g.Guard(dict(positive=None,negative=None))
    values=iter([-.1,.1,-.1,.1,-.1,.1])
    monkeypatch.setattr(g,'margins',lambda *args:(torch.tensor(.2),torch.tensor(next(values))))
    def tick(t,scene,proposal):
        return guard.step(t,scene,torch.ones(5),.6,proposal)[2]
    assert not tick(0,0,True)
    assert not tick(.4,1,False)
    assert not tick(.8,1,True)
    assert not tick(1.5,1,False)
    assert not tick(1.9,1,True)
    assert tick(2.3,1,False)
    with pytest.raises(ValueError):
        tick(2.3,1,False)


def test_phase_clock():
    last=-float('inf')
    ticks=[]
    for i in range(20):
        if due(i/15,last):
            last=i/15
            ticks.append(i)
    assert ticks==[3,9,15]
