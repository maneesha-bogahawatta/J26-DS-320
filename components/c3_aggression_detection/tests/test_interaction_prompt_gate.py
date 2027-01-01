import numpy as np
import pytest
import torch
from src import interaction_prompt_gate as g, proposal_tiles as p


def pair(separation):
    x=np.array([[10.,10.,30.,90.,.8]+[0.]*51]*2)
    x[1,[0,2]]+=separation
    return x


def test_track_and_cut():
    before=pair(60)
    now=pair(45)
    a=p.evidence([before,now],[0,.4],[0,0])
    assert a['near'] and a['linked'] and a['closing']
    assert not p.evidence([before,now],[0,.4],[0,1])['linked']
    assert not p.evidence([before,now],[0,.9],[0,0])['linked']
    assert not p.evidence([now,before],[0,.4],[0,0])['closing']


def test_no_double_count():
    assert not p.evidence([pair(0),pair(0)],[0,.4],[0,0])['near']
    with pytest.raises(ValueError):
        p.evidence([pair(1)],[0],[0])


def test_prompt_prefix_invariance():
    x=torch.tensor([[-1.,1.]]*4+[[1.,1.],[-1.,1.]],dtype=torch.double)
    axes=torch.tensor([[1.,0.]]*3+[[-1.,0.]],dtype=torch.double)
    def run(n,scene):
        return g.signals([pair(45)]*n,scene,[j*.4 for j in range(n)],x[:n],axes)
    result=run(6,[0]*6)
    assert result[1.6]['grounded']
    assert result[1.6]==run(5,[0]*5)[1.6]
    assert not run(5,[0]*4+[1])[1.6]['rising']
    assert not result[2.]['language']


def test_invalid_history():
    with pytest.raises(ValueError):
        g.signals([],[],[],torch.ones(2,2),torch.ones(4,2))
