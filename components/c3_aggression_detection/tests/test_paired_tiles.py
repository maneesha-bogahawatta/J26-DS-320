import pytest
import torch
from src import paired_tile_fit as f, paired_tile_trial as trial


def data(times):
    return torch.arange(len(times),dtype=torch.float).reshape(-1,1),torch.tensor(times,dtype=torch.double)


def test_boundary_pairs():
    a,b=data([0.,2.,3.,4.,5.]),data([.2,2.2,3.2,4.2,5.2])
    risk,early=f.align(a,b,6.)
    assert risk[:,:,0].tolist()==[[2.,2.],[3.,3.]]
    assert early[:,:,0].tolist()==[[0.,0.]]
    assert torch.equal(risk.flip(1),f.align(b,a,6.)[0])


def test_exclude_target_straddling_pair():
    assert f.align(data([2.7]),data([2.9]),6.)==(None,None)
    with pytest.raises(ValueError):
        f.align(data([5.9]),data([6.]),6.)


def test_shortage():
    _,pairs=f.align(data([0.,.4,.8,1.2]),data([.2,1.]),None)
    assert pairs[:,:,0].tolist()==[[0.,0.],[2.,1.]]
    with pytest.raises(ValueError):
        f.align(data([1,1]),data([1]),None)


def test_penalty():
    aligned=torch.tensor([[[1.,1.]]*6,[[0.,0.]]*6])
    poor=aligned.clone()
    poor[0,:,1]=0.
    assert f.objective(poor,1,'consistent')>f.objective(aligned,1,'consistent')
    assert torch.equal(f.objective(poor,1,'consistent'),f.objective(poor.flip(2),1,'consistent'))


def test_first_warning_only():
    assert trial.status({'contact':10.,'shifted':{'combined':[1.,8.]}},'shifted','combined')=='premature'


def test_no_motion():
    x=torch.empty(0,9,12,12)
    assert trial.infer([],1.,(x,torch.empty(0),torch.empty(0,dtype=torch.bool)))==dict(raw=[],strict=[],motion=[])


def test_rank_counts_ties_and_excludes_short_prefixes():
    from src.paired_tile_gap import rank
    t=torch.tensor([0.,1.,4.])
    assert rank(torch.tensor([0.,1.,1.]),t,6.)==.75
    assert rank(torch.tensor([1.]),t[-1:],6.) is None
    with pytest.raises(ValueError):
        rank(torch.ones(3),t,4.)
