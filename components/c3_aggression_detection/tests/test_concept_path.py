import pytest
import torch
from src import concept_path as cp,ucf_prefix_compare as case


def test_no_lookahead_and_cut():
    x=torch.randn(10,3,dtype=torch.double)
    basis=torch.eye(3,dtype=torch.double)
    times=[.4*i for i in range(len(x))]
    scenes=[0]*5+[1]*5
    z,valid=cp.features(x,times,scenes,basis)
    assert valid.tolist()==([False]*3+[True]*2)*2
    p,_=cp.features(x[:5],times[:5],scenes[:5],basis)
    assert torch.allclose(p,z[:5])
    y=x.clone()
    y[:5]*=-1
    assert torch.allclose(cp.features(y,times,scenes,basis)[0][5:],z[5:])
    model=dict(scale=[1.]*9,w=[1.]*9)
    assert torch.where(torch.isfinite(cp.predict(model,(z,valid,times))))[0].tolist()==[4,9]


def test_invalid_clock():
    with pytest.raises(ValueError):
        cp.features(torch.ones(2,3),[.2,.2],[0,0],torch.eye(3,dtype=torch.double))


def test_cooldown():
    x=torch.ones(16,1)
    t=[.4*i for i in range(16)]
    assert cp.emit(dict(scale=[1.],w=[1.],threshold=.75),(x,torch.ones(16,dtype=torch.bool),t))==[t[1],t[14]]


def test_contact_exclusion():
    with pytest.raises(ValueError,match='Contact leakage'):
        cp.learn({'a':(torch.ones(2,1),torch.ones(2,dtype=torch.bool),[.4,.8])},{'a':.8},['a'])


def test_prefix_stops_at_first():
    a=dict(t=0.,candidate=False)
    b=dict(t=.4,candidate=True)
    assert case.verify([a,b],[0,.4,.8],'candidate')==.4
    assert case.verify([a],[0],'candidate') is None
    with pytest.raises(ValueError):
        case.verify([a],[0,.4],'candidate')
    with pytest.raises(ValueError):
        case.verify([a,b,b],[0,.4,.8],'candidate')


def test_inventory_exclusion():
    rows=case.inputs.roster()
    assert len(rows)==len({r['source'] for r in rows})==14
    assert all(r['onset']>=3 and r['source'].startswith('Fighting') for r in rows)
    assert not {r['source'] for r in rows}&{r['source'] for r in case.inputs.old.roster()}


def test_comparison_boundaries_and_abstention():
    from src.ucf_prefix_audit import compare
    out=compare([(0.,.8),(1.,.1),(2.,None),(3.,.2),(3.6,.95)],4.)
    assert out==dict(target_n=2,before_n=1,target=.2,early=.8,usable=4)
    assert compare([(0.,None)],2.)['target'] is None
