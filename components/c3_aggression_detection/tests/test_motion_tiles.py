import torch
import pytest
from src import motion_tiles as m, motion_tile_results as r, motion_tile_order as o


def sample(n):
    x=torch.zeros(n,18,32,2)
    x[:,6:10,25:28,0]=20
    return x,torch.ones(n,dtype=torch.bool),torch.zeros(n,dtype=torch.long),torch.arange(n)*.4


def test_future_and_right_edge():
    x,valid,s,t=sample(7)
    x[5:,:,:10]=70
    ix,a,xy=m.regions(x,valid,s,t)
    j,b,pos=m.regions(x[:5],valid[:5],s[:5],t[:5])
    assert j.tolist()==[2,3,4] and torch.equal(a[:3],b)
    assert torch.equal(pos,xy[:3]) and (pos[:,0]>10).all()
    assert b.shape==(3,9,12,12)


def test_no_fill():
    x,v,s,t=sample(10)
    v[2]=False
    s[6:]=1
    assert m.regions(x,v,s,t)[0].tolist()==[5,8,9]
    x.zero_()
    assert not len(m.regions(x,v,s,t)[0])


def test_gap_and_clock():
    x,v,s,t=sample(6)
    t[3:]+=2
    assert m.regions(x,v,s,t)[0].tolist()==[2,5]
    with pytest.raises(ValueError):
        m.regions(x,v,s,-t)


def test_transformations():
    x=torch.randn(3,9,12,12)
    assert torch.equal(m.flip(m.flip(x)),x)
    assert torch.equal(o.reverse(o.reverse(x)),x)
    assert torch.equal(o.repeat(x)[:,:3],x[:,-3:])
    assert torch.equal(o.reverse(x)[:,:3],x[:,-3:])


def test_comparison_box():
    assert r.covers([10,3],[160,60,80,60])
    assert not r.covers([10,3],[159,60,80,60])


def test_supervision_boundary():
    x=torch.randn(6,9,12,12)
    data={'train':(x,torch.arange(6),5,None)}
    with pytest.raises(ValueError,match='leakage'):
        m.bags(data,['train'])


def test_replay_timing_and_provenance():
    from src.motion_tile_parity import audit
    row=dict(times=[.4],values=[2.],xy=[[3,4]],contact=2.,level=1.)
    start=dict(t='0',elapsed='.03',score='',alarm='False')
    end=dict(t='.4',elapsed='.5',score='2',reverse='-1',static='-1',xy='[3,4]',alarm='True')
    assert audit([start,end],row)['lead']==1.5
    for override in [dict(xy='[4,3]'),dict(reverse='1'),dict(elapsed='.3'),dict(score='1')]:
        with pytest.raises(ValueError):
            audit([start,dict(end,**override)],row)
