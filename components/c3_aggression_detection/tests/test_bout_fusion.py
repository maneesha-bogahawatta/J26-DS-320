import pytest
import torch
from src import field_fusion as fusion, field_order as order, bout_watch as watch
from src.bout_cache import slices
from src.bout_forecast import project,scores


def test_order_after_motion():
    h=order.Order(1.)
    assert not h.step(1.,0,2.,.2,1.)
    assert h.step(1.4,0,.2,.6,1.)==['motion_then_appearance','either_order']


def test_context_resets():
    for t,seg in [(2.,0),(1.4,1)]:
        h=order.Order(1.)
        h.step(1.,0,2.,.2,1.)
        assert not h.step(t,seg,.2,.6,1.)


def test_previous_sample_only():
    h=fusion.Fusion(dict(joint=1.,instant=1.,field_level=1.,mu_m=0.,mu_a=0.,sd_m=1.,sd_a=.1))
    assert h.step(1.,0,2.,.2,1.)==[]
    assert h.step(1.4,0,.2,.6,1.)==['joint']
    assert not h.step(2.,0,2.,.7,-1.)
    with pytest.raises(ValueError):
        h.step(2.,0,.2,.8,1.)


def test_no_leak_on_bout_boundary():
    b=list(slices([(30,100),(44,65),(150,170),(221,260)],10,241))
    assert len(b)==2 and b[0]['prefix']==[]
    assert min(b[1]['prefix'])>170 and max(b[1]['prefix'])<221
    assert min(b[1]['active'])==221 and max(b[1]['active'])<241


def test_source_balancing():
    q=torch.eye(2,dtype=torch.double)
    assert torch.allclose(project(q,q,q.new_ones(2)),
        project(q[[0,0,1]],q[[0,0,1]],q.new_tensor([.5,.5,1.])))


def test_bounded_prefix():
    x=torch.randn(50,512,dtype=torch.double)
    axes=torch.randn(512,3,dtype=torch.double)
    v=scores(x,axes)
    for i in range(1,51):
        assert torch.allclose(v[i-1],scores(x[max(0,i-14):i],axes)[-1])


def test_arm_does_not_use_previous_or_current_confirmation():
    g=watch.Watch(2.)
    assert not g.step(0.,0,None,.7,1.,True)
    assert not g.step(.4,0,None,.7,1.,False)
    assert not g.step(.8,0,None,.2,1.,False)
    assert g.step(1.2,0,None,.6,1.,False)==['appearance','either']
    assert not g.step(1.6,0,None,.7,1.,False)


def test_watch_expiry_and_cut():
    for stop,seg in [(26,0),(2,1)]:
        g=watch.Watch(2.)
        for i in range(stop):
            assert not g.step(.4*i,0,None,.2,1.,i==0)
        assert not g.step(.4*stop,seg,None,.7,1.,False)
