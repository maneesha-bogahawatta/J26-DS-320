import torch
import pytest
from src import motion_recurrence as r,recurrence_delivery as d


def signal(size,side):
    a=torch.zeros(9,12,12)
    a[2::3,:,side:side+4]=size
    return a


def test_repeat_and_burst():
    h=r.History()
    for j in range(5):
        assert not h.step(.4*j,0,signal(1,0))['novel']
    assert not h.step(2.,0,signal(4,0))['novel']
    q=h.step(2.4,0,signal(2,8))
    assert q['novel'] and q['similarity']==0 and q['count']==4


def test_memory_and_cuts():
    h=r.History()
    for j in range(50):
        q=h.step(.4*j,0,signal(1,0))
    assert q['count']==18
    assert h.step(20.,1,signal(2,8))['count']==0
    assert h.step(21.,1,signal(2,8))['count']==0
    with pytest.raises(ValueError):
        h.step(21.,1,None)


def test_no_substitute_motion():
    h=r.History()
    assert h.step(0,0,None) is None
    with pytest.raises(ValueError):
        h.step(.4,0,torch.full((9,12,12),float('nan')))


def test_first_warning_boundaries():
    assert d.prior.classify(6,3)=='timely'
    assert d.prior.classify(6,5)=='timely'
    assert d.prior.classify(6,2.9)=='premature'
    assert d.prior.classify(6,5.1)=='late'
    assert d.prior.classify(6,None)=='no_precontact'
    assert r.merge([1.,6.],[1.1,5.,12.])==[1.,6.,12.]
