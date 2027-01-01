import pytest
from src.crowd_confirmation import Confirm


def test_crowd_confirmation_time():
    c=Confirm()
    assert not c.step(0,0,3,.8,.3,False)
    assert not c.step(.4,0,2,.8,.3,True)
    assert c.pending
    assert c.step(.8,0,1,.6,.1,False)
    assert c.alarm==.8
    assert not c.step(1.2,0,2,.8,.1,True)


@pytest.mark.parametrize('t,scene,count,score,margin',[
    (.4,0,0,.9,.1),(.4,0,2,.5,.1),(.4,0,2,.9,0),(.7,0,2,.9,.1),(.4,1,2,.9,.1)])
def test_cancel_on_missing_evidence(t,scene,count,score,margin):
    c=Confirm()
    assert not c.step(0,0,3,.9,.1,True)
    assert not c.step(t,scene,count,score,margin,False)
    assert not c.step(t+.4,scene,1,.9,.1,False)


def test_no_delay_if_one_pair():
    c=Confirm()
    assert c.step(0,0,2,.8,.2,True)
    with pytest.raises(ValueError):
        c.step(0,0,2,.8,.2,False)


def test_ablation_consistency():
    assert Confirm('plain').step(0,0,4,.8,.1,True)
    assert not Confirm('all').step(0,0,1,.8,.1,True)
    with pytest.raises(ValueError):
        Confirm('invalid')
