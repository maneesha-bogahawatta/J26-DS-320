import numpy as np
import pytest
from src.overlap_memory import Evidence,Gate

one=np.array([[0,0,10,10,.9]])
both=np.vstack([one,[6,0,16,10,.7]])
far=np.vstack([one,[11,0,21,10,.6]])


def test_overlap_requires_continuous_support():
    e=Evidence()
    assert e.step(0,0,both)==(False,False)
    assert e.step(.4,0,one)==(True,True)
    assert e.step(.8,0,one)==(True,True)
    e.step(1.2,0,one[:0])
    assert not e.step(1.6,0,one)[1]


@pytest.mark.parametrize('t,scene',[(.7,0),(.4,1)])
def test_cut(t,scene):
    e=Evidence()
    e.step(0,0,both)
    assert e.step(t,scene,one)==(False,False)


def test_expiry_no_overlap_and_reversal():
    e=Evidence()
    e.step(0,0,both)
    for i in range(1,6):
        assert e.step(.4*i,0,one)[1]
    assert not e.step(2.4,0,one)[1]
    e.step(2.8,0,far)
    assert not e.step(3.2,0,one)[1]
    with pytest.raises(ValueError):
        e.step(3.2,0,one)


def test_rescue_requires_score_and_motion_and_respects_cooldown():
    g=Gate()
    g.step(0,0,both,False,False,False,False)
    assert not g.step(.4,0,one,False,False,False,True)['warning']
    assert not g.step(.8,0,one,True,False,False,False)['warning']
    assert g.step(1.2,0,one,True,False,False,True)['rescued']
    assert not g.step(1.6,0,one,True,True,True,True)['warning']
