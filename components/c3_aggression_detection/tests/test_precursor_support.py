import pytest
import numpy as np
from src.precursor_support import History,fit,replay,score

box=np.array([[10,10,20,30,.8]])
empty=np.empty((0,5))


def test_two_ticks_not_two_people():
    h=History()
    assert h.step(0,0,np.vstack([box,box]),100) is None
    assert h.step(.4,0,empty,100) is None
    assert h.step(.8,0,box,100) is not None


@pytest.mark.parametrize('time,scene',[(.7,0),(.4,1)])
def test_no_cross_gap_or_cut(time,scene):
    h=History()
    h.step(0,0,box,100)
    assert h.step(time,scene,box,100) is None
    with pytest.raises(ValueError):
        h.step(time,scene,box,100)


def test_expired_detection():
    h=History()
    h.step(0,0,box,100)
    for i in range(1,6):
        h.step(.4*i,0,empty,100)
    assert h.step(2.4,0,box,100) is None


def test_wait_never_backdates():
    x=np.ones(4)
    m=fit({k:[x] for k in range(5)})
    assert score(m,None)==0
    assert replay([(0,1,None),(.4,1,x)],[0],m,2)==[.4]
    assert replay([(0,1,None),(.4,1,x)],[0],m,0)==[]
    assert replay([(0,1,None),(.4,2,x)],[0],m,2)==[]
    assert replay([(0,1,None),(.7,1,x)],[0],m,2)==[]
