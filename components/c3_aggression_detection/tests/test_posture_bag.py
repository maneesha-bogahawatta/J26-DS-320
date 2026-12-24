import numpy as np
import pytest
from src.posture_confirm import confirm
from src import posture_bag as pb


def observations():
    rows=np.zeros((3,56))
    rows[:,:5]=[0,0,40,100,.9]
    points=rows[:,5:].reshape(3,17,3)
    points[:,5]=[20,40,.9]
    points[:,9]=[20,60,.9]
    points[1,9,1]=10
    return rows


def test_mask_and_order():
    rows=observations()
    np.testing.assert_equal(pb.envelope(rows),pb.envelope(rows[::-1]))
    rows[:,5+9*3+2]=.2
    assert pb.envelope(rows) is None


def test_prefix_and_reset():
    z=dict(observed=observations(),offsets=np.arange(4),times=np.arange(3)*.4,segment=[0,0,1])
    seq=pb.sequence(z)
    assert seq[1][1][0,24]==.5
    assert not seq[2][1][0,21:].any()
    z['observed'][2]=0
    np.testing.assert_equal(pb.sequence(z)[1][1],seq[1][1])
    assert not len(pb.sequence(z)[2][1])


def test_gap():
    z=dict(observed=observations(),offsets=np.arange(4),times=[0,2,2.4],segment=[0,0,0])
    assert not pb.sequence(z)[1][1][0,21:].any()


def test_confirmation_before_cooldown():
    model=dict(weight=[1.],mean=[0.],scale=[1.],level=.5)
    seq=[(t,np.ones((1,1))) for t in (0,.4,.8,1.2)]
    signals=[(0,0,None,.5,1),(.4,0,None,.9,0),(.8,0,None,.9,1),(1.2,0,None,.9,1)]
    assert confirm(seq,model,signals)==[.8]
    with pytest.raises(ValueError,match='Time mismatch'):
        confirm(seq,model,signals[1:])
