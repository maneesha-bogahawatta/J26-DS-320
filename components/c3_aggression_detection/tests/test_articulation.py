import numpy as np
import pytest
from src import pair_articulation as pa


def box(x):
    j=np.array([[x+i%3,2*i+5,.9] for i in range(17)],float)
    return np.r_[x-5,0,x+5,45,.9,j.flatten()]


def test_swap_and_mirror():
    a={1:box(4),2:box(26)}
    b={1:box(7),2:box(24)}
    x=pa.features(a,b,(1,2))
    np.testing.assert_allclose(x,pa.features(a,b,(2,1)))
    for p in (*a.values(),*b.values()):
        p[[0,2]]=50-p[[2,0]]
        p[5::3]=50-p[5::3]
    np.testing.assert_allclose(x,pa.features(a,b,(1,2)))


def test_no_evidence():
    a=box(7)
    a[7::3]=.1
    assert np.isnan(pa.actor(a,1)).all()
    x=pa.features({1:a,2:a},{1:a,2:a},(1,2))
    np.testing.assert_equal(pa.fill(x,np.ones_like(x)),np.ones_like(x))


def test_reset():
    def frame(t,s=1,pair=(1,2)):
        return dict(t=t,segment=s,pairs={pair:([],1)},boxes={i:box(i*3) for i in pair})
    f=[frame(0),frame(.4),frame(.8,2),frame(1.9,2),frame(2.3,2,(2,3))]
    assert list(map(bool,pa.observations(f)))==[False,True,False,False,False]


def test_missing_side():
    a=box(1)
    a[5+9*3+2]=0.
    y=pa.actor(a,1)
    assert np.isnan(y[0,1:4]).all()
    assert np.isfinite(y[1,1:4]).all()
    a[3]=0
    with pytest.raises(ValueError):
        pa.actor(a,1)
