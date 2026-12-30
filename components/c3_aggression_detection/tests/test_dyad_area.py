import numpy as np
import pytest
from src import dyad_area as da


def test_partner_exchange_and_time():
    p=np.zeros((4,2,8))
    p[1:,0,0]=.5
    p[2:,1,1]=.7
    base,z=da.signature(p)
    b,y=da.signature(p[:,::-1])
    np.testing.assert_allclose(base,b)
    np.testing.assert_allclose(z,y)
    reverse=da.signature(p[::-1])[1]
    assert z[0]>0
    np.testing.assert_allclose(reverse[:6],-z[:6])
    np.testing.assert_allclose(reverse[6:],z[6:])


def test_invisible_channel():
    p=np.zeros((4,2,8))
    p[1:,0,0]=1
    p[2:,1,1]=1
    p[1,0,0]=np.nan
    assert not da.signature(p)[1].any()


def frame(t,s=0,pair=(0,1)):
    row=np.array([0.,0.,30.,100.,1.]+[10.,20.,.8]*17)
    other=row.copy()
    other[[0,2]]+=60
    return dict(t=t,segment=s,pairs={pair:(np.ones(30),3)},boxes={pair[0]:row,pair[1]:other})


def test_causal_resets():
    f=[frame(t) for t in [0,.4,.8]]
    q=da.extract(f)
    assert not q[0] and not q[1] and q[2]
    for tail in [frame(1.2,1),frame(1.2,pair=(0,2)),frame(2.)]:
        rows=da.extract(f+[tail])
        assert not rows[-1]
        np.testing.assert_equal(rows[2][0,1]['ordered'],q[2][0,1]['ordered'])
    with pytest.raises(ValueError):
        da.extract(f+[frame(.8)])


def test_missing_actor_joints():
    frames=[frame(t) for t in [0,.4,.8]]
    frames[1]['boxes'][0][7::3]=.1
    assert not any(da.extract(frames))
