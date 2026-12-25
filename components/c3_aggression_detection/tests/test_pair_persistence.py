import numpy as np
from src import pair_persistence as pp


def test_no_carry_after_scene_cut():
    rows=np.zeros((2,56),dtype=float)
    rows[:,:5]=[[0,0,10,40,.8],[30,0,40,40,.7]]
    z=dict(times=np.arange(6)*.4,segment=[0,0,0,1,1,1],offsets=np.arange(7)*2,
           observed=np.tile(rows,(6,1)))
    w=pp.pr.WIDTH
    model=dict(mean=np.zeros(w),scale=np.ones(w),weight=np.ones(w))
    result=pp.sequence(z,model)
    assert [r[2] is not None for r in result]==[False,False,True,False,False,True]
    # The first motion estimate changes the feature delta even in a still scene.
    for i in (2,5):
        assert result[i][3]==result[i][1]-result[i-1][1]
    assert result[3][1:] == (None,None,None)
    np.testing.assert_allclose(result[2][1:],result[5][1:])


def test_gap_does_not_confirm():
    assert pp.select([(0,.9,None),(.4,.2,.2),(.8,.9,None)],2,.3)==[]
