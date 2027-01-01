import numpy as np
import pytest
from src import rgb_rescue as r


def test_shifted_control_reversal():
    x=np.random.default_rng(1).normal(size=(3,3,512))
    a=r.directions(x)
    b=r.directions(x[:,[0,2,1]])
    np.testing.assert_allclose(a[2],-b[2])
    np.testing.assert_allclose(a[0],b[1])


def test_gaps_and_scene_change():
    s=r.Stream(np.eye(3,512))
    z=np.zeros((0,56))
    def step(t,scene):
        return s.step(t,scene,z,np.ones(512))[1]
    assert all(step(t,0) is None for t in (0,.4,.8))
    assert step(1.2,0) is not None
    assert step(1.6,1) is None
    for t in (2.,2.4,2.8):
        step(t,1)
    assert step(4.,1) is None
    with pytest.raises(ValueError):
        step(4.,1)


def test_merged_cooldown():
    assert r.emit([1,2,3,6,7],[None,.8,.9,.5,.7],.5,[1,3])==[1,7]


def test_bad_input():
    with pytest.raises(ValueError):
        r.Stream(np.eye(3,512)).step(1,1,np.zeros((0,56)),np.full(512,np.nan))
