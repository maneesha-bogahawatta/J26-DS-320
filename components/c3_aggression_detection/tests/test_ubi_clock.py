import numpy as np
import pytest
import torch
from src import ubi_clock_trial as trial, ubi_clock_support as support, ubi_clock_placebo as placebo


def test_prefix_crop():
    x=torch.randn(50,8,dtype=torch.double)
    t=np.arange(50)*.4
    seg=np.zeros(50)
    a=trial.sample(x,t,seg,12)
    assert a[2] and all(1<=12-s<=3 for s in a[2])
    x[t>=12]=torch.nan
    b=trial.sample(x,t,seg,12)
    torch.testing.assert_close(a,b)


def test_no_cross_cut():
    x=torch.randn(50,8,dtype=torch.double)
    t=np.arange(50)*.4
    with pytest.raises(ValueError):
        trial.sample(x,t,np.arange(50),12)
    z,v=trial.paths(trial.tr.features(x,(t>=8).astype(int).tolist(),t))
    assert not v[20:25].any()
    assert v[25]


def test_rivals_and_score():
    x=torch.randn(40,8,dtype=torch.double)
    t=np.arange(40)*.4
    data=trial.tr.features(x,[0]*40,t)
    q,v=trial.paths(data)
    examples=[trial.sample(x,t,np.zeros(40),j) for j in (8,10,12)]
    with pytest.raises(ValueError):
        trial.fit(examples,[q[v]])
    w=trial.fit(examples,[q[v],q[v],q[v]])
    assert torch.isfinite(trial.score(data,w)).equal(v)


def test_normal_weighting():
    parts=[torch.randn(30,3,dtype=torch.double) for _ in range(3)]
    a=support.calibration(parts)
    b=support.calibration([parts[0].repeat(2,1),*parts[1:]])
    torch.testing.assert_close(a,b)
    with pytest.raises(ValueError):
        support.calibration(parts[:1])


def test_placebo_range():
    rng=np.random.default_rng(2)
    assert all(8<=placebo.draw(rng,{'original':48})<=45 for _ in range(100))
    with pytest.raises(ValueError):
        placebo.draw(rng,{'original':10})
