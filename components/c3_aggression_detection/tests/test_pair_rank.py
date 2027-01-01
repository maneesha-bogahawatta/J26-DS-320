import numpy as np
import pytest
from src import pair_rank as p


def matrix(x):
    return np.full((1,p.WIDTH),x,dtype=float)


def test_only_observed_pairs():
    rows=np.zeros((2,56),dtype=float)
    rows[:,:5]=[[0,0,10,40,.8],[30,0,40,40,.7]]
    s=p.Stream()
    assert len(s.step(0,0,rows))==0
    assert s.step(.4,0,rows).shape==(1,p.WIDTH)
    assert len(s.step(.8,0,rows[:1]))==0
    assert len(s.step(1.2,0,rows))==0
    assert len(s.step(1.6,1,rows))==0
    assert len(s.step(3,1,rows))==0


def test_training_uses_only_clear_history():
    seq=[(i,matrix(i)) for i in range(12)]
    [(pos,neg)]=p.grouped(seq,[(3,9)])
    assert list(pos[:,0])==[6,7]
    assert list(neg[:,0])==[3,4,5]


def test_missing_ignored_not_labelled():
    assert not p.grouped([(0,matrix(0)),(2,matrix(0)[:0])],[(0,4)])
    assert p.score({},matrix(0)[:0]) is None


def test_reject_shared_source():
    with pytest.raises(ValueError):
        p.train({'a':[(matrix(1),matrix(0))],'b':[(matrix(1),matrix(0))]},
                {'a':matrix(1),'c':matrix(1)})


def test_cooldown_and_strict_cutoff():
    model=dict(mean=np.zeros(p.WIDTH),scale=np.ones(p.WIDTH),
               weight=np.ones(p.WIDTH),level=0.)
    assert p.alarms([(0,matrix(0)),(1,matrix(1)),(3,matrix(2)),(6,matrix(2))],model)==[1,6]
