import pytest
from src.scene_surprise import Monitor
from src.scene_delivery import evaluate


def warm():
    m=Monitor(1.)
    for i in range(7):
        assert not m.step(.4*i,0,0.)[0]
    return m


def test_ready_with_lag():
    m=warm()
    assert m.step(2.8,0,2.)==(True,True,False)
    assert m.step(3.2,0,2.)==(True,True,True)
    assert m.step(3.6,0,None)==(False,False,False)
    assert not m.step(4.,0,4.)[2]


def test_noise_and_missing():
    m=Monitor(1.)
    for i in range(12):
        m.step(.4*i,0,None)
    assert not m.step(4.8,0,10.)[0]
    m=Monitor(1.)
    for i in range(12):
        m.step(.4*i,0,2. if i%2 else 0.)
    assert m.step(4.8,0,2.1)==(True,False,False)


@pytest.mark.parametrize('time,scene',[(3.1,0),(2.8,1)])
def test_scene_or_gap(time,scene):
    assert warm().step(time,scene,4.)==(False,False,False)


def test_expired_observations():
    m=warm()
    for i in range(7,42):
        m.step(i*.4,0,None)
    assert not m.step(16.8,0,3.)[0]


def test_no_duplicate_clock():
    with pytest.raises(ValueError):
        warm().step(2.,0,1.)


def test_latency_can_miss():
    seq=[dict(t=0.,elapsed=.1,alarm=False),dict(t=.4,elapsed=.85,alarm=True)]
    assert not evaluate(seq,1.8,[.4])['timely']
    assert evaluate(seq,2.,[.4])['timely']


def test_no_post_boundary_credit():
    seq=[dict(t=0.,elapsed=.1,alarm=False),dict(t=.4,elapsed=.55,alarm=True)]
    assert evaluate(seq,.4,[])['frame'] is None
    with pytest.raises(ValueError):
        evaluate(seq,2.,[])


def test_bad_clock():
    with pytest.raises(ValueError):
        evaluate([dict(t=0.,elapsed=.1,alarm=False),dict(t=.4,elapsed=.2,alarm=True)],2.,[.4])
    with pytest.raises(ValueError):
        evaluate([dict(t=0.,elapsed=.1,alarm=False)],2.,[])
