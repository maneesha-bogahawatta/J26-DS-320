import numpy as np
from src import pair_path as p


def frames():
    return [dict(t=i*.4,segment=0,pairs={(1,2):(np.full(30,i*.1),1)}) for i in range(8)]


def test_targets():
    y=p.targets(frames(),0,(1,2))
    np.testing.assert_allclose(y.reshape(3,-1)[:,0],[.3,.5,.7])


def test_censor_at_cut_gap_or_pair_loss():
    for change in [dict(segment=1),dict(t=8),dict(pairs={})]:
        f=frames()
        f[2].update(change)
        assert p.targets(f,0,(1,2)) is None


def test_causal_stream():
    w=np.ones((61,36))*.02
    d=np.ones(36)
    f=frames()
    a=list(p.stream(f,w,d))
    f[5]['pairs'].clear()
    assert a[:5]==list(p.stream(f,w,d))[:5]


def test_no_history_abstains():
    f=frames()[0]
    f['pairs'][(1,2)]=(np.ones(30),0)
    assert list(p.stream([f],None,None))==[(0.,(None,None))]


def test_threshold_and_cooldown():
    assert p.emit([(0,(1,None)),(1,(2,None)),(2,(3,None)),(6,(2,None))],1)==[1,6]
