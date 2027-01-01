from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from src.veto_monitor import Ahead,Ring,may_warn,mon,veto


def test_hint_follows_head_without_mutating():
    head = mon.ec.CausalDecision((.5,1.000001))
    assert not may_warn(head,0.)
    assert not head.update(0.,(0.,0.),True,0)[2]
    assert not head.update(.4,(1.,0.),True,0)[2]
    assert may_warn(head,.4)
    assert head.update(.8,(1.,0.),True,0)[2]
    assert not may_warn(head,.8)
    assert not may_warn(head,6.)
    assert not head.update(1.2,(0.,0.),True,1)[2]
    assert not may_warn(head,1.2)


@pytest.mark.parametrize('fps',[8.,15.,23.976,29.,30.,60.])
def test_schedule_reuses_exact_past_pairs(monkeypatch,fps):
    def mock_motion(a,b):
        return (int(b[0,0])-int(a[0,0]))%128
    monkeypatch.setattr(veto.b,'motion',mock_motion)
    with ThreadPoolExecutor(2) as pool:
        ring = Ahead(pool,0.,False)
        baseline = Ring()
        last = -1.
        sample = 0.
        for i in range(int(fps*7)):
            frame=np.full((35,35,3),i%128,np.uint8)
            ring.add(i,fps,frame)
            baseline.add(i,fps,frame)
            assert all(a<b<=i for a,b in ring.cache)
            assert len(ring.cache)<=40
            t=i/fps
            if t+1e-9>=sample:
                while sample<=t+1e-9:
                    sample+=1/15
                if t-last>=.4-1e-8:
                    last=t
                    assert ring.stats(t,pool,ring.cache)==baseline.stats(t)
                    if t<3 or t>4.5:
                        ring.prepare(i)
        with pytest.raises(KeyError):
            ring.stats((i+1)/fps,pool,ring.cache)
