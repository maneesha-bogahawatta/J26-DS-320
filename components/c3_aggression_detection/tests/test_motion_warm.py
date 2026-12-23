from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
import numpy as np
import pytest
from src import motion_warm as m


@pytest.mark.parametrize('fps',[8.,15.,23.976,29.,30.,60.])
def test_prefetch_exact_and_causal(monkeypatch,fps):
    monkeypatch.setattr(m.vm.veto.b,'motion',lambda a,b: int(b[0,0])-int(a[0,0]))
    with ThreadPoolExecutor(2) as pool:
        ring=m.SplitAhead(pool,0.,False)
        first=int(6*fps)
        second=m.next_index(first,fps)
        third=m.next_index(second,fps)
        for i in range(third+1):
            ring.add(i,fps,np.full((24,24,3),i%255,np.uint8))
            if i==first:
                ring.warm(i)
                assert len(ring.early)==20
                assert all(a<b<=i for a,b in ring.early)
            if i==second:
                ring.cache.update(ring.early)
                ring.prepare(i)
                assert ring.reused==20
                assert all(a<b<=i for a,b in ring.cache)
        assert ring.stats(third/fps,pool,ring.cache)==ring.stats(third/fps)
        with pytest.raises(ValueError):
            ring.warm(first)


def test_hint_cancellation(monkeypatch):
    monkeypatch.setattr(m.vm.veto.b,'motion',lambda a,b: 1)
    monkeypatch.setattr(m,'may_warn',lambda policy,t: False)
    with ThreadPoolExecutor(2) as pool:
        ring=m.SplitAhead(pool,0.,False)
        for i in range(100):
            ring.add(i,15.,np.zeros((12,12,3),np.uint8))
        policy=SimpleNamespace(state=[.61],thresholds=[.7],last_alert=-100,cooldown_s=5)
        ring.schedule(policy,6.6)
        assert ring.early
        policy.state=[.3]
        ring.schedule(policy,6.6)
        assert not ring.early and not ring.cache
